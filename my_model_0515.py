from Vis.visualizer import get_local
get_local.activate()

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'      # 本机GPU内存不够

TARGET_TIC_LEN = 512

from sklearn.metrics import roc_auc_score, precision_score, recall_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_curve, auc  # 添加这行
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from torch.cuda.amp import autocast
from torch.utils.tensorboard import SummaryWriter
from transform import video_transforms, volume_transforms
import SimpleITK as sitk
from torch.autograd import Variable
from pytorchvideo.transforms import (
    ApplyTransformToKey,
    Normalize,
    RandomShortSideScale,
    RemoveKey,
    ShortSideScale,
    UniformTemporalSubsample
)
import csv
import torch.nn.functional as F

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from viclip_factory import ViCLIPEncoder
from model_factory import InternVideo2Encoder
from typing import Any, Tuple, Union, Optional, List
from losses.cls_loss import LabelSmoothCELoss, BCE_LOSS, SoftmaxEQLV2Loss, SoftTargetCrossEntropy

print(f"Using GPU: {torch.cuda.current_device()}, name: {torch.cuda.get_device_name()}")


def cosine_anneal_schedule(t, nb_epoch, lr):
    cos_inner = np.pi * (t % (nb_epoch))  # t - 1 is used when t has 1-based indexing.
    cos_inner /= (nb_epoch)
    cos_out = np.cos(cos_inner) + 1
    return float(lr / 2 * cos_out)

def multimodal_collate_fn(batch):
    """
    batch 中每个元素是:
      (frames_list, inputs, targets, patient, grey, tic)
    我们只需要 inputs (视频张量)、grey、tic、targets 四部分。
    """

    frames_lists, inputs_list, targets_list, patients, greys, tics = zip(*batch)
    #print(f"[DEBUG] greys shape before collate fn: {greys[0].shape}")  # [1,224,224]对
    #print(f"[DEBUG] tics shape before collate fn: {tics[0].shape}")  # [1,TIC_len]对

    vids = torch.stack(inputs_list, dim=0)  # [B, C, 4, H, W]

    grey_tensors = []
    for g in greys:
        if g.ndim == 3:
            g = g.expand(3, -1, -1)
        grey_tensors.append(g)
    greys = torch.stack(grey_tensors, dim=0)  # [B, 3, H, W]
    #print(f"[DEBUG] greys shape in multi collate fn: {greys.shape}")  # [B, 3, 224, 224]对

    processed_tics = []
    for t in tics:
        #print(f"[DEBUG] t shape before collate processing: {t.shape}")  # [TIC_len,]
        # 假设每个 t 是 [L,] 
        t1 = t.squeeze()                  # [L]
        t2 = t1.unsqueeze(0).unsqueeze(0) # [1,1,L]
        # 线性插值到 TARGET_TIC_LEN
        t3 = F.interpolate(
            t2, size=TARGET_TIC_LEN,
            mode='linear', align_corners=False
        ).squeeze()                       # [TARGET_TIC_LEN]

        # —— 归一化到 [0,1] —— 
        t_min, t_max = t3.min(), t3.max()
        if t_max > t_min:
            t4 = (t3 - t_min) / (t_max - t_min)
        else:
            # 如果全常数，设为全 0
            t4 = torch.zeros_like(t3)

        processed_tics.append(t4)
    # stack 成 [B, TARGET_TIC_LEN]
    tics_tensor = torch.stack(processed_tics, dim=0)

    # —— labels
    labels = torch.tensor(targets_list, dtype=torch.long)

    return vids, greys, tics_tensor, labels, patients


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.2, gamma=3, size_average=True):
        super(FocalLoss, self).__init__()
        self.alpha = torch.tensor(alpha).cuda()
        self.gamma = gamma
        self.size_average = size_average

    def forward(self, pred, target):
        # 如果模型最后没有 nn.Sigmoid()，那么这里就需要对预测结果计算一次 Sigmoid 操作
        pred = torch.softmax(pred,dim=1) # 先把 logits 变成概率，形状为 [B, C]，B 是 batch_size，C 是类别数

        # 构造 one-hot mask，构造的是预测向量的one-hot 形式
        class_mask = torch.zeros(pred.shape[0], pred.shape[1]).cuda()
        class_mask.scatter_(1, target.view(-1, 1).long(), 1.)

        # 利用 one-hot mask 将所需概率值挑选出来；比如说我们有一个预测向量 [0.1, 0.9]，那么 class_mask 就是 [0, 1]，那么 probs 就是 0.9
        probs = (pred * class_mask).sum(dim=1).view(-1, 1) #.view(-1,1):[B]->[B,1];有B个样本
        probs = probs.clamp(min=0.0001, max=1.0)  # 限制概率值范围，避免 log(0) 的情况

        # 计算概率的 log 值
        log_p = probs.log()

        # 根据论文中所述，对 alpha　进行设置（该参数用于调整正负样本数量不均衡带来的问题）
        alpha = torch.ones(pred.shape[0], pred.shape[1]).cuda()
        alpha[:, 0] = alpha[:, 0] * (1 - self.alpha)
        alpha[:, 1] = alpha[:, 1] * self.alpha

        alpha = (alpha * class_mask).sum(dim=1).view(-1, 1)

        # 根据 Focal Loss 的公式计算 Loss
        batch_loss = -alpha * (torch.pow((1 - probs), self.gamma)) * log_p
        if self.size_average:
            loss = batch_loss.mean()
        else:
            loss = batch_loss.sum()

        return loss

class TripleEncoderModel(nn.Module):
    def __init__(self,
                 image_encoder: Any,
                 video_text_encoder: Any,
                 embed_dim: int = 512,
                 num_classes: int = 2):
        super().__init__()
        self.image_enc = image_encoder
        self.vt_enc    = video_text_encoder
        # ViCLIP 输出 768 → 512
        self.img_proj = nn.Linear(768, embed_dim)

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 3, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, vid_frames, vt_texts, img_np):
        # 视频 + 文本 分支
        # Defensive: ensure encode_video and encode_text are callable
        encode_video_fn = getattr(self.vt_enc, "encode_video", None)
        if not callable(encode_video_fn):
            raise TypeError(f"vt_enc.encode_video is not callable: {type(encode_video_fn)}")
        vid_feat = encode_video_fn(vid_frames)     # expected [B,512]

        encode_text_fn = getattr(self.vt_enc, "encode_text", None)
        if not callable(encode_text_fn):
            raise TypeError(f"vt_enc.encode_text is not callable: {type(encode_text_fn)}")
        text_feat = encode_text_fn(vt_texts)       # expected [B,512]

        # ————— 图像 —————
        img_feats = []
        B = img_np.size(0)
        for i in range(B):
            single = img_np[i]
            encode_image_fn = getattr(self.image_enc, "encode_image", None)
            if not callable(encode_image_fn):
                raise TypeError(f"image_enc.encode_image is not callable: {type(encode_image_fn)}")
            feat_i = encode_image_fn(single)  # 返回 [1,768] or [768]
            img_feats.append(feat_i)

        # 合并成 [B,768]
        img_feats = torch.cat([x if isinstance(x, torch.Tensor) else torch.as_tensor(x) for x in img_feats], dim=0)
        # 投影到 [B,512]
        img_feat = self.img_proj(img_feats)

        # 拼接并分类：确保都是 tensors
        vid_feat = vid_feat if isinstance(vid_feat, torch.Tensor) else torch.as_tensor(vid_feat)
        text_feat = text_feat if isinstance(text_feat, torch.Tensor) else torch.as_tensor(text_feat)
        img_feat = img_feat if isinstance(img_feat, torch.Tensor) else torch.as_tensor(img_feat)
        fused = torch.cat([vid_feat, img_feat, text_feat], dim=1)  # [B,1536]
        return self.classifier(fused)                             # [B,num_classes]

class KZDataset(torch.utils.data.Dataset):
    def __init__(self, path_0=None,path_1=None, typ='train',transform=None, rand=False):
        self.data_info_0 = self.get_img_info(path_0)
        self.data_info_1 = self.get_img_info(path_1)
        if rand:
            random.seed(1)
            random.shuffle(self.data_info_0)
            random.shuffle(self.data_info_1)

        if typ == 'val':
            self.data_info = self.data_info_0 + self.data_info_1
            self.data_samplr = video_transforms.Compose([UniformTemporalSubsample(4)])  # (C, T, H, W)
            self.data_transform = video_transforms.Compose([
                video_transforms.Resize(256, interpolation='bilinear'),   # (T, H, W, C)
                video_transforms.CenterCrop(size=(224, 224)),
                video_transforms.ToTensorVideo(),
                video_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

        elif typ == 'train':
            self.data_info = self.data_info_0 + self.data_info_1
            self.data_samplr = video_transforms.Compose([UniformTemporalSubsample(4)])  # (C, T, H, W)
            self.data_transform = video_transforms.Compose([
                video_transforms.Resize(256, interpolation='bilinear'),  # (T, H, W, C)
                video_transforms.RandomCrop(size=(224, 224)),
                video_transforms.ToTensorVideo(),
                video_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        
        elif typ == 'test':
            self.data_info = self.data_info_0 + self.data_info_1
            self.data_samplr = video_transforms.Compose([UniformTemporalSubsample(4)])  # (C, T, H, W)
            self.data_transform = video_transforms.Compose([
                video_transforms.Resize(256, interpolation='bilinear'),  # (T, H, W, C)
                video_transforms.RandomCrop(size=(224, 224)),
                video_transforms.ToTensorVideo(),
                video_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

        #print(len(self.data_info))

        # print(self.data_info)
        # print('0_length:',len(self.data_info_0),'1_length:',len(self.data_info_1))
        # print(len(self.data_info))
        self.is_transf = transform

    def __getitem__(self, index):
        # 1) 先读出体数据，得到 numpy array (T, H, W, C)
        vid_pth, img_pth,text_pth,label = self.data_info[index]
        volume_np = sitk.GetArrayFromImage(sitk.ReadImage(vid_pth))  # shape: (T, H, W, 3)
        #print(f"[DEBUG] volume_np shape: {volume_np.shape}")
        
        # 2) 先用 data_samplr 采样 4 帧，再 resize 并做列表
        x = torch.from_numpy(volume_np).permute(3, 0, 1, 2)  # (C, T_all, H, W)
        x = self.data_samplr(x)                             # (C, 4, H, W)
        # 转回 numpy: (4, H, W, C)
        x_np = x.permute(1, 2, 3, 0).cpu().numpy()
        #print(f"[DEBUG] x_np shape: {x_np.shape}")
        # resize 并做成列表
        target_size = (224, 224)
        frames_list = []
        for i in range(x_np.shape[0]):
            frame = x_np[i]
            frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_LINEAR)
            frames_list.append(frame)


        # 3) 用采样后的 x_np（或 frames_list）做数据增强，得到 Tensor inputs
        if self.is_transf:
            # 如果你要在 transform 里再 resize，也可以直接：
            inputs = self.data_transform(x_np)  # 期望 (4,224,224,3) 进 transform
        else:
            inputs = None


        # 4) 获取 patient 信息
        patient = os.path.basename(vid_pth)[:-4]

        grey = np.load(img_pth) #[H,W]
        grey = cv2.resize(grey,(224,224))
        grey = torch.from_numpy(grey).unsqueeze(0).float()  # [1,224,224]

        tic = np.load(text_pth) #[TIC_len,]
        tic = torch.from_numpy(tic).unsqueeze(0).float() # [1,TIC_len]
        

        return frames_list, inputs, label, patient, grey, tic

    def __len__(self):
        return len(self.data_info)

    @staticmethod
    def get_img_info(txt_path):
        """
        读取 CSV，每行格式应当是：<dcm路径>,<img路径>,<tic路径>,<标签>
        """
        data_info = []
        with open(txt_path, 'r', encoding='utf-8', errors='ignore') as f:
            reader = csv.reader(f)
            for line_num, row in enumerate(reader, start=1):
                if len(row) < 4:
                    print(f"[Warning] 行 {line_num} 列数不足 4：{row}")
                    continue

                dcm_pth  = row[0].strip()
                img_pth  = row[1].strip()
                tic_pth  = row[2].strip()
                label_str = row[3].strip()

                try:
                    label = int(label_str)
                except ValueError:
                    print(f"[Warning] 行 {line_num} 无法解析标签：{label_str}")
                    continue

                data_info.append((dcm_pth, img_pth, tic_pth, label))
        
        return data_info

def disabled_train(self, mode=True):
    """Overwrite model.train with this function to make sure train/eval mode
    does not change anymore."""
    return self


def train(nb_epoch, batch_size, store_name, resume=False, start_epoch=0, model_path=None, freeze_vdmodel=None):

    max_val_acc = 0.0

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    os.makedirs('./' + store_name, exist_ok=True)
    exp_dir = './' + store_name
    try:
        os.stat(exp_dir)
    except:
        os.makedirs(exp_dir)
    K = 5
    for ki in range(0,K):
        use_cuda = torch.cuda.is_available()
        print(use_cuda)


        log_dir = './666/tvt811RJMC/' + store_name +'/'+'logs'
        writer = SummaryWriter(log_dir)

        print('==> Preparing data..')

        trainset = KZDataset(path_0='/database2/xuminxuan/InternVideo_0422/meta_data/train/list0.csv',
                             path_1='/database2/xuminxuan/InternVideo_0422/meta_data/train/list1.csv',
                             typ='train', transform=True, rand=False)
        valset = KZDataset(path_0='/database2/xuminxuan/InternVideo_0422/meta_data/val/list0.csv',
                           path_1='/database2/xuminxuan/InternVideo_0422/meta_data/val/list1.csv',
                           typ='val', transform=True, rand=False)

        trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0,collate_fn = multimodal_collate_fn)
        valloader = torch.utils.data.DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=multimodal_collate_fn)

    # 1) 构造编码器
    vt_encoder = InternVideo2Encoder(
        device=device,
        bert_vocab_path='weights/bert-large-uncased/vocab.txt',
        bert_pretrained_dir='weights/bert-large-uncased',
        intern_ckpt_path='weights/InternVideo2-stage2_1b-224p-f4.pt',
        num_frames=4,
        img_size=224
    )
    img_encoder = ViCLIPEncoder(
        device=device,
        pretrain=True  
    )

    # 2) 构造三路模型
    model = TripleEncoderModel(
        image_encoder=img_encoder,
        video_text_encoder=vt_encoder,
        embed_dim=512,
        num_classes=2
    ).to(device)
    

    if freeze_vdmodel:
        # 先把所有参数 freeze
        for p in model.parameters():
            p.requires_grad = False

        # 解冻 InternVideo2 vision_encoder 中的 resblocks 36–39
        for i in range(36, 40):
            block = model.vt_enc.model.vision_encoder.blocks[i]
            for p in block.parameters():
                p.requires_grad = True
            grad_flags = [p.requires_grad for p in block.parameters()]
            print(f"Block {i} requires_grad flags:", grad_flags)

        # 解冻分类头：img_proj + classifier
        # for p in model.img_proj.parameters():
        #     p.requires_grad = True
        # for p in model.classifier.parameters():
        #     p.requires_grad = True
        for name, p in model.img_proj.named_parameters():
            p.requires_grad = True
            print(f"Unfroze img_proj parameter: {name}, requires_grad={p.requires_grad}")

        for name, p in model.classifier.named_parameters():
            p.requires_grad = True
            print(f"Unfroze classifier parameter: {name}, requires_grad={p.requires_grad}")



    CELoss = BCE_LOSS()
    #把整个三路融合模型 model（包括 image_enc、vt_enc 和分类头）都传给了优化器；optimizer.step() 会遍历 model.parameters() 中所有 requires_grad=True 的参数，自动更新它们的值
    optimizer = optim.SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.002, momentum=0.9, weight_decay=5e-4#原5e-4
    )
    max_val_acc = 0
    lr = [0.002, 0.002, 0.002, 0.002, 0.002, 0.002, 0.002, 0.002, 0.002, 0.0002]

    for epoch in range(start_epoch, nb_epoch):
            print('\nEpoch: %d' % epoch)
            model.train()

            train_loss = 0
            correct = 0
            total = 0

            all_targets = []
            all_probs = []
            all_preds = []

            for batch_idx, (inputs, grey, tic, targets, patients) in enumerate(trainloader):

                #print(f"[DEBUG] inputs shape_in train: {inputs.shape if inputs is not None else 'None'}") #[2,3,8,224,224]  BCTHW

                vid_frames = inputs.float()
                targets = targets.to(device)

                # 文本/图像占位,现在改为数据输入
                #B = vid_frames.size(0)
                #vt_texts = [""] * B
                vt_texts = tic
                vt_texts = vt_texts.to(device)
                #img_np    = torch.zeros((B, 1, inputs.size(1), inputs.size(3), inputs.size(4)),device=device)
                img_np = grey.float().to(device)  #【B,1,3,224,224】


                for nlr in range(len(optimizer.param_groups)):
                    optimizer.param_groups[nlr]['lr'] = cosine_anneal_schedule(epoch, nb_epoch, lr[nlr])
                    
                '原loss'
                optimizer.zero_grad()
                with autocast():
                    output_concat = model(vid_frames, vt_texts, img_np)  # [B,2]
                concat_loss = CELoss(output_concat, targets)
                #反向传播，backward()函数会计算出每个参数的梯度，可以直接调用
                concat_loss.backward()
                optimizer.step()
                '原loss'
                '改良loss'
                # with autocast():
                #     output_concat = v(inputs)
                # concat_loss = CELoss(output_concat, targets)
                # b = torch.tensor(0.008)
                # flood = (concat_loss-b).abs() + b
                # optimizer.zero_grad()
                # flood.backward()
                # optimizer.step()
                '改良loss'


                _, predicted = torch.max(output_concat.data, 1)
                total += targets.size(0)
                correct += predicted.eq(targets.data).sum()

                train_loss += concat_loss.item()
                #_,preds = output_concat.max(1)
                correct += predicted.eq(targets).sum().item()
                total += targets.size(0)
                

                # 累积用于 AUC/PR 的概率和标签
                probs = torch.softmax(output_concat, dim=1)[:, 1].detach().cpu().numpy()  # 正类概率 [B]
                all_probs.extend(probs.tolist())
                all_preds.extend(predicted.detach().cpu().numpy().tolist())
                all_targets.extend(targets.detach().cpu().numpy().tolist())

                if batch_idx % 5 == 0:
                    # viz.line([[train_loss / (batch_idx + 1), 100. * float(correct) / total]],
                    #          [[epoch*400+batch_idx, epoch*400+batch_idx]], win='train_loss', update='append')
                    print(
                        'K-fold %d, Epoch %d, Step: %d| Loss: %.3f | Acc: %.3f%% (%d/%d)' % (
                        ki, epoch, batch_idx, train_loss / (batch_idx + 1),
                        100. * float(correct) / total, correct, total))

            train_acc = 100. * float(correct) / total
            train_loss = train_loss / (batch_idx + 1)

            epoch_auc  = roc_auc_score(all_targets, all_probs)
            epoch_pr   = precision_score(all_targets, all_preds)
            epoch_re   = recall_score(all_targets, all_preds)
            print(f"Epoch {epoch} Summary: "
                  f"Loss: {train_loss:.4f} | Acc: {train_acc:.2f}% | "
                  f"AUC: {epoch_auc:.4f} | Precision: {epoch_pr:.4f} | Recall: {epoch_re:.4f}")

            if train_acc > max_val_acc:
                max_val_acc = train_acc
                ckpt_name = f"data_vt_best_acc_{max_val_acc:.2f}_epoch{epoch}.pth"
                ckpt_path = os.path.join(exp_dir, ckpt_name)
                torch.save(model.state_dict(), ckpt_path)
                print(f"[Checkpoint] New best model saved to {ckpt_path}")

            writer.add_scalar('train/train_loss', train_loss, epoch)
            writer.add_scalar('train/train_acc', train_acc, epoch)
            writer.add_scalar('train/auc', epoch_auc, epoch)
            writer.add_scalar('train/precision', epoch_pr, epoch)
            writer.add_scalar('train/recall', epoch_re, epoch)
            with open(exp_dir + '/results_train_np_%d.txt' % ki, 'a') as file:
                file.write(
                    'K-fold %d, Epoch %d | train_acc = %.5f | train_loss = %.5f\n' % (
                    ki, epoch, train_acc, train_loss))

            torch.cuda.empty_cache()


def test_origin(model_path, batch_size=8):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)
    
    # 1. 准备数据集
    testset = KZDataset(
        path_0='/database2/xuminxuan/InternVideo_0422/meta_data/test/list0.csv',
        path_1='/database2/xuminxuan/InternVideo_0422/meta_data/test/list1.csv',
        typ='test',
        transform=True,
        rand=False
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False, num_workers=0,
        collate_fn=multimodal_collate_fn
    )

    # 2. 构造模型结构
    vt_encoder = InternVideo2Encoder(
        device=device,
        bert_vocab_path='weights/bert-large-uncased/vocab.txt',
        bert_pretrained_dir='weights/bert-large-uncased',
        intern_ckpt_path='weights/InternVideo2-stage2_1b-224p-f4.pt',
        num_frames=4,
        img_size=224
    )
    img_encoder = ViCLIPEncoder(device=device, pretrain=True)
    model = TripleEncoderModel(
        image_encoder=img_encoder,
        video_text_encoder=vt_encoder,
        embed_dim=512,
        num_classes=2
    ).to(device)

    # 3. 加载权重
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 4. 测试过程
    CELoss = BCE_LOSS()

    all_targets = []
    all_preds = []
    all_probs = []

    test_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_idx, (inputs, grey, tic, targets,patients) in enumerate(testloader):
            inputs = inputs.float().to(device)
            grey = grey.float().to(device)
            tic = tic.to(device)
            targets = targets.to(device)

            with autocast():
                output = model(inputs, tic, grey)

            loss = CELoss(output, targets)
            test_loss += loss.item()

            _, predicted = torch.max(output.data, 1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)

            probs = torch.softmax(output, dim=1)[:, 1].detach().cpu().numpy()
            all_probs.extend(probs.tolist())
            all_preds.extend(predicted.cpu().numpy().tolist())
            all_targets.extend(targets.cpu().numpy().tolist())

    # 5. 计算评价指标
    test_acc = 100. * correct / total
    test_loss = test_loss / len(testloader)
    auc_score = roc_auc_score(all_targets, all_probs)
    precision = precision_score(all_targets, all_preds)
    recall = recall_score(all_targets, all_preds)

    print(f"Test Summary: Loss: {test_loss:.4f} | Acc: {test_acc:.2f}% | AUC: {auc_score:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f}")

    # 混淆矩阵
    cm = confusion_matrix(all_targets, all_preds)
    if cm.size == 4:  # 确保是二分类问题
        TN, FP, FN, TP = cm.ravel()
    else:
        # 如果不是标准的2x2矩阵，使用备选方法
        TN = cm[0, 0]
        FP = cm[0, 1]
        FN = cm[1, 0]
        TP = cm[1, 1]
    
    sensitivity = TP / (TP + FN + 1e-8)
    specificity = TN / (TN + FP + 1e-8)
    ppv = TP / (TP + FP + 1e-8)
    npv = TN / (TN + FN + 1e-8)

    print(f"Sensitivity (Recall): {sensitivity:.4f}")
    print(f"Specificity:          {specificity:.4f}")
    print(f"Positive Predictive Value (PPV): {ppv:.4f}")
    print(f"Negative Predictive Value (NPV): {npv:.4f}")

    # ========== 绘制并保存ROC曲线和AUC ==========
    # 计算ROC曲线
    fpr, tpr, thresholds = roc_curve(all_targets, all_probs)
    
    # 创建绘图
    plt.figure(figsize=(10, 8))
    
    # 绘制ROC曲线
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {auc_score:.4f})')
    
    # 绘制随机猜测线
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    
    # 添加AUC值标注
    plt.fill_between(fpr, tpr, color='lightblue', alpha=0.3)
    plt.text(0.6, 0.4, f'AUC = {auc_score:.4f}', fontsize=14, 
             bbox=dict(facecolor='white', alpha=0.8))
    
    # 设置图表属性
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=14)
    plt.ylabel('True Positive Rate (Sensitivity)', fontsize=14)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=16)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # 添加性能指标文本
    text_str = (f'Accuracy: {test_acc:.2f}%\n'
                f'Precision: {precision:.4f}\n'
                f'Recall: {recall:.4f}\n'
                f'Specificity: {specificity:.4f}\n'
                f'AUC: {auc_score:.4f}')
    plt.text(0.6, 0.2, text_str, fontsize=12, 
             bbox=dict(facecolor='white', alpha=0.5))
    
    # 保存图片
    model_name = os.path.basename(model_path).split('.')[0]
    save_dir = os.path.dirname(model_path)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # 保存ROC曲线图（包含AUC）
    roc_save_path = os.path.join(save_dir, f"{model_name}_ROC_AUC.png")
    plt.savefig(roc_save_path, dpi=300, bbox_inches='tight')
    print(f"ROC curve with AUC saved to: {roc_save_path}")
    
    # 关闭图表释放内存
    plt.close()
    
    # ========== 可选：单独保存AUC值到文本文件 ==========
    auc_file_path = os.path.join(save_dir, f"{model_name}_metrics.txt")
    with open(auc_file_path, 'w') as f:
        f.write(f"Model: {model_path}\n")
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Accuracy: {test_acc:.2f}%\n")
        f.write(f"AUC: {auc_score:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall: {recall:.4f}\n")
        f.write(f"Specificity: {specificity:.4f}\n")
        f.write(f"PPV: {ppv:.4f}\n")
        f.write(f"NPV: {npv:.4f}\n")
        f.write(f"Confusion Matrix:\n{cm}\n")
    
    print(f"Metrics saved to: {auc_file_path}")
    
    # 返回结果供后续使用
    return {
        'targets': all_targets,
        'probs': all_probs,
        'preds': all_preds,
        'fpr': fpr,
        'tpr': tpr,
        'auc': auc_score,
        'accuracy': test_acc,
        'precision': precision,
        'recall': recall,
        'specificity': specificity
    }


def visualize_grid_to_grid_con(att_map, image, grid_size=32, ly=2, alpha=0.6, patients=None):
    """
    可视化已经平均融合后的 attention map。
    参数：
        att_map: numpy 数组，形状 (H, W)，如 (512, 512)
        image: 图像 tensor，形状 [B, C, H, W]，默认使用 image[0, 5]
        grid_size: grid 大小，仅用于标注（实际不使用）
        ly: 当前 transformer 层编号
        alpha: 不透明度（保留，暂未使用）
    """
    # 获取原始图像的第6通道（即 image[0, 5]），转换为 PIL
    print(f"[DEBUG] image shape in visualize_grid_to_grid_con: {image.shape}")  # [B, C, H, W]
    frame_index = 2  # 第3帧（从0开始）
    image = image[0, :, frame_index]  # → 取batch第0个、所有通道、帧索引为2 → [3, 224, 224]
    image_np = image.permute(1, 2, 0).cpu().numpy()  # → [224, 224, 3]
    single_image = Image.fromarray(np.uint8(image_np))

    # 将 attention map resize 到图像大小
    att_im = Image.fromarray(att_map).resize(single_image.size)
    att_np = np.array(att_im)

    # 可视化
    save_dir = 'ceus_0622'
    os.makedirs(save_dir, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    ax.imshow(att_np / np.max(att_np + 1e-8), cmap='rainbow')
    ax.axis('off')
    plt.tight_layout()
    patient_str = patients if patients is not None else 'unknown'
    plt.savefig(f'ceus_0622/{patient_str}L{ly}_AH_AQ.png')
    plt.close(fig)



import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

def visualize_grid_to_grid_avg(att_maps, grid_index, image, grid_size: Union[int, Tuple[int, int]] = 28, ly=11, alpha=0.6, patients=None):
    if not isinstance(grid_size, tuple):
        grid_size = (grid_size, grid_size)  # 改为默认正方形划分

    print(f"[DEBUG] att_maps shape: {att_maps.shape}")  # [512,512]

    att_map = att_maps
    H, W = att_map.shape  
    with_cls_token = False

    frame_index = 2  # 第3帧（从0开始）
    image = image[0, :, frame_index] 
    image_np = image.permute(1, 2, 0).cpu().numpy()
    single_image = Image.fromarray(np.uint8(image_np))  

    # ✅ 画出红框
    grid_image = highlight_grid(single_image, [grid_index], grid_size)

    # ✅ 显示对应注意力图的平均响应
    mask = att_map[grid_index].reshape(grid_size[0], grid_size[1])
    mask = np.array(Image.fromarray(mask).resize(single_image.size))

    fig, ax = plt.subplots(1, 2, figsize=(10, 7))
    fig.tight_layout()

    ax[0].imshow(grid_image)
    ax[0].axis('off')

    ax[1].imshow(single_image)  # 背景是原图
    ax[1].imshow(mask / (np.max(mask) + 1e-5), cmap='rainbow', alpha=1)  # 注意力透明叠加
    ax[1].axis('off')

    save_path = f'ceus_0622/L{ly}_AH_Q{patients}_{grid_index}.png'
    plt.savefig(save_path)
    plt.close(fig)



def highlight_grid(image, grid_indexes, grid_size: Union[int, Tuple[int, int]] = 28):
    if not isinstance(grid_size, tuple):
        grid_size = (grid_size, grid_size)

    W, H = image.size  # 注意 PIL 是 (宽, 高)
    h = H / grid_size[0]
    w = W / grid_size[1]
    image = image.copy()
    draw = ImageDraw.Draw(image)
    for grid_index in grid_indexes:
        x, y = np.unravel_index(grid_index, (grid_size[0], grid_size[1]))
        draw.rectangle([(y * w, x * h), (y * w + w, x * h + h)], outline='red', width=2)
    return image



def visualize_combined_attention_map(attention_maps, image, alpha=0.6):
    # 假设 attention_maps 的形状为 (batch_size, num_heads, height, width)
    combined_att_map = np.mean(attention_maps, axis=1)[0]  # 对所有头求平均 1,6,784,784->1,784,784
    # 将注意力图缩放到图像的大小
    att_map_normalized = (combined_att_map - np.min(combined_att_map)) / (
            np.max(combined_att_map) - np.min(combined_att_map))  # 归一化到 [0, 1]

    # 使用颜色映射
    cmap = plt.cm.get_cmap('rainbow')
    att_map_colored = cmap(att_map_normalized)  # 使用 rainbow 色图，结果形状为 (784, 784, 4)
    att_map_colored = (att_map_colored[:, :, :3] * 255).astype(np.uint8)  # 去掉 alpha 通道并转为整数类型

    # 可视化结果
    plt.figure(figsize=(10, 7))
    # plt.imshow(combined_image)
    plt.imshow(att_map_colored)
    plt.axis('off')
    plt.show()


def test(model_path, batch_size=8):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)

    testset = KZDataset(
        path_0='/database2/xuminxuan/InternVideo_0422/meta_data/test/list0.csv',
        path_1='/database2/xuminxuan/InternVideo_0422/meta_data/test/list1.csv',
        typ='test',
        transform=True,
        rand=False
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False, num_workers=0,
        collate_fn=multimodal_collate_fn
    )

    vt_encoder = InternVideo2Encoder(
        device=device,
        bert_vocab_path='weights/bert-large-uncased/vocab.txt',
        bert_pretrained_dir='weights/bert-large-uncased',
        intern_ckpt_path='weights/InternVideo2-stage2_1b-224p-f4.pt',
        num_frames=4,
        img_size=224
    )
    img_encoder = ViCLIPEncoder(device=device, pretrain=True)
    model = TripleEncoderModel(
        image_encoder=img_encoder,
        video_text_encoder=vt_encoder,
        embed_dim=512,
        num_classes=2
    ).to(device)

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    CELoss = BCE_LOSS()

    all_targets = []
    all_preds = []
    all_probs = []

    test_loss = 0
    correct = 0
    total = 0

    model_name = os.path.basename(model_path).split('.')[0]
    save_dir = os.path.dirname(model_path)
    attn_dir = os.path.join(save_dir, f"{model_name}_attn_vis")
    os.makedirs(attn_dir, exist_ok=True)

    with torch.no_grad():
        for batch_idx, (inputs, grey, tic, targets, patients) in enumerate(testloader):
            inputs = inputs.float().to(device)
            grey = grey.float().to(device)
            tic = tic.to(device)
            targets = targets.to(device)

            with autocast():
                output = model(inputs, tic, grey)

            loss = CELoss(output, targets)
            test_loss += loss.item()

            _, predicted = torch.max(output.data, 1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)

            probs = torch.softmax(output, dim=1)[:, 1].detach().cpu().numpy()
            all_probs.extend(probs.tolist())
            all_preds.extend(predicted.cpu().numpy().tolist())
            all_targets.extend(targets.cpu().numpy().tolist())

            # --- 只保存最后一层注意力图 ---
            cache = get_local.cache
            attention_maps = cache.get("Attention.forward")
            if attention_maps is None:
                # nothing to visualize
                continue

            # print length safely
            try:
                print(len(attention_maps))  # e.g. 40
            except Exception:
                pass

            for l, att_layer in enumerate(attention_maps):
                try:
                    # att_layer shape: (1, num_heads, tokens, tokens)
                    print(getattr(att_layer, 'shape', None))
                    # 只处理第一个样本，shape: (num_heads, tokens, tokens)
                    attn = att_layer[0]
                    avg_attn_map = np.mean(attn, axis=0)  # → (tokens, tokens)

                    # 去掉 class token if present
                    if avg_attn_map.shape[0] > 1024:
                        avg_attn_map = avg_attn_map[1:, 1:]

                    # try to split into four 512x512 regions when possible
                    if avg_attn_map.shape[0] >= 1024:
                        avg_attn_map1 = avg_attn_map[:512, :512]
                        avg_attn_map2 = avg_attn_map[:512, 512:1024]
                        avg_attn_map3 = avg_attn_map[512:1024, :512]
                        avg_attn_map4 = avg_attn_map[512:1024, 512:1024]
                        attn_map_list = [avg_attn_map1, avg_attn_map2, avg_attn_map3, avg_attn_map4]
                        attn_map_mean = np.mean(np.array(attn_map_list), axis=0)
                    else:
                        attn_map_mean = avg_attn_map

                    # 可视化（inputs0 是原图）
                    visualize_grid_to_grid_con(attn_map_mean, inputs, grid_size=32, ly=l, patients=patients[0])
                    visualize_grid_to_grid_avg(attn_map_mean, 90, inputs, grid_size=(16, 32), ly=l, patients=patients[0])

                except Exception as e:
                    print(f"Skipping attention layer {l} visualization due to: {e}")
                    continue



    test_acc = 100. * correct / total
    test_loss = test_loss / len(testloader)
    auc_score = roc_auc_score(all_targets, all_probs)
    precision = precision_score(all_targets, all_preds)
    recall = recall_score(all_targets, all_preds)

    print(f"Test Summary: Loss: {test_loss:.4f} | Acc: {test_acc:.2f}% | AUC: {auc_score:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f}")

    cm = confusion_matrix(all_targets, all_preds)
    TN, FP, FN, TP = cm.ravel() if cm.size == 4 else (cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1])
    sensitivity = TP / (TP + FN + 1e-8)
    specificity = TN / (TN + FP + 1e-8)
    ppv = TP / (TP + FP + 1e-8)
    npv = TN / (TN + FN + 1e-8)

    print(f"Sensitivity (Recall): {sensitivity:.4f}")
    print(f"Specificity:          {specificity:.4f}")
    print(f"PPV:                  {ppv:.4f}")
    print(f"NPV:                  {npv:.4f}")

    fpr, tpr, thresholds = roc_curve(all_targets, all_probs)
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.fill_between(fpr, tpr, color='lightblue', alpha=0.3)
    plt.text(0.6, 0.4, f'AUC = {auc_score:.4f}', fontsize=14, bbox=dict(facecolor='white', alpha=0.8))
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=14)
    plt.ylabel('True Positive Rate', fontsize=14)
    plt.title('Receiver Operating Characteristic (ROC)', fontsize=16)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    roc_save_path = os.path.join(save_dir, f"{model_name}_ROC_AUC.png")
    plt.savefig(roc_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"ROC curve saved to: {roc_save_path}")

    auc_file_path = os.path.join(save_dir, f"{model_name}_metrics.txt")
    with open(auc_file_path, 'w') as f:
        f.write(f"Model: {model_path}\n")
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Accuracy: {test_acc:.2f}%\n")
        f.write(f"AUC: {auc_score:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall: {recall:.4f}\n")
        f.write(f"Specificity: {specificity:.4f}\n")
        f.write(f"PPV: {ppv:.4f}\n")
        f.write(f"NPV: {npv:.4f}\n")
        f.write(f"Confusion Matrix:\n{cm}\n")

    print(f"Metrics saved to: {auc_file_path}")

    return {
        'targets': all_targets,
        'probs': all_probs,
        'preds': all_preds,
        'fpr': fpr,
        'tpr': tpr,
        'auc': auc_score,
        'accuracy': test_acc,
        'precision': precision,
        'recall': recall,
        'specificity': specificity
    }





train(nb_epoch=100,             # number of epoch
      batch_size=2,         # batch size
      store_name='ceus_0510', #'RJIndp_5f_bce_sgd_0.002_e100',     # folder for output
      resume=False,          # resume training from checkpoint
      start_epoch=0,         # the start epoch number when you resume the training
      model_path=None,
      freeze_vdmodel=True)         # the saved model where you want to resume the training


#test(model_path='ceus_0521/data_cut_dcm_best_acc_85.55_epoch94.pth', batch_size=1)



