import os
from PIL import Image
import random
import torch.optim as optim
import torch.backends.cudnn as cudnn
import torch
import numpy as np
import math
from collections import OrderedDict
from torch.autograd import Variable
import torch.nn as nn
import SimpleITK as sitk
from tensorboardX import SummaryWriter
from models.internvideo2 import internvideo2_1B_patch14_224, internvideo2_6B_patch14_224
from losses.cls_loss import LabelSmoothCELoss, BCE_LOSS, SoftmaxEQLV2Loss, SoftTargetCrossEntropy
from torchvision import transforms
from transform import video_transforms, volume_transforms
from torch.cuda.amp import autocast, GradScaler
from pytorchvideo.transforms import (
    ApplyTransformToKey,
    Normalize,
    RandomShortSideScale,
    RemoveKey,
    ShortSideScale,
    UniformTemporalSubsample
)


os.environ['CUDA_VISIBLE_DEVICES'] = '0'      # 本机GPU内存不够
def cosine_anneal_schedule(t, nb_epoch, lr):
    cos_inner = np.pi * (t % (nb_epoch))  # t - 1 is used when t has 1-based indexing.
    cos_inner /= (nb_epoch)
    cos_out = np.cos(cos_inner) + 1
    return float(lr / 2 * cos_out)
        
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.2, gamma=3, size_average=True):
        super(FocalLoss, self).__init__()
        self.alpha = torch.tensor(alpha).cuda()
        self.gamma = gamma
        self.size_average = size_average

    def forward(self, pred, target):
        # 如果模型最后没有 nn.Sigmoid()，那么这里就需要对预测结果计算一次 Sigmoid 操作
        pred = torch.softmax(pred,dim=1)

        # 展开 pred 和 target,此时 pred.size = target.size = (BatchSize,1)
        # pred = pred[:,0].view(-1, 1)
        # target = target.view(-1, 1)

        # 此处将预测样本为正负的概率都计算出来，此时 pred.size = (BatchSize,2)
        # pred = torch.cat((1 - pred, pred), dim=1)

        # 根据 target 生成 mask，即根据 ground truth 选择所需概率
        # 用大白话讲就是：
        # 当标签为 1 时，我们就将模型预测该样本为正类的概率代入公式中进行计算
        # 当标签为 0 时，我们就将模型预测该样本为负类的概率代入公式中进行计算
        class_mask = torch.zeros(pred.shape[0], pred.shape[1]).cuda()
        # 这里的 scatter_ 操作不常用，其函数原型为:
        # scatter_(dim,index,src)->Tensor
        # Writes all values from the tensor src into self at the indices specified in the index tensor.
        # For each value in src, its output index is specified by its index in src for dimension != dim and by the corresponding value in index for dimension = dim.
        class_mask.scatter_(1, target.view(-1, 1).long(), 1.)

        # 利用 mask 将所需概率值挑选出来
        probs = (pred * class_mask).sum(dim=1).view(-1, 1)
        probs = probs.clamp(min=0.0001, max=1.0)

        # 计算概率的 log 值
        log_p = probs.log()

        # 根据论文中所述，对 alpha　进行设置（该参数用于调整正负样本数量不均衡带来的问题）
        alpha = torch.ones(pred.shape[0], pred.shape[1]).cuda()
        alpha[:, 0] = alpha[:, 0] * (1 - self.alpha)
        alpha[:, 1] = alpha[:, 1] * self.alpha

        alpha = (alpha * class_mask).sum(dim=1).view(-1, 1)

        # 根据 Focal Loss 的公式计算 Loss
        batch_loss = -alpha * (torch.pow((1 - probs), self.gamma)) * log_p

        # Loss Function的常规操作，mean 与 sum 的区别不大，相当于学习率设置不一样而已
        if self.size_average:
            loss = batch_loss.mean()
        else:
            loss = batch_loss.sum()

        return loss


class KZDataset():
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
                volume_transforms.ClipToTensor(),
                video_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

        elif typ == 'train':
            self.data_info = self.data_info_0 + self.data_info_1
            self.data_samplr = video_transforms.Compose([UniformTemporalSubsample(4)])  # (C, T, H, W)
            self.data_transform = video_transforms.Compose([
                video_transforms.Resize(256, interpolation='bilinear'),  # (T, H, W, C)
                video_transforms.RandomCrop(size=(224, 224)),
                volume_transforms.ClipToTensor(),
                video_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

        print(len(self.data_info))

        # print(self.data_info)
        # print('0_length:',len(self.data_info_0),'1_length:',len(self.data_info_1))
        # print(len(self.data_info))
        self.is_transf = transform

    def __getitem__(self, index):
    	# Dataset读取图片的函数
        img_pth, label = self.data_info[index]
        img = sitk.ReadImage(img_pth)
        img = sitk.GetArrayFromImage(img)  #32,224,224,3
        patient = img_pth.split('\\')[-1][:-4]
        if self.is_transf:
            img =  torch.tensor(img).permute(3, 0, 1, 2)  # 3,32,224,224
            img = self.data_samplr(img)  # 3,8,224,224
            img =  np.array(img.permute(1, 2, 3, 0))  # 8,224,224,3
            img = self.data_transform(img)
        img = img.transpose(0, 1) #8,3,224,224
        return img, label, patient
    def __len__(self):
        return len(self.data_info)

    @staticmethod
    def get_img_info(txt_path):
    	# 解析输入的txt的函数
    	# 转为二维list存储，每一维为 [ 图片路径，图片类别]
        data_info = []
        data = open(txt_path, 'r', encoding='utf-8-sig')
        data_lines = data.readlines()
        for data_line in data_lines:
            data_line = data_line.replace(",", " ").replace("\n", "")  # 改变元素，去掉，和换行符\n,tab键则把逗号换成"/t",空格换成" "
            data_line = data_line.split()
            img_pth = data_line[0]
            label = int(data_line[1])
            data_info.append((img_pth, label))
        return data_info


def disabled_train(self, mode=True):
    """Overwrite model.train with this function to make sure train/eval mode
    does not change anymore."""
    return self

    
def train(nb_epoch, batch_size, store_name, resume=False, start_epoch=0, model_path=None, freeze_vdmodel=None):
    os.makedirs('./' + store_name, exist_ok=True)
    exp_dir = './' + store_name
    try:
        os.stat(exp_dir)
    except:
        os.makedirs(exp_dir)
    K = 1
    for ki in range(0,K):
        use_cuda = torch.cuda.is_available()
        print(use_cuda)


        log_dir = './666/tvt811RJMC/' + store_name +'/'+'logs'
        writer = SummaryWriter(log_dir)

        print('==> Preparing data..')

        trainset = KZDataset(path_0='/database/zcq/01RUIJINVideo/data_roidcm_16_224/select/usea100/train0_969.csv',
                             path_1='/database/zcq/01RUIJINVideo/data_roidcm_16_224/select/usea100/train1_1190.csv',
                             typ='train', transform=True, rand=False)
        valset = KZDataset(path_0='/database/zcq/01RUIJINVideo/data_roidcm_16_224/select/usea100/val0_115.csv',
                           path_1='/database/zcq/01RUIJINVideo/data_roidcm_16_224/select/usea100/val1_144.csv',
                           typ='val', transform=True, rand=False)

        trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)

        if resume:   #恢复训练的话去掉
            #model_path = r'D:\02DualDis\00MyCode\RJIndp_bce_sgd_0.002_e100\model_focal_5fold%d.pth' % ki
            v = torch.load(model_path)
        else:
            v = internvideo2_1B_patch14_224(pretrained=True)  # internvideo2_6B_patch14_224 internvideo2_1B_patch14_224
        # 包含image_encoder.xxx和mask_decoder.xxx
        checkpoint_v = torch.load(
            '/home/zhaocq/RUIJINVideo/InterVideo/00MyCode/checkpoints/stage1/1B_ft_k710_f8.pth',
            map_location="cpu")

        model_keys = 'model|module'
        for model_key in model_keys.split('|'):
            if model_key in checkpoint_v:
                state_dict_v = checkpoint_v[model_key]

        for key_head in ['head.weight', 'head.bias']:
            del state_dict_v[key_head]

        state_dict = state_dict_v
        v.load_state_dict(state_dict,
                          strict=False)  # strict=True, Missing key(s) in state_dict: "norm.weight", "norm.bias".

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        v.to(device)

        if freeze_vdmodel:
            for param_name, param in v.named_parameters():
                if ("head." not in param_name and "blocks.39." not in param_name and "blocks.38." not in param_name and
                    "blocks.37." not in param_name and "blocks.36." not in param_name and "fc_norm." not in param_name):
                    param.requires_grad = False
                print(f'{param_name}: requires_grad={param.requires_grad}')
            v.eval()
        #CELoss = FocalLoss()
        #CELoss = nn.CrossEntropyLoss()
        CELoss = BCE_LOSS()
        #CELoss = SoftmaxEQLLoss(num_classes=2)
        # CELoss = SoftmaxEQLV2Loss(num_classes=2)
        #CELoss = SoftTargetCrossEntropy()

        optimizer = optim.SGD([{'params': v.parameters(), 'lr': 0.002}], momentum=0.9, weight_decay=5e-4)
        #optimizer = optim.AdamW(v.parameters(), lr=0.001, betas=(0.5, 0.9) )

        max_val_acc = 0
        max_val_acc_e = 0
        #lr = [0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.0001]
        lr = [0.002, 0.002, 0.002, 0.002, 0.002, 0.002, 0.002, 0.002, 0.002, 0.0002]
        #lr = [0.0002, 0.0002, 0.0002, 0.0002, 0.0002, 0.0002, 0.0002, 0.0002, 0.0002, 0.00002]
        #lr = [0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.0004]

        scaler = GradScaler()
        for epoch in range(start_epoch, nb_epoch):
            #print('\nEpoch: %d' % epoch)
            #v.train() # 原来训练必加的
            if freeze_vdmodel:
                v.train = disabled_train
            else:
                v.train()

            train_loss = 0
            correct = 0
            total = 0
            for batch_idx, (inputs, targets, patient) in enumerate(trainloader): #进行序列化(每一个元素弄上标号)
                inputs = inputs.permute(0, 2, 1, 3, 4).float()  # 变换维度位置BTCHW->BCTHW
                if use_cuda:
                    inputs, targets = inputs.to(device), targets.to(device)
                inputs, targets = Variable(inputs, requires_grad=True), Variable(targets)

                for nlr in range(len(optimizer.param_groups)):
                    optimizer.param_groups[nlr]['lr'] = cosine_anneal_schedule(epoch, nb_epoch, lr[nlr])
                '原loss'
                optimizer.zero_grad()
                with autocast():
                    output_concat = v(inputs)
                concat_loss = CELoss(output_concat, targets)
                #反向传播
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
                correct += predicted.eq(targets.data).cpu().sum()

                train_loss += concat_loss.item()

                if batch_idx % 5 == 0:
                    # viz.line([[train_loss / (batch_idx + 1), 100. * float(correct) / total]],
                    #          [[epoch*400+batch_idx, epoch*400+batch_idx]], win='train_loss', update='append')
                    print(
                        'K-fold %d, Epoch %d, Step: %d| Loss: %.3f | Acc: %.3f%% (%d/%d)' % (
                        ki, epoch, batch_idx, train_loss / (batch_idx + 1),
                        100. * float(correct) / total, correct, total))

            train_acc = 100. * float(correct) / total
            train_loss = train_loss / (batch_idx + 1)

            writer.add_scalar('train/train_loss', train_loss, epoch)
            writer.add_scalar('train/train_acc', train_acc, epoch)
            with open(exp_dir + '/results_train_np_%d.txt' % ki, 'a') as file:
                file.write(
                    'K-fold %d, Epoch %d | train_acc = %.5f | train_loss = %.5f\n' % (
                    ki, epoch, train_acc, train_loss))

            torch.cuda.empty_cache()


            # test ------------------------------------------
            testloader = torch.utils.data.DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=0)
            v.eval()
            test_loss = 0
            correct = 0
            total = 0
            for batch_idx, (inputs, targets, patient) in enumerate(testloader):
                inputs = inputs.permute(0, 2, 1, 3, 4).float()  # 变换维度位置BTCHW->BCTHW
                if use_cuda:
                    inputs, targets = inputs.to(device), targets.to(device)
                inputs, targets = Variable(inputs, requires_grad=True), Variable(targets)

                with torch.no_grad():
                    with autocast():
                        output = v(inputs)
                loss = CELoss(output, targets)
        
                test_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                total += targets.size(0)
                correct += predicted.eq(targets.data).cpu().sum()
                # print('label:',targets.data.cpu(),'pred:',predicted.cpu())
        
                if batch_idx % 50 == 0:
                    print('Step: %d | Loss: %.3f | Acc: %.3f%% (%d/%d)' % (
                    batch_idx, test_loss / (batch_idx + 1), 100. * float(correct) / total, correct, total))
        
            test_acc = 100. * float(correct) / total
            test_loss = test_loss / (batch_idx + 1)

            writer.add_scalar('test/test_loss', test_loss, epoch)
            writer.add_scalar('test/test_acc', test_acc, epoch)
            with open(exp_dir + '/results_test_np_%d.txt' % ki, 'a') as file:
                file.write(
                    'K-fold %d, Epoch %d | test_acc = %.5f | test_loss = %.5f\n' % (
                    ki, epoch, test_acc, test_loss))


            if test_acc > max_val_acc: # and epoch > int(nb_epoch/2):
                print('Best test accuracy, %f' % test_acc)
                max_val_acc = test_acc
                v.cpu()
                torch.save(v, './' + store_name + '/model_bce_5fold%d.pth'% ki)
                # if test_acc > max_val_acc_e and epoch > int(nb_epoch/2):
                #     max_val_acc_e = test_acc
                #     torch.save(v, './' + store_name + '/e_model_focal_5fold%d.pth' % ki)
                v.to(device)

        torch.cuda.empty_cache()

train(nb_epoch=100,             # number of epoch
      batch_size=2,         # batch size
      store_name='FZ_bce_sgd_0.001_e50', #'RJIndp_5f_bce_sgd_0.002_e100',     # folder for output
      resume=False,          # resume training from checkpoint
      start_epoch=0,         # the start epoch number when you resume the training
      model_path=None,
      freeze_vdmodel=True)         # the saved model where you want to resume the trai