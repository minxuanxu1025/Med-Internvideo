import numpy as np
import cv2
import os
import io
import glob
import torch
from torch import nn

from models.backbones.internvideo2 import pretrain_internvideo2_1b_patch14_224
from models.backbones.bert.builder import build_bert
from models.criterions import get_sim
from models.backbones.internvideo2.pos_embed import interpolate_pos_embed_internvideo2_new
#from models.backbones.bert.tokenization_bert import BertTokenizer
from transformers import BertTokenizer

#从视频中逐帧读取
def _frame_from_video(video):
    while video.isOpened():
        success, frame = video.read()
        if success:
            yield frame
        else:
            break
        
v_mean = np.array([0.485, 0.456, 0.406]).reshape(1,1,3)
v_std = np.array([0.229, 0.224, 0.225]).reshape(1,1,3)


#vid_list（帧列表）、fnum（帧数）、target_size（目标尺寸）、device（设备）
#返回处理后的张量，形状应该是(batch, time, channels, height, width)，适合视频模型输入。
import os
import glob
import cv2
import numpy as np
import torch

def normalize(data):
    return (data/255.0-v_mean)/v_std


# def frames2tensor(frames_source,
#                   fnum=8,
#                   target_size=(224, 224),
#                   device=torch.device('cuda')):
#     """
#     将一段视频的若干帧，转成模型输入的 (1, C, T, H, W) Tensor。
#     frames_source: 
#       - str (folder path): glob 读取该目录下的 *.jpg/*.png
#       - list of np.ndarray: 已经用 cv2.imread 或者视频解码读好的每帧
#     """
#     # —— 1. 取到 vid_list：一组图片路径 or 图片 ndarray —— 
#     if isinstance(frames_source, list) and frames_source:
#         # 如果列表中第一个元素是 ndarray，就认定是已经读好的帧
#         if isinstance(frames_source[0], np.ndarray):
#             images = frames_source
#         else:
#             # 否则当作路径列表
#             vid_list = sorted(frames_source)
#             images = [cv2.imread(p)[:, :, ::-1] for p in vid_list]
#     else:
#         # 当作目录路径
#         frames_dir = frames_source
#         vid_list = sorted(glob.glob(os.path.join(frames_dir, '*.jpg')))
#         if not vid_list:
#             vid_list = sorted(glob.glob(os.path.join(frames_dir, '*.png')))
#         print(f"[DEBUG] Found {len(vid_list)} frames in {frames_dir}")
#         images = [cv2.imread(p)[:, :, ::-1] for p in vid_list]

#     # —— 2. 检查并补齐到至少 fnum 张 —— 
#     n = len(images)
#     print(f"[DEBUG] Got {n} frames, expected >= {fnum}")
#     if n == 0:
#         raise RuntimeError("No frames available to build tensor.")
#     if n < fnum:
#         images += [images[-1]] * (fnum - n)
#         print(f"[DEBUG] Padded frames to {len(images)}")

#     # —— 3. 均匀采样到恰好 fnum 张 —— 
#     step = len(images) / fnum
#     indices = [int(i * step) for i in range(fnum)]
#     sampled = [images[idx] for idx in indices]

#     # —— 4. Resize / normalize / 转 Tensor —— 
#     tubes = []
#     for img in sampled:
#         img_rsz = cv2.resize(img, target_size, interpolation=cv2.INTER_LINEAR)
#         normed = normalize(img_rsz)           # HWC, float32
#         # expand to (1,1,H,W,C)
#         tubes.append(np.expand_dims(np.expand_dims(normed, 0), 0))

#     # concat -> (1, fnum, H, W, C), then transpose -> (1, C, fnum, H, W)
#     arr = np.concatenate(tubes, axis=1)
#     print(f"[DEBUG] Pre-transpose arr.shape = {arr.shape}")  # 检查一下 shape
#     arr = np.transpose(arr, (0, 1, 4, 2, 3))
#     print(f"[DEBUG] Post-transpose arr.shape = {arr.shape}")
    

#     tensor = torch.from_numpy(arr).to(device, non_blocking=True).float()
#     return tensor

def frames2tensor(frames_source,
                  fnum=8,
                  target_size=(224, 224),
                  device=torch.device('cuda')):
    """
    完整修改后的视频帧转Tensor函数，支持多种输入类型
    Args:
        frames_source: 支持以下类型
            - str: 视频帧文件夹路径
            - list: 包含 np.ndarray 或 torch.Tensor 的列表
            - torch.Tensor: 原始视频张量 (B,T,H,W,C)
        fnum: 需要采样的帧数
        target_size: 目标分辨率
        device: 输出设备
    
    Returns:
        torch.Tensor: 输出形状 (1, C, T, H, W)
    """
    # = 1. 处理Tensor输入 = #
    if isinstance(frames_source, torch.Tensor):
        # 验证输入形状并转换维度
        if frames_source.ndim == 5:  # (B,T,H,W,C)
            tensor = frames_source.permute(0, 4, 1, 2, 3)  # -> (B,C,T,H,W)
        elif frames_source.ndim == 4:  # (T,H,W,C)
            tensor = frames_source.permute(0, 3, 1, 2).unsqueeze(0)  # -> (1,C,T,H,W)
        else:
            raise ValueError(f"Invalid tensor shape: {frames_source.shape}")
        return tensor.to(device).float()

    # = 2. 处理内存中的帧数据（np.ndarray或Tensor列表） = #
    if isinstance(frames_source, list):
        # 统一转换为numpy数组列表
        images = []
        for frame in frames_source:
            if isinstance(frame, torch.Tensor):
                # 转换Tensor到numpy
                img = frame.cpu().numpy()
                if img.dtype == np.float32:  # 反标准化
                    img = (img * 255).astype(np.uint8)
                images.append(img)
            elif isinstance(frame, np.ndarray):
                images.append(frame)
            else:
                raise TypeError(f"Unsupported frame type: {type(frame)}")
            #print(f"[DEBUG] Frame shape: {img.shape}")  # 检查一下 shape
    else:
        # = 3. 处理文件路径输入 = #
        frames_dir = frames_source
        # 自动检测jpg/png格式
        vid_list = sorted(glob.glob(os.path.join(frames_dir, '*.jpg')))
        if not vid_list:
            vid_list = sorted(glob.glob(os.path.join(frames_dir, '*.png')))
        if not vid_list:
            raise FileNotFoundError(f"No frames found in {frames_dir}")
        # 读取图像并转换BGR->RGB
        images = [cv2.imread(p)[:, :, ::-1] for p in vid_list]

    # = 4. 帧数校验与补齐 = #
    if len(images) == 0:
        raise RuntimeError("Empty frame sequence")
    
    # 自动填充最后一帧
    if len(images) < fnum:
        pad_num = fnum - len(images)
        images += [images[-1].copy() for _ in range(pad_num)]

    # = 5. 均匀采样 = #
    step = max(len(images) / fnum, 1)
    indices = [int(i*step) for i in range(fnum)]
    sampled = [images[i] for i in indices]

    # = 6. 预处理流水线 = #
    processed = []
    for img in sampled:
        # 尺寸标准化
        if img.shape[:2] != target_size:
            img = cv2.resize(img, target_size, interpolation=cv2.INTER_LINEAR)
        
        # 归一化到[0,1]范围
        img = img.astype(np.float32) / 255.0
        
        # 转换维度 (H,W,C) -> (C,H,W)
        img = np.transpose(img, (2, 0, 1))
        processed.append(img)

    # = 7. 构造最终Tensor = #
    # 组合维度 (T,C,H,W) -> (1,C,T,H,W)
    tensor = torch.from_numpy(np.stack(processed, axis=0))  # (T,C,H,W)
    tensor = tensor.unsqueeze(0).to(device)  # (1, T, C, H, W)
    #print(f"[DEBUG] Pre-transpose tensor shape: {tensor.shape}")  # 检查一下 shape
    return tensor.permute(0, 2, 1, 3, 4).contiguous().float()


#文本特征提取，输出: {文本: 特征} 的字典
def get_text_feat_dict(texts, clip, text_feat_d={}):
    for t in texts:
        feat = clip.get_txt_feat(t)
        text_feat_d[t] = feat
    return text_feat_d


def get_vid_feat(frames, vlm):
    return vlm.get_vid_features(frames)

#视频文本跨模态检索，vlm使用，返回的是与视频最匹配的前 topk 个文本及其相似度分数
def retrieve_text(frames, 
                  texts, 
                  model,
                  topk:int=5,
                  config: dict={},
                  device=torch.device('cuda')):
    
    vlm = model
    vlm = vlm.to(device)
    
    fn = config.get('num_frames', 8)
    size_t = config.get('size_t', 224)
    frames_tensor = frames2tensor(frames, fnum=fn, target_size=(size_t, size_t), device=device)
    vid_feat = vlm.get_vid_feat(frames_tensor)

    text_feat_d = {}
    text_feat_d = get_text_feat_dict(texts, vlm, text_feat_d)
    text_feats = [text_feat_d[t] for t in texts]
    text_feats_tensor = torch.cat(text_feats, 0)
    
    probs, idxs = vlm.predict_label(vid_feat, text_feats_tensor, top=topk)

    ret_texts = [texts[i] for i in idxs.long().numpy()[0].tolist()]
    return ret_texts, probs.float().numpy()[0]


def setup_internvideo2(config: dict):
    if "bert" in config.model.text_encoder.name:
        tokenizer = BertTokenizer.from_pretrained(config.model.text_encoder.pretrained, local_files_only=True)
        model = InternVideo2_Stage2(config=config, tokenizer=tokenizer, is_pretrain=True)
    else:
        model = InternVideo2_Stage2(config=config, is_pretrain=True)
        tokenizer = model.tokenizer

    if config.get('compile_model', False):
        torch.set_float32_matmul_precision('high')
        model = torch.compile(model)

    model = model.to(torch.device(config.device))
    model_without_ddp = model


    if (config.pretrained_path.strip() and (os.path.isfile(config.pretrained_path)) or "s3://" in config.pretrained_path):
        checkpoint = torch.load(config.pretrained_path, map_location="cpu")
        try:
            if "model" in checkpoint.keys():
                state_dict = checkpoint["model"]
            else:
                state_dict = checkpoint["module"] # This is a deepspeed stage 1 model
        except:  
            state_dict = checkpoint

        if config.get('origin_num_frames', None) is not None:
            a = len(state_dict)
            interpolate_pos_embed_internvideo2_new(state_dict, model_without_ddp.vision_encoder, orig_t_size=config.origin_num_frames)
            assert a == len(state_dict), state_dict.keys()

        msg = model_without_ddp.load_state_dict(state_dict, strict=False)
        print(f"load_state_dict: {msg}")

    # 精度设置
    if config.get('use_bf16', False):
        model_without_ddp = model_without_ddp.to(torch.bfloat16)
    elif config.get('use_half_precision', False):
        model_without_ddp = model_without_ddp.to(torch.float16)
    else:
        model_without_ddp = model_without_ddp.to(torch.float32)

    model_without_ddp.eval()
    return (model_without_ddp, tokenizer)

#vision-encoder，text-encoder，和特征投影层
class InternVideo2_Stage2(nn.Module):
    """docstring for InternVideo2_Stage2"""
    print("InternVideo2_Stage2 is loaded.")
    def __init__(self, 
                 config, 
                 tokenizer, 
                 is_pretrain: bool=True):
        super(InternVideo2_Stage2, self).__init__()

        self.config = config
        self.tokenizer = tokenizer

        self.is_pretrain = is_pretrain
        self.vision_width = config.model.vision_encoder.clip_embed_dim
        self.text_width = config.model.text_encoder.d_model
        self.embed_dim = config.model.embed_dim

        # create modules.
        self.vision_encoder = self.build_vision_encoder()#在228行有定义这个函数
        self.freeze_vision()

        self.text_encoder = self.build_text_encoder()
        self.freeze_text()

        #将不同模态的特征映射到同一语义空间
        self.vision_proj = nn.Linear(self.vision_width, self.embed_dim)
        self.text_proj = nn.Linear(self.text_width, self.embed_dim)

    def freeze_vision(self):
        """freeze vision encoder"""
        for p in self.vision_encoder.parameters():
            p.requires_grad = False

    def freeze_text(self):
        """freeze text encoder"""
        for p in self.text_encoder.parameters():
            p.requires_grad = False

    @property
    def dtype(self):
        return self.vision_encoder.patch_embed.proj.weight.dtype

    #通过视频编码器提取时空特征
    def encode_vision(self, 
                      image: torch.Tensor, 
                      test: bool=False):
        """encode image / videos as features.

        Args:
            image (torch.Tensor): The input images.
            test (bool): Whether testing.

        Returns: tuple.
            - vision_embeds (torch.Tensor): The output features. Shape: [B,N,C].
            - pooled_vision_embeds (torch.Tensor): The pooled output features. Shape: [B,1,C].
            - student_output (torch.Tensor): The features of alignment. Shape: [K,B,N,C].
            - clip_output (torch.Tensor): The features of clip. Shape: [K,B,N,C].

        """
        
        T = image.shape[1]
        use_image = True if T == 1 else False
        image = image.permute(0, 2, 1, 3, 4).to(self.dtype) # [B,T,C,H,W] -> [B,C,T,H,W]
        # whether save temporal dimension
        # keep_temporal=self.config.model.vision_encoder.keep_temporal
        if test:
            vision_embeds, pooled_vision_embeds, _, _ = self.vision_encoder(
                image, None, use_image)
            return vision_embeds, pooled_vision_embeds
        else:
            mask, targets_clip_middle_vis, targets_clip_final_vis = self.encode_teacher(image) 
            # if mask is not None and (self.video_mask_type != 'tube' or self.image_mask_type != 'tube'):
            #     keep_temporal = False
            # print(f"\033[31mmask is {type(mask)}\033[0m")
            vision_embeds, pooled_vision_embeds, student_output, student_output_final = self.vision_encoder(
                    image, mask, use_image)
            return vision_embeds, pooled_vision_embeds, student_output, student_output_final, targets_clip_middle_vis, targets_clip_final_vis

    #输入：分词后的文本字典（input_ids, attention_mask）输出：文本序列特征 + 聚合特征
    def encode_text(self, 
                    text: dict):
        """encode text.
        Args:
            text (dict): The output of huggingface's `PreTrainedTokenizer`. contains keys:
                - input_ids (torch.Tensor): Token ids to be fed to a model. Shape: [B,L].
                - attention_mask (torch.Tensor): The mask indicate padded tokens. Shape: [B,L]. 0 is padded token.
                - other keys refer to "https://huggingface.co/docs/transformers/v4.21.2/en/main_classes/tokenizer#transformers.PreTrainedTokenizer.__call__".
        Returns: tuple.
            - text_embeds (torch.Tensor): The features of all tokens. Shape: [B,L,C].
            - pooled_text_embeds (torch.Tensor): The pooled features. Shape: [B,C].

        """
        text_output = self.get_text_encoder()(
            text.input_ids,
            attention_mask=text.attention_mask,
            return_dict=True,
            mode="text",
        )
        text_embeds = text_output.last_hidden_state
        pooled_text_embeds = text_embeds[:, 0]
        return text_embeds, pooled_text_embeds

    def build_vision_encoder(self):
        """build vision encoder
        Returns: (vision_encoder, clip_teacher). Each is a `nn.Module`.

        """
        encoder_name = self.config.model.vision_encoder.name
        
        if encoder_name == 'pretrain_internvideo2_1b_patch14_224':
            vision_encoder = pretrain_internvideo2_1b_patch14_224(self.config.model)
        else:
            raise ValueError(f"Not implemented: {encoder_name}")

        # parameters for mask
        img_size = self.config.model.vision_encoder.img_size
        num_frames = self.config.model.vision_encoder.num_frames
        tublet_size = self.config.model.vision_encoder.tubelet_size
        patch_size = self.config.model.vision_encoder.patch_size
        self.clip_img_size = self.config.model.vision_encoder.clip_input_resolution
        self.video_mask_type = self.config.model.vision_encoder.video_mask_type
        self.video_window_size = (num_frames // tublet_size, img_size // patch_size, img_size // patch_size)
        self.video_mask_ratio = self.config.model.vision_encoder.video_mask_ratio
        self.image_mask_type = self.config.model.vision_encoder.image_mask_type
        self.image_window_size = (1, img_size // patch_size, img_size // patch_size)
        self.image_mask_ratio = self.config.model.vision_encoder.image_mask_ratio
        
        return vision_encoder

    def build_text_encoder(self):
        """build text_encoder and possiblly video-to-text multimodal fusion encoder.
        Returns: nn.Module. The text encoder

        """
        encoder_name = self.config.model.text_encoder.name

        if "bert" in encoder_name:
            text_encoder = build_bert(
                self.config.model,
                self.is_pretrain,
                self.config.gradient_checkpointing,
            )
        else:
            raise ValueError(f"Not implemented: {encoder_name}")

        return text_encoder

    def get_text_encoder(self):
        """get text encoder, used for text and cross-modal encoding"""
        encoder = self.text_encoder
        return encoder.bert if hasattr(encoder, "bert") else encoder
    
    def get_vid_feat(self, 
                     frames: torch.Tensor):
        """get the video features for the given frames.

        Args:
            frames (torch.Tensor): The input frames. Shape: [B,T,C,H,W].

        Returns: tuple.
            - vision_embeds (torch.Tensor): The output features. Shape: [B,N,C].
            - pooled_vision_embeds (torch.Tensor): The pooled output features. Shape: [B,1,C].

        """
        with torch.no_grad():  
            _, vfeat = self.encode_vision(frames, test=True)
            vfeat = self.vision_proj(vfeat)
            vfeat /= vfeat.norm(dim=-1, keepdim=True)
        return vfeat
    
    def get_txt_feat(self, 
                     text: str):
        """get the text features for the given text."""
        with torch.no_grad():
            text = self.tokenizer(
                text, 
                padding="max_length", 
                truncation=True, 
                max_length=self.config.max_txt_l, 
                return_tensors="pt",).to(self.config.device)
            _, tfeat = self.encode_text(text)
            tfeat = self.text_proj(tfeat)
            tfeat /= tfeat.norm(dim=-1, keepdim=True)
        return tfeat
    
    #相似度计算
    def predict_label(self, 
                      vid_feat: torch.Tensor, 
                      txt_feat: torch.Tensor, 
                      top: int=5):
        label_probs = (100.0 * vid_feat @ txt_feat.T).softmax(dim=-1)
        top_probs, top_labels = label_probs.float().cpu().topk(top, dim=-1)
        return top_probs, top_labels
