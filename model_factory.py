# internvideo2_encoder.py

import os
import torch
import cv2
import numpy as np

from types import SimpleNamespace
from models.backbones.bert.tokenization_bert import BertTokenizer
from demo.utils import InternVideo2_Stage2, frames2tensor

class InternVideo2Encoder:
    def __init__(self,
                 device: torch.device,
                 bert_vocab_path: str,
                 bert_pretrained_dir: str,
                 intern_ckpt_path: str,
                 num_frames: int = 4,
                 img_size: int = 224):
        """
        封装了 InternVideo2_Stage2 的构建、BERT 文本加载、视频-文本权重加载，并提供推理接口。
        Args:
            device: torch.device
            bert_vocab_path: e.g. 'weights/bert-large-uncased/vocab.txt'
            bert_pretrained_dir: e.g. 'weights/bert-large-uncased'
            intern_ckpt_path: InternVideo2-stage2 的 .pt 权重文件路径
            num_frames: 模型输入帧数
            img_size:   模型输入尺寸
        """
        self.device = device
        # 1) 准备 config
        _cfg = {
            'device': device,
            'num_frames': num_frames,
            'size_t': img_size,
            'max_txt_l': 40,
            'gradient_checkpointing': False,
            'model': {
                'vision_encoder': {
                    'name': 'pretrain_internvideo2_1b_patch14_224',
                    'img_size': img_size,
                    'num_frames': num_frames,
                    'tubelet_size': 1,
                    'patch_size': 14,
                    'd_model': 1408,
                    'clip_embed_dim': 768,
                    'clip_teacher_embed_dim': 3200,
                    'clip_teacher_final_dim': 768,
                    'clip_norm_type': 'l2',
                    'clip_return_layer': 6,
                    'clip_student_return_interval': 1,
                    'pretrained': intern_ckpt_path,
                    'use_checkpoint': False,
                    'checkpoint_num': 40,
                    'use_flash_attn': False,
                    'use_fused_rmsnorm': False,
                    'use_fused_mlp': False,
                    'clip_teacher': None,
                    'clip_input_resolution': img_size,
                    'clip_teacher_return_interval': 1,
                    'video_mask_type': 'random',
                    'video_mask_ratio': 0.8,
                    'image_mask_type': 'random',
                    'image_mask_ratio': 0.5,
                    'sep_image_video_pos_embed': True,
                    'keep_temporal': False,
                    'only_mask': True
                },
                'text_encoder': {
                    'name': 'bert_large',
                    'config': 'configs/config_bert_large.json',
                    'd_model': 1024,
                    'fusion_layer': 19,
                    'pretrained': bert_pretrained_dir
                },
                'embed_dim': 512,
                'multimodal': {'enable': True},
                'find_unused_parameters': False,
                'temp': 0.07
            }
        }

        # 转 namespace
        def dict2ns(d):
            for k, v in d.items():
                if isinstance(v, dict):
                    d[k] = dict2ns(v)
            return SimpleNamespace(**d)
        cfg = dict2ns(_cfg)

        # 2) tokenizer + model 构建
        tokenizer = BertTokenizer(vocab_file=bert_vocab_path)
        self.model = InternVideo2_Stage2(
            config=cfg,
            tokenizer=tokenizer,
            is_pretrain=True
        )
        # to device
        self.model = self.model.to_empty(device=device)
        self.model = self.model.to(device)

        # 3) 加载 InternVideo2 权重（如果模型 init 没自动加载的话）
        if cfg.model.vision_encoder.pretrained and os.path.isfile(intern_ckpt_path):
            ckpt = torch.load(intern_ckpt_path, map_location='cpu')
            state = (ckpt.get('model',
                                ckpt.get('state_dict',
                                        ckpt.get('module', ckpt))))
            new_sd = {k.replace('module.', ''): v for k, v in state.items()}
            self.model.load_state_dict(new_sd, strict=False)

        self.model.eval()
        self.num_frames = num_frames
        self.img_size = img_size

        print("=== InternVideo2Encoder vision_encoder sub-modules ===")
        vision_names = [name for name, _ in self.model.named_modules()
                        if name.startswith("vision_encoder")]
        for n in vision_names:
            print(n)
        leaf_vis = [n for n in vision_names if n]
        last4 = leaf_vis[-4:]
        print("=== Last 4 vision_encoder sub-modules ===")
        for n in last4:
            print(n)

    def _frames_to_tensor(self, frames_list):
            """调用修改后的frames2tensor函数"""
            from demo.utils import frames2tensor  # 根据实际路径调整
            #print(f"[DEBUG] frames_list length_in _frames_to_tensor: {len(frames_list)}")  
            return frames2tensor(
                frames_list,
                fnum=self.num_frames,
                target_size=(self.img_size, self.img_size),
                device=self.device
            )

    def encode_video(self, frames_list):
        # 直接将帧列表转换为张量
        vid_tensor = self._frames_to_tensor(frames_list)
        print("before permute, vid_tensor.shape:", vid_tensor.shape, "dtype:", vid_tensor.dtype)

        # Robust reordering: frames2tensor may sometimes produce different
        # layouts depending on input type. We want to ensure the output is
        # (B, T, C, H, W) for downstream code (InternVideo2.get_vid_feat expects
        # [B, T, C, H, W]). Detect which axis corresponds to channels (==3),
        # temporal (== self.num_frames) and spatial (== self.img_size) and
        # permute accordingly. If detection fails, fall back to the old heuristic.
        if vid_tensor.ndim == 5:
            B, d1, d2, d3, d4 = vid_tensor.shape
            dims = [d1, d2, d3, d4]
            # Find indices
            chan_idx = None
            time_idx = None
            spatial_idxs = []
            for i, v in enumerate(dims):
                if v == 3 and chan_idx is None:
                    chan_idx = i + 1  # +1 because dims excludes batch
                if v == self.num_frames and time_idx is None:
                    time_idx = i + 1
                if v == self.img_size:
                    spatial_idxs.append(i + 1)

            if chan_idx is not None and time_idx is not None and len(spatial_idxs) == 2:
                # Build permutation to (B, T, C, H, W)
                # current axes are (B, d1, d2, d3, d4) where d* indices are 1..4
                perm = [0]
                # find order: T, C, H, W in terms of current axis positions
                perm.append(time_idx)
                perm.append(chan_idx)
                # ensure spatial order H then W by using the two spatial_idxs order
                h_idx, w_idx = spatial_idxs[0], spatial_idxs[1]
                # if spatial_idxs are out of order (width first), sort by original size
                # (they are equal), so keep as found
                perm.append(h_idx)
                perm.append(w_idx)
                # convert to zero-based indices for permute
                permute_tuple = tuple(p for p in perm)
                # subtract nothing because permute expects absolute positions
                # but we must convert them into zero-based indices
                permute_zero_based = tuple([p for p in permute_tuple])
                # Adjust because our perm currently uses 0..4 where 0 is batch
                # torch.permute expects an ordering of all dims: (0..4)
                try:
                    vid_tensor = vid_tensor.permute(*permute_zero_based).contiguous()
                except Exception:
                    # fallback to original simple heuristic
                    if d1 in (1, 3):
                        vid_tensor = vid_tensor.permute(0, 2, 1, 3, 4).contiguous()
            else:
                # fallback: if first non-batch dim looks like channels (1 or 3),
                # swap it with the temporal dim
                if d1 in (1, 3):
                    vid_tensor = vid_tensor.permute(0, 2, 1, 3, 4).contiguous()

        vid_tensor = vid_tensor.to(self.device)
        with torch.no_grad():
            video_features = self.model.get_vid_feat(vid_tensor)
        return video_features



    def encode_text(self, text):
        """
        text: 一维向量
        返回: txt_feat ([1,512] tensor)
        """
        # If the model provides a get_txt_feat utility, use it to convert text to tensor
        try:
            # support single string or list of strings
            if isinstance(text, str):
                with torch.no_grad():
                    txt_feat = self.model.get_txt_feat(text)
                return txt_feat
            elif isinstance(text, (list, tuple)):
                with torch.no_grad():
                    feats = [self.model.get_txt_feat(t) for t in text]
                return torch.cat(feats, dim=0)
            else:
                # If already tensor-like, just return as-is
                return text
        except Exception:
            # Fallback: return a zero tensor of embed_dim if model doesn't implement text encoding
            return torch.zeros((1, getattr(self.model.config, 'embed_dim', 512)), device=self.device)
    
    def __call__(self, vid_tensor, text_list):
        """
        直接可调用接口，保持与原 vt_model(vid, text) 一致：
        返回 (vid_feat, text_feat)
        """
        # vid_tensor: [B,T,3,H,W]
        # text_list: list of str 长度 B
        # 1) 直接用 model.get_vid_feat
        with torch.no_grad():
            vid_feat = self.model.get_vid_feat(vid_tensor)
            # 2) 文本特征：对每个 text 调用 get_txt_feat，再 cat
            txt_feats = [self.model.get_txt_feat(t) for t in text_list]
            # 每个 txt_feat 维度 [1,D]，拼成 [B,D]
            text_feat = torch.cat(txt_feats, dim=0)
        return vid_feat, text_feat




if __name__ == "__main__":
    import os
    import cv2
    import torch

    # 1. 初始化封装好的编码器
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    encoder = InternVideo2Encoder(
        device=device,
        bert_vocab_path='weights/bert-large-uncased/vocab.txt',
        bert_pretrained_dir='weights/bert-large-uncased',
        intern_ckpt_path='weights/InternVideo2-stage2_1b-224p-f4.pt',
        num_frames=4,
        img_size=224
    )

    # 2. 读取视频帧
    video_path = 'demo/example1.mp4'
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"视频文件不存在: {video_path}")

    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    # 3. 提取视频特征
    vid_feat = encoder.encode_video(frames)  # 返回 [1, 512] tensor
    print("提取到视频特征 shape:", vid_feat.shape)
    print("视频特征:", vid_feat.cpu().numpy())

    # 4. 提取同一段描述的文本特征
    text = "A person is playing basketball."
    txt_feat = encoder.encode_text(text)    # 返回 [1, 512] tensor
    print("提取到文本特征 shape:", txt_feat.shape)
    print("文本特征:", txt_feat.cpu().numpy())
    

