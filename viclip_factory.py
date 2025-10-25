import os
import torch
import numpy as np
from typing import Union
import cv2

from viclip_hf.simple_tokenizer import SimpleTokenizer as _Tokenizer
from viclip_hf.viclip import ViCLIP


class ViCLIPEncoder:
    """
    封装 ViCLIP 模型的初始化、权重加载和推理接口。
    """
    def __init__(self,
                 device: torch.device,
                 pretrain: bool = True):
        """
        Args:
            device: torch.device, e.g. torch.device('cuda')
            pretrain: 是否在 ViCLIP.__init__ 中加载预训练权重
        """
        self.device = device
        # 1) tokenizer + model
        self.tokenizer = _Tokenizer()
        # ViCLIP 在 __init__ 内部会根据 pretrain 加载默认权重
        self.model = ViCLIP(self.tokenizer, pretrain='viclip_hf/ViCLIP-L_InternVid-FLT-10M.pth').to(device).eval()

        module_names = [name for name, _ in self.model.named_modules()]
        # print("=== All ViCLIP sub-modules ===")
        # for n in module_names:
        #     print(n)
        # # 过滤掉空名（顶层）后，取最后四个
        # leaf_names = [n for n in module_names if n]
        # last4 = leaf_names[-4:]
        # print("=== Last 4 sub-modules ===")
        # for n in last4:
        #     print(n)

    @staticmethod
    def _preprocess_image(img: np.ndarray,
                          target_size=(224, 224)) -> np.ndarray:
        """
        BGR numpy -> RGB, resize, normalize -> float32 numpy
        """
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, target_size)
        img = img.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean[None, None]) / std[None, None]
        return img

    def encode_image(self,
                     img: Union[np.ndarray, torch.Tensor],
                     target_size=(224, 224)) -> torch.Tensor:
        """
        将单张 BGR numpy 图像编码为特征向量 [1, D]。
        """
        # If caller passed a torch.Tensor, convert it to numpy HWC first
        if torch.is_tensor(img):
            if img.ndim == 5:
                img = img[0, 0]
            img_np = img.permute(1, 2, 0).cpu().numpy()
        else:
            img_np = img

        img_np = self._preprocess_image(img_np, target_size)
        # HWC -> [1,1,C,H,W]
        tensor = torch.from_numpy(img_np).permute(2, 0, 1)[None, None]
        tensor = tensor.to(self.device)
        with torch.no_grad():
            feat = self.model.get_vid_features(tensor)  # ViCLIP 兼容 T=1
        return feat
    
    def __call__(self, img_input) -> torch.Tensor:
        """
        统一接口，只处理单张图像：
         - 如果传入 np.ndarray，调用 encode_image
         - 如果传入 [B,1,C,H,W] Tensor，直接跑模型
        """
        # numpy 图片
        if isinstance(img_input, np.ndarray):
            return self.encode_image(img_input)

        # Tensor，期望形状 [B,1,C,H,W]
        if torch.is_tensor(img_input):
            if img_input.ndim == 5 and img_input.size(1) == 1:
                with torch.no_grad():
                    return self.model.get_vid_features(img_input.to(self.device))
            else:
                raise ValueError("Tensor 输入必须是 [B,1,C,H,W] 形状")

        raise ValueError("ViCLIPEncoder 接受 np.ndarray 或 [B,1,C,H,W] Tensor")



if __name__ == '__main__':

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    encoder = ViCLIPEncoder(device=device, pretrain=True)

    img_path = 'examplepic1.jpg'
    if not os.path.isfile(img_path):
        raise FileNotFoundError(f"图像文件不存在: {img_path}")
    img = cv2.imread(img_path)  # BGR
    img_feat = encoder.encode_image(img)
    # print('Image feature shape:', img_feat.shape)
    # print('First 5 dims:', img_feat[0, :5].cpu().numpy())


