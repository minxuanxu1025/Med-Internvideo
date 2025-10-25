import numpy as np
import matplotlib.pyplot as plt
import os

# 路径配置
attn_path = "/database2/xuminxuan/InternVideo_0422/ceus_0521/data_cut_dcm_best_acc_85_attn_vis/batch0_sample1_attn.npy"
save_img_path = attn_path.replace(".npy", ".png")

# 加载注意力图
attn_map = np.load(attn_path)  # shape = (512, 512)
print("注意力图 shape:", attn_map.shape)

# 可选归一化（防止图像太暗）
attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)

# 可视化并保存
plt.figure(figsize=(6, 6))
plt.imshow(attn_map, cmap='hot')  # 或 'jet'、'viridis'
plt.colorbar()
plt.title("Attention Map")
plt.axis('off')
plt.tight_layout()
plt.savefig(save_img_path, dpi=300)
plt.show()

print(f"注意力图保存为图像: {save_img_path}")
