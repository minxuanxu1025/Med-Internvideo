import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

def extract_right_colored_region(img):
    """提取右半部分的彩色区域，去除白边"""
    h, w, _ = img.shape
    right = img[:, w//2:]

    # 灰度 + 反阈值白色区域
    gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

    # 提取非白区域
    coords = cv2.findNonZero(thresh)
    x, y, w, h = cv2.boundingRect(coords)
    cropped = right[y:y+h, x:x+w]
    return cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)

# 文件夹路径
folder = 'AH'

# 获取排序后的图像文件名
img_files_all = sorted([f for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

# 选定的图像索引（从1开始的）
selected_indices = [1, 23, 15, 7, 45, 9, 10, 32]
selected_files = [img_files_all[i - 1] for i in selected_indices if i - 1 < len(img_files_all)]

# 读取并处理图像
right_imgs = []
for fname in selected_files:
    path = os.path.join(folder, fname)
    img = cv2.imread(path)
    if img is not None:
        right = extract_right_colored_region(img)
        right_imgs.append(right)

# 统一图像大小
min_h = min(img.shape[0] for img in right_imgs)
min_w = min(img.shape[1] for img in right_imgs)
resized_imgs = [cv2.resize(img, (min_w, min_h)) for img in right_imgs]

# 拼图 2x4
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
plt.subplots_adjust(wspace=0.05, hspace=0.05)

for i, ax in enumerate(axes.flat):
    ax.imshow(resized_imgs[i])
    ax.axis('off')

plt.tight_layout()
plt.savefig("right_half_cleaned_grid.png", dpi=300, bbox_inches='tight')
plt.close()
