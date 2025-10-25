import os
import numpy as np
from PIL import Image

# 源文件夹路径
src_folder = '/database2/xuminxuan/InternVideo_0422/img_grey/1.HCC/1.2022.5.23  张卫东 US21079679'
# 目标文件夹路径
dst_folder = '/database2/xuminxuan/InternVideo_0422/img_grey_png/1.HCC/1.2022.5.23  张卫东 US21079679_png'

# 如果目标文件夹不存在，创建它
os.makedirs(dst_folder, exist_ok=True)

# 遍历源文件夹下的所有 .npy 文件
for filename in os.listdir(src_folder):
    if filename.endswith('.npy'):
        npy_path = os.path.join(src_folder, filename)
        png_path = os.path.join(dst_folder, filename.replace('.npy', '.png'))
        
        # 加载 .npy 数据
        array = np.load(npy_path)
        
        # 将数组归一化到 0-255 再转成 uint8
        norm_array = 255 * (array - np.min(array)) / (np.ptp(array) + 1e-8)
        norm_array = norm_array.astype(np.uint8)
        
        # 转换为图像
        image = Image.fromarray(norm_array)
        image.save(png_path)

print("转换完成。")
