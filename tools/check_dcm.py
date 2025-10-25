# import pydicom
# import sys
# import os

# # 默认 DICOM 文件路径（可替换为你的路径）
# #default_dcm_path = "data/1.HCC/1.2022.5.23  张卫东 US21079679/20220523110844827.dcm"
# default_dcm_path = "data_3/train/0/E2081.dcm"

# def check_dcm_info(dcm_path):
#     # 读取 DICOM 文件
#     ds = pydicom.dcmread(dcm_path)

#     # 图像尺寸
#     rows = getattr(ds, "Rows", None)
#     cols = getattr(ds, "Columns", None)

#     # 帧数（有些 DICOM 是多帧的）
#     if hasattr(ds, "NumberOfFrames"):
#         num_frames = int(ds.NumberOfFrames)
#     else:
#         num_frames = 1  # 单帧图像

#     print(f"文件名: {os.path.basename(dcm_path)}")
#     print(f"图像尺寸: {rows} × {cols}")
#     print(f"帧数: {num_frames}")

# if __name__ == "__main__":
#     # 判断是否传入了命令行参数
#     if len(sys.argv) > 1:
#         dcm_path = sys.argv[1]
#     else:
#         dcm_path = default_dcm_path

#     check_dcm_info(dcm_path)

import pydicom
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import os

def show_dcm_image(dcm_path, frame_index=0, save_path=None):
    ds = pydicom.dcmread(dcm_path)

    if hasattr(ds, "NumberOfFrames") and int(ds.NumberOfFrames) > 1:
        # 多帧图像
        pixel_array = ds.pixel_array[frame_index]
    else:
        # 单帧图像
        pixel_array = ds.pixel_array

    # 显示图像
    plt.imshow(pixel_array, cmap='gray')
    plt.title(f"Frame {frame_index}")
    plt.axis('off')
    plt.show()

    # 保存为 PNG
    if save_path:
        image = Image.fromarray(pixel_array)
        image.save(save_path)
        print(f"已保存为图片: {save_path}")

# 修改为你自己的 DICOM 文件路径
#dcm_path = "data_3/train/0/E2081.dcm"
dcm_path = "data/1.HCC/1.2022.5.23  张卫东 US21079679/20220523110844827.dcm"
show_dcm_image(dcm_path, frame_index=0, save_path="output_frame0_ceus.png")
