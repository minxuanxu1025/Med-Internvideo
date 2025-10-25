# import os
# import pydicom
# import numpy as np
# from tqdm import tqdm
# from pydicom.uid import generate_uid

# input_root = "/database2/xuminxuan/InternVideo_0422/data_3/dcm_data3_nocut/1"
# output_root = "/database2/xuminxuan/InternVideo_0422/data_3/dcm_data3/1"

# def process_dcm_file(input_path, output_path):
#     try:
#         ds = pydicom.dcmread(input_path)
#         arr = ds.pixel_array  # Should be (T, H, W, C) or (T, H, W)

#         if arr.ndim == 3:
#             # (T, H, W): grayscale video -> stack to RGB
#             arr = np.stack([arr] * 3, axis=-1)
#         elif arr.ndim != 4 or arr.shape[-1] != 3:
#             print(f"[跳过] 不支持的 shape: {arr.shape} @ {input_path}")
#             return

#         T, H, W, C = arr.shape
#         left_half = arr[:, :, W // 2 :, :]

#         # 将像素值写回 DICOM 文件结构
#         ds.PixelData = left_half.tobytes()
#         ds.Rows = H
#         ds.Columns = W // 2
#         ds.SamplesPerPixel = 3
#         ds.PhotometricInterpretation = "RGB"
#         ds.PlanarConfiguration = 0
#         ds.NumberOfFrames = T
#         ds.BitsAllocated = 8
#         ds.BitsStored = 8
#         ds.HighBit = 7
#         ds.PixelRepresentation = 0

#         # 替换 SOPInstanceUID 防止冲突
#         ds.SOPInstanceUID = generate_uid()

#         # 保存
#         os.makedirs(os.path.dirname(output_path), exist_ok=True)
#         ds.save_as(output_path)

#     except Exception as e:
#         print(f"[错误] {input_path}: {e}")

# def traverse_and_process():
#     for root, _, files in os.walk(input_root):
#         for file in files:
#             if file.lower().endswith(".dcm"):
#                 input_path = os.path.join(root, file)
#                 relative_path = os.path.relpath(input_path, input_root)
#                 output_path = os.path.join(output_root, relative_path)
#                 process_dcm_file(input_path, output_path)

# if __name__ == "__main__":
#     traverse_and_process()

import pydicom
import cv2
import numpy as np
import os

# 输入DICOM文件路径和输出文件夹
dcm_path = '/database2/xuminxuan/InternVideo_0422/data/4.FNH/东4厂家EPIQ7/ZS15280768/XU ZHONGCEUS LIVER20151117102542183.dcm'
output_folder = 'dicom_frames_16'  # 输出文件夹名称
os.makedirs(output_folder, exist_ok=True)  # 创建文件夹（若不存在）

# 读取DICOM文件
ds = pydicom.dcmread(dcm_path)
pixel_array = ds.pixel_array
num_frames = int(ds.NumberOfFrames)

# 验证帧数量
if num_frames != 16:
    print(f"❌ 错误：预期32帧，实际读取到 {num_frames} 帧！")
    exit()

print(f"✅ 开始保存 {num_frames} 帧到文件夹：{output_folder}")

# 逐帧处理并保存
for frame_idx in range(num_frames):
    # 1. 提取单帧数据
    frame = pixel_array[frame_idx]
    
    # 2. 应用像素值校正（根据DICOM元数据）
    slope = getattr(ds, 'RescaleSlope', 1.0)
    intercept = getattr(ds, 'RescaleIntercept', 0.0)
    frame = frame.astype(np.float32) * slope + intercept
    
    # 3. 归一化到0-255，转换为uint8
    frame_norm = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    # 4. 生成文件名（格式：frame_001.png, frame_002.png, ...）
    filename = os.path.join(output_folder, f"frame_{frame_idx+1:03d}.png")
    
    # 5. 保存为PNG图片
    cv2.imwrite(filename, frame_norm)
    print(f"已保存：{filename}，尺寸：{frame_norm.shape}")

print(f"\n✅ 全部 {num_frames} 帧保存完成！")