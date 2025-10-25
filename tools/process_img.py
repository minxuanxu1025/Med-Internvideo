import os
import numpy as np

# 源文件夹和目标文件夹路径（请根据实际情况修改）
src_dir = r"img_grey"
dst_dir = r"img_grey_process"

# 遍历源文件夹
for root, dirs, files in os.walk(src_dir):
    # 计算相对路径
    rel_path = os.path.relpath(root, src_dir)
    # 在目标文件夹下创建相同结构的目录
    target_root = os.path.join(dst_dir, rel_path)
    os.makedirs(target_root, exist_ok=True)
    
    for filename in files:
        if not filename.lower().endswith('.npy'):
            continue
        src_path = os.path.join(root, filename)
        dst_path = os.path.join(target_root, filename)
        
        # 加载 npy
        arr = np.load(src_path)
        # 归一化到 [0,1]
        min_val = arr.min()
        max_val = arr.max()
        if max_val > min_val:
            norm_arr = (arr - min_val) / (max_val - min_val)
        else:
            # 如果所有数值相同，直接置零数组
            norm_arr = np.zeros_like(arr, dtype=np.float32)
        
        # 保存到目标路径
        np.save(dst_path, norm_arr)
        print(f"Processed: {src_path} -> {dst_path}")

print("All .npy files have been normalized and saved.")
