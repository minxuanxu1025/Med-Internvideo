import os
import shutil

def move_img_grey_files_from_dcm_val(dcm_val_dir, img_grey_train_dir, img_grey_val_dir):
    os.makedirs(img_grey_val_dir, exist_ok=True)
    dcm_files = [f for f in os.listdir(dcm_val_dir) if f.endswith('.dcm')]
    dcm_files.sort()

    for dcm_file in dcm_files:
        base_name = os.path.splitext(dcm_file)[0]

        npy_file = base_name + '.npy'
        png_file = base_name + '.png'

        src_npy = os.path.join(img_grey_train_dir, npy_file)
        dst_npy = os.path.join(img_grey_val_dir, npy_file)
        if os.path.exists(src_npy):
            shutil.move(src_npy, dst_npy)
        else:
            print(f"警告：未找到对应的 npy 文件 {src_npy}")

        src_png = os.path.join(img_grey_train_dir, png_file)
        dst_png = os.path.join(img_grey_val_dir, png_file)
        if os.path.exists(src_png):
            shutil.move(src_png, dst_png)
        else:
            print(f"警告：未找到对应的 png 文件 {src_png}")

# 对0和1文件夹分别处理
move_img_grey_files_from_dcm_val("dcm/val/0", "TIC/train/0", "TIC/val/0")
move_img_grey_files_from_dcm_val("dcm/val/1", "TIC/train/1", "TIC/val/1")


# import os
# import random
# import shutil

# def split_dcm_files(train_dir, val_dir, val_ratio=0.125):
#     os.makedirs(val_dir, exist_ok=True)
#     dcm_files = [f for f in os.listdir(train_dir) if f.endswith('.dcm')]
#     dcm_files.sort()

#     val_num = int(len(dcm_files) * val_ratio)
#     val_files = set(random.sample(dcm_files, val_num))

#     for dcm_file in dcm_files:
#         if dcm_file in val_files:
#             src = os.path.join(train_dir, dcm_file)
#             dst = os.path.join(val_dir, dcm_file)
#             shutil.move(src, dst)

#     print(f"从 {train_dir} 中共 {len(dcm_files)} 个文件中，移动了 {val_num} 个到 {val_dir}")

# # 对 train/0 和 train/1 分别执行
# split_dcm_files("train/0", "val/0", val_ratio=0.125)
# split_dcm_files("train/1", "val/1", val_ratio=0.125)
