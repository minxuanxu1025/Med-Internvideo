import os
import csv

# --- CONFIG ---
# 原始 CSV 相对/绝对路径
ORIG_CSV = "FNH.csv"
# 新 CSV 输出路径
NEW_CSV = "FNH_with_npy.csv"
# data 根目录的标识（用来替换到 results_TIC）
DATA_ROOT = os.path.normpath("data")
TEXT_ROOT = os.path.normpath("results_TIC")
# ------------------

def make_paths(dcm_path):
    """
    给定一条 DICOM 路径，生成
      - image_np: 同目录下、同名字、.npy
      - text_np: 把最上层 data/ 换成 results_TIC/，同名字、.npy
    """
    # 1) image npy——只改后缀
    img_npy = os.path.splitext(dcm_path)[0] + ".npy"

    # 2) text npy——把 “…/data/…” 换成 “…/results_TIC/…”
    parts = os.path.normpath(dcm_path).split(os.sep)
    try:
        idx = parts.index(DATA_ROOT)
    except ValueError:
        # 如果没有找到 “data” 目录，就原封不动，只换后缀并放到 results_TIC 根下
        text_npy = os.path.join(TEXT_ROOT,
                                os.path.basename(os.path.splitext(dcm_path)[0] + ".npy"))
    else:
        parts[idx] = TEXT_ROOT
        # 重组路径，并把扩展名改成 .npy
        text_npy = os.path.splitext(os.path.join(*parts))[0] + ".npy"

    return img_npy, text_npy

def main():
    with open(ORIG_CSV, newline='', encoding='utf-8') as fin, \
         open(NEW_CSV, 'w', newline='', encoding='utf-8') as fout:

        reader = csv.reader(fin)
        writer = csv.writer(fout)
        # 写表头
        writer.writerow(["dcm_path", "image_npy_path", "text_npy_path", "label"])

        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            dcm_path = row[0].strip()
            label    = row[-1].strip()
            img_npy, text_npy = make_paths(dcm_path)

            writer.writerow([dcm_path, img_npy, text_npy, label])

    print(f"✓ 已生成新 CSV：{NEW_CSV}")

if __name__ == "__main__":
    main()
