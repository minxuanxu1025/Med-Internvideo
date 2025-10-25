import os

# 请根据实际情况修改为你的 results_TIC 根目录
results_tic_dir = r"results_TIC"

for dirpath, dirnames, filenames in os.walk(results_tic_dir):
    for fname in filenames:
        base, ext = os.path.splitext(fname)
        # 如果已经以 _tic 结尾则跳过
        if base.endswith("_tic"):
            continue
        new_name = f"{base}_tic{ext}"
        old_path = os.path.join(dirpath, fname)
        new_path = os.path.join(dirpath, new_name)
        try:
            os.rename(old_path, new_path)
            print(f"Renamed:\n  {old_path}\n→ {new_path}")
        except Exception as e:
            print(f"Failed to rename {old_path}: {e}")
