import os

# 根目录路径，修改为你的实际路径
results_tic_dir = r"results_TIC"
# 输出日志文件路径
log_file = r"results_TIC_shapes.txt"

with open(log_file, 'w', encoding='utf-8') as f:
    for dirpath, _, filenames in os.walk(results_tic_dir):
        for fname in filenames:
            if not fname.lower().endswith('.npy'):
                continue
            full_path = os.path.join(dirpath, fname)
            try:
                import numpy as np
                arr = np.load(full_path)
                f.write(f"{full_path} -> shape: {arr.shape}\n")
            except Exception as e:
                f.write(f"Failed to load {full_path}: {e}\n")

print(f"Shapes have been written to {log_file}")
