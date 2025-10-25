import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

def get_positional_encoding(max_len, d_model):
    PE = np.zeros((max_len, d_model))
    for pos in range(max_len):
        for i in range(0, d_model, 2):
            PE[pos, i] = np.sin(pos / (10000 ** (i / d_model)))
            if i+1 < d_model:
                PE[pos, i+1] = np.cos(pos / (10000 ** (i / d_model)))
    return PE

max_len = 50
d_model = 64
PE = get_positional_encoding(max_len, d_model)

# 自定义浅蓝色渐变
colors = [
    (218/255, 227/255, 245/255),  # 浅蓝色起点
    (180/255, 200/255, 230/255),  # 中间色
    (140/255, 170/255, 215/255),  # 深一点的蓝
    (90/255, 130/255, 190/255)    # 最深蓝
]
custom_cmap = LinearSegmentedColormap.from_list('custom_blue', colors, N=256)

plt.figure(figsize=(10, 6))
plt.imshow(PE.T, cmap=custom_cmap, aspect='auto')
plt.xlabel('Position')
plt.ylabel('Encoding Dimension')
plt.title('Sinusoidal Positional Encoding Heatmap (Custom Blue)')
plt.colorbar()

plt.savefig('positional_encoding_custom_blue.png')
plt.show()
