import os
import csv
import re

# 输入 CSV 路径、输出 TXT 路径
CSV_PATH = 'meta_data/val/list0.csv'
OUT_TXT = 'compare_results_val_list0.txt'

# 匹配 "<任意>_YYYYMMDDHHMMSS_(xxxx)_(last|tic).npy" 里 xxxx
pattern = re.compile(r'_(\d{4})_(?:last|tic)\.npy$')

with open(CSV_PATH, newline='', encoding='utf-8') as f_csv, \
     open(OUT_TXT, 'w', encoding='utf-8') as f_out:
    
    reader = csv.reader(f_csv)
    for idx, row in enumerate(reader, start=1):
        if len(row) < 3:
            f_out.write(f"Line {idx}: 列数不足，跳过\n")
            continue
        
        fn_last = os.path.basename(row[1].strip())
        fn_tic  = os.path.basename(row[2].strip())
        
        m_last = pattern.search(fn_last)
        m_tic  = pattern.search(fn_tic)
        
        if not m_last or not m_tic:
            f_out.write(f"Line {idx}: 无法匹配模式 -> '{fn_last}', '{fn_tic}'\n")
            continue
        
        code_last = m_last.group(1)
        code_tic  = m_tic.group(1)
        same = (code_last == code_tic)
        
        status = "MATCH" if same else "DIFFER"
        f_out.write(f"Line {idx}: {fn_last} vs {fn_tic} -> {code_last} vs {code_tic} => {status}\n")

print(f"比对完成，结果已写入 {OUT_TXT}")
