import pandas as pd
from sklearn.model_selection import train_test_split
import os

def split_dataset(pos_csv='FNH_with_npy.csv', neg_csv='not_FNH_with_npy.csv', output_dir='list'):
    # 读取数据
    pos_df = pd.read_csv(pos_csv, header=None, names=['dcm','img','text','label'])
    neg_df = pd.read_csv(neg_csv, header=None, names=['dcm','img','text','label'])
    
    # 合并并打乱
    df = pd.concat([pos_df, neg_df]).sample(frac=1, random_state=42)
    
    # 分层划分
    train, temp = train_test_split(df, test_size=0.2, stratify=df['label'], random_state=42)
    val, test = train_test_split(temp, test_size=0.5, stratify=temp['label'], random_state=42)
    
    # 保存划分结果
    splits = {'meta_data_0515/train': train, 'meta_data_0515/val': val, 'meta_data_0515/test': test}
    for split_name, split_df in splits.items():
        # 创建目录
        os.makedirs(f"{output_dir}/{split_name}", exist_ok=True)
        
        # 按类别保存
        for label in [0, 1]:
            class_df = split_df[split_df['label'] == label]
            class_df[['dcm','img','text','label']].to_csv(
                f"{output_dir}/{split_name}/list{label}.csv",
                index=False,
                header=False
            )

if __name__ == "__main__":
    split_dataset(output_dir='list')