import pandas as pd
from datasets import load_dataset
import os

print("Đang tải bộ dataset chuẩn về Tiếng Việt từ Hugging Face (Phục hồi tập E-commerce đa dạng)...")
dataset_name = "anotherpolarbear/vietnamese-sentiment-analysis"
ds = load_dataset(dataset_name)

train_df = ds['train'].to_pandas()

def map_label_to_text(star):
    if star in [1, 2]: return "Tiêu cực"
    if star == 3: return "Trung tính"
    if star in [4, 5]: return "Tích cực"
    return "Trung tính"

train_df['sentiment'] = train_df['label'].apply(map_label_to_text)
train_df = train_df.rename(columns={'comment': 'text'})
train_df = train_df[['text', 'sentiment', 'label']]

output_path = "data/vietnamese_sentiment_standard.csv"
train_df.to_csv(output_path, index=False, encoding="utf-8")

print(f"Đã tải và lưu thành công {len(train_df)} mẫu đánh giá vào file: {output_path}")
print("Một số mẫu dữ liệu:")
print(train_df.head(5))
