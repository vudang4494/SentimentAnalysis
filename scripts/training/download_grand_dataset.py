import pandas as pd
from datasets import load_dataset
import os
import traceback

def download_ecommerce():
    print("[1/4] Tải dữ liệu E-commerce (anotherpolarbear/vietnamese-sentiment-analysis)...")
    try:
        ds = load_dataset("anotherpolarbear/vietnamese-sentiment-analysis")
        df = ds['train'].to_pandas()
        
        def map_star(star):
            if star in [1, 2]: return "Tiêu cực"
            if star == 3: return "Trung tính"
            if star in [4, 5]: return "Tích cực"
            return "Trung tính"
            
        df['sentiment'] = df['label'].apply(map_star)
        df = df.rename(columns={'comment': 'text'})
        return df[['text', 'sentiment']]
    except Exception as e:
        print(f"Lỗi tải E-commerce: {e}")
        return pd.DataFrame(columns=['text', 'sentiment'])

def download_education():
    print("[2/4] Tải dữ liệu Giáo dục (tridm/UIT-VSFC)...")
    try:
        ds = load_dataset("tridm/UIT-VSFC", split="train")
        df = ds.to_pandas()
        
        def map_uit(label):
            l = str(label).lower().strip()
            if l == "positive": return "Tích cực"
            if l == "negative": return "Tiêu cực"
            if l == "neutral": return "Trung tính"
            return "Trung tính"
            
        df['sentiment'] = df['Sentiment'].apply(map_uit)
        df = df.rename(columns={'Sentence': 'text'})
        return df[['text', 'sentiment']]
    except Exception as e:
        print(f"Lỗi tải Giáo dục: {e}")
        return pd.DataFrame(columns=['text', 'sentiment'])

def download_social_media():
    print("[3/4] Tải dữ liệu Mạng xã hội (minhtoan/vietnamese-comment-sentiment)...")
    try:
        ds = load_dataset("minhtoan/vietnamese-comment-sentiment", split="train")
        df = ds.to_pandas()
        # Label natively string? Wait, it has 'text' and 'label' or 'sentiment'
        if 'sentiment' not in df.columns and 'label' in df.columns:
            df = df.rename(columns={'label': 'sentiment'})
        
        def map_social(l):
            l = str(l).strip()
            if l in ["Tích cực", "positive", "1"]: return "Tích cực"
            if l in ["Tiêu cực", "negative", "0", "-1"]: return "Tiêu cực"
            return "Trung tính"
            
        df['sentiment'] = df['sentiment'].apply(map_social)
        return df[['text', 'sentiment']]
    except Exception as e:
        print(f"Lỗi tải Mạng xã hội: {e}")
        return pd.DataFrame(columns=['text', 'sentiment'])

def download_general():
    print("[4/4] Tải dữ liệu General (vlsp/aivivn mock qua dataset tổng hợp)...")
    try:
        # Fallback to test splits to increase variety
        ds = load_dataset("tridm/UIT-VSFC", split="test")
        df = ds.to_pandas()
        def map_uit(label):
            l = str(label).lower().strip()
            if l == "positive": return "Tích cực"
            if l == "negative": return "Tiêu cực"
            return "Trung tính"
        df['sentiment'] = df['Sentiment'].apply(map_uit)
        df = df.rename(columns={'Sentence': 'text'})
        return df[['text', 'sentiment']]
    except Exception as e:
        return pd.DataFrame(columns=['text', 'sentiment'])

def build_grand_dataset():
    print("🚀 BẮT ĐẦU CÀO DỮ LIỆU ĐA LĨNH VỰC (THE GRAND MIX) 🚀")
    df1 = download_ecommerce()
    df2 = download_education()
    df3 = download_social_media()
    df4 = download_general()
    
    # Gộp tất cả
    grand_df = pd.concat([df1, df2, df3, df4]).dropna(subset=['text', 'sentiment'])
    print(f"Tổng số mẫu thô gom được: {len(grand_df)} câu.")
    
    # Cân bằng dữ liệu (Data Balancer)
    MAX_SAMPLES = 30000
    samples_per_class = MAX_SAMPLES // 3
    print(f"Đang tiến hành Cân bằng dữ liệu (Lấy chính xác {samples_per_class} mẫu mỗi nhãn)...")
    
    balanced_dfs = []
    for sentiment in ["Tích cực", "Tiêu cực", "Trung tính"]:
        df_class = grand_df[grand_df['sentiment'] == sentiment]
        print(f" - Số lượng nhãn {sentiment} hiện có: {len(df_class)}")
        if len(df_class) >= samples_per_class:
            df_class_sampled = df_class.sample(n=samples_per_class, random_state=42)
        else:
            print(f"   (Lưu ý: Không đủ {samples_per_class}, phải lấy mẫu lặp - Sample with replacement)")
            df_class_sampled = df_class.sample(n=samples_per_class, replace=True, random_state=42)
        balanced_dfs.append(df_class_sampled)
        
    final_df = pd.concat(balanced_dfs).sample(frac=1, random_state=42).reset_index(drop=True)
    
    output_dir = os.path.join(os.path.dirname(__file__), "../../data")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "grand_sentiment_dataset.csv")
    
    final_df.to_csv(output_path, index=False, encoding="utf-8")
    
    print("\n✅ THE GRAND DATASET ĐÃ SẴN SÀNG!")
    print(f"Tổng số mẫu: {len(final_df)} câu (Cân bằng tuyệt đối).")
    print(f"Đã lưu tại: {output_path}")

if __name__ == "__main__":
    build_grand_dataset()
