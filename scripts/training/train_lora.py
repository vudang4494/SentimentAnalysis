import os
import torch
import numpy as np
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model, TaskType
from pyvi import ViTokenizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

MODEL_NAME = "wonrax/phobert-base-vietnamese-sentiment"
LORA_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "../../models/fine_tuned_lora")
CSV_PATH = os.path.join(os.path.dirname(__file__), "../../data/vietnamese_sentiment_standard.csv")

# Lấy 3000 mẫu để train siêu nhanh với LoRA
MAX_SAMPLES = 3000

LABEL_MAP = {
    "Tiêu cực": 0,
    "Tích cực": 1,
    "Trung tính": 2
}

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted', zero_division=0)
    return {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall
    }

def load_local_csv_dataset():
    print(f"Đọc dữ liệu từ file {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH).dropna(subset=['text', 'sentiment'])
    
    if MAX_SAMPLES and MAX_SAMPLES < len(df):
        print(f"Cân bằng dữ liệu: Lấy {MAX_SAMPLES} mẫu chia đều cho 3 nhãn...")
        samples_per_class = MAX_SAMPLES // 3
        balanced_dfs = []
        for sentiment in df['sentiment'].unique():
            df_class = df[df['sentiment'] == sentiment]
            # Sample with replacement if there are not enough samples for this class
            if len(df_class) >= samples_per_class:
                df_class_sampled = df_class.sample(n=samples_per_class, random_state=42)
            else:
                df_class_sampled = df_class.sample(n=samples_per_class, replace=True, random_state=42)
            balanced_dfs.append(df_class_sampled)
            
        # Nối lại và xáo trộn ngẫu nhiên
        df = pd.concat(balanced_dfs).sample(frac=1, random_state=42).reset_index(drop=True)
        print(f"Phân bổ dữ liệu sau khi cân bằng: \n{df['sentiment'].value_counts()}")
        
    texts = df['text'].tolist()
    labels = [LABEL_MAP[lbl] for lbl in df['sentiment'].tolist()]
    return Dataset.from_dict({"text": texts, "label": labels})

def run_lora_training():
    dataset = load_local_csv_dataset()
    split = dataset.train_test_split(test_size=0.2, seed=42)
    train_ds, test_ds = split['train'], split['test']
    
    print("Khởi tạo Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    
    def preprocess_function(examples):
        segmented_texts = [ViTokenizer.tokenize(str(text)) for text in examples["text"]]
        return tokenizer(segmented_texts, padding="max_length", truncation=True, max_length=256)
        
    print("Đang tiền xử lý (Tokenization)...")
    tokenized_train = train_ds.map(preprocess_function, batched=True)
    tokenized_test = test_ds.map(preprocess_function, batched=True)
    
    print("Tải mô hình AI gốc...")
    # Vì PhoBERT là RoBERTa-based, cấu trúc Attention gồm có query, key, value
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3, ignore_mismatched_sizes=True)
    
    print("Áp dụng LoRA Adapter...")
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS, 
        r=8, 
        lora_alpha=16, 
        lora_dropout=0.1,
        target_modules=["query", "value"] # Gắn Adapter vào các lớp Query và Value của Attention
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    
    training_args = TrainingArguments(
        output_dir=LORA_OUTPUT_DIR,
        eval_strategy="epoch",
        learning_rate=2e-4, # LoRA có thể dùng learning rate lớn hơn (2e-4) so với full finetuning (2e-5)
        per_device_train_batch_size=8, 
        per_device_eval_batch_size=8,
        num_train_epochs=2,
        weight_decay=0.01,
        save_strategy="epoch",
        logging_dir='./logs_lora',
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy"
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        compute_metrics=compute_metrics,
    )
    
    print("🚀 Bắt đầu quá trình Huấn luyện với LoRA...")
    trainer.train()
    
    print(f"Đã hoàn thành! Lưu LoRA Adapter siêu nhẹ vào {LORA_OUTPUT_DIR}...")
    model.save_pretrained(LORA_OUTPUT_DIR)
    tokenizer.save_pretrained(LORA_OUTPUT_DIR)
    print("✅ Cập nhật bộ não LoRA hoàn tất.")

if __name__ == "__main__":
    run_lora_training()
