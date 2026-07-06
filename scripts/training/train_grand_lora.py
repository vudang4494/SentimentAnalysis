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
CSV_PATH = os.path.join(os.path.dirname(__file__), "../../data/grand_sentiment_dataset.csv")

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

def load_grand_dataset():
    print(f"Đọc dữ liệu từ siêu tập dữ liệu {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH).dropna(subset=['text', 'sentiment'])
    print(f"Tổng số mẫu: {len(df)}")
    
    texts = df['text'].astype(str).tolist()
    labels = [LABEL_MAP[lbl] for lbl in df['sentiment'].tolist()]
    return Dataset.from_dict({"text": texts, "label": labels})

def run_grand_lora_training():
    dataset = load_grand_dataset()
    # Tập dữ liệu 30.000 mẫu. Chia 10% cho test (3000 mẫu test, 27000 mẫu train)
    split = dataset.train_test_split(test_size=0.1, seed=42)
    train_ds, test_ds = split['train'], split['test']
    
    print("Khởi tạo Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    
    def preprocess_function(examples):
        segmented_texts = [ViTokenizer.tokenize(str(text)) for text in examples["text"]]
        return tokenizer(segmented_texts, padding="max_length", truncation=True, max_length=256)
        
    print("Đang tiền xử lý (Tokenization) cho 30.000 mẫu (Vui lòng đợi 1-2 phút)...")
    tokenized_train = train_ds.map(preprocess_function, batched=True)
    tokenized_test = test_ds.map(preprocess_function, batched=True)
    
    print("Tải mô hình AI gốc PhoBERT-base...")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3, ignore_mismatched_sizes=True)
    
    print("Áp dụng LoRA Adapter...")
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS, 
        r=8, 
        lora_alpha=16, 
        lora_dropout=0.1,
        target_modules=["query", "value"] 
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    
    training_args = TrainingArguments(
        output_dir=LORA_OUTPUT_DIR,
        eval_strategy="epoch",
        learning_rate=3e-4, # Rate lớn hơn chút để hội tụ nhanh với dataset đa lĩnh vực
        per_device_train_batch_size=8, # Tránh OOM
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2, # Tăng kích thước batch ảo lên 16
        num_train_epochs=2, # 2 Epochs là đủ với 30k mẫu vì lượng dữ liệu lớn
        weight_decay=0.01,
        save_strategy="epoch",
        logging_dir='./logs_lora_grand',
        logging_steps=100,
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
    
    print("🚀 Bắt đầu quá trình THE GRAND TRAINING (Có thể mất 5-10 phút)...")
    trainer.train()
    
    print(f"Đã hoàn thành! Lưu LoRA Adapter siêu mạnh vào {LORA_OUTPUT_DIR}...")
    model.save_pretrained(LORA_OUTPUT_DIR)
    tokenizer.save_pretrained(LORA_OUTPUT_DIR)
    print("✅ Cập nhật bộ não LoRA Grand hoàn tất.")

if __name__ == "__main__":
    run_grand_lora_training()
