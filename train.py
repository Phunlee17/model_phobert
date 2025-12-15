# =============================================
# TRAIN PHOBERT SENTIMENT (CPU) - HOÀN CHỈNH & CHUẨN
# Dataset CSV: comment,sentiment,label
# label: 0=neutral | 1=positive | 2=negative
# =============================================

import pandas as pd
import re
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)
from sklearn.metrics import accuracy_score, f1_score
import collections

# =========================
# CONFIG
# =========================
MODEL_NAME = "vinai/phobert-base"
CSV_PATH = "C:/train_model/data/Sentiment_label.csv"
TEXT_COL = "comment"
LABEL_COL = "label"
NUM_LABELS = 3
MAX_LENGTH = 128
OUTPUT_DIR = "./output_cpu"

# =========================
# EMOJI MAP
# =========================
EMOJI_MAP = {
    "❤️": " yêu thương ",
    "💖": " yêu thương ",
    "🙏": " cầu nguyện ",
    "😊": " vui vẻ ",
    "🥰": " hạnh phúc ",
    "✨": " tích cực ",
    "👍": " đồng ý ",
    "👎": " phản đối ",
    "😡": " tức giận ",
    "🤬": " cực kỳ tức giận ",
    "😠": " tức giận ",
    "😤": " bực bội ",
    "🤮": " ghê tởm ",
    "🤢": " phản cảm ",
    "❌": " không ủng hộ "
}


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    for emo, meaning in EMOJI_MAP.items():
        text = text.replace(emo, meaning)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# =========================
# LOAD & CLEAN DATA
# =========================
print("Loading dataset...")
df = pd.read_csv(CSV_PATH, encoding="utf-8")

# chỉ giữ cột cần thiết
df = df[[TEXT_COL, LABEL_COL]]

# chuẩn hóa text
df[TEXT_COL] = df[TEXT_COL].astype(str).apply(normalize_text)

# đảm bảo label đúng kiểu
df[LABEL_COL] = df[LABEL_COL].astype(int)

# kiểm tra phân bố nhãn
print("Label distribution:")
print(df[LABEL_COL].value_counts())

# =========================
# HUGGINGFACE DATASET
# =========================
dataset = Dataset.from_pandas(df)
dataset = dataset.train_test_split(test_size=0.2, seed=42)

train_ds = dataset["train"]
eval_ds = dataset["test"]

# =========================
# TOKENIZER (PHOBERT)
# =========================
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=False
)


def tokenize(batch):
    return tokenizer(
        batch[TEXT_COL],
        truncation=True,
        max_length=MAX_LENGTH
    )

train_ds = train_ds.map(tokenize, batched=True)
eval_ds = eval_ds.map(tokenize, batched=True)

train_ds = train_ds.rename_column(LABEL_COL, "labels")
eval_ds = eval_ds.rename_column(LABEL_COL, "labels")

train_ds.set_format("torch", ["input_ids", "attention_mask", "labels"])
eval_ds.set_format("torch", ["input_ids", "attention_mask", "labels"])

print("Train label check:", collections.Counter(train_ds["labels"]))
print("Eval label check :", collections.Counter(eval_ds["labels"]))

# =========================
# DATA COLLATOR (RẤT QUAN TRỌNG CHO PHOBERT)
# =========================
data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer,
    padding=True
)

# =========================
# MODEL
# =========================
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label={0: "neutral", 1: "positive", 2: "negative"},
    label2id={"neutral": 0, "positive": 1, "negative": 2}
)

# =========================
# METRICS
# =========================

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted")
    }

# =========================
# TRAINING ARGUMENTS (CPU SAFE)
# =========================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    logging_steps=200,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    save_total_limit=1,
    use_cpu=True
)

# =========================
# TRAINER
# =========================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

# =========================
# TRAIN
# =========================
trainer.train()

# =========================
# SAVE BEST MODEL
# =========================
trainer.save_model(f"{OUTPUT_DIR}/best_model")
tokenizer.save_pretrained(f"{OUTPUT_DIR}/best_model")

print("Training completed successfully.")