import torch
import re
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# =========================
# CONFIG
# =========================
MODEL_PATH = "./output_cpu/best_model"
MAX_LENGTH = 128
DEVICE = "cpu"

# ⚠️ MAP ĐÚNG THEO DATASET
ID2LABEL = {
    0: "neutral",
    1: "positive",
    2: "negative"
}

# threshold để tránh bị kéo về neutral
POS_THRESHOLD = 0.65
NEG_THRESHOLD = 0.65

# =========================
# EMOJI MAP (GIỐNG TRAIN)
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
    for emo, meaning in EMOJI_MAP.items():
        text = text.replace(emo, meaning)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# =========================
# LOAD MODEL
# =========================
print("🔄 Loading model...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    use_fast=False
)

model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(DEVICE)
model.eval()
print("✅ Model loaded successfully!")

# =========================
# PREDICT FUNCTION (CÓ THRESHOLD)
# =========================
def predict(comment: str):
    text = normalize_text(comment)

    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH
    )

    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=-1)[0]

    neutral_p = probs[0].item()
    positive_p = probs[1].item()
    negative_p = probs[2].item()

    # 🎯 LOGIC QUYẾT ĐỊNH NHÃN
    if positive_p >= POS_THRESHOLD:
        label = "positive"
        confidence = positive_p
    elif negative_p >= NEG_THRESHOLD:
        label = "negative"
        confidence = negative_p
    else:
        label = "neutral"
        confidence = neutral_p

    return {
        "label": label,
        "confidence": round(confidence, 4),
        "scores": {
            "neutral": round(neutral_p, 4),
            "positive": round(positive_p, 4),
            "negative": round(negative_p, 4)
        }
    }

# =========================
# INTERACTIVE LOOP
# =========================
print("\n📝 Nhập comment (gõ 'exit' để thoát):\n")

while True:
    comment = input("👉 Comment: ").strip()

    if comment.lower() == "exit":
        print("👋 Kết thúc.")
        break

    if not comment:
        print("⚠️ Comment rỗng, nhập lại.\n")
        continue

    result = predict(comment)

    print(
        f"🎯 Kết quả: {result['label'].upper()} "
        f"| confidence = {result['confidence']}"
    )
    print("📊 Scores:", result["scores"], "\n")
