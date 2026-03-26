import pandas as pd
import json
import torch
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, f1_score, accuracy_score

# ✨ ALL REQUIRED HUGGING FACE IMPORTS ✨
from datasets import Dataset
from transformers import (
    DistilBertTokenizerFast, 
    DistilBertForSequenceClassification, 
    Trainer, 
    TrainingArguments,
    DataCollatorWithPadding
)

print("🚀 Environment initialized. Loading datasets and mapping Ekman emotions...")

# ===============================
# 1. Load Mapping Dictionaries
# ===============================
with open("emotions.txt", "r") as f:
    emotion_names = f.read().splitlines()

with open("ekman_mapping.json", "r") as f:
    ekman_mapping = json.load(f)

# Build mapping: emotion index -> Ekman label
id_to_ekman = {}
for idx, name in enumerate(emotion_names):
    assigned = False
    for ekman_label, specific_emotions in ekman_mapping.items():
        if name in specific_emotions:
            id_to_ekman[str(idx)] = ekman_label
            assigned = True
            break
    if not assigned:
        id_to_ekman[str(idx)] = "neutral"

# ===============================
# 2. Load TSV datasets
# ===============================
train = pd.read_csv("train.tsv", sep="\t", header=None, names=["text","labels","id"])
dev = pd.read_csv("dev.tsv", sep="\t", header=None, names=["text","labels","id"])

train = train.dropna(subset=["text"])
dev = dev.dropna(subset=["text"])

# Convert multi-label to single-label
train["ekman_label"] = train["labels"].astype(str).str.split(",").str[0].map(id_to_ekman)
dev["ekman_label"] = dev["labels"].astype(str).str.split(",").str[0].map(id_to_ekman)

# ===============================
# 3. Encode labels for training
# ===============================
le = LabelEncoder()
train["label_id"] = le.fit_transform(train["ekman_label"])
dev["label_id"] = le.transform(dev["ekman_label"])
print("Label order:", list(le.classes_))
num_labels = len(le.classes_)

# ===============================
# 4. Convert pandas → HuggingFace Dataset
# ===============================
train_ds = Dataset.from_pandas(train[["text","label_id"]])
dev_ds = Dataset.from_pandas(dev[["text","label_id"]])

# ===============================
# 5. Tokenization (Optimized for dynamic padding)
# ===============================
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

def tokenize(batch):
    # Relying on DataCollator to dynamically pad each batch to its longest sequence
    return tokenizer(batch["text"], truncation=True, max_length=128)

train_ds = train_ds.map(tokenize, batched=True)
dev_ds = dev_ds.map(tokenize, batched=True)

# Remove unnecessary columns to keep data clean
train_ds = train_ds.remove_columns(["text"])
dev_ds = dev_ds.remove_columns(["text"])
train_ds = train_ds.rename_column("label_id", "labels")
dev_ds = dev_ds.rename_column("label_id", "labels")

# Set format for PyTorch tensors
train_ds.set_format("torch")
dev_ds.set_format("torch")

# Initialize dynamic data collator
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# ===============================
# 6. Load DistilBERT model
# ===============================
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=num_labels
)

# ===============================
# 7. Custom Evaluation Function
# ===============================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    # Calculate Macro F1 and Accuracy
    macro_f1 = f1_score(labels, predictions, average='macro')
    acc = accuracy_score(labels, predictions)
    
    return {"accuracy": acc, "macro_f1": macro_f1}


# ===============================
# 8. Training configuration & Trainer
# ===============================
training_args = TrainingArguments(
    output_dir="./bert_results",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    eval_strategy="epoch",       
    save_strategy="epoch",       
    logging_steps=50,
    load_best_model_at_end=True, 
    metric_for_best_model="macro_f1" 
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=dev_ds,
    # 删掉了 tokenizer=tokenizer, 这一行
    data_collator=data_collator,   
    compute_metrics=compute_metrics 
)

# ===============================
# 9. Train model
# ===============================
print("🔥 Starting DistilBERT fine-tuning! (Note: Mac will handle this via MPS automatically...)")
trainer.train()

# ===============================
# 10. Evaluation 
# ===============================
print("📊 Evaluating the BEST model on validation set...")
predictions = trainer.predict(dev_ds)

y_true = dev_ds["labels"]
y_pred = predictions.predictions.argmax(axis=1)

print("\n🏆 DistilBERT Final Classification Report (Ekman 7 Categories):")
print(classification_report(y_true, y_pred, target_names=le.classes_))