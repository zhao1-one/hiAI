# task5: trainer + optimize

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)
import os

dataset = load_dataset("imdb")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

def tokenize(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True)

encoded_dataset = dataset.map(tokenize, batched=True)

model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)

training_args = TrainingArguments(
    output_dir="./model_trained_local/result-clf",
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    save_strategy="no",
    save_total_limit=1,
    num_train_epochs=1,
    weight_decay=0.01,

    logging_dir="./model_trained_local/logs",
    logging_steps=50,
    logging_first_step=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded_dataset["train"].select(range(2000)),
    eval_dataset=encoded_dataset["test"].select(range(500)),
)

trainer.train()
print(f"模型将被保存在: {os.path.abspath('./model_trained_local/result-clf')}")