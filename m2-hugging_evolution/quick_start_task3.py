from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch


# task3: Tokenizer + Model
# tokenizer → tensor → model → logits → probility
tokenizer = AutoTokenizer.from_pretrained("bert-base-chinese")
model = AutoModelForSequenceClassification.from_pretrained("bert-base-chinese", num_labels=2)

text = "我很喜欢这家餐厅"
inputs = tokenizer(text, return_tensors="pt")
outputs = model(**inputs)

print("tokens:", tokenizer.tokenize(text))
print("inputs:", inputs)
print("input_ids:", inputs["input_ids"][0].tolist())
print("tokens from ids:", tokenizer.convert_ids_to_tokens(inputs["input_ids"][0]))
print("attention_mask:", inputs["attention_mask"])
print("Logits:", outputs.logits)
print("Prob:", torch.softmax(outputs.logits, dim=-1))