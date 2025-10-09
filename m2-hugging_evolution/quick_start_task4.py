# task4: datasets

from transformers import AutoTokenizer
from datasets import load_dataset

tokenizer = AutoTokenizer.from_pretrained("bert-base-chinese")

dataset_show = load_dataset("imdb")
print(dataset_show)
print(type(dataset_show))
print(dataset_show["train"][0])
print("===============")

dataset = load_dataset("imdb", split="train[:10%]")
print(dataset)
print(type(dataset))
print(dataset[0])
print("===============")


def tokenize(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True)

encoded_dataset = dataset.map(tokenize, batched=True)
print(encoded_dataset)