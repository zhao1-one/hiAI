from transformers import pipeline

# task2.1: text generator
text_gen = pipeline("text-generation", model="gpt2")
print(text_gen("how to use Hugging Face?", max_length=30))


# task2.2: Chinese emotion analyse
cn_emotion_classifier = pipeline("text-classification", model="IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment")
print(cn_emotion_classifier("你在这儿瞅啥呢？"))


import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# task2.3: Chinese emotion analyse by zero-shot-classification
zero_shot_classifier = pipeline(
    "zero-shot-classification", 
    model="BAAI/bge-small-zh")

print(zero_shot_classifier(
    "你在这儿瞅啥呢？", 
    candidate_labels=["正面", "负面", "中性"]))
print(zero_shot_classifier(
    "你在这儿瞅啥呢？", 
    candidate_labels=["正面", "负面"]))

print(zero_shot_classifier(
    "他们家价格合理，环境一般。服务也还行。", 
    candidate_labels=["好评", "差评", "一般"]))
print(zero_shot_classifier(
    "服务态度很差，再也不来了,", 
    candidate_labels=["好评", "差评", "一般"]))