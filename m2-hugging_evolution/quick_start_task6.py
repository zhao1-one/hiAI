# task6: reasoning + eval

from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
import evaluate

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model_trained_local = AutoModelForSequenceClassification.from_pretrained("./model_trained_local/result-clf/checkpoint-250", local_files_only=True)

clf = pipeline(
    "sentiment-analysis", 
    model=model_trained_local,
    tokenizer=tokenizer,
)
print(clf("I really enjoyed this movie.\n"))

metric = evaluate.load("accuracy")
print(metric.compute(predictions=[1,0,1], references=[1,0,0]))