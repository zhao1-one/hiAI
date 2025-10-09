from transformers import pipeline

# =======================
# https://huggingface.co/
# =======================


# task1.1: sentiment-analysis
sentiment_pipeline = pipeline("sentiment-analysis")
print(sentiment_pipeline("I love Hugging Face!"))


# task1.2: text-classification
# https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english
text_class_pipeline = pipeline(
    task="text-classification",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    revision="714eb0f"
)
print(text_class_pipeline("I've been waiting for a HuggingFace course my whole life."))


from transformers import pipelines
# task1.3
print(pipelines.check_task("sentiment-analysis"))
print(pipelines.SUPPORTED_TASKS.keys())