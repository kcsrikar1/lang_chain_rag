from transformers import pipeline

def load_summarization_model():
    """Directly load the summarization pipeline."""
    return pipeline("summarization", model="facebook/bart-large-cnn")

def generate_summary(text, pipeline_instance):
    """Functional summarization without any OOP structure."""
    if not text or len(text.strip()) < 50:
        return text
    try:
        result = pipeline_instance(text, max_length=150, min_length=40, do_sample=False)
        return result[0]['summary_text']
    except Exception as e:
        print(f"Summarization failed: {e}")
        return text