import re


def clean_text(text):
    text = text.lower()
    text = text.replace("’", "'")
    text = re.sub(r"\[.*?\]", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z' ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text