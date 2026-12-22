import string

from app.models import ModelManager


def remove_stop_words(text: str, lang: str, model_manager: ModelManager) -> str:
    stop_words = model_manager.get_stop_words(lang)

    # Tokenize the text by splitting on whitespace
    tokens = text.split()

    # Filter out stop words
    filtered_tokens = [word for word in tokens if word.lower() not in stop_words]

    # Reconstruct the text from filtered tokens
    return " ".join(filtered_tokens)


def strip_punctuation(text: str) -> str:
    translator = str.maketrans("", "", string.punctuation)
    return text.translate(translator)
