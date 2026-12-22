from typing import List, Optional

from cachetools import cached
from loguru import logger

from app.models import ModelManager

from ..utils.caching import cache, make_hashable
from .preprocessing.text_cleaning import (
    strip_punctuation,
)


@cached(cache, key=make_hashable)
def identify_language(sentence: str, model) -> (str, float):
    cleaned_sentence = sentence.replace("▁", "").strip()

    predictions = model.predict([cleaned_sentence], k=1)

    language = predictions[0][0][0].replace("__label__", "")
    confidence = predictions[1][0][0]

    return language, confidence


def validate_languages(source_lang: str, supported_langs: List[str]) -> bool:
    if source_lang not in supported_langs:
        return False

    target_langs = list(set(supported_langs) - {source_lang})
    is_valid = ModelManager.validate_languages([source_lang, *target_langs])
    if not is_valid:
        raise ValueError("Invalid language codes provided.")

    return True


def get_target_languages(source_lang: str, model_manager: ModelManager) -> List[str]:
    supported_langs = model_manager.get_supported_languages()

    if not validate_languages(source_lang, supported_langs):
        return []
    target_langs = list(set(supported_langs) - {source_lang})

    return target_langs


@cached(cache, key=make_hashable)
def validate_language_with_numberbatch(
    sentence: str,
    detected_lang: str,
    model_manager: ModelManager,
    threshold: float = 0.5,
) -> bool:
    clean_sentence = strip_punctuation(sentence.lower())
    words = clean_sentence.split()

    numberbatch_token2idx = model_manager.get_numberbatch_token2idx()

    if detected_lang not in numberbatch_token2idx:
        logger.info(f"Detected language '{detected_lang}' is not supported by Numberbatch.")
        return False

    token2idx = numberbatch_token2idx[detected_lang]
    total_words = len(words)
    if total_words == 0:
        logger.info("The sentence contains no words after cleaning.")
        return False

    # Count the number of words present in the Numberbatch vocabulary of detected language
    present_words = sum(1 for word in words if word in token2idx)

    coverage = present_words / total_words

    return coverage >= threshold


@cached(cache, key=make_hashable)
def detect_and_validate_language(
    sentence: str,
    model_manager: ModelManager,
) -> Optional[str]:
    language_model = model_manager.get_fasttext_language_identification_model()

    # Step 1: Identify Language
    detected_lang, confidence = identify_language(sentence, language_model)

    # Step 2: Validate Language with Numberbatch
    is_valid = validate_language_with_numberbatch(sentence, detected_lang, model_manager, threshold=0.5)

    if not is_valid:
        # Skip invalid languages
        return None

    return detected_lang
