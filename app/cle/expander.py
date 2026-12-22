from typing import Dict, List, Union

from loguru import logger
from spacy.matcher import PhraseMatcher

from app.cle.embeddings import (
    extract_word_embedding,
    get_embeddings,
)
from app.cle.models import (
    ModelManager,
)
from app.cle.translations import (
    translate_word_in_sentence,
)


def crosslingual_lexical_expansion(
    source_sentence: str,
    words_of_interest: List[str],
    source_lang: str,
    model_manager: ModelManager,
    return_flattened: bool = True,
) -> Union[Dict[str, Dict[str, str]], List[str]]:
    """Execute the translation pipeline on a single sentence and its words of interest.

    Args:
        source_sentence (str): The sentence to process.
        words_of_interest (List[str]): Words within the sentence to translate.
        source_lang (str): The source language of the sentence.
        model_manager (ModelManager): The model manager instance to use.
        return_flattened (bool): Whether to return a flattened list or a dictionary.

    Returns:
        Union[Dict[str, Dict[str, str]], List[str]]: Translated words.
    """
    logger.info(f"Starting crosslingual lexical expansion for sentence: '{source_sentence}'")
    logger.debug(f"Words of interest: {words_of_interest}")
    logger.debug(f"Source language: '{source_lang}'")

    target_langs = get_target_languages(source_lang, model_manager)
    tokenizer, model, device, source_nlp = initialize_models(model_manager, source_lang)
    matcher = initialize_matcher(source_nlp, words_of_interest)
    matched_words = find_matched_words(source_nlp, source_sentence, matcher)

    if not matched_words:
        logger.info("No words of interest found in the source sentence.")
        return {}

    source_embeddings = compute_source_embeddings(source_sentence, tokenizer, model, device)
    if source_embeddings is None:
        logger.error("Failed to compute source sentence embeddings.")
        return {}

    expanded_words = process_matched_words(
        matched_words,
        source_sentence,
        source_embeddings,
        source_lang,
        target_langs,
        tokenizer,
        model,
        device,
        source_nlp,
        model_manager,
    )

    if return_flattened:
        return flatten_expanded_words(expanded_words)

    return expanded_words


def validate_languages(source_lang: str, supported_langs: List[str]) -> bool:
    """Validate source and target languages."""
    logger.debug("Validating source language.")
    if source_lang not in supported_langs:
        logger.error(f"Source language '{source_lang}' is not supported by the model.")
        return False

    logger.debug("Validating target language codes.")
    target_langs = list(set(supported_langs) - {source_lang})
    is_valid = ModelManager.validate_languages([source_lang, *target_langs])
    if not is_valid:
        logger.error("One or more language codes are invalid.")
        raise ValueError("Invalid language codes provided.")
    logger.debug("Language codes validated successfully.")
    return True


def get_target_languages(source_lang: str, model_manager: ModelManager) -> List[str]:
    """Determine target languages by excluding the source language."""
    supported_langs = model_manager.get_supported_languages()
    if not validate_languages(source_lang, supported_langs):
        return []
    target_langs = list(set(supported_langs) - {source_lang})
    logger.debug(f"Target languages after excluding source language: {target_langs}")
    return target_langs


def initialize_models(model_manager: ModelManager, source_lang: str) -> tuple:
    """Retrieve tokenizer, model, device, and spaCy model."""
    logger.debug("Retrieving tokenizer, model, device, and spaCy model from ModelManager.")
    tokenizer = model_manager.get_tokenizer()
    model = model_manager.get_transformer_model()
    device = model_manager.device
    source_nlp = model_manager.get_spacy_model(source_lang)
    logger.debug("Retrieved all necessary models and resources.")
    return tokenizer, model, device, source_nlp


def initialize_matcher(source_nlp, words_of_interest: List[str]) -> PhraseMatcher:
    """Initialize PhraseMatcher with words of interest."""
    logger.debug("Initializing PhraseMatcher for multi-token words of interest.")
    matcher = PhraseMatcher(source_nlp.vocab, attr="LOWER")  # Case-insensitive
    patterns = [source_nlp.make_doc(word) for word in words_of_interest]
    matcher.add("WORDS_OF_INTEREST", patterns)
    logger.debug(f"Added patterns to PhraseMatcher: {words_of_interest}")
    return matcher


def find_matched_words(source_nlp, source_sentence: str, matcher: PhraseMatcher) -> set:
    """Find matched words in the source sentence."""
    logger.debug(f"Processing sentence: '{source_sentence}'")
    logger.debug("Processing the source sentence with spaCy.")
    doc = source_nlp(source_sentence)

    logger.debug("Finding matches for words of interest in the sentence.")
    matches = matcher(doc)
    matched_words = set()
    for match_id, start, end in matches:
        span = doc[start:end]
        matched_word = span.text
        matched_words.add(matched_word)
        logger.debug(f"Found match: '{matched_word}' at positions {start}-{end}")

    logger.debug(f"Matched words: {matched_words}")
    return matched_words


def compute_source_embeddings(source_sentence: str, tokenizer, model, device) -> Union[tuple, None]:
    """Compute embeddings for the source sentence."""
    logger.debug("Computing embeddings for the source sentence.")
    embeddings = get_embeddings(source_sentence, tokenizer, model, device)
    if embeddings is None:
        return None
    logger.debug(f"Source sentence embedding shape: {embeddings[0].shape}")
    logger.debug(f"Source token embeddings shape: {embeddings[1].shape}")
    logger.debug(f"Source tokens: {embeddings[2]}")
    return embeddings


def process_matched_words(
    matched_words: set,
    source_sentence: str,
    source_embeddings: tuple,
    source_lang: str,
    target_langs: List[str],
    tokenizer,
    model,
    device,
    source_nlp,
    model_manager: ModelManager,
) -> Dict[str, Dict[str, str]]:
    """Translate each matched word and collect translations."""
    expanded_words = {source_sentence: {}}
    source_sentence_embedding, source_token_embeddings, source_tokens = source_embeddings

    for word in matched_words:
        logger.debug(f"Translating word: '{word}'")

        source_word_embedding = extract_word_embedding(source_token_embeddings, source_tokens, word)

        if source_word_embedding is None:
            logger.warning(f"Word '{word}' not found in the source sentence embeddings.")
            continue
        logger.debug(f"Source word embedding shape for '{word}': {source_word_embedding.shape}")

        translations = translate_word_in_sentence(
            source_sentence=source_sentence,
            source_sentence_embedding=source_sentence_embedding,
            source_word=word,
            source_word_embedding=source_word_embedding,
            source_lang=source_lang,
            target_langs=target_langs,
            tokenizer=tokenizer,
            model=model,
            device=device,
            source_nlp=source_nlp,
            wordnet_lexicons=model_manager.get_wordnet_lexicons(),
        )

        if not translations:
            logger.warning(f"No translations available for word '{word}'.")
            continue

        logger.debug(f"Translations for word '{word}': {translations}")
        expanded_words[source_sentence][word] = translations
        logger.info(f"Translations of word '{word}': {translations}")

    logger.debug(f"Completed crosslingual lexical expansion for sentence: '{source_sentence}'")
    logger.debug(f"Final expanded words: {expanded_words}")

    return expanded_words


def flatten_expanded_words(
    expanded_words: Dict[str, Dict[str, Dict[str, str]]],
) -> List[str]:
    """Flatten the expanded words dictionary into a list."""
    flattened = []
    for sentence, words in expanded_words.items():
        for word, translations in words.items():
            flattened.append(word)
            for lang, translation in translations.items():
                flattened.append(translation)
    logger.debug(f"Flattened expanded words: {flattened}")
    return flattened
