import re
from typing import Dict, List, Optional, Tuple

import spacy.language
import torch
import wn
from loguru import logger
from transformers import PreTrainedModel, PreTrainedTokenizer
from wn import Synset


def remove_duplicate_translations(translations: List[str]) -> List[str]:
    """Remove duplicate translations from a list while maintaining order.

    Parameters:
        translations (List[str]): The list of translations.

    Returns:
        List[str]: A list of unique translations.
    """
    seen = set()
    unique_translations: List[str] = []
    for translation in translations:
        if translation not in seen:
            seen.add(translation)
            unique_translations.append(translation)

    return unique_translations


def replace_word_in_sentence(sentence: str, word: str, translation: str) -> str:
    """Replace the target word with its translation in a sentence.

    Parameters:
        sentence (str): The original sentence.
        word (str): The word to replace.
        translation (str): The translation of the word.

    Returns:
        str: The sentence with the word replaced by its translation.
    """
    pattern = r"\b" + re.escape(word) + r"\b"
    return re.sub(pattern, translation, sentence)


def spacy_to_wordnet_pos(spacy_pos: str) -> Optional[str]:
    spacy_to_wordnet_map = {
        "NOUN": wn.constants.NOUN,
        "PROPN": wn.constants.NOUN,
        "NUM": wn.constants.NOUN,
        "PRON": wn.constants.NOUN,
        "VERB": wn.constants.VERB,
        "ADJ": wn.constants.ADJ,
        "ADV": wn.constants.ADV,
    }

    return spacy_to_wordnet_map.get(spacy_pos)


def should_translate_entity(ner_label: Optional[str]) -> bool:
    """Decide whether to translate a word based on its NER label.

    General rule: Do not translate NEs unless they are of certain types.
    """
    if ner_label is None:
        # Not a Named Entity, translate
        return True
    elif ner_label in {
        "DATE",  # e.g., "Friday", "January"
        "TIME",  # e.g., "noon", "midnight"
        "PERCENT",  # e.g., "50%"
        "MONEY",  # e.g., "$100"
        "QUANTITY",  # e.g., "dozen", "kilogram"
        "ORDINAL",  # e.g., "first", "second"
        "CARDINAL",  # e.g., "one", "two"
        "EVENT",  # e.g., "Olympics", "World War II"
        "WORK_OF_ART",  # e.g., book titles, song names
        "LANGUAGE",  # e.g., "English", "Spanish"
        "GPE",  # Countries, cities, states (with caution)
    }:
        # Translate these entity types
        return True
    else:
        # Do not translate other NEs (e.g., PERSON, ORG, LOC, NORP)
        return False


def get_word_info(sentence: str, word: str, nlp: spacy.language.Language) -> Tuple[Optional[str], Optional[str]]:
    """Retrieve the WordNet POS tag and NER label for a word in a sentence."""
    doc = nlp(sentence)
    word_doc = nlp(word)
    word_lemma = word_doc[0].lemma_.lower() if word_doc else word.lower()

    # Search for the word in named entities
    for ent in doc.ents:
        if ent.text == word:
            wordnet_pos = spacy_to_wordnet_pos(ent[0].pos_)
            return wordnet_pos, ent.label_

    # Search for the word in tokens
    for token in doc:
        if token.lemma_.lower() == word_lemma:
            wordnet_pos = spacy_to_wordnet_pos(token.pos_)
            return wordnet_pos, token.ent_type_ or None

    return None, None


def get_possible_translations(
    word: str,
    source_lang: str,
    target_langs: List[str],
    source_word_embedding: torch.Tensor,
    tokenizer: PreTrainedTokenizer,
    model: PreTrainedModel,
    device: torch.device,
    source_nlp: spacy.language.Language,
    wordnet_pos: str,
    wordnet_lexicons: dict[str, str],
    source_sentence_embedding: torch.Tensor,
) -> Dict[str, List[str]]:
    """Retrieve possible translations for a given word into multiple target languages."""
    from .comparison import (
        get_and_select_sense_embedding,
    )

    translations = {}

    best_synset = get_and_select_sense_embedding(
        word,
        source_word_embedding,
        source_lang,
        wordnet_pos,
        tokenizer,
        model,
        device,
        source_nlp,
        wordnet_lexicons,
        source_sentence_embedding,
    )

    if not best_synset:
        return {}

    for target_lang in target_langs:
        translations[target_lang] = get_translated_words(best_synset, target_lang, wordnet_lexicons)

    return translations


def get_translated_words(synset: Synset, target_lang: str, wordnet_lexicons: dict[str, str]) -> List[str]:
    translated_synset = synset.translate(lang=target_lang, lexicon=wordnet_lexicons[target_lang])
    target_lemmas = []
    for ts in translated_synset:
        target_lemmas.extend(ts.lemmas())
    target_translations = remove_duplicate_translations([lemma for lemma in target_lemmas if lemma != "GAP!"])

    return target_translations


def get_synsets(
    word: str,
    source_lang: str,
    nlp,
    wordnet_lexicons: Dict[str, str],
    pos: Optional[str] = None,
) -> Dict[wn.synset, str]:
    """Retrieves synsets for a given word from WordNet.

    Args:
        word (str): The target word to retrieve synsets for.
        source_lang (str): The language code of the source word.
        nlp: The NLP model for lemmatization (e.g., spaCy).
        wordnet_lexicons (Dict[str, str]): Mapping of language codes to WordNet lexicons.
        pos (Optional[str], optional): Part-of-speech tag to filter synsets.

    Returns:
        Tuple[List[wn.synset], Dict[wn.synset, str]]: A tuple containing the list
        of synsets and a dictionary mapping synsets to their sense texts.
    """
    synsets = fetch_synsets(word, source_lang, wordnet_lexicons, pos)
    if not synsets:
        synsets = attempt_lemmatization(word, source_lang, nlp, wordnet_lexicons)

    synsets = translate_synsets_if_needed(synsets, word, source_lang, wordnet_lexicons)
    if not synsets:
        logger.warning(f"No synsets found for word '{word}' in language '{source_lang}'.")

        return {}

    sense_texts = extract_sense_texts(synsets)

    return sense_texts


def fetch_synsets(word: str, lang: str, lexicons: Dict[str, str], pos: str) -> List[wn.synset]:
    """Fetches synsets for a word from WordNet based on the specified language.

    Args:
        word (str): The target word.
        lang (str): Language code.
        lexicons (Dict[str, str]): Mapping of language codes to lexicons.
        pos (str): Part-of-speech tag.

    Returns:
        List[wn.synset]: List of retrieved synsets.
    """
    logger.debug("Fetching synsets from WordNet.")
    synsets = wn.synsets(word, lang=lang, lexicon=lexicons.get(lang, None), pos=pos)
    logger.log("TECH_DEBUG", f"Number of synsets retrieved: {len(synsets)}")

    return synsets


def attempt_lemmatization(word: str, lang: str, nlp, lexicons: Dict[str, str]) -> List[wn.synset]:
    """Attempts to lemmatize the word and fetch synsets again.

    Args:
        word (str): The original word.
        lang (str): Language code.
        nlp: NLP model for lemmatization.
        lexicons (Dict[str, str]): Mapping of language codes to lexicons.

    Returns:
        List[wn.synset]: List of synsets after lemmatization attempt.
    """
    logger.debug(f"No synsets found for '{word}'. Attempting lemmatization.")
    doc = nlp(word)
    lemmatized_word = doc[0].lemma_
    logger.log("TECH_DEBUG", f"Lemmatized word: '{lemmatized_word}'")
    synsets = wn.synsets(lemmatized_word, lang=lang, lexicon=lexicons.get(lang, None))
    logger.log("TECH_DEBUG", f"Number of synsets after lemmatization: {len(synsets)}")

    return synsets


def translate_synsets_if_needed(
    synsets: List[wn.synset], word: str, lang: str, lexicons: Dict[str, str]
) -> List[wn.synset]:
    """Translates synsets to English only if they lack a definition in original lexicon.

    Args:
        synsets (List[wn.synset]): Original list of synsets.
        word (str): The target word.
        lang (str): Language code.
        lexicons (Dict[str, str]): Mapping of language codes to lexicons.

    Returns:
        List[wn.synset]: List of synsets with translations where necessary.
    """
    count = 0
    for i, synset in enumerate(synsets):
        if not synset.definition() or synset.definition() == "GAP!":
            try:
                translations = synset.translate(lang="en", lexicon=lexicons.get("en"))
                if translations:
                    translated_synset = translations[0]
                    synsets[i] = translated_synset
                    logger.debug(f"Translated synset '{synset.id}' to '{translated_synset.id}'.")
                    count += 1
                else:
                    logger.warning(f"No translations found for synset: {synset.id}")
            except Exception as e:
                logger.error(f"Error translating synset '{synset.id}': {e}")

    logger.debug(f"Translated {count}/{len(synsets)} synsets to English.")

    return synsets


def extract_sense_texts(synsets: List[wn.synset]) -> Dict[wn.synset, str]:
    """Extracts sense texts (definitions and examples) from each synset.

    Args:
        synsets (List[wn.synset]): List of synsets to process.

    Returns:
        Dict[wn.synset, str]: Mapping of synsets to their sense texts.
    """
    sense_texts = {}
    for synset in synsets:
        logger.debug(f"Processing synset: {synset.id} ({synset.definition()})")
        sense_text = build_sense_text(synset)
        if sense_text:
            sense_texts[synset] = sense_text
        else:
            logger.warning(
                f"No textual information found for synset " f"'{synset.id} ({synset.definition()})'. Skipping."
            )

    return sense_texts


def build_sense_text(synset: wn.synset) -> str:
    """Constructs the sense text for a synset by combining its definition and examples.

    Args:
        synset (wn.synset): The synset to process.

    Returns:
        str: The constructed sense text.
    """
    parts = []
    definition = synset.definition()
    if definition:
        parts.append(definition)
    examples = synset.examples()
    if examples:
        parts.append(" ".join(examples))

    return " ".join(parts).strip()


# TODO use encoder embeddings for word selection?
# TODO can we control how many synonyms we include?
# TODO does the hybrid similarity work better on retrieval?
#  Do BoW in one language and see if it adds those words in the other language
# TODO Does my expansion work even better?
def translate_word_in_sentence(
    source_sentence: str,
    source_sentence_embedding: torch.Tensor,
    source_word: str,
    source_word_embedding: torch.Tensor,
    source_lang: str,
    target_langs: List[str],
    tokenizer: PreTrainedTokenizer,
    model: PreTrainedModel,
    device: torch.device,
    source_nlp: spacy.language.Language,
    wordnet_lexicons: dict[str, str],
    beta: float = 0.5,
) -> Optional[Dict[str, str]]:
    """Translate a word within a sentence into multiple target languages."""
    logger.debug(f"Translating word '{source_word}' in sentence '{source_sentence}'.")

    # Get word info, including NER label
    wordnet_pos, ner_label = get_word_info(source_sentence, source_word, source_nlp)

    # Decide whether to translate based on NER label
    if not should_translate_entity(ner_label):
        logger.debug(f"Skipping translation for NE '{source_word}' with label '{ner_label}'.")
        return {}  # Return the original word

    # Proceed with translation as before
    if not wordnet_pos:
        logger.debug(f"No WordNet POS tag found for word '{source_word}'.")

        return {}

    possible_translations = get_possible_translations(
        source_word,
        source_lang,
        target_langs,
        source_word_embedding,
        tokenizer,
        model,
        device,
        source_nlp,
        wordnet_pos,
        wordnet_lexicons,
        source_sentence_embedding,
    )
    from .comparison import (
        rank_translations,
    )

    if not possible_translations:
        logger.warning(f"No translations found for word '{source_word}'.")
        return None

    expanded_words = {}
    for target_lang, translations in possible_translations.items():
        if not translations:
            logger.warning(f"No translations available into language '{target_lang}'.")
            continue

        ranked_translations = rank_translations(
            source_sentence,
            source_word,
            translations,
            source_sentence_embedding,
            source_word_embedding,
            tokenizer,
            model,
            device,
            source_lang,
            target_lang,
        )

        if not ranked_translations:
            logger.info(f"No valid translations after ranking for language '{target_lang}'.")
            continue

        best_translation, best_score = ranked_translations[0]
        expanded_words[target_lang] = str(best_translation)

        logger.log(
            "TECH_DEBUG",
            f"\nBest translation in '{target_lang}': {best_translation} " f"(Similarity: {best_score:.4f})",
        )

    return expanded_words if expanded_words else None
