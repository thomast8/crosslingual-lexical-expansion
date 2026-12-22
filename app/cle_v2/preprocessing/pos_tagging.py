from typing import List

import wn
from loguru import logger

from app.models import ModelManager


def map_spacy_pos_to_wordnet(spacy_pos: str) -> str | None:
    pos_mapping = {
        "NOUN": wn.constants.NOUN,  # 'n'
        "PROPN": wn.constants.NOUN,  # Proper nouns treated as nouns
        "VERB": wn.constants.VERB,  # 'v'
        "ADJ": wn.constants.ADJ,  # 'a'
        "ADV": wn.constants.ADV,  # 'r'
        # Add more mappings if necessary
    }
    return pos_mapping.get(spacy_pos, None)


def pos_tag_sentence(sentence, lang, pos_taggers):
    nlp = pos_taggers[lang]
    doc = nlp(sentence)

    return doc


def filter_synsets_by_pos(
    synsets: List[wn.Synset],
    word: str,
    context_sentence: str,
    model_manager: ModelManager,
    language: str = "en",
) -> list:
    pos_taggers = model_manager.get_spacy_pipelines()

    doc = pos_tag_sentence(context_sentence, language, pos_taggers)

    word_pos = None

    # Iterate through tokens to find the target word and its POS
    for token in doc:
        if token.text.lower() == word.lower():
            word_pos = map_spacy_pos_to_wordnet(token.pos_)
            break

    if word_pos is None:
        logger.warning(f"Could not determine POS for word '{word}' in sentence.")

        return []

    filtered_synsets = [s for s in synsets if s.pos == word_pos]

    return filtered_synsets
