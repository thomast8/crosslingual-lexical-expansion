from typing import Dict, Optional

from loguru import logger


# TODO could be improved by using ConceptNet
def resolve_oov_word(word: str, numberbatch_tokens: Dict[str, int]) -> Optional[int]:
    original_word = word

    while len(word) > 0:
        if word in numberbatch_tokens:
            logger.info(f"Resolved OOV word '{original_word}' to '{word}'.")

            return numberbatch_tokens[word]
        word = word[:-1]
    logger.warning(f"Could not resolve OOV word '{original_word}'. Using zero vector.")

    return None  # Indicate that no resolution was possible
