from typing import Dict, List, Optional, Tuple

import spacy
import torch
import torch.nn.functional as F
from loguru import logger
from transformers import PreTrainedModel, PreTrainedTokenizer
from wn import Synset

from app.cle.utils import (
    get_optimised_weighting_factors,
)


def select_best_sense(
    contextual_embedding: torch.Tensor, sense_embeddings: Dict[Synset, torch.Tensor]
) -> Tuple[Synset, Dict[Synset, float]]:
    """Select the best sense for a target word based on cosine similarity.

    Parameters:
    - contextual_embedding (torch.Tensor): The embedding of the target word
    in its context.
    - sense_embeddings (Dict[Synset, torch.Tensor]): A dictionary mapping
    each synset to its embedding.

    Returns:
    - Tuple[Synset, Dict[Synset, float]]:
        - best_synset: The synset with the highest similarity to the contextual embedding.
        - similarities: A dictionary mapping each synset to its cosine similarity score.
    """
    logger.debug("Starting selection of the best sense based on cosine similarity.")
    similarities: Dict[Synset, float] = {}

    # Compute cosine similarity for each synset embedding
    for synset, sense_embedding in sense_embeddings.items():
        similarity = F.cosine_similarity(contextual_embedding.unsqueeze(0), sense_embedding.unsqueeze(0)).item()
        similarities[synset] = similarity
        logger.log(
            "TECH_DEBUG",
            f"Similarity with {synset.id} ({synset.definition()}): {similarity}",
        )

    # Select the synset with the highest similarity
    best_synset = max(similarities, key=similarities.get)
    logger.log(
        "TECH_DEBUG",
        f"Best synset selected: {best_synset.id} ({best_synset.definition()}) "
        f"with similarity {similarities[best_synset]:.4f}",
    )

    return best_synset, similarities


def rank_translations(
    sentence: str,
    word: str,
    translations: List[str],
    source_sentence_embedding: torch.Tensor,
    source_word_embedding: torch.Tensor,
    tokenizer: PreTrainedTokenizer,
    model: PreTrainedModel,
    device: torch.device,
    source_lang: str,
    target_lang: str,
) -> List[Tuple[str, float]]:
    """Rank translations based on similarity scores.

    This step helps in selecting the best translation for a word in a sentence as the
    multilingual WordNet may provide multiple translations for a single word with not
    all of them being contextually relevant.  WordNet synsets represent the senses of a
    word, not the synonyms, so the context of the sentence is crucial for selecting the
    most appropriate translation.
    """
    from .embeddings import (
        batch_get_embeddings,
        extract_word_embedding,
    )
    from .translations import (
        replace_word_in_sentence,
    )

    alpha, _ = get_optimised_weighting_factors(source_lang, target_lang)
    logger.log(
        "TECH_DEBUG",
        f"Optimised weighting factor for `{source_lang}->`{target_lang}`: alpha={alpha}",
    )

    translated_sentences = [replace_word_in_sentence(sentence, word, translation) for translation in translations]

    embedded_translations = batch_get_embeddings(translated_sentences, tokenizer, model, device)

    translations_scores = []
    for translation, (
        target_sentence_embedding,
        target_token_embeddings,
        target_tokens,
    ) in zip(translations, embedded_translations):
        target_word_embedding = extract_word_embedding(target_token_embeddings, target_tokens, translation)
        if target_word_embedding is None:
            continue

        similarity = compute_combined_similarity(
            [
                (source_word_embedding, target_word_embedding),
                (source_sentence_embedding, target_sentence_embedding),
            ],
            weights=[alpha, 1 - alpha],
        )
        translations_scores.append((translation, similarity))

    return sorted(translations_scores, key=lambda x: x[1], reverse=True)


def compute_combined_similarity(
    embedding_pairs: List[Tuple[torch.Tensor, torch.Tensor]],
    weights: Optional[List[float]] = None,
) -> float:
    """Compute a combined similarity score by computing cosine similarity for each pair.

    Parameters:
    - embedding_pairs (List[Tuple[torch.Tensor, torch.Tensor]]):
        A list of tuples, each containing a pair of embeddings between
        which to compute similarity.
    - weights (Optional[List[float]]):
        A list of weights corresponding to each similarity score.
        If not provided, all similarities are weighted equally.

    Returns:
    - float: The combined similarity score.
    """
    if not embedding_pairs:
        raise ValueError("At least one embedding pair must be provided.")

    if isinstance(weights, float):
        weights = [weights]

    if weights is not None and len(weights) != len(embedding_pairs):
        raise ValueError("Number of weights must match number of embedding pairs.")
    elif weights is None and len(embedding_pairs) == 1:
        weights = [1.0]
    elif weights is None:
        weights = [1.0 / len(embedding_pairs)] * len(embedding_pairs)

    similarities = []
    for idx, (src_emb, tgt_emb) in enumerate(embedding_pairs):
        # Ensure embeddings are 1-dimensional
        if src_emb.dim() != 1 or tgt_emb.dim() != 1:
            raise ValueError(f"Embeddings at index {idx} must be 1-dimensional tensors.")

        similarity = F.cosine_similarity(src_emb.unsqueeze(0), tgt_emb.unsqueeze(0)).item()
        similarities.append(similarity)
        logger.log("TECH_DEBUG", f"Similarity for pair {idx + 1}: {similarity:.4f}")

    # Normalize weights to sum to 1
    total_weight = sum(weights)
    weights = [w / total_weight for w in weights]

    # Compute weighted average of similarities
    combined_similarity = sum(w * s for w, s in zip(weights, similarities))
    logger.log("TECH_DEBUG", f"Combined similarity score: {combined_similarity:.4f}")

    return combined_similarity


def get_and_select_sense_embedding(
    word: str,
    source_word_embedding: torch.Tensor,
    source_lang: str,
    wordnet_pos: str,
    tokenizer: PreTrainedTokenizer,
    model: PreTrainedModel,
    device: torch.device,
    nlp: spacy.language.Language,
    wordnet_lexicons: dict[str, str],
    source_sentence_embedding: torch.Tensor,
) -> Synset | list:
    """Fetch translations for a single target language."""
    from .embeddings import (
        get_sense_embeddings,
    )

    logger.debug(f"Fetching sense embeddings for word '{word}' in language '{source_lang}'.")

    _, beta = get_optimised_weighting_factors(source_lang)
    logger.log("TECH_DEBUG", f"Optimised weighting factor for `{source_lang}`: beta={beta}")

    sense_embeddings = get_sense_embeddings(
        word,
        source_lang,
        tokenizer,
        model,
        device,
        nlp,
        wordnet_lexicons,
        pos=wordnet_pos,
    )
    logger.debug(f"Retrieved {len(sense_embeddings)} sense embeddings for '{word}'.")

    if not sense_embeddings:
        logger.warning(f"No sense embeddings found for word '{word}' in language '{source_lang}'.")
        return []

    # Compute cosine similarity for each synset embedding
    logger.debug("Starting selection of the best sense based on cosine similarity.")
    similarities: Dict[Synset, float] = {}
    for synset, sense_embedding in sense_embeddings.items():
        similarity = compute_combined_similarity(
            [
                (source_word_embedding, sense_embedding),
                (source_sentence_embedding, sense_embedding),
            ],
            weights=[beta, 1 - beta],
        )
        similarities[synset] = similarity

    # Select the synset with the highest similarity
    best_synset = max(similarities, key=similarities.get)
    logger.debug(
        f"Best synset selected: {best_synset.id} ({best_synset.definition()}) "
        f"with similarity {similarities[best_synset]:.4f}"
    )
    logger.info(f"Selected meaning for word '{word}': '{best_synset.definition()}'")
    logger.log("TECH_DEBUG", f"Similarities computed: {similarities}")

    if not best_synset:
        logger.warning(f"No suitable synset found for word '{word}'.")

    return best_synset
