from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from cachetools import cached
from loguru import logger
from wn import Synset

from app.cle_v2.oov_resolution import resolve_oov_word
from app.models import ModelManager
from app.utils.caching import cache, make_hashable


def compute_combined_similarity(
    embedding_pairs: List[Tuple[torch.Tensor, torch.Tensor]],
    weights: Optional[List[float]] = None,
) -> float:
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

    # Normalize weights to sum to 1
    total_weight = sum(weights)
    weights = [w / total_weight for w in weights]

    # Compute weighted average of similarities
    combined_similarity = sum(w * s for w, s in zip(weights, similarities))

    return combined_similarity


def select_best_synset(
    source_sentence_embedding: torch.Tensor,
    source_word_emb: torch.Tensor,
    sense_embeddings_gte: Dict[Synset, torch.Tensor],
    sense_embeddings_nb: Dict[Synset, torch.Tensor],
    source_nb_sentence_embedding: torch.Tensor,
    source_nb_embedding: torch.Tensor,
    filtered_synsets: List[Synset],
    weights: List[float],
) -> Optional[Synset]:
    similarities = {}
    for synset in filtered_synsets:
        gte_sense_emb = sense_embeddings_gte[synset]
        nb_sense_emb = sense_embeddings_nb[synset]

        similarity = compute_combined_similarity(
            [
                (source_sentence_embedding, gte_sense_emb),
                (source_word_emb, gte_sense_emb),
                (source_nb_sentence_embedding, nb_sense_emb),
                (source_nb_embedding, nb_sense_emb),
            ],
            weights=weights,
        )
        similarities[synset] = similarity

    if similarities:
        best_synset = max(similarities, key=similarities.get)
        return best_synset

    return None


def _get_numberbatch_resources(
    model_manager: ModelManager,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, List[str]], Dict[str, Dict[str, int]]]:
    numberbatch_tensors = model_manager.get_numberbatch_tensors()
    numberbatch_tokens = model_manager.get_numberbatch_tokens()
    numberbatch_token2idx = model_manager.get_numberbatch_token2idx()

    return numberbatch_tensors, numberbatch_tokens, numberbatch_token2idx


def _normalize_embedding(embedding: torch.Tensor, dim: Optional[int] = None) -> torch.Tensor:
    if dim is not None:
        return embedding / embedding.norm(p=2, dim=dim, keepdim=True)
    else:
        return embedding / embedding.norm(p=2)


def _get_source_embedding_for_word(
    source_word: str,
    source_lang: str,
    numberbatch_tensors: Dict[str, torch.Tensor],
    numberbatch_token2idx: Dict[str, Dict[str, int]],
) -> Optional[torch.Tensor]:
    if source_lang not in numberbatch_tensors:
        logger.warning(f"Source language '{source_lang}' not found in Numberbatch model.")
        return None
    if source_word not in numberbatch_token2idx[source_lang]:
        logger.warning(f"Source word '{source_word}' not found in language '{source_lang}'.")
        return None

    lang_tensor = numberbatch_tensors[source_lang]
    source_idx = numberbatch_token2idx[source_lang][source_word]
    source_emb = lang_tensor[source_idx]

    return source_emb


def _aggregate_embeddings(
    translations: Dict[str, List[str]],
    numberbatch_tensors: Dict[str, torch.Tensor],
    numberbatch_token2idx: Dict[str, Dict[str, int]],
    aggregation_method: str = "average",
) -> Optional[torch.Tensor]:
    aggregated_embedding = None
    valid_word_count = 0

    for lang, words in translations.items():
        if not _is_language_supported(lang, numberbatch_tensors):
            continue

        lang_tensor = numberbatch_tensors[lang]
        lang_token2idx = numberbatch_token2idx[lang]

        for word in words:
            word_emb = _get_word_embedding(lang, word, lang_tensor, lang_token2idx)
            if word_emb is not None:
                aggregated_embedding = _add_embedding(aggregated_embedding, word_emb)
                valid_word_count += 1

    if valid_word_count == 0:
        logger.info("No valid words found in translations dictionary for aggregation.")
        return None

    aggregated_embedding = _finalize_aggregation(aggregated_embedding, valid_word_count, aggregation_method)

    return aggregated_embedding


def _is_language_supported(lang: str, numberbatch_tensors: Dict[str, torch.Tensor]) -> bool:
    if lang not in numberbatch_tensors:
        logger.info(f"Language '{lang}' not found in Numberbatch model. Skipping its lemmas.")
        return False
    return True


def _get_word_embedding(
    lang: str,
    word: str,
    lang_tensor: torch.Tensor,
    lang_token2idx: Dict[str, int],
) -> Optional[torch.Tensor]:
    word_underscored = word.replace(" ", "_")
    if word_underscored in lang_token2idx:
        idx = lang_token2idx[word_underscored]
        return lang_tensor[idx].clone()
    elif "_" in word_underscored:
        return _multiple_word_embedding(lang, word, lang_tensor, lang_token2idx)
    else:
        idx = resolve_oov_word(word, lang_token2idx)
        if idx is not None:
            return lang_tensor[idx].clone()


def _multiple_word_embedding(
    lang: str,
    word: str,
    lang_tensor: torch.Tensor,
    lang_token2idx: Dict[str, int],
) -> Optional[torch.Tensor]:
    tokens = word.split(" ")
    token_embeddings = []
    missing_tokens = []

    for token in tokens:
        token_underscored = token.replace(" ", "_")
        if token_underscored in lang_token2idx:
            token_idx = lang_token2idx[token_underscored]
            token_emb = lang_tensor[token_idx]
            token_embeddings.append(token_emb)
        else:
            token_idx = resolve_oov_word(token, lang_token2idx)
            if token_idx is not None:
                token_emb = lang_tensor[token_idx]
                token_embeddings.append(token_emb)
        if token_emb is None:
            missing_tokens.append(token)

    if token_embeddings:
        tokens_avg_emb = torch.stack(token_embeddings).mean(dim=0)
        if missing_tokens:
            logger.warning(
                f"Partial tokens {missing_tokens} from word '{word}' "
                f"not found in Numberbatch for language '{lang}'. "
                f"Using available tokens for averaging."
            )
        return tokens_avg_emb
    else:
        logger.warning(
            f"Word '{word}' not found in Numberbatch for language '{lang}', "
            f"and none of its constituent tokens were found. Skipping."
        )
        return None


def _add_embedding(
    aggregated_embedding: Optional[torch.Tensor],
    word_emb: torch.Tensor,
) -> torch.Tensor:
    if aggregated_embedding is None:
        return word_emb.clone()
    else:
        return aggregated_embedding + word_emb


def _finalize_aggregation(
    aggregated_embedding: torch.Tensor,
    valid_word_count: int,
    aggregation_method: str,
) -> torch.Tensor:
    if aggregation_method == "average":
        return aggregated_embedding / valid_word_count
    elif aggregation_method == "sum":
        return aggregated_embedding
    else:
        raise ValueError("Unsupported aggregation_method. Use 'average' or 'sum'.")


def _find_top_k_similar_words(
    source_norm: torch.Tensor,
    numberbatch_tensors: Dict[str, torch.Tensor],
    numberbatch_tokens: Dict[str, List[str]],
    top_k_per_language: int,
    lang_codes: List[str],
) -> Dict[str, List[str]]:
    similar_words_per_language = {}
    for lang in lang_codes:
        if lang not in numberbatch_tensors:
            logger.info(f"Language '{lang}' not found in Numberbatch model. Skipping.")
            continue

        target_tensor = numberbatch_tensors[lang]
        target_tokens = numberbatch_tokens[lang]
        target_norm = _normalize_embedding(target_tensor, dim=1)

        similarities = torch.mm(source_norm.unsqueeze(0), target_norm.transpose(0, 1)).squeeze(0)

        actual_top_k = min(top_k_per_language, similarities.size(0))
        if actual_top_k == 0:
            logger.info(f"No tokens available in language '{lang}' to compute similarities.")
            continue

        top_values, top_indices = torch.topk(similarities, actual_top_k, largest=True, sorted=True)
        selected_tokens = [target_tokens[i].replace("_", " ") for i in top_indices.tolist()]
        similar_words_per_language[lang] = selected_tokens

    return similar_words_per_language


@cached(cache, key=make_hashable)
def find_similar_words_nb(
    source_word: str,
    source_lang: str,
    model_manager: ModelManager,
    top_k_per_language: int = 1,
    lang_codes: Optional[List[str]] = None,
) -> Dict[str, List[str]]:
    if lang_codes is None:
        lang_codes = ["en", "it", "fr", "de"]

    numberbatch_tensors, numberbatch_tokens, numberbatch_token2idx = _get_numberbatch_resources(model_manager)

    source_emb = _get_source_embedding_for_word(source_word, source_lang, numberbatch_tensors, numberbatch_token2idx)
    if source_emb is None:
        return {}
    source_norm = _normalize_embedding(source_emb)

    result = _find_top_k_similar_words(
        source_norm,
        numberbatch_tensors,
        numberbatch_tokens,
        top_k_per_language,
        lang_codes,
    )

    return result


@cached(cache, key=make_hashable)
def find_similar_embeddings_nb(
    source_embedding: torch.Tensor,
    source_lang: str,
    model_manager: ModelManager,
    top_k_per_language: int = 1,
    lang_codes: Optional[List[str]] = None,
) -> Dict[str, List[str]]:
    if lang_codes is None:
        lang_codes = ["en", "it", "fr", "de"]

    numberbatch_tensors, numberbatch_tokens, numberbatch_token2idx = _get_numberbatch_resources(model_manager)

    if source_lang not in numberbatch_tensors:
        logger.info(f"Source language '{source_lang}' not found in Numberbatch model.")
        return {}

    # Ensure the source_embedding is a 1D tensor
    if source_embedding.dim() != 1:
        raise ValueError("source_embedding must be a 1-dimensional tensor.")

    # Normalize the source embedding
    source_norm = _normalize_embedding(source_embedding)

    result = _find_top_k_similar_words(
        source_norm,
        numberbatch_tensors,
        numberbatch_tokens,
        top_k_per_language,
        lang_codes,
    )

    return result


def find_similar_words_across_languages_nb(
    translations: Dict[str, List[str]],
    model_manager: ModelManager,
    top_k_per_language: int = 5,
    aggregation_method: str = "average",
    lang_codes: Optional[List[str]] = None,
) -> Dict[str, List[str]]:
    if lang_codes is None:
        lang_codes = list(translations.keys())

    numberbatch_tensors, numberbatch_tokens, numberbatch_token2idx = _get_numberbatch_resources(model_manager)

    aggregated_embedding = _aggregate_embeddings(
        translations, numberbatch_tensors, numberbatch_token2idx, aggregation_method
    )
    if aggregated_embedding is None:
        return {}

    aggregated_norm = _normalize_embedding(aggregated_embedding)

    similar_words_per_language = _find_top_k_similar_words(
        aggregated_norm,
        numberbatch_tensors,
        numberbatch_tokens,
        top_k_per_language,
        lang_codes,
    )

    for lang, words in translations.items():
        if lang in similar_words_per_language:
            similar_words_per_language[lang] = [word for word in similar_words_per_language[lang] if word not in words]

    return similar_words_per_language
