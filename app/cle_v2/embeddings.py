from typing import Dict, List, Optional, Tuple

import torch
from cachetools import cached
from loguru import logger
from wn import Synset

from app.models import ModelManager

from ..utils.caching import cache, make_hashable
from .oov_resolution import resolve_oov_word
from .synsets import (
    build_sense_text,
)


def sentence_embedding_sif(
    sentence_tokens: List[str],
    numberbatch: Dict[str, torch.Tensor],
    word_frequencies: Dict[str, float],
    a: float = 1e-3,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    weighted_vectors = []
    for word in sentence_tokens:
        if word in numberbatch and word in word_frequencies:
            pw = word_frequencies[word] / sum(word_frequencies.values())
            weight = a / (a + pw)
            weighted_vector = numberbatch[word] * weight
            weighted_vectors.append(weighted_vector)

    if not weighted_vectors:
        return torch.zeros(300, device=device)  # Adjust dimensionality as needed

    # Stack all weighted vectors into a tensor
    weighted_matrix = torch.stack(weighted_vectors).to(device)  # Shape: (num_words, embedding_dim)

    # Step 1: Compute weighted average
    sentence_vector = torch.mean(weighted_matrix, dim=0)  # Shape: (embedding_dim,)

    # Step 2: Remove first principal component using SVD
    # Compute covariance matrix
    covariance_matrix = torch.mm(weighted_matrix.T, weighted_matrix) / weighted_matrix.size(
        0
    )  # Shape: (embedding_dim, embedding_dim)

    # Perform SVD
    U, S, V = torch.linalg.svd(covariance_matrix)

    # First principal component
    u = U[:, 0]  # Shape: (embedding_dim,)

    # Remove projection
    sentence_vector = sentence_vector - torch.dot(u, sentence_vector) * u

    return sentence_vector


@cached(cache, key=make_hashable)
def get_numberbatch_sentence_embedding(
    sentence: str,
    model_manager: ModelManager,
    detected_lang: str,
) -> torch.Tensor:
    device = model_manager.get_device()

    # Tokenize the sentence
    words = sentence.split()
    word_vectors = []

    # Retrieve Numberbatch data from ModelManager
    numberbatch_tensors = model_manager.get_numberbatch_tensors()
    numberbatch_token2idx = model_manager.get_numberbatch_token2idx()

    lang_tensor = numberbatch_tensors.get(detected_lang, None)
    token2idx = numberbatch_token2idx.get(detected_lang, {})

    if lang_tensor is None:
        logger.info(f"Language '{detected_lang}' is not supported in Numberbatch.")
        return torch.zeros(300, dtype=torch.float32, device=device)  # Adjust as needed

    for w in words:
        idx = token2idx.get(w, None)
        if idx is not None:
            vec = lang_tensor[idx]
            word_vectors.append(vec.to(device))

    if not word_vectors:
        # If no words have embeddings, return a zero vector
        return torch.zeros(300, dtype=torch.float32, device=device)  # Adjust dimensionality as needed

    # Stack all word vectors into a tensor
    stacked_vectors = torch.stack(word_vectors).to(device)  # Shape: (num_words, embedding_dim)

    # Compute the mean embedding
    avg_vector = torch.mean(stacked_vectors, dim=0)  # Shape: (embedding_dim,)

    return avg_vector


def extract_word_embedding(
    token_embeddings: torch.Tensor,
    tokens: List[str],
    target_word: str,
    max_subwords: int,
    model_manager: ModelManager,
) -> Optional[torch.Tensor]:
    device = model_manager.get_device()

    word_embeddings = []
    sequence_length = len(tokens)

    for i in range(sequence_length):
        for j in range(1, max_subwords + 1):
            if i + j > sequence_length:
                break
            token_slice = tokens[i : i + j]
            cleaned_tokens = [token.strip("▁Ġ##__") for token in token_slice]
            reconstructed_word = "".join(cleaned_tokens)

            # removing the space in the target word makes it possible to match when
            # the target word is composite,
            # for ex. "documents" -> "file di testo" in Italian
            if reconstructed_word == target_word.replace(" ", ""):
                matched_embeddings = token_embeddings[i : i + j, :]
                aggregated_embedding = matched_embeddings.mean(dim=0)
                word_embeddings.append(aggregated_embedding)
                break

    if not word_embeddings:
        return torch.zeros(token_embeddings.shape[1], dtype=torch.float32).to(device)

    if len(word_embeddings) > 1:
        final_embedding = torch.stack(word_embeddings).mean(dim=0)

        return final_embedding
    else:
        return word_embeddings[0]


@cached(cache, key=make_hashable)
def get_embeddings(
    sentence: str,
    model_manager: ModelManager,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    tokenizer = model_manager.get_tokenizer()
    embedder = model_manager.get_transformer_model()
    device = model_manager.get_device()

    encoded = tokenizer(sentence, return_tensors="pt", add_special_tokens=True).to(device)
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    with torch.no_grad():
        outputs = embedder(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state

    # Keep sentence-level embedding on device
    sentence_embedding = hidden_states.mean(dim=1).squeeze()

    # Keep token-level embeddings on device
    token_embeddings = hidden_states.squeeze(0)

    # Convert token IDs to tokens on CPU side, token_ids stay on device until conversion
    token_ids = input_ids[0]
    tokens = tokenizer.convert_ids_to_tokens(token_ids.tolist())

    return sentence_embedding, token_embeddings, tokens


def generate_sense_embeddings(
    synsets: list,
    detected_lang: str,
    model_manager: ModelManager,
    include_definition: bool = True,
    include_examples: bool = False,
    include_lemmas: bool = False,
    include_hypernyms: bool = False,
    include_labels: bool = False,
) -> Dict[Synset, torch.Tensor]:
    sense_embeddings = {}

    for synset in synsets:
        sense_text = build_sense_text(
            synset,
            detected_lang,
            model_manager,
            include_definition=include_definition,
            include_examples=include_examples,
            include_lemmas=include_lemmas,
            include_hypernyms=include_hypernyms,
            include_labels=include_labels,
        )

        sense_embedding, _, _ = get_embeddings(
            sense_text,
            model_manager,
        )

        sense_embeddings[synset] = sense_embedding

    return sense_embeddings


def generate_sense_embeddings_nb(
    synsets: list,
    detected_lang: str,
    model_manager: ModelManager,
    include_definition: bool = True,
    include_examples: bool = False,
    include_lemmas: bool = False,
    include_hypernyms: bool = False,
    include_labels: bool = False,
) -> Dict[Synset, torch.Tensor]:
    sense_embeddings = {}

    for synset in synsets:
        sense_text = build_sense_text(
            synset,
            detected_lang,
            model_manager,
            include_definition=include_definition,
            include_examples=include_examples,
            include_lemmas=include_lemmas,
            include_hypernyms=include_hypernyms,
            include_labels=include_labels,
        )

        sense_embedding = get_numberbatch_sentence_embedding(sense_text, model_manager, detected_lang)

        sense_embeddings[synset] = sense_embedding

    return sense_embeddings


@cached(cache, key=make_hashable)
def get_nb_word_embedding(word: str, lang: str, model_manager: ModelManager) -> torch.Tensor:
    device = model_manager.get_device()

    numberbatch_token2idx = model_manager.get_numberbatch_token2idx()
    numberbatch_tensors = model_manager.get_numberbatch_tensors()

    if word in numberbatch_token2idx.get(lang, {}):
        source_word_nb_emb = numberbatch_tensors[lang][numberbatch_token2idx[lang][word]].to(device)
    else:
        source_word_nb_index = resolve_oov_word(word, numberbatch_token2idx[lang])
        source_word_nb_emb = numberbatch_tensors[lang][source_word_nb_index].to(device)

    if source_word_nb_emb is None:
        logger.warning(f"Source word '{word}' not found in Numberbatch for language " f"'{lang}'. Using zero vector.")
        source_word_nb_emb = torch.zeros(300, dtype=torch.float32, device=device)

    return source_word_nb_emb
