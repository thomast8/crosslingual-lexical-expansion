from typing import Dict, List, Optional, Tuple

import spacy
import torch
from loguru import logger
from nltk.corpus.reader.wordnet import Synset
from transformers import PreTrainedModel, PreTrainedTokenizer

from .translations import (
    get_synsets,
)


def get_embeddings(
    sentence: str,
    tokenizer: PreTrainedTokenizer,
    model: PreTrainedModel,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    logger.debug(f"Computing embeddings for sentence: '{sentence}'")

    encoded = tokenizer(sentence, return_tensors="pt", add_special_tokens=True).to(device)
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    logger.log("TECH_DEBUG", f"Tokenized input_ids: {input_ids}")
    logger.log("TECH_DEBUG", f"Attention mask: {attention_mask}")

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state

    # Keep sentence-level embedding on device
    sentence_embedding = hidden_states.mean(dim=1).squeeze()
    logger.log("TECH_DEBUG", f"Sentence embedding shape: {sentence_embedding.shape}")

    # Keep token-level embeddings on device
    token_embeddings = hidden_states.squeeze(0)
    logger.log("TECH_DEBUG", f"Token embeddings shape: {token_embeddings.shape}")

    # Convert token IDs to tokens on CPU side, token_ids stay on device until conversion
    token_ids = input_ids[0]
    tokens = tokenizer.convert_ids_to_tokens(token_ids.tolist())
    logger.log("TECH_DEBUG", f"Converted tokens: {tokens}")

    logger.debug("Completed computing embeddings for the sentence.")

    return sentence_embedding, token_embeddings, tokens


def extract_word_embedding(
    token_embeddings: torch.Tensor,
    tokens: List[str],
    target_word: str,
    max_subwords: int = 15,
) -> Optional[torch.Tensor]:
    """Retrieve the embedding for the target word from token-level embeddings.

    Parameters:
    - token_embeddings (torch.Tensor): Embeddings for each token.
    - tokens (List[str]): List of tokens in the sentence.
    - target_word (str): The word to extract embeddings for.
    - max_subwords (int): Maximum number of subword tokens to consider.

    Returns:
    - Optional[torch.Tensor]: The embedding of the target word or None if not found.
    """
    logger.debug(f"Extracting embedding for target word: '{target_word}'")
    word_embeddings = []
    sequence_length = len(tokens)
    logger.log("TECH_DEBUG", f"Sequence length: {sequence_length}")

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
                logger.log(
                    "TECH_DEBUG",
                    f"Match found for '{target_word}' with tokens {token_slice}. "
                    f"Aggregated embedding shape: {aggregated_embedding.shape}",
                )
                break

    if not word_embeddings:
        logger.error(f"Word '{target_word}' not found in tokens: {tokens}")
        return None

    if len(word_embeddings) > 1:
        logger.debug(f"Multiple embeddings found for '{target_word}'. Averaging them.")
        final_embedding = torch.stack(word_embeddings).mean(dim=0)
        logger.log("TECH_DEBUG", f"Final aggregated embedding shape: {final_embedding.shape}")
        return final_embedding
    else:
        logger.debug(f"Single embedding found for '{target_word}'.")
        return word_embeddings[0]


def get_sense_embeddings(
    word: str,
    source_lang: str,
    tokenizer: PreTrainedTokenizer,
    model: PreTrainedModel,
    device: torch.device,
    nlp: spacy.language.Language,
    wordnet_lexicons: dict[str, str],
    pos: Optional[str] = None,
) -> Dict[Synset, torch.Tensor]:
    """Retrieve or compute embeddings for each sense of a word.

    Parameters:
    - word (str): The word to disambiguate.
    - tokenizer (PreTrainedTokenizer): The tokenizer for text processing.
    - model (PreTrainedModel): The transformer model.
    - device (torch.device): The device for computations.
    - pos (Optional[str]): The part-of-speech tag (optional).

    Returns:
    - Dict[Synset, torch.Tensor]: A dictionary mapping each synset to its embedding.
    """
    logger.debug(f"Retrieving sense embeddings for word: '{word}' in language: '{source_lang}'")
    sense_embeddings: Dict[Synset, torch.Tensor] = {}

    sense_texts = get_synsets(word, source_lang, nlp, wordnet_lexicons, pos)

    if not sense_texts:
        logger.warning("No synsets or sense texts found for the word.")

        return sense_embeddings

    for synset, sense_text in sense_texts.items():
        logger.debug(f"Sense text for embedding: '{sense_text}'")
        encoded = tokenizer(sense_text, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**encoded)
            sense_embedding = outputs.last_hidden_state.mean(dim=1).squeeze().cpu()
            logger.log(
                "TECH_DEBUG",
                f"Computed embedding for synset " f"'{synset.id} ({synset.definition()})': {sense_embedding.shape}",
            )

        sense_embeddings[synset] = sense_embedding
        logger.log(
            "TECH_DEBUG",
            f"Added embedding for synset '{synset.id} ({synset.definition()})'.",
        )

        logger.log("TECH_DEBUG", f"Total sense embeddings retrieved: {len(sense_embeddings)}")

    return sense_embeddings


def batch_get_embeddings(
    sentences: List[str],
    tokenizer: PreTrainedTokenizer,
    model: PreTrainedModel,
    device: torch.device,
) -> List[Tuple[torch.Tensor, torch.Tensor, List[str]]]:
    """Compute embeddings for a batch of sentences.

    Parameters:
    - sentences (List[str]): A list of sentences to process.
    - tokenizer (PreTrainedTokenizer): The tokenizer for text processing.
    - model (PreTrainedModel): The transformer model.
    - device (torch.device): The device for computations.

    Returns:
    - List[Tuple[torch.Tensor, torch.Tensor, List[str]]]:
        - Each tuple contains sentence embedding, token embeddings, and tokens.
    """
    logger.debug(f"Computing embeddings for a batch of {len(sentences)} sentences.")
    logger.debug("Tokenizing batch of sentences.")
    encoded = tokenizer(
        sentences,
        return_tensors="pt",
        padding=True,
        truncation=True,
        add_special_tokens=True,
    ).to(device)
    logger.log("TECH_DEBUG", f"Batch input_ids shape: {encoded['input_ids'].shape}")
    logger.log("TECH_DEBUG", f"Batch attention_mask shape: {encoded['attention_mask'].shape}")

    # Get model outputs
    logger.debug("Generating model outputs for the batch.")
    with torch.no_grad():
        outputs = model(**encoded)
        hidden_states = outputs.last_hidden_state
    logger.log("TECH_DEBUG", f"Hidden states shape for batch: {hidden_states.shape}")

    results = []
    for i, sentence in enumerate(sentences):
        logger.debug(f"Processing sentence {i+1}/{len(sentences)}: '{sentence}'")
        sentence_embedding = hidden_states[i].mean(dim=0).cpu()
        logger.log("TECH_DEBUG", f"Sentence embedding shape: {sentence_embedding.shape}")
        token_embeddings = hidden_states[i].cpu()
        logger.log("TECH_DEBUG", f"Token embeddings shape: {token_embeddings.shape}")
        token_ids = encoded["input_ids"][i].cpu()
        tokens = tokenizer.convert_ids_to_tokens(token_ids)
        logger.log("TECH_DEBUG", f"Converted tokens for sentence {i+1}: {tokens}")
        results.append((sentence_embedding, token_embeddings, tokens))

    logger.debug("Completed computing embeddings for the batch of sentences.")
    return results
