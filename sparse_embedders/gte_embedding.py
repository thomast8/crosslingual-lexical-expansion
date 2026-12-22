import string
import typing
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import spacy
import torch
from loguru import logger
from transformers import (
    PreTrainedModel,
    PreTrainedTokenizer,
)


class GTESparseEmbedder(torch.nn.Module):
    """GTEEmbedding module for encoding texts into dense and sparse embeddings.

    Utilizes a pretrained token classification model and spaCy for language-specific
    Named Entity Recognition (NER) to generate rich embeddings for input texts.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        spacy_pipelines: Dict[str, spacy.language.Language],
        device: Optional[torch.device] = None,
        normalized: bool = True,
    ):
        """Initialize the GTEEmbedding module.

        Sets up the tokenizer, model, device, and loads necessary spaCy models for
        supported languages.

        Args:
            model (PreTrainedModel): The pretrained model to use for encoding texts.
            tokenizer (PreTrainedTokenizer): The tokenizer to use for tokenizing texts.
            spacy_pipelines (Dict[str, spacy.language.Language]): The spaCy pipelines
            for supported languages.
            device (Optional[str], default=None): The device to run the model on.
            normalized (bool, default=True): Whether to normalize dense embeddings
            using L2 normalization.

        Raises:
            Exception: If spaCy models fail to load for specified languages.
        """
        super().__init__()
        self.normalized = normalized
        self.model = model
        self.tokenizer = tokenizer
        self.spacy_pipelines = spacy_pipelines
        self.device = device

        self.vocab_size = self.model.config.vocab_size

    def encode(
        self,
        texts: Optional[List[str] | str] = None,
        dimension: Optional[int] = None,
        max_length: int = 8192,
        batch_size: int = 16,
        return_dense: bool = True,
        return_sparse: bool = False,
        use_ner: bool = True,
        lang_codes: Optional[List[str] | str] = None,
    ) -> Dict[str, typing.Union[torch.Tensor, List[Dict[str, float]]]]:
        """Encode a list of texts into dense embeddings and/or sparse token weights.

        Processes texts in batches, calling the internal _encode() method for each
        batch, and aggregates the results.

        Args:
            texts (Optional[List[str]]):
                A list of input strings to encode. If None, returns an empty dict.

            dimension (Optional[int]):
                The dimensionality of dense embeddings. Defaults to model's hidden size.

            max_length (int, default=8192):
                Maximum token length for tokenizer. Texts longer are truncated.

            batch_size (int, default=16):
                Number of texts to process per batch.

            return_dense (bool, default=True):
                Whether to return dense embeddings.

            return_sparse (bool, default=False):
                Whether to return sparse token weights.

            use_ner (bool, default=True):
                Whether to maintain Named Entity Recognition (NER) grouping.
                If False, aggregates token weights at the word level without NER.

            lang_codes (Optional[List[str] | str]):
                Language codes for each input text. If a single code is provided,
                it is used for all texts. If None, language detection is skipped.

        Returns:
            Dict[str, Union[torch.Tensor, List[Dict[str, float]]]]:
                A dictionary containing:
                    - "dense_embeddings": Tensor of shape (num_texts, hidden_size).
                    - "token_weights": List of dicts mapping words/entities to weights.
        """
        if texts is None:
            return {}
        if isinstance(texts, str):
            texts = [texts]
        if isinstance(lang_codes, str):
            lang_codes = [lang_codes]
        if lang_codes is not None and len(lang_codes) != len(texts):
            raise ValueError("Number of language codes must match the number of input texts.")

        num_texts = len(texts)
        all_dense_vecs = []
        all_token_weights = []

        for i in range(0, num_texts, batch_size):
            batch = texts[i : i + batch_size]
            results = self._encode(
                batch,
                dimension,
                max_length,
                return_dense,
                return_sparse,
                use_ner,
                lang_codes,
            )
            if return_dense and "dense_embeddings" in results:
                all_dense_vecs.append(results["dense_embeddings"])
            if return_sparse and "token_weights" in results:
                all_token_weights.extend(results["token_weights"])

        output = {}
        if return_dense and all_dense_vecs:
            all_dense_vecs = torch.cat(all_dense_vecs, dim=0)
            output["dense_embeddings"] = all_dense_vecs
        if return_sparse and all_token_weights:
            output["token_weights"] = all_token_weights

        return output

    @torch.no_grad()
    def _encode(
        self,
        texts: Optional[List[str]] = None,
        dimension: Optional[int] = None,
        max_length: int = 1024,
        return_dense: bool = True,
        return_sparse: bool = False,
        use_ner: bool = True,
        lang_codes: Optional[List[str]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Encode a batch of texts into dense embeddings and/or sparse token weights.

        Processes a list of texts by performing language detection, tokenization,
        model inference, and aggregating token weights with Named Entity Recognition.

        Args:
            texts (Optional[List[str]]):
                A list of input strings to encode. If None, returns an empty dict.

            dimension (Optional[int], default=None):
                The dimensionality of dense embeddings. Defaults to model's hidden size.

            max_length (int, default=1024):
                Maximum token length for tokenizer. Texts longer are truncated.

            return_dense (bool, default=True):
                Whether to return dense embeddings.

            return_sparse (bool, default=False):
                Whether to return sparse token weights.

            use_ner (bool, default=True):
                Whether to maintain NER grouping during token weight aggregation.
                If False, aggregates weights at the word level without NER.

            lang_codes (Optional[List[str]]):
                Language codes for each input text.

        Returns:
            Dict[str, torch.Tensor]:
                A dictionary containing:
                    - "dense_embeddings": Tensor of dense embeddings.
                    - "token_weights": List of dicts mapping words/entities to weights.
        """
        if texts is None or len(texts) == 0:
            return {}

        if dimension is None:
            dimension = self.model.config.hidden_size

        # Tokenize the texts with offset mappings
        encoding = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=max_length,
            return_offsets_mapping=True,
            return_attention_mask=True,
        )

        # Get word_ids and offset mappings for each example
        batch_word_ids = []
        batch_offset_mappings = []
        for i in range(len(texts)):
            # Access the encoding for the i-th example
            enc = encoding.encodings[i]
            word_ids_i = enc.word_ids
            offset_mappings_i = enc.offsets  # List of (start, end) tuples
            batch_word_ids.append(word_ids_i)
            batch_offset_mappings.append(offset_mappings_i)

        # Move inputs to the appropriate device
        text_input = {k: v.to(self.device) for k, v in encoding.items() if k != "offset_mapping"}

        # Forward pass through the model
        model_out = self.model(**text_input, return_dict=True)

        output = {}

        if return_dense:
            # Extract dense embeddings (e.g., [CLS] token representations)
            dense_vecs = model_out.last_hidden_state[:, 0, :dimension]
            if self.normalized:
                dense_vecs = torch.nn.functional.normalize(dense_vecs, dim=-1)
            output["dense_embeddings"] = dense_vecs

        if return_sparse:
            # Extract logits and apply ReLU to get token weights
            token_weights = torch.relu(model_out.logits).squeeze(-1)

            # Process each example in the batch
            token_weights_list = []
            for i in range(len(texts)):
                token_weights_i = token_weights[i]
                input_ids_i = text_input["input_ids"][i]
                word_ids_i = batch_word_ids[i]
                offset_mappings_i = batch_offset_mappings[i]
                sentence = texts[i]
                lang_code = lang_codes[i]

                # Process token weights into word-level weights
                token_weights_processed = self._process_token_weights(
                    token_weights_i.detach().cpu().numpy().tolist(),
                    input_ids_i.cpu().numpy().tolist(),
                    word_ids_i,
                    offset_mappings_i,
                    sentence,
                    lang_code,
                    use_ner,
                )
                token_weights_list.append(token_weights_processed)

            output["token_weights"] = token_weights_list

        return output

    def _process_token_weights(
        self,
        token_weights: List[float],
        input_ids: List[int],
        word_ids: List[Optional[int]],
        offset_mappings: List[Tuple[int, int]],
        sentence: str,
        lang_code: str,
        use_ner: bool,
    ) -> Dict[str, float]:
        """Aggregate token weights into word-level weights, optionally using NER.

        Groups tokens into words, identifies named entities if `use_ner` is True,
        and computes average weights.

        Args:
            token_weights (List[float]):
                List of weights for each token.

            input_ids (List[int]):
                List of token IDs corresponding to tokens.

            word_ids (List[Optional[int]]):
                List mapping tokens to their word IDs.

            offset_mappings (List[Tuple[int, int]]):
                List of (start_char, end_char) for each token.

            sentence (str):
                Original text sentence.

            lang_code (str):
                Detected language code of the sentence.

            use_ner (bool):
                Whether to maintain NER grouping during aggregation.

        Returns:
            Dict[str, float]: Mapping of words/entities to their aggregated weights.
        """
        # Collect words, weights, and their character spans
        raw_words_weights_spans = self._collect_words(input_ids, token_weights, word_ids, offset_mappings)

        if not raw_words_weights_spans:
            return {}

        if use_ner:
            # Extract named entities from the sentence
            named_entities = self._get_named_entities(sentence, lang_code)

            # Assign words to entities
            entity_spans_with_id = [
                (ent_start, ent_end, ent_id) for ent_id, (ent_start, ent_end) in enumerate(named_entities)
            ]
            entity_indices = self._assign_words_to_entities(raw_words_weights_spans, entity_spans_with_id)

            # Group words based on their entity assignments
            final_words_weights = self._group_words(raw_words_weights_spans, entity_indices)
        else:
            # Without NER: Normalize and strip punctuation, then aggregate weights
            final_words_weights = []
            for word, weight, (start, end) in raw_words_weights_spans:
                cleaned_word = self._strip_punctuation(self._normalize_word(word, False))
                if cleaned_word:
                    final_words_weights.append((cleaned_word, weight))

        # Aggregate and average weights
        average_weights = self._aggregate_grouped_weights(final_words_weights)

        return average_weights

    def _collect_words(
        self,
        input_ids: List[int],
        token_weights: List[float],
        word_ids: List[Optional[int]],
        offset_mappings: List[Tuple[int, int]],
    ) -> List[Tuple[str, float, Tuple[int, int]]]:
        """Group tokens into words and aggregate their weights and spans.

        Decodes token IDs into words, averages their weights, and records character spans.

        Args:
            input_ids (List[int]):
                List of token IDs.

            token_weights (List[float]):
                List of weights for each token.

            word_ids (List[Optional[int]]):
                List mapping tokens to their word IDs.

            offset_mappings (List[Tuple[int, int]]):
                List of (start_char, end_char) for each token.

        Returns:
            List[Tuple[str, float, Tuple[int, int]]]:
                List of tuples containing word, average weight, and character span.
        """
        unused_tokens = {
            self.tokenizer.cls_token_id,
            self.tokenizer.eos_token_id,
            self.tokenizer.pad_token_id,
            self.tokenizer.unk_token_id,
        }

        words = []
        weights = []
        spans = []
        current_word_id = None
        current_word_tokens = []
        current_word_weights = []
        current_start = None
        current_end = None

        for idx, weight, word_id, (start, end) in zip(input_ids, token_weights, word_ids, offset_mappings):
            if idx in unused_tokens or word_id is None:
                continue

            if word_id != current_word_id:
                if current_word_id is not None and current_word_tokens:
                    word = self.tokenizer.decode(current_word_tokens, skip_special_tokens=True)
                    words.append(word)
                    weights.append(sum(current_word_weights) / len(current_word_weights))
                    spans.append((current_start, current_end))
                current_word_id = word_id
                current_word_tokens = [int(idx)]
                current_word_weights = [weight]
                current_start = start
                current_end = end
            else:
                current_word_tokens.append(int(idx))
                current_word_weights.append(weight)
                current_end = end  # Update the end position

        # Process the last word
        if current_word_id is not None and current_word_tokens:
            word = self.tokenizer.decode(current_word_tokens, skip_special_tokens=True)
            words.append(word)
            weights.append(sum(current_word_weights) / len(current_word_weights))
            spans.append((current_start, current_end))

        return list(zip(words, weights, spans))

    def _get_named_entities(self, sentence: str, lang_code: str) -> List[Tuple[int, int]]:
        """Extract named entity spans from a sentence using spaCy.

        Identifies entities based on the detected language.

        Args:
            sentence (str):
                The input sentence.

            lang_code (str):
                Language code of the sentence.

        Returns:
            List[Tuple[int, int]]: List of (start_char, end_char) for each entity.
        """
        nlp = self.spacy_pipelines.get(lang_code)
        named_entities = []
        if nlp:
            doc = nlp(sentence)
            for ent in doc.ents:
                named_entities.append((ent.start_char, ent.end_char))
        logger.debug(f"Named entities in sentence spans: {named_entities}")
        return named_entities

    def _assign_words_to_entities(
        self,
        raw_words_weights_spans: List[Tuple[str, float, Tuple[int, int]]],
        entity_spans: List[Tuple[int, int, int]],
    ) -> List[Optional[int]]:
        """Assign each word to a named entity based on character spans.

        Determines if a word is part of any named entity.

        Args:
            raw_words_weights_spans (List[Tuple[str, float, Tuple[int, int]]]):
                List of words with their weights and spans.

            entity_spans (List[Tuple[int, int, int]]):
                List of entity spans with IDs.

        Returns:
            List[Optional[int]]: List indicating entity ID or None for each word.
        """
        entity_indices = [None] * len(raw_words_weights_spans)
        for i, (word, weight, (start, end)) in enumerate(raw_words_weights_spans):
            for ent_start, ent_end, ent_id in entity_spans:
                if start >= ent_start and end <= ent_end:
                    entity_indices[i] = ent_id
                    break
        return entity_indices

    def _group_words(
        self,
        raw_words_weights_spans: List[Tuple[str, float, Tuple[int, int]]],
        entity_indices: List[Optional[int]],
    ) -> List[Tuple[str, float]]:
        """Group words based on their named entity assignments.

        Concatenates entity words and handles non-entity words separately.

        Args:
            raw_words_weights_spans (List[Tuple[str, float, Tuple[int, int]]]):
                List of words with weights and spans.

            entity_indices (List[Optional[int]]):
                List indicating entity ID or None for each word.

        Returns:
            List[Tuple[str, float]]: List of grouped words/entities with weights.
        """
        grouped_words = {}
        for i, ent_id in enumerate(entity_indices):
            word, weight, (start, end) = raw_words_weights_spans[i]
            if ent_id is not None:
                # Word is part of a named entity
                if ent_id not in grouped_words:
                    grouped_words[ent_id] = {"words": [], "weights": []}
                grouped_words[ent_id]["words"].append(word)
                grouped_words[ent_id]["weights"].append(weight)
            else:
                # Word is not part of any entity
                cleaned_word = self._strip_punctuation(self._normalize_word(word, False))
                if cleaned_word:
                    # Use a unique key for non-entity words to avoid overwriting
                    grouped_words_key = f"non_entity_{i}"
                    grouped_words[grouped_words_key] = {
                        "words": [cleaned_word],
                        "weights": [weight],
                    }

        # Combine grouped words and aggregate weights
        final_words_weights = []
        for key, value in grouped_words.items():
            words = value["words"]
            weights = value["weights"]
            if str(key).startswith("non_entity_"):
                # Non-entity word
                merged_word = words[0]
                avg_weight = weights[0]
            else:
                # Named entity
                merged_word = " ".join(words)
                avg_weight = sum(weights) / len(weights)
            final_words_weights.append((merged_word, avg_weight))
        return final_words_weights

    def _aggregate_grouped_weights(self, final_words_weights: List[Tuple[str, float]]) -> Dict[str, float]:
        """Aggregate and average weights for grouped words/entities.

        Ensures each unique word/entity has a single average weight.

        Args:
            final_words_weights (List[Tuple[str, float]]):
                List of grouped words/entities with their weights.

        Returns:
            Dict[str, float]: Mapping of words/entities to their average weights.
        """
        if not final_words_weights:
            return {}
        words, weights = zip(*final_words_weights)
        return self._aggregate_weights(list(words), list(weights))

    @staticmethod
    def _aggregate_weights(words: List[str], weights: List[float]) -> Dict[str, float]:
        """Aggregate and average weights for each unique word.

        Sums weights and computes the average for repeated words.

        Args:
            words (List[str]):
                List of words.

            weights (List[float]):
                Corresponding list of weights.

        Returns:
            Dict[str, float]: Mapping of unique words to their average weights.
        """
        total_weights = defaultdict(float)
        counts = defaultdict(int)

        for word, weight in zip(words, weights):
            total_weights[word] += weight
            counts[word] += 1

        average_weights = {word: total_weights[word] / counts[word] for word in total_weights}
        return average_weights

    @staticmethod
    def _strip_punctuation(word: str) -> str:
        """Strip leading and trailing punctuation from a word.

        Uses Python's string punctuation characters.

        Args:
            word (str):
                The word to process.

        Returns:
            str: The word without leading/trailing punctuation.
        """
        return word.strip(string.punctuation)

    @staticmethod
    def _normalize_word(word: str, is_named_entity: bool) -> str:
        """Normalize a word by lowercasing it unless it's a named entity.

        Keeps the original casing for named entities.

        Args:
            word (str):
                The word to normalize.

            is_named_entity (bool):
                Indicates if the word is part of a named entity.

        Returns:
            str: Normalized word.
        """
        return word if is_named_entity else word.lower()

    def compute_sparse_scores(self, embs1: List[Dict[str, float]], embs2: List[Dict[str, float]]) -> np.ndarray:
        """Compute sparse similarity scores for pairs of embeddings.

        Applies the sparse scoring function to each pair of embeddings in the lists.

        Args:
            embs1 (List[Dict[str, float]]):
                List of first embeddings as dicts mapping tokens to weights.

            embs2 (List[Dict[str, float]]):
                List of second embeddings as dicts mapping tokens to weights.

        Returns:
            np.ndarray: Array of sparse similarity scores for each pair.
        """
        return np.array([self._compute_sparse_scores(emb1, emb2) for emb1, emb2 in zip(embs1, embs2)])

    def _compute_sparse_scores(self, embs1: Dict[str, float], embs2: Dict[str, float]) -> float:
        """Compute sparse similarity score between two embeddings.

        Calculates the sum of products of matching tokens' weights from both embeddings.

        Args:
            embs1 (Dict[str, float]):
                First embedding as a dict mapping tokens to weights.

            embs2 (Dict[str, float]):
                Second embedding as a dict mapping tokens to weights.

        Returns:
            float: The computed sparse similarity score.
        """
        return sum(weight * embs2.get(token, 0.0) for token, weight in embs1.items())

    def compute_dense_scores(self, embs1: torch.Tensor, embs2: torch.Tensor) -> np.ndarray:
        """Compute dense similarity scores between two sets of embeddings.

        Uses element-wise multiplication followed by sum over dimensions.

        Args:
            embs1 (torch.Tensor):
                First set of dense embeddings, shape (N, D).

            embs2 (torch.Tensor):
                Second set of dense embeddings, shape (N, D).

        Returns:
            np.ndarray: Array of dense similarity scores.
        """
        return torch.sum(embs1 * embs2, dim=-1).cpu().detach().numpy()

    @torch.no_grad()
    def compute_scores(
        self,
        text_pairs: List[Tuple[str, str]],
        dimension: Optional[int] = None,
        max_length: int = 1024,
        batch_size: int = 16,
        dense_weight: float = 1.0,
        sparse_weight: float = 0.1,
        use_ner: bool = True,
    ) -> List[float]:
        """Compute combined dense and sparse similarity scores for text pairs.

        Encodes both texts in each pair and combines their dense and sparse scores
        using specified weights.

        Args:
            text_pairs (List[Tuple[str, str]]):
                List of tuples, each containing a pair of texts to compare.

            dimension (Optional[int], default=None):
                Dimensionality of dense embeddings. Defaults to model's hidden size.

            max_length (int, default=1024):
                Maximum token length for tokenizer. Texts longer are truncated.

            batch_size (int, default=16):
                Number of text pairs to process per batch.

            dense_weight (float, default=1.0):
                Weight for the dense similarity score.

            sparse_weight (float, default=0.1):
                Weight for the sparse similarity score.

            use_ner (bool, default=True):
                Whether to maintain NER grouping during encoding. If False,
                aggregates token weights at the word level without NER.

        Returns:
            List[float]: Combined similarity scores for each text pair.
        """
        if not text_pairs:
            return []

        text1_list = [pair[0] for pair in text_pairs]
        text2_list = [pair[1] for pair in text_pairs]

        # Encode both sets of texts
        embs1 = self.encode(
            text1_list,
            dimension,
            max_length,
            batch_size,
            return_dense=True,
            return_sparse=True,
            use_ner=use_ner,
        )
        embs2 = self.encode(
            text2_list,
            dimension,
            max_length,
            batch_size,
            return_dense=True,
            return_sparse=True,
            use_ner=use_ner,
        )

        # Compute dense scores
        dense_scores = self.compute_dense_scores(embs1["dense_embeddings"], embs2["dense_embeddings"])

        # Compute sparse scores
        sparse_scores = self.compute_sparse_scores(embs1["token_weights"], embs2["token_weights"])

        # Combine scores with respective weights
        combined_scores = dense_scores * dense_weight + sparse_scores * sparse_weight

        return combined_scores.tolist()


# Example Usage
if __name__ == "__main__":
    from .models import (
        ModelManager,
    )

    model_manager = ModelManager()
    gte = model_manager.get_sparse_embedder()

    # Example documents in multiple languages
    docs = [
        "Running runs ran",  # English verbs
        "You are the hero",
        "you are the Hero",  # 'Hero' with different casing
        "Apple is looking at buying U.K. startup for $1 billion",
        "La Rivoluzione francese ebbe inizio nel 1789.",  # Italian sentence
        "Die schnelle braune Füchsin springt über den faulen Hund.",  # German sentence
        "La corsa veloce del cane.",  # Italian sentence
    ]
    print("docs", docs)

    # Encode the documents
    embs = gte.encode(docs, return_dense=True, return_sparse=True, use_ner=True)
    # print("dense vecs", embs["dense_embeddings"])
    # print("sparse vecs", embs["token_weights"])
    for i, doc in enumerate(docs):
        print(f"Document {i}: {doc}")
        print(
            sorted(embs["token_weights"][i].items(), key=lambda x: x[1], reverse=True),
        )

    # Example documents in multiple languages
    docs = [
        "Running runs ran",  # English verbs
        "You are the hero",
        "you are the Hero",  # 'Hero' with different casing
        "Apple is looking at buying U.K. startup for $1 billion",
        "La Rivoluzione francese ebbe inizio nel 1789.",  # Italian sentence
        "Die schnelle braune Füchsin springt über den faulen Hund.",  # German sentence
        "La corsa veloce del cane.",  # Italian sentence
    ]
    print("docs", docs)

    # Encode the documents without NER grouping
    embs = gte.encode(docs, return_dense=True, return_sparse=True, use_ner=False)
    # print("dense vecs", embs["dense_embeddings"])
    # print("sparse vecs", embs["token_weights"])
    for i, doc in enumerate(docs):
        print(f"Document {i}: {doc}")
        print(
            sorted(embs["token_weights"][i].items(), key=lambda x: x[1], reverse=True),
        )

    # Compute scores between pairs of documents
    text_pairs = [
        ("Black龙江离俄罗斯很近", "black龙江离俄罗斯很近"),
        ("Running runs ran", "running runs ran"),
        ("You are the Hero", "you are the Hero"),
        (
            "Apple is looking at buying U.K. startup for $1 billion",
            "Apple is buying U.K. startup.",
        ),
        ("La Rivoluzione francese ebbe inizio nel 1789.", "La corsa veloce del cane."),
    ]
    scores = gte.compute_scores(text_pairs, dense_weight=1.0, sparse_weight=0.1, use_ner=True)
    print("Scores:", scores)
