import re
import string
import typing
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import spacy
import torch
from loguru import logger
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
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
        model: Optional[PreTrainedModel] = None,
        tokenizer: Optional[PreTrainedTokenizer] = None,
        spacy_pipelines: Optional[Dict[str, spacy.language.Language]] = None,
        device: Optional[torch.device] = None,
        normalized: bool = True,
        use_fp16: bool = True,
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
            use_fp16 (bool, default=True): Whether to use FP16 precision for model
            inference.

        Raises:
            Exception: If spaCy models fail to load for specified languages.
        """
        super().__init__()

        self.use_fp16 = use_fp16
        model_name = "Alibaba-NLP/gte-multilingual-base"
        if model is None:
            self.model = AutoModelForTokenClassification.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.use_fp16 else torch.float32,
            )
        else:
            self.model = model
        if tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        else:
            self.tokenizer = tokenizer
        self.vocab_size = self.model.config.vocab_size

        self.normalized = normalized
        self.spacy_pipelines = spacy_pipelines
        self.device = device

    def encode(
        self,
        texts: Optional[List[str] | str] = None,
        dimension: Optional[int] = None,
        max_length: int = 8192,
        batch_size: int = 16,
        return_dense: bool = True,
        return_sparse: bool = True,
        use_ner: bool = False,
        lang_codes: Optional[List[str] | str] = None,
    ) -> Dict[str, typing.Union[torch.Tensor, List[Dict[str, float]]]]:
        """Encode a list of texts into dense embeddings and/or sparse token weights.

        Processes texts in batches, calling the internal _encode_batch() method for each
        batch, and aggregates the results.

        Args:
            texts (Optional[List[str]] | str):
                A list of input strings to encode or a single string.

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

            lang_codes (Optional[List[str]] | str):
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

        texts = self._ensure_list(texts)
        lang_codes = self._prepare_lang_codes(lang_codes, len(texts))
        self._validate_inputs(texts, use_ner, lang_codes)

        all_dense_vecs, all_token_weights = self._process_batches(
            texts,
            dimension,
            max_length,
            batch_size,
            return_dense,
            return_sparse,
            use_ner,
            lang_codes,
        )

        return self._aggregate_results(all_dense_vecs, all_token_weights, return_dense, return_sparse)

    def _ensure_list(self, texts: Optional[List[str] | str]) -> List[str]:
        """Ensure that texts is a list.

        Args:
            texts (Optional[List[str]] | str): Input texts.

        Returns:
            List[str]: List of texts.
        """
        return [texts] if isinstance(texts, str) else texts

    def _validate_inputs(
        self,
        texts: List[str],
        use_ner: bool,
        lang_codes: Optional[List[str]],
    ) -> None:
        """Validate inputs for the encode method.

        Args:
            texts (List[str]): List of input texts.
            use_ner (bool): Whether NER is used.
            lang_codes (Optional[List[str]]): Language codes.

        Raises:
            ValueError: If validations fail.
        """
        if use_ner:
            if lang_codes is None:
                raise ValueError("Language codes are required for Named Entity Recognition (NER).")
            if self.spacy_pipelines is None:
                raise ValueError("spaCy pipelines are required for Named Entity Recognition.")
        if lang_codes is not None and len(lang_codes) != len(texts):
            raise ValueError("Number of language codes must match the number of input texts.")

    def _prepare_lang_codes(self, lang_codes: Optional[List[str] | str], num_texts: int) -> Optional[List[str]]:
        """Prepare language codes for processing.

        Args:
            lang_codes (Optional[List[str]] | str): Language codes input.
            num_texts (int): Number of texts.

        Returns:
            Optional[List[str]]: Processed list of language codes.
        """
        if isinstance(lang_codes, str):
            lang_codes = [lang_codes] * num_texts
        return lang_codes

    def _process_batches(
        self,
        texts: List[str],
        dimension: Optional[int],
        max_length: int,
        batch_size: int,
        return_dense: bool,
        return_sparse: bool,
        use_ner: bool,
        lang_codes: Optional[List[str]],
    ) -> Tuple[List[torch.Tensor], List[Dict[str, float]]]:
        """Process texts in batches and collect embeddings and token weights.

        Args:
            texts (List[str]): List of input texts.
            dimension (Optional[int]): Dimension of embeddings.
            max_length (int): Maximum token length.
            batch_size (int): Batch size.
            return_dense (bool): Whether to return dense embeddings.
            return_sparse (bool): Whether to return sparse token weights.
            use_ner (bool): Whether to use NER.
            lang_codes (Optional[List[str]]): Language codes.

        Returns:
            Tuple[List[torch.Tensor], List[Dict[str, float]]]: Collected dense embeddings
            and token weights.
        """
        all_dense_vecs = []
        all_token_weights = []

        for batch in self._get_batches(texts, batch_size):
            results = self._encode_batch(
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

        return all_dense_vecs, all_token_weights

    def _get_batches(self, texts: List[str], batch_size: int) -> List[List[str]]:
        """Yield successive batches from texts.

        Args:
            texts (List[str]): List of input texts.
            batch_size (int): Size of each batch.

        Yields:
            List[str]: A batch of texts.
        """
        for i in range(0, len(texts), batch_size):
            yield texts[i : i + batch_size]

    def _encode_batch(
        self,
        batch: List[str],
        dimension: Optional[int],
        max_length: int,
        return_dense: bool,
        return_sparse: bool,
        use_ner: bool,
        lang_codes: Optional[List[str]],
    ) -> Dict[str, torch.Tensor]:
        """Encode a single batch of texts.

        Args:
            batch (List[str]): Batch of texts.
            dimension (Optional[int]): Dimension of embeddings.
            max_length (int): Maximum token length.
            return_dense (bool): Whether to return dense embeddings.
            return_sparse (bool): Whether to return sparse token weights.
            use_ner (bool): Whether to use NER.
            lang_codes (Optional[List[str]]): Language codes.

        Returns:
            Dict[str, torch.Tensor]: Encoded results.
        """
        return self._encode(
            texts=batch,
            dimension=dimension,
            max_length=max_length,
            return_dense=return_dense,
            return_sparse=return_sparse,
            use_ner=use_ner,
            lang_codes=lang_codes,
        )

    def _aggregate_results(
        self,
        all_dense_vecs: List[torch.Tensor],
        all_token_weights: List[Dict[str, float]],
        return_dense: bool,
        return_sparse: bool,
    ) -> Dict[str, typing.Union[torch.Tensor, List[Dict[str, float]]]]:
        """Aggregate dense vectors and token weights into the final output.

        Args:
            all_dense_vecs (List[torch.Tensor]): List of dense embeddings.
            all_token_weights (List[Dict[str, float]]): List of token weights.
            return_dense (bool): Whether to include dense embeddings.
            return_sparse (bool): Whether to include token weights.

        Returns:
            Dict[str, Union[torch.Tensor, List[Dict[str, float]]]]: Final output.
        """
        output = {}
        if return_dense and all_dense_vecs:
            output["dense_embeddings"] = torch.cat(all_dense_vecs, dim=0)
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
                Whether to maintain NER grouping during aggregation.

            lang_codes (Optional[List[str]]):
                Language codes for each input text.

        Returns:
            Dict[str, torch.Tensor]:
                A dictionary containing:
                    - "dense_embeddings": Tensor of dense embeddings.
                    - "token_weights": List of dicts mapping words/entities to weights.
        """
        if not texts:
            return {}

        dimension = dimension or self.model.config.hidden_size

        encoding = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=max_length,
            return_offsets_mapping=True,
            return_attention_mask=True,
        )

        batch_word_ids, batch_offset_mappings = self._extract_word_ids_and_offsets(encoding, len(texts))

        text_input = {k: v.to(self.device) for k, v in encoding.items() if k != "offset_mapping"}

        model_out = self.model(**text_input, return_dict=True)

        output = {}

        if return_dense:
            dense_vecs = self._get_dense_embeddings(model_out, dimension)
            output["dense_embeddings"] = dense_vecs

        if return_sparse:
            token_weights = torch.relu(model_out.logits).squeeze(-1)
            token_weights_list = self._process_token_weights_batch(
                token_weights,
                encoding,
                texts,
                batch_word_ids,
                batch_offset_mappings,
                use_ner,
                lang_codes,
            )
            output["token_weights"] = token_weights_list

        return output

    def _extract_word_ids_and_offsets(
        self, encoding, num_texts: int
    ) -> Tuple[List[List[Optional[int]]], List[List[Tuple[int, int]]]]:
        """Extract word IDs and offset mappings from tokenizer encoding.

        Args:
            encoding: Tokenizer encoding object.
            num_texts (int): Number of texts.

        Returns:
            Tuple[List[List[Optional[int]]], List[List[Tuple[int, int]]]]:
                word_ids and offset_mappings for each text.
        """
        batch_word_ids = []
        batch_offset_mappings = []
        for i in range(num_texts):
            enc = encoding.encodings[i]
            batch_word_ids.append(enc.word_ids)
            batch_offset_mappings.append(enc.offsets)
        return batch_word_ids, batch_offset_mappings

    def _get_dense_embeddings(self, model_out, dimension: int) -> torch.Tensor:
        """Extract and normalize dense embeddings from model output.

        Args:
            model_out: Model output.
            dimension (int): Dimension of embeddings.

        Returns:
            torch.Tensor: Normalized dense embeddings.
        """
        dense_vecs = model_out.last_hidden_state[:, 0, :dimension]
        if self.normalized:
            dense_vecs = torch.nn.functional.normalize(dense_vecs, dim=-1)
        return dense_vecs

    def _process_token_weights_batch(
        self,
        token_weights: torch.Tensor,
        encoding,
        texts: List[str],
        batch_word_ids: List[List[Optional[int]]],
        batch_offset_mappings: List[List[Tuple[int, int]]],
        use_ner: bool,
        lang_codes: Optional[List[str]],
    ) -> List[Dict[str, float]]:
        """Process token weights for a batch of texts.

        Args:
            token_weights (torch.Tensor): Tensor of token weights.
            encoding: Tokenizer encoding object.
            texts (List[str]): List of input texts.
            batch_word_ids (List[List[Optional[int]]]): Word IDs for each text.
            batch_offset_mappings (List[List[Tuple[int, int]]]): Offset mappings of texts.
            use_ner (bool): Whether to use NER.
            lang_codes (Optional[List[str]]): Language codes.

        Returns:
            List[Dict[str, float]]: List of token weights dictionaries.
        """
        token_weights_list = []
        for i, text in enumerate(texts):
            token_weights_i = token_weights[i]
            input_ids_i = encoding["input_ids"][i]
            word_ids_i = batch_word_ids[i]
            offset_mappings_i = batch_offset_mappings[i]
            lang_code = lang_codes[i] if use_ner else None

            processed_weights = self._process_single_token_weights(
                token_weights_i.detach().cpu().numpy().tolist(),
                input_ids_i.cpu().numpy().tolist(),
                word_ids_i,
                offset_mappings_i,
                text,
                lang_code,
                use_ner,
            )
            token_weights_list.append(processed_weights)
        return token_weights_list

    def _aggregate_results(
        self,
        all_dense_vecs: List[torch.Tensor],
        all_token_weights: List[Dict[str, float]],
        return_dense: bool,
        return_sparse: bool,
    ) -> Dict[str, typing.Union[torch.Tensor, List[Dict[str, float]]]]:
        """Aggregate dense embeddings and token weights into final output.

        Args:
            all_dense_vecs (List[torch.Tensor]): List of dense embeddings.
            all_token_weights (List[Dict[str, float]]): List of token weights.
            return_dense (bool): Whether to include dense embeddings.
            return_sparse (bool): Whether to include token weights.

        Returns:
            Dict[str, Union[torch.Tensor, List[Dict[str, float]]]]: Final output.
        """
        output = {}
        if return_dense and all_dense_vecs:
            output["dense_embeddings"] = torch.cat(all_dense_vecs, dim=0)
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
                Whether to maintain NER grouping during aggregation.

            lang_codes (Optional[List[str]]):
                Language codes for each input text.

        Returns:
            Dict[str, torch.Tensor]:
                A dictionary containing:
                    - "dense_embeddings": Tensor of dense embeddings.
                    - "token_weights": List of dicts mapping words/entities to weights.
        """
        if not texts:
            return {}

        dimension = dimension or self.model.config.hidden_size

        encoding = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=max_length,
            return_offsets_mapping=True,
            return_attention_mask=True,
        )

        batch_word_ids, batch_offset_mappings = self._extract_word_ids_and_offsets(encoding, len(texts))

        text_input = {k: v.to(self.device) for k, v in encoding.items() if k != "offset_mapping"}

        model_out = self.model(**text_input, return_dict=True)

        output = {}

        if return_dense:
            dense_vecs = self._get_dense_embeddings(model_out, dimension)
            output["dense_embeddings"] = dense_vecs

        if return_sparse:
            token_weights = torch.relu(model_out.logits).squeeze(-1)
            token_weights_list = self._process_token_weights_batch(
                token_weights,
                encoding,
                texts,
                batch_word_ids,
                batch_offset_mappings,
                use_ner,
                lang_codes,
            )
            output["token_weights"] = token_weights_list

        return output

    def _extract_word_ids_and_offsets(
        self, encoding, num_texts: int
    ) -> Tuple[List[List[Optional[int]]], List[List[Tuple[int, int]]]]:
        """Extract word IDs and offset mappings from tokenizer encoding.

        Args:
            encoding: Tokenizer encoding object.
            num_texts (int): Number of texts.

        Returns:
            Tuple[List[List[Optional[int]]], List[List[Tuple[int, int]]]]:
                word_ids and offset_mappings for each text.
        """
        batch_word_ids = []
        batch_offset_mappings = []
        for i in range(num_texts):
            enc = encoding.encodings[i]
            batch_word_ids.append(enc.word_ids)
            batch_offset_mappings.append(enc.offsets)
        return batch_word_ids, batch_offset_mappings

    def _get_dense_embeddings(self, model_out, dimension: int) -> torch.Tensor:
        """Extract and normalize dense embeddings from model output.

        Args:
            model_out: Model output.
            dimension (int): Dimension of embeddings.

        Returns:
            torch.Tensor: Normalized dense embeddings.
        """
        dense_vecs = model_out.last_hidden_state[:, 0, :dimension]
        if self.normalized:
            dense_vecs = torch.nn.functional.normalize(dense_vecs, dim=-1)
        return dense_vecs

    def _process_token_weights_batch(
        self,
        token_weights: torch.Tensor,
        encoding,
        texts: List[str],
        batch_word_ids: List[List[Optional[int]]],
        batch_offset_mappings: List[List[Tuple[int, int]]],
        use_ner: bool,
        lang_codes: Optional[List[str]],
    ) -> List[Dict[str, float]]:
        """Process token weights for a batch of texts.

        Args:
            token_weights (torch.Tensor): Tensor of token weights.
            encoding: Tokenizer encoding object.
            texts (List[str]): List of input texts.
            batch_word_ids (List[List[Optional[int]]]): Word IDs for each text.
            batch_offset_mappings (List[List[Tuple[int, int]]]): Offset mappings of texts.
            use_ner (bool): Whether to use NER.
            lang_codes (Optional[List[str]]): Language codes.

        Returns:
            List[Dict[str, float]]: List of token weights dictionaries.
        """
        token_weights_list = []
        for i, text in enumerate(texts):
            token_weights_i = token_weights[i]
            input_ids_i = encoding["input_ids"][i]
            word_ids_i = batch_word_ids[i]
            offset_mappings_i = batch_offset_mappings[i]
            lang_code = lang_codes[i] if use_ner else None

            processed_weights = self._process_single_token_weights(
                token_weights_i.detach().cpu().numpy().tolist(),
                input_ids_i.cpu().numpy().tolist(),
                word_ids_i,
                offset_mappings_i,
                text,
                lang_code,
                use_ner,
            )
            token_weights_list.append(processed_weights)
        return token_weights_list

    def _process_single_token_weights(
        self,
        token_weights: List[float],
        input_ids: List[int],
        word_ids: List[Optional[int]],
        offset_mappings: List[Tuple[int, int]],
        sentence: str,
        lang_code: Optional[str],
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

            lang_code (Optional[str]):
                Detected language code of the sentence.

            use_ner (bool):
                Whether to maintain NER grouping during aggregation.

        Returns:
            Dict[str, float]: Mapping of words/entities to their aggregated weights.
        """
        # TODO lang_code might be none
        raw_words_weights_spans = self._collect_words(
            input_ids, token_weights, word_ids, offset_mappings, sentence, lang_code
        )

        if not raw_words_weights_spans:
            return {}

        if use_ner:
            named_entities = self._get_named_entities(sentence, lang_code)
            entity_spans_with_id = [
                (ent_start, ent_end, ent_id) for ent_id, (ent_start, ent_end) in enumerate(named_entities)
            ]
            entity_indices = self._assign_words_to_entities(raw_words_weights_spans, entity_spans_with_id)
            final_words_weights = self._group_words(raw_words_weights_spans, entity_indices)
        else:
            final_words_weights = [
                (self._strip_punctuation(self._normalize_word(word, False)), weight)
                for word, weight, _ in raw_words_weights_spans
                if self._strip_punctuation(self._normalize_word(word, False))
            ]

        average_weights = self._aggregate_grouped_weights(final_words_weights)

        return average_weights

    def _is_contraction(self, token_text: str, lang_code: Optional[str] = None) -> bool:
        """Determine if a token is a contraction based on language-specific patterns.

        Args:
            token_text (str): The text of the token.
            lang_code (Optional[str]): Language code to apply language-specific patterns.

        Returns:
            bool: True if the token is a contraction or clitic, False otherwise.
        """
        # Define contraction patterns for each language
        contraction_patterns = {
            "it": [
                r"^l'$",
                r"^dell'$",
                r"^all'$",
                r"^nell'$",
                r"^sull'$",
                r"^c'$",
                r"^d'$",
                r"^qu'$",
                r"^t'$",  # Add more as needed
            ],
            "fr": [
                r"^l'$",
                r"^j'$",
                r"^c'$",
                r"^d'$",
                r"^qu'$",
                r"^m'$",
                r"^s'$",
                r"^t'$",  # Add more as needed
            ],
            "en": [
                r"^n't$",
                r"'s$",
                r"'re$",
                r"'ve$",
                r"'ll$",
                r"'d$",
                r"'m$",
                r"'ll$",
                r"^'m$",  # Add more as needed
            ],
            "de": [
                r"^am$",
                r"^im$",
                r"^zum$",
                r"^zur$",
                r"^vom$",
                r"^ans$",
                r"^ins$",
                r"^hast du's?$",
                r"^wie geht's?$",  # Add more as needed
            ],
        }

        # Retrieve patterns based on language
        patterns = []
        if lang_code and lang_code in contraction_patterns:
            patterns = contraction_patterns[lang_code]
        else:
            # Fallback to general patterns if language-specific not provided
            patterns = [
                r"^[A-Za-z]+'$",  # e.g., "I'm", "you're"
                r".+'$",  # Any token ending with an apostrophe
            ]

        # Check against patterns
        for pattern in patterns:
            if re.match(pattern, token_text, re.IGNORECASE):
                return True

        # Additionally, check if token contains an apostrophe indicating contraction
        if "'" in token_text:
            return True

        return False

    def _is_hyphenated_word(self, token_text: str) -> bool:
        """Determine if a token is a hyphenated word.

        Args:
            token_text (str): The text of the token.

        Returns:
            bool: True if the token is hyphenated, False otherwise.
        """
        return "-" in token_text

    def _collect_words(
        self,
        input_ids: List[int],
        token_weights: List[float],
        word_ids: List[Optional[int]],
        offset_mappings: List[Tuple[int, int]],
        sentence: str,
        lang_code: Optional[str],
    ) -> List[Tuple[str, float, Tuple[int, int]]]:
        """Group tokens into words and aggregate their weights and spans.

        Handles contractions and clitics by treating them as separate words.

        Args:
            input_ids (List[int]): List of token IDs.
            token_weights (List[float]): List of weights for each token.
            word_ids (List[Optional[int]]): List mapping tokens to their word IDs.
            offset_mappings (List[Tuple[int, int]]): List of (start_char, end_char)
            for each token.
            sentence (str): The original sentence.
            lang_code (Optional[str]): Language code of the sentence.

        Returns:
            List[Tuple[str, float, Tuple[int, int]]]: List of tuples containing word,
            average weight, and character span.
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

            token_text = self.tokenizer.decode([idx], skip_special_tokens=True)

            # Check for contractions or clitics
            is_contr = self._is_contraction(token_text, lang_code)
            # is_hyphenated = self._is_hyphenated_word(token_text)

            if is_contr:
                # If there are accumulated tokens, finalize the current word
                if current_word_id is not None and current_word_tokens:
                    word = self.tokenizer.decode(current_word_tokens, skip_special_tokens=True)
                    words.append(word)
                    weights.append(sum(current_word_weights) / len(current_word_weights))
                    spans.append((current_start, current_end))
                    current_word_id = None
                    current_word_tokens = []
                    current_word_weights = []
                    current_start = None
                    current_end = None

                # Treat the contraction or hyphenated token as a separate word
                words.append(token_text)
                weights.append(weight)
                spans.append((start, end))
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

    def _get_named_entities(self, sentence: str, lang_code: Optional[str]) -> List[Tuple[int, int]]:
        """Extract named entity spans from a sentence using spaCy.

        Identifies entities based on the detected language.

        Args:
            sentence (str):
                The input sentence.

            lang_code (Optional[str]):
                Language code of the sentence.

        Returns:
            List[Tuple[int, int]]: List of (start_char, end_char) for each entity.
        """
        named_entities = []
        if lang_code and self.spacy_pipelines.get(lang_code):
            nlp = self.spacy_pipelines[lang_code]
            doc = nlp(sentence)
            named_entities = [(ent.start_char, ent.end_char) for ent in doc.ents]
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

        text1_list, text2_list = zip(*text_pairs)

        # Encode both sets of texts
        embs1 = self.encode(
            texts=list(text1_list),
            dimension=dimension,
            max_length=max_length,
            batch_size=batch_size,
            return_dense=True,
            return_sparse=True,
            use_ner=use_ner,
        )
        embs2 = self.encode(
            texts=list(text2_list),
            dimension=dimension,
            max_length=max_length,
            batch_size=batch_size,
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

    @staticmethod
    def threshold_embeddings(embeddings: dict[str, float], threshold: float) -> tuple[dict[str, float], float]:
        """Threshold embeddings by setting values below a threshold to zero.

        Args:
            embeddings (torch.Tensor): Input embeddings.
            threshold (float): Threshold value.

        Returns:
            torch.Tensor: Thresholded embeddings.
        """
        thresholded_embeddings = {
            k: v for k, v in sorted(embeddings.items(), key=lambda x: x[1], reverse=True) if v >= threshold
        }
        sparsity = 100 - len(thresholded_embeddings) / len(embeddings) * 100

        return thresholded_embeddings, sparsity


# Example Usage
if __name__ == "__main__":
    embedder = GTESparseEmbedder()

    # Example documents in multiple languages
    docs = [
        "L'amore è bello.",  # Italian sentence
        "Running runs ran",  # English verbs
        "You are the hero",
        "you are the Hero",  # 'Hero' with different casing
        "Apple is looking at buying U.K. startup for $1 billion",
        "La Rivoluzione francese ebbe inizio nel 1789.",  # Italian sentence
        "Die schnelle braune Füchsin springt über den faulen Hund.",  # German sentence
    ]
    print("docs", docs)

    # Encode the documents without NER grouping
    embs = embedder.encode(
        texts=docs,
        return_dense=True,
        return_sparse=True,
        use_ner=False,
    )
    # print("dense vecs", embs["dense_embeddings"])
    # print("sparse vecs", embs["token_weights"])
    for i, doc in enumerate(docs):
        print(f"Document {i}: {doc}")
        print(
            sorted(embs["token_weights"][i].items(), key=lambda x: x[1], reverse=True),
        )
