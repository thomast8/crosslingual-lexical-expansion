# models.py

import threading
from typing import ClassVar, Dict, List, Optional, Set

import fasttext
import h5py
import nltk
import numpy as np
import spacy
import torch
import wn
from loguru import logger
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    is_torch_npu_available,
)

from app.GTE.GTE import GTESparseEmbedder
from app.utils.suppress_stderr import suppress_stderr_fd

NumberbatchModel = Dict[str, Dict[str, torch.Tensor]]


class ModelManager:
    _instance = None
    _lock = threading.Lock()

    SUPPORTED_LANGUAGES: ClassVar = {
        "en": {"spacy": "en_core_web_sm", "wn": "omw-en"},
        "it": {"spacy": "it_core_news_sm", "wn": "omw-it"},
        "fr": {"spacy": "fr_core_news_sm", "wn": "omw-fr"},
        "de": {"spacy": "de_core_news_sm", "wn": "odenet"},
    }

    def __new__(
        cls,
        model_name: str = "Alibaba-NLP/gte-multilingual-base",
        use_fp16: bool = True,
        device: Optional[str] = None,
        fasttext_model_path: str = "lid.176.bin",
        numberbatch_path: str = "numberbatch.h5",
    ):
        logger.debug("Attempting to create a new instance of ModelManager.")
        if cls._instance is None:
            logger.debug("No existing instance found. Acquiring lock to create a new instance.")
            with cls._lock:
                if cls._instance is None:
                    logger.debug("Creating a new instance of ModelManager.")
                    cls._instance = super(ModelManager, cls).__new__(cls)
                else:
                    logger.debug("Instance already created by another thread.")
        else:
            logger.debug("Using existing instance of ModelManager.")
        return cls._instance

    def __init__(
        self,
        model_name: str = "Alibaba-NLP/gte-multilingual-base",
        use_fp16: bool = True,
        device: Optional[str] = None,
        fasttext_model_path: str = "lid.176.bin",
        numberbatch_path: str = "numberbatch.h5",
    ):
        logger.info("Initializing ModelManager with extended resources.")
        logger.debug("Initializing ModelManager class.")
        # Check if already initialized
        if getattr(self, "_initialized", False):
            logger.debug("ModelManager is already initialized. Skipping re-initialization.")
            return

        self.use_fp16 = use_fp16
        logger.debug(f"use_fp16 set to: {self.use_fp16}")
        self.device = self.determine_device(device)
        logger.debug(f"Device determined as: {self.device}")

        self.load_transformer_model(model_name, self.device)
        self.load_all_spacy_models()
        self.initialize_nltk()
        self.initialize_wordnet_lexicons()
        self.load_sparse_embedder()
        self.load_fasttext_language_identification_model(fasttext_model_path)
        self.load_numberbatch_embeddings(numberbatch_path)
        self.preload_stop_words()  # New method to preload stop words

        self._initialized = True  # Set the flag to prevent re-initialization
        logger.debug("ModelManager initialization complete.")

    def determine_device(self, device: Optional[str]) -> torch.device:
        """Determine the device to use."""
        logger.debug(f"Determining device with user-specified device: {device}")
        if device:
            if device not in ["cpu", "cuda", "npu", "mps"]:
                logger.error(f"Invalid device specified: {device}")
                raise ValueError("Invalid device specified.")
            chosen_device = torch.device(device)
            logger.debug(f"Using user-specified device: {chosen_device}")
            return chosen_device
        if torch.cuda.is_available():
            logger.debug("CUDA device available. Using CUDA.")
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            logger.debug("MPS device available. Using MPS.")
            return torch.device("mps")
        elif is_torch_npu_available():
            logger.debug("NPU device available. Using NPU.")
            return torch.device("npu")
        else:
            logger.debug("No GPU device available. Using CPU.")
            return torch.device("cpu")

    @staticmethod
    def initialize_nltk() -> None:
        logger.debug("Initializing NLTK resources.")
        nltk.download("punkt", quiet=True)
        logger.debug("Downloaded NLTK 'punkt' tokenizer.")
        nltk.download("averaged_perceptron_tagger", quiet=True)
        logger.debug("Downloaded NLTK 'averaged_perceptron_tagger'.")
        nltk.download("stopwords", quiet=True)  # Ensure stopwords are downloaded
        logger.debug("Downloaded NLTK 'stopwords'.")

    @staticmethod
    def initialize_wordnet_lexicons() -> None:
        logger.debug("Initializing WordNet resources.")
        with suppress_stderr_fd():
            for lang_code, model_info in ModelManager.SUPPORTED_LANGUAGES.items():
                logger.debug(f"Loading WordNet model '{model_info['wn']}' " f"for language '{lang_code}'.")
                wn.download(model_info["wn"])
            logger.debug("Downloading additional WordNet model 'cili'.")
            wn.download("cili")
        logger.debug("WordNet initialization complete.")

    def load_all_spacy_models(self):
        """Load all supported spaCy language models."""
        logger.debug("Initializing spaCy models.")
        nlp_models = {}
        for lang_code, model_info in self.SUPPORTED_LANGUAGES.items():
            try:
                logger.debug(f"Attempting to load spaCy model '{model_info['spacy']}' " f"for language '{lang_code}'.")
                nlp_models[lang_code] = spacy.load(model_info["spacy"])
                logger.debug(f"Loaded spaCy model '{model_info['spacy']}' " f"for language '{lang_code}'.")
            except OSError:
                logger.warning(
                    f"spaCy model '{model_info['spacy']}' not found "
                    f"for language '{lang_code}'. "
                    f"Attempting to download."
                )
                logger.debug(f"Downloading spaCy model '{model_info['spacy']}' " f"for language '{lang_code}'...")
                spacy.cli.download(model_info["spacy"])
                nlp_models[lang_code] = spacy.load(model_info["spacy"])
                logger.info(
                    f"Downloaded and loaded spaCy model '{model_info['spacy']}' " f"for language '{lang_code}'."
                )
        self.nlp_models = nlp_models
        logger.debug("All spaCy models loaded successfully.")

    def load_transformer_model(self, model_name: str, device: torch.device):
        """Load tokenizer and transformer model for token classification."""
        logger.debug(f"Loading '{model_name}' tokenizer.")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        logger.debug(f"Tokenizer '{model_name}' loaded successfully.")

        logger.debug(f"Loading '{model_name}' for token classification.")
        model = AutoModelForTokenClassification.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16 if self.use_fp16 else torch.float32,
        ).to(device)  # Move model to device
        logger.debug(f"'{model_name}' loaded and moved to device '{device}'.")

        # Disable sparse gradients in embedding layers if using MPS
        if device.type == "mps":
            logger.debug("MPS device detected. Disabling sparse gradients for embedding layers.")
            for name, module in model.named_modules():
                if isinstance(module, torch.nn.Embedding):
                    module.sparse = False
                    logger.debug(f"Set sparse=False for embedding layer: {name}")

        self.tokenizer, self.embedder_model = tokenizer, model
        logger.debug("Transformer model and tokenizer loaded successfully.")

    def load_sparse_embedder(self):
        logger.debug("Loading GTESparseEmbedder.")
        self.embedder = GTESparseEmbedder(
            self.embedder_model,
            self.tokenizer,
            self.nlp_models,
            normalized=True,
            device=self.device,
            use_fp16=self.use_fp16,
        )
        logger.debug("GTESparseEmbedder loaded successfully.")

    def load_fasttext_language_identification_model(self, fasttext_model_path: str):
        """Load the fastText model for POS tagging.

        Args:
            fasttext_model_path (str): Path to the fastText POS model binary.
        """
        logger.debug(f"Loading fastText POS tagger from '{fasttext_model_path}'.")
        try:
            self.fasttext_language_identification_model = fasttext.load_model(fasttext_model_path)
            logger.debug("fastText POS tagger loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load fastText POS tagger: {e}")
            raise

    def load_numberbatch_embeddings(self, numberbatch_path: str):
        logger.debug(f"Loading Numberbatch embeddings from '{numberbatch_path}'.")
        try:
            with h5py.File(numberbatch_path, "r") as h5f:
                numberbatch_tensors = {}
                numberbatch_tokens = {}
                numberbatch_token2idx = {}
                for lang in h5f:
                    logger.debug(f"Processing language '{lang}'.")
                    # Load tokens and embeddings
                    tokens = [token.decode("utf-8") for token in h5f[lang]["words"][:]]
                    embeddings_np = h5f[lang]["vectors"][:].astype(np.float32)
                    embeddings_tensor = torch.from_numpy(embeddings_np).to(
                        self.device
                    )  # Shape: (num_tokens, embedding_dim)

                    numberbatch_tensors[lang] = embeddings_tensor
                    numberbatch_tokens[lang] = tokens
                    numberbatch_token2idx[lang] = {token: idx for idx, token in enumerate(tokens)}

                    logger.debug(f"Loaded {len(tokens)} tokens for language '{lang}'.")

                # Assign to instance variables
                self.numberbatch_tensors = numberbatch_tensors  # Dict[str, torch.Tensor]
                self.numberbatch_tokens = numberbatch_tokens  # Dict[str, List[str]]
                self.numberbatch_token2idx = numberbatch_token2idx  # Dict[str, Dict[str, int]]

            logger.debug("Numberbatch embeddings loaded and organized into tensors successfully.")
        except Exception as e:
            logger.error(f"Failed to load Numberbatch embeddings: {e}")
            raise

    def get_numberbatch_tensors(self) -> Dict[str, torch.Tensor]:
        """Retrieve the preloaded Numberbatch embedding tensors per language."""
        logger.debug("Retrieving Numberbatch embedding tensors.")
        return self.numberbatch_tensors

    def get_numberbatch_tokens(self) -> Dict[str, List[str]]:
        """Retrieve the list of tokens per language."""
        logger.debug("Retrieving Numberbatch tokens.")
        return self.numberbatch_tokens

    def get_numberbatch_token2idx(self) -> Dict[str, Dict[str, int]]:
        """Retrieve the token-to-index mappings per language."""
        logger.debug("Retrieving Numberbatch token-to-index mappings.")
        return self.numberbatch_token2idx

    def get_fasttext_language_identification_model(self) -> fasttext.FastText._FastText:
        """Retrieve the fastText POS tagger."""
        logger.debug("Retrieving fastText POS tagger instance.")
        if not hasattr(self, "fasttext_language_identification_model"):
            logger.error("fastText POS tagger not initialized.")
            raise AttributeError("fastText POS tagger not initialized.")
        return self.fasttext_language_identification_model

    def get_transformer_model(self) -> PreTrainedModel:
        logger.debug("Retrieving transformer model.")
        return self.embedder_model

    def get_tokenizer(self) -> PreTrainedTokenizer:
        logger.debug("Retrieving tokenizer.")
        return self.tokenizer

    def get_spacy_model(self, lang_code: str) -> spacy.language.Language:
        """Retrieve the spaCy model for a given language code."""
        logger.debug(f"Retrieving spaCy model for language code '{lang_code}'.")
        if lang_code not in self.nlp_models:
            logger.error(f"Unsupported language code: {lang_code}")
            raise ValueError(f"Unsupported language code: {lang_code}")
        logger.debug(f"Retrieved spaCy model for language code '{lang_code}'.")
        return self.nlp_models[lang_code]

    def get_spacy_pipelines(self) -> Dict[str, spacy.language.Language]:
        logger.debug("Retrieving all spaCy pipelines.")
        return self.nlp_models

    def get_sparse_embedder(self) -> GTESparseEmbedder:
        logger.debug("Retrieving GTESparseEmbedder instance.")
        return self.embedder

    def get_wordnet_lexicons(self) -> Dict[str, str]:
        logger.debug("Retrieving WordNet lexicons.")
        return {lang: info["wn"] for lang, info in self.SUPPORTED_LANGUAGES.items()}

    def get_device(self) -> torch.device:
        logger.debug("Retrieving device.")
        return self.device

    @staticmethod
    def get_supported_languages() -> list[str]:
        logger.debug("Retrieving list of supported languages.")
        return list(ModelManager.SUPPORTED_LANGUAGES.keys())

    @staticmethod
    def validate_languages(langs: list) -> bool:
        logger.debug(f"Validating languages: {langs}")
        supported_langs = ModelManager.SUPPORTED_LANGUAGES.keys()
        is_valid = all(lang in supported_langs for lang in langs)
        if is_valid:
            logger.debug("All provided languages are supported.")
        else:
            unsupported = [lang for lang in langs if lang not in supported_langs]
            logger.warning(f"Unsupported languages detected: {unsupported}")
        return is_valid

    def preload_stop_words(self) -> None:
        """Preload stop words for all supported languages."""
        logger.debug("Preloading stop words for supported languages.")
        self._stop_words: Dict[str, Set[str]] = {}
        lang_dict = {"en": "english", "it": "italian", "fr": "french", "de": "german"}

        for lang_code in self.get_supported_languages():
            nltk_lang = lang_dict.get(lang_code)
            if not nltk_lang:
                logger.warning(f"No NLTK language mapping found for '{lang_code}'. " f"Skipping stop words.")
                self._stop_words[lang_code] = set()
                continue
            try:
                stop_words = set(nltk.corpus.stopwords.words(nltk_lang))
                self._stop_words[lang_code] = stop_words
                logger.debug(f"Loaded {len(stop_words)} stop words for language '{lang_code}'.")
            except LookupError:
                logger.error(
                    f"Stop words not found for language '{lang_code}'. " f"Ensure NLTK stopwords are downloaded."
                )
                self._stop_words[lang_code] = set()

    def get_stop_words(self, lang: str) -> Set[str]:
        logger.debug(f"Retrieving stop words for language '{lang}'.")
        if lang not in self._stop_words:
            logger.warning(f"Stop words for language '{lang}' are not preloaded.")
            return set()
        return self._stop_words[lang]
