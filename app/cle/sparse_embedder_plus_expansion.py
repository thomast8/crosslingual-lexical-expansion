from app.cle.expander import (
    crosslingual_lexical_expansion,
)
from app.models import (
    ModelManager,
)
from app.utils.loggingcodetimer import LoggingCodeTimer
from app.utils.loguru_setup import loguru_set_level
from app.utils.query_PGPT_language_detection import (
    detect_language,
)


def sparse_embedder_plus_expansion(
    input: str,
    sparse_threshold: float = 1,
    model_manager: ModelManager = None,
    log_level: str = "DOCS",
):
    logger = loguru_set_level(log_level)

    logger.info(f"Input file: '{input}'")

    if model_manager is not None:
        logger.debug("ModelManager instance provided.")
    else:
        # Initialize the ModelManager
        with LoggingCodeTimer("Model Initialization"):
            logger.debug("Initializing ModelManager instance.")
            model_manager = ModelManager()
            logger.debug("ModelManager initialized successfully.")

    # Retrieve the sparse embedder from the ModelManager
    logger.debug("Retrieving sparse embedder from ModelManager.")
    sparse_embedder = model_manager.get_sparse_embedder()
    logger.debug("Sparse embedder retrieved successfully.")

    # Detect the language of the document
    with LoggingCodeTimer("Detecting Language"):
        logger.debug("Starting language detection.")
        language_detection_result = detect_language(input)
        source_lang = language_detection_result.lang_code
        logger.info(f"Detected language: '{source_lang}'")

    # Encode the sentence
    with LoggingCodeTimer("Encoding Sentences"):
        logger.debug("Starting sentence encoding using sparse embedder.")
        embs = sparse_embedder.encode(
            input,
            return_dense=False,
            return_sparse=True,
            use_ner=True,
            lang_codes=source_lang,
        )
        logger.debug("Sentence encoding completed.")
        logger.debug(f"Embedding keys available: {list(embs.keys())}")

    # Filter out sparse embeddings with weights less than 1
    logger.debug(f"Selecting sparse embeddings with weight >= {sparse_threshold}.")

    thresholded_sparse_embs, sparsity_percentage = sparse_embedder.threshold_embeddings(
        embs["token_weights"][0], sparse_threshold
    )
    logger.info(f"Sparse embeddings: {thresholded_sparse_embs}")
    logger.info(f"Sparsity: {sparsity_percentage:.2f}%")

    # Perform crosslingual lexical expansion
    with LoggingCodeTimer("Crosslingual Lexical Expansion"):
        logger.debug("Starting crosslingual lexical expansion.")
        expanded_words = crosslingual_lexical_expansion(
            source_sentence=input,
            words_of_interest=list(thresholded_sparse_embs.keys()),
            source_lang=source_lang,
            model_manager=model_manager,
            return_flattened=True,
        )
        logger.info(f"Expanded words: {expanded_words}")

    logger.debug("Processing completed.")

    return expanded_words
