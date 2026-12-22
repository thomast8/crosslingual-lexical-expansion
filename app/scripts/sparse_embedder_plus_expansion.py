import json
from pathlib import Path

from app.cle.expander import (
    crosslingual_lexical_expansion,
)
from app.cle.models import (
    ModelManager,
)
from app.cle.utils import (
    read_sentences,
)
from app.utils.loggingcodetimer import LoggingCodeTimer
from app.utils.loguru_setup import loguru_set_level
from app.utils.query_PGPT_language_detection import (
    detect_language,
)

# Specify the input file
input_file = "../../res/inputs/expansion_input_short.txt"

# Set the logging level ("SILENT", "DOCS", "INFO", "DEBUG", "TECH_DEBUG")
log_level = "INFO"
logger = loguru_set_level(log_level)

logger.info(f"Input file: '{input_file}'")

# Initialize the ModelManager
with LoggingCodeTimer("Model Initialization"):
    logger.debug("Initializing ModelManager instance.")
    model_manager = ModelManager()
    logger.debug("ModelManager initialized successfully.")

# Retrieve the sparse embedder from the ModelManager
logger.debug("Retrieving sparse embedder from ModelManager.")
sparse_embedder = model_manager.get_sparse_embedder()
logger.debug("Sparse embedder retrieved successfully.")

# Read sentences from the input file
documents = read_sentences(input_file)

# Initialize a list to hold the processed document data
expanded_words_documents = []

# Process each document
for idx, document in enumerate(documents, start=1):
    logger.log("DOCS", f"Processing Document {idx}/{len(documents)}: '{document}'")

    # Initialize a dictionary to store data for the current document
    document_data = {
        "document": document,
        "language": None,
        "sparse_embeddings": {},
        "expanded_words": {},
    }

    # Detect the language of the document
    with LoggingCodeTimer("Detecting Language"):
        logger.debug("Starting language detection.")
        language_detection_result = detect_language(document)
        source_lang = language_detection_result.lang_code
        document_data["language"] = source_lang  # Store detected language
        logger.info(f"Detected language: '{source_lang}'")

    # Encode the sentence
    with LoggingCodeTimer("Encoding Sentences"):
        logger.debug("Starting sentence encoding using sparse embedder.")
        embs = sparse_embedder.encode(
            document,
            return_dense=False,
            return_sparse=True,
            use_ner=True,
            lang_codes=source_lang,
        )
        logger.debug("Sentence encoding completed.")
        logger.debug(f"Embedding keys available: {list(embs.keys())}")

    # Filter out sparse embeddings with weights less than 1
    logger.debug("Selecting sparse embeddings with weight >= 1.")
    thresholded_sparse_embs, sparsity_percentage = sparse_embedder.threshold_embeddings(embs["token_weights"][0], 1)
    document_data["sparse_embeddings"] = thresholded_sparse_embs  # Store sparse embeddings
    logger.info(f"Sparse embeddings: {thresholded_sparse_embs}")
    logger.info(f"Sparsity: {sparsity_percentage:.2f}%")

    # Perform crosslingual lexical expansion
    with LoggingCodeTimer("Crosslingual Lexical Expansion"):
        logger.debug("Starting crosslingual lexical expansion.")
        expanded_words = crosslingual_lexical_expansion(
            source_sentence=document,
            words_of_interest=list(thresholded_sparse_embs.keys()),
            source_lang=source_lang,
            model_manager=model_manager,
        )
        document_data["expanded_words"] = expanded_words  # Store expanded words
        logger.info(f"Expanded words for Document {idx}: {expanded_words}")

    # Append the document data to the list
    expanded_words_documents.append(document_data)

    logger.debug(f"Completed processing Document {idx}")

# Log all expanded words for verification
logger.info(f"All expanded words {expanded_words_documents}")

logger.debug("Processing completed.")

# Define the output file name
output_file = f"../../res/results/expansion/{Path(input_file).stem}_expanded.json"

# Save the processed data to the output JSON file
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(expanded_words_documents, f, indent=4, ensure_ascii=False)

logger.info(f"Results saved to '{output_file}'")
