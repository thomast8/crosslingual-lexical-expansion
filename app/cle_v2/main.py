from app.models import ModelManager
from app.utils.loguru_setup import loguru_set_level

from .language import (
    detect_and_validate_language,
)
from .lexical_expansion import (
    lexical_expansion,
)


def main():
    logger = loguru_set_level("INFO")

    # Hyperparameters optimised with optimize_nb_embedding.py
    w1 = 0.9045300699288633  # Sentence-GTE
    w2 = 0.807936048896798  # Word-GTE
    w3 = 0.32621420616619495  # Sentence-NB
    w4 = 0.03657000812766622  # Word-NB
    categorical_params = {
        "include_definition": True,
        "include_examples": True,
        "include_lemmas": True,
        "include_hypernyms": True,
        "include_labels": False,
    }
    sparse_threshold = 1.0

    # Input
    sentence_financial_institute = "She will visit the bank to open a new account."
    # sentence_river_bank = "The river bank was covered in mud."
    sentence = sentence_financial_institute

    # Initialize ModelManager once with paths to fastText and Numberbatch
    model_manager = ModelManager(
        model_name="Alibaba-NLP/gte-multilingual-base",
        use_fp16=True,
        device=None,  # Let ModelManager determine the device
        fasttext_model_path="res/models/lid.176.bin",
        numberbatch_path="res/models/numberbatch.h5",
    )

    # Detect and validate language
    source_lang = detect_and_validate_language(sentence, model_manager)
    if source_lang is None:
        logger.info(f"Language validation failed for sentence: '{sentence}'")
        return None

    # Get sparse embeddings
    sparse_embedder = model_manager.get_sparse_embedder()
    embs = sparse_embedder.encode(
        sentence,
        return_dense=False,
        return_sparse=True,
        use_ner=True,  # TODO check if better with or without NER
        lang_codes=source_lang,
    )
    thresholded_sparse_embs, sparsity_percentage = sparse_embedder.threshold_embeddings(
        embs["token_weights"][0], sparse_threshold
    )

    # Perform lexical expansion
    for word in list(thresholded_sparse_embs.keys()):
        logger.info(f"Performing lexical expansion for word '{word}' in sentence: '{sentence}'")

        best_synset, translated_synonyms, fallback_synonyms = lexical_expansion(
            word,
            sentence,
            model_manager,
            source_lang,
            include_definition=categorical_params["include_definition"],
            include_examples=categorical_params["include_examples"],
            include_lemmas=categorical_params["include_lemmas"],
            include_hypernyms=categorical_params["include_hypernyms"],
            include_labels=categorical_params["include_labels"],
            weights=[w1, w2, w3, w4],
        )

        if best_synset:
            logger.info(
                f"'{word}' in '{sentence}': "
                f"\nBest synset: {best_synset.id} ({best_synset.definition()})"
                f"\nTranslated synonyms with GTE: {translated_synonyms}"
                f"\nSimilar words in other Numberbatch: {fallback_synonyms}"
            )
        else:
            logger.warning(f"No suitable synset found for word '{word}' in sentence.")


if __name__ == "__main__":
    main()
