from typing import List, Optional

from loguru import logger
from wn import Synset

from app.models import ModelManager

from .embeddings import (
    extract_word_embedding,
    generate_sense_embeddings,
    generate_sense_embeddings_nb,
    get_embeddings,
    get_nb_word_embedding,
    get_numberbatch_sentence_embedding,
)
from .language import (
    get_target_languages,
)
from .preprocessing.pos_tagging import (
    filter_synsets_by_pos,
)
from .preprocessing.text_cleaning import (
    remove_stop_words,
    strip_punctuation,
)
from .similarity import (
    find_similar_words_across_languages_nb,
    select_best_synset,
)
from .synsets import (
    get_synsets,
)
from .translation import (
    get_translated_words,
)


def lexical_expansion(
    word: str,
    sentence: str,
    model_manager: ModelManager,
    source_lang: str,
    include_definition: bool = True,
    include_examples: bool = False,
    include_lemmas: bool = False,
    include_hypernyms: bool = False,
    include_labels: bool = False,
    weights: Optional[List[float]] = None,
) -> Optional[tuple[Synset | None, dict[str, List[str]], dict[str, List[str]]]]:
    if weights is None:
        weights = [0.25, 0.25, 0.25, 0.25]

    target_langs = get_target_languages(source_lang, model_manager)

    cleaned_sentence = remove_stop_words(sentence, source_lang, model_manager)
    cleaned_sentence = strip_punctuation(cleaned_sentence)

    source_sentence_embedding, token_embeddings, tokens = get_embeddings(cleaned_sentence, model_manager)

    source_word_emb = extract_word_embedding(token_embeddings, tokens, word, 15, model_manager)

    source_word_nb_emb = get_nb_word_embedding(word, source_lang, model_manager)

    source_nb_sentence_embedding = get_numberbatch_sentence_embedding(cleaned_sentence, model_manager, source_lang)

    synsets = get_synsets(word, model_manager, lang=source_lang)

    filtered_synsets = filter_synsets_by_pos(
        synsets,
        word,
        sentence,
        model_manager,
        language=source_lang,
    )
    if not filtered_synsets:
        return None, {}, {}

    sense_embeddings_gte = generate_sense_embeddings(
        filtered_synsets,
        source_lang,
        model_manager,
        include_definition=include_definition,
        include_examples=include_examples,
        include_lemmas=include_lemmas,
        include_hypernyms=include_hypernyms,
        include_labels=include_labels,
    )
    sense_embeddings_nb = generate_sense_embeddings_nb(
        filtered_synsets,
        source_lang,
        model_manager,
        include_definition=include_definition,
        include_examples=include_examples,
        include_lemmas=include_lemmas,
        include_hypernyms=include_hypernyms,
        include_labels=include_labels,
    )

    best_synset = select_best_synset(
        source_sentence_embedding,
        source_word_emb,
        sense_embeddings_gte,
        sense_embeddings_nb,
        source_nb_sentence_embedding,
        source_word_nb_emb,
        filtered_synsets,
        weights=weights,
    )
    if best_synset is None:
        logger.warning(f"No suitable synset found for word '{word}' in sentence.")
        return None, {}, {}

    translations = {}
    for target_lang in [source_lang, *target_langs]:
        translations[target_lang] = get_translated_words(best_synset, target_lang, model_manager)

    similar_words_nb = find_similar_words_across_languages_nb(
        translations,
        model_manager,
        top_k_per_language=3,
        aggregation_method="average",
        lang_codes=[source_lang, *target_langs],
    )

    return best_synset, translations, similar_words_nb
