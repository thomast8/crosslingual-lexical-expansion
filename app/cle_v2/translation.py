from typing import List

from wn import Synset

from app.models import ModelManager


def get_translated_words(synset: Synset, target_lang: str, model_manager: ModelManager) -> List[str]:
    wordnet_lexicons = model_manager.get_wordnet_lexicons()

    translated_synset = synset.translate(lang=target_lang, lexicon=wordnet_lexicons[target_lang])
    target_lemmas = []
    for ts in translated_synset:
        target_lemmas.extend(ts.lemmas())

    # "GAP!" is a WordNet placeholder for missing translations
    target_translations = remove_duplicate_translations([lemma for lemma in target_lemmas if lemma != "GAP!"])
    target_translations = [lemma.lower() for lemma in target_translations]

    return target_translations


def get_translated_words_with_hypernyms(synset: Synset, target_lang: str, model_manager: ModelManager) -> List[str]:
    wordnet_lexicons = model_manager.get_wordnet_lexicons()
    translated_lemmas = []

    translated_synsets = synset.translate(lang=target_lang, lexicon=wordnet_lexicons.get(target_lang, None))

    for ts in translated_synsets:
        translated_lemmas.extend(ts.lemmas())

    hypernyms = synset.hypernyms()

    for hypernym in hypernyms:
        translated_hypernyms = hypernym.translate(lang=target_lang, lexicon=wordnet_lexicons.get(target_lang, None))
        for th in translated_hypernyms:
            translated_lemmas.extend(th.lemmas())

    # "GAP!" is a WordNet placeholder for missing translations
    target_translations = remove_duplicate_translations([lemma for lemma in translated_lemmas if lemma != "GAP!"])

    return target_translations


def remove_duplicate_translations(translations: List[str]) -> List[str]:
    seen = set()
    unique_translations: List[str] = []
    for translation in translations:
        if translation not in seen:
            seen.add(translation)
            unique_translations.append(translation)

    return unique_translations
