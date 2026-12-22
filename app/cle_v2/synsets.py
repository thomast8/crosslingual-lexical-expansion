import wn

from app.models import ModelManager

from .preprocessing.text_cleaning import (
    remove_stop_words,
    strip_punctuation,
)


def get_synsets(word, model_manager: ModelManager, lang="eng", pos=None):
    lexicons = model_manager.get_wordnet_lexicons()

    synsets = wn.synsets(word, lang=lang, lexicon=lexicons.get(lang, None), pos=pos)

    return synsets


def build_sense_text(
    synset,
    lang: str,
    model_manager: ModelManager,
    include_definition: bool = True,
    include_examples: bool = False,
    include_lemmas: bool = False,
    include_hypernyms: bool = False,
    include_labels: bool = True,
) -> str:
    def append_part(condition, content, label):
        if condition and content:
            part = f"{label}: {content}" if include_labels else content
            sense_text_parts.append(part)

    sense_text_parts = []

    # Handle Definition
    if include_definition:
        definition = synset.definition()
        append_part(definition, definition, "Definition")

    # Handle Examples
    if include_examples:
        examples = synset.examples()
        examples_text = " ".join(examples) if examples else ""
        append_part(examples_text, examples_text, "Examples")

    # Handle Lemmas
    if include_lemmas:
        lemmas = synset.lemmas()
        lemma_names = ", ".join(set(lemma for lemma in lemmas)) if lemmas else ""
        append_part(lemma_names, lemma_names, "Lemmas")

    # Handle Hypernyms
    if include_hypernyms:
        hypernyms = synset.hypernyms()
        hypernym_names = (
            "; ".join(", ".join(lemma for lemma in hypernym.lemmas()) for hypernym in hypernyms if hypernym.lemmas())
            if hypernyms
            else ""
        )
        append_part(hypernym_names, hypernym_names, "Hypernyms")

    # Combine all parts
    sense_text = " ".join(sense_text_parts).strip()
    sense_text = remove_stop_words(sense_text, lang, model_manager)
    sense_text = strip_punctuation(sense_text)

    return sense_text
