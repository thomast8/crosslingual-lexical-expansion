from typing import Tuple


def read_sentences(file_path):
    """Reads a text file and returns a list of sentences, ignoring category headers.

    Args:
        file_path (str): The path to the text file.

    Returns:
        list: A list of sentences.
    """
    sentences = []
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            for line in file:
                # Strip leading/trailing whitespace
                stripped_line = line.strip()
                # Skip empty lines and lines starting with '#'
                if stripped_line and not stripped_line.startswith("#"):
                    sentences.append(stripped_line)
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
    except IOError:
        print(f"Error: An I/O error occurred while reading '{file_path}'.")

    return sentences


def get_optimised_weighting_factors(
    source_lang: str, target_lang: str = "", return_default: bool = True
) -> Tuple[float, float]:
    """Optimises the weighting factors alpha and beta for the given language pair.

    Based on empirical evaluation of the crosslingual lexical expansion model using
    evaluate_expansion.py.

    Args:
        source_lang (str): The source language code (e.g., 'en', 'fr').
        target_lang (str): The target language code (e.g., 'en', 'fr'). Defaults to "".
        return_default (bool): Return agnostic weights. Defaults to True.

    Returns:
        tuple: A tuple containing the optimised (alpha, beta) values.
    """
    if return_default:
        # Return default alpha and beta values
        return (0.5, 0.5)

    # Define beta values per source language
    beta_values = {
        "en": 1.0,  # English source
        "fr": 0.5,  # French source
        "it": 0.0,  # Italian source
        "de": 0.5,  # German source
    }

    # Define alpha values per source-target language pair
    alpha_values = {
        # English Source
        "en->fr": 0.5,
        "en->de": 0.5,
        "en->it": 0.5,
        # French Source
        "fr->en": 0.0,
        "fr->de": 1.0,
        "fr->it": 0.0,
        # Italian Source
        "it->en": 1.0,
        "it->fr": 1.0,
        "it->de": 1.0,
        # German Source
        "de->en": 1.0,
        "de->fr": 0.5,
        "de->it": 1.0,
        # Self-Translations
        "en->en": 0.0,
        "fr->fr": 0.0,
        "it->it": 0.0,
        "de->de": 0.0,
    }

    # Handle self-translations separately
    if source_lang == target_lang and target_lang != "":
        # Self-translations are perfect; no weighting needed
        return (0.0, 0.0)

    if not target_lang:
        # When target_lang is not specified, return default alpha
        # and beta based on source_lang
        # Default alpha is set to 0.5 as a general starting point
        alpha_default = 0.5
        beta = beta_values.get(source_lang, 0.5)  # Default beta is 0.5 if source_lang not found
        return (alpha_default, beta)
    else:
        # Construct the key for source-target pair
        pair_key = f"{source_lang}->{target_lang}"

        # Retrieve alpha for the specific language pair; default to 0.5 if not found
        alpha = alpha_values.get(pair_key, 0.5)

        # Retrieve beta based on the source language; default to 0.5
        # if source_lang not found
        beta = beta_values.get(source_lang, 0.5)

        return (alpha, beta)
