import os
from collections import defaultdict

import h5py
import numpy as np
from gensim.models import KeyedVectors
from tqdm import tqdm


def load_numberbatch_gensim(input_file, binary=False, encoding="utf-8"):
    """Load NumberBatch vectors using Gensim's KeyedVectors.

    Args:
        input_file (str): Path to the NumberBatch embeddings file.
        binary (bool): Whether the file is in binary format.
        encoding (str): Encoding of the text file.

    Returns:
        KeyedVectors: Loaded word vectors.
    """
    print(f"Loading NumberBatch vectors from '{input_file}' using Gensim...")
    kv = KeyedVectors.load_word2vec_format(input_file, binary=binary, unicode_errors="ignore")
    print(f"Loaded {len(kv.key_to_index)} word vectors.")
    return kv


def organize_vectors_by_language(kv, language_prefix_map):
    """Organize word vectors by language based on their prefixes.

    Args:
        kv (KeyedVectors): Loaded word vectors.
        language_prefix_map (dict): Mapping from language codes to their prefixes.

    Returns:
        dict: A dictionary with language codes as keys and lists of (word, vector) tuples
    """
    print("Organizing vectors by language...")
    embeddings_dict = defaultdict(list)
    for word in tqdm(kv.key_to_index, desc="Organizing words"):
        for lang, prefix in language_prefix_map.items():
            if word.startswith(prefix):
                base_word = word[len(prefix) :]
                vector = kv[word]
                embeddings_dict[lang].append((base_word, vector))
                break  # Assume each word belongs to only one language
    for lang, embeddings in embeddings_dict.items():
        print(f"Language '{lang}': {len(embeddings)} vectors")
    return embeddings_dict


def write_to_hdf5(embeddings_dict, output_file):
    """Write organized embeddings to an HDF5 file with each language as a subgroup.

    Args:
        embeddings_dict (dict): Dictionary with language codes as keys
        output_file (str): Path to the output HDF5 file.
    """
    print(f"Writing embeddings to HDF5 file '{output_file}'...")
    with h5py.File(output_file, "w") as h5file:
        for lang, embeddings in tqdm(embeddings_dict.items(), desc="Writing languages"):
            print(f"Processing language: {lang} with {len(embeddings)} embeddings")
            lang_group = h5file.create_group(lang)

            words, vectors = zip(*embeddings) if embeddings else ([], [])
            words = list(words)
            vectors = np.array(vectors, dtype=np.float32) if vectors else np.empty((0,))

            dt = h5py.string_dtype(encoding="utf-8")
            lang_group.create_dataset("words", data=np.array(words, dtype=object), dtype=dt)
            lang_group.create_dataset("vectors", data=vectors)
    print("HDF5 file creation complete.")


def main():
    # Configuration
    # Path to your input embeddings file
    INPUT_FILE = "../saved_embeddings/numberbatch_filtered.txt"
    OUTPUT_FILE = "../saved_embeddings/numberbatch.h5"

    # Define the language prefixes as per your data format
    LANGUAGE_PREFIX_MAP = {
        "en": "/c/en/",
        "fr": "/c/fr/",
        "it": "/c/it/",
        "de": "/c/de/",
    }

    # Check if input file exists
    if not os.path.isfile(INPUT_FILE):
        print(f"Input file not found at '{INPUT_FILE}'. Please check the path.")
        return

    # Load NumberBatch vectors using Gensim
    kv = load_numberbatch_gensim(INPUT_FILE, binary=False)

    # Organize vectors by language
    embeddings_dict = organize_vectors_by_language(kv, LANGUAGE_PREFIX_MAP)

    # Write organized embeddings to HDF5
    write_to_hdf5(embeddings_dict, OUTPUT_FILE)


if __name__ == "__main__":
    main()
