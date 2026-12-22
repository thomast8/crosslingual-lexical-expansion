import logging
import os
import pickle
import re
import sys

import h5py
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)


def load_pickle_file(file_path):
    """Loads a pickle file and returns its content.

    Args:
        file_path (str): Path to the pickle file.

    Returns:
        dict: The loaded dictionary from the pickle file.
    """
    try:
        with open(file_path, "rb") as file:
            data = pickle.load(file)
        logging.info(f"Successfully loaded pickle file: {file_path}")
        return data
    except Exception as e:
        logging.error(f"Error loading pickle file {file_path}: {e}")
        raise


def prepare_data(data_dict):
    """Prepares tokens and embeddings from the word-to-vector dictionary.

    Args:
        data_dict (dict): Mapping from words to their embedding vectors.

    Returns:
        tuple: (tokens, embeddings)
            - tokens (list of str): List of words.
            - embeddings (np.ndarray): Array of embedding vectors.
    """
    tokens = list(data_dict.keys())
    embeddings = np.array([data_dict[word] for word in tokens], dtype=np.float32)
    return tokens, embeddings


def compile_pickles_to_hdf5(pickles_dir, languages, output_hdf5_path):
    """Compiles aggregated and original pickle files into a structured HDF5 file.

    This function scans a single directory for pickle files, identifies whether
    each pickle is for aggregated or original vectors based on its filename,
    and organizes them accordingly within the HDF5 file.

    Args:
        pickles_dir (str): Directory containing all pickle files.
        languages (list of str): List of language codes to process.
        output_hdf5_path (str): Path to the output HDF5 file.
    """
    # Regular expression pattern to match filenames
    # Example filenames:
    #   base_form_to_aggregated_vector_en.pkl
    #   base_form_to_original_vector_fr.pkl
    pattern = re.compile(r"base_form_to_(aggregated|original)_vector_(\w+)\.pkl$", re.IGNORECASE)

    # Initialize a dictionary to hold file paths categorized by type and language
    categorized_pickles = {"aggregated": {}, "original": {}}

    # Iterate over all files in the pickles directory
    for filename in os.listdir(pickles_dir):
        match = pattern.match(filename)
        if match:
            vector_type = match.group(1).lower()  # 'aggregated' or 'original'
            lang = match.group(2).lower()  # e.g., 'en', 'it'
            if lang in languages:
                file_path = os.path.join(pickles_dir, filename)
                categorized_pickles[vector_type][lang] = file_path
                logging.info(f"Categorized '{filename}' as '{vector_type}' for language '{lang}'")
            else:
                logging.warning(
                    f"Language '{match.group(2)}' in file '{filename}' " f"is not in the specified languages list."
                )
        else:
            logging.warning(f"Filename '{filename}' does not match the expected pattern " f"and will be skipped.")

    # Create the HDF5 file
    with h5py.File(output_hdf5_path, "w") as h5f:
        # Create main groups
        aggregated_group = h5f.create_group("aggregated_vectors")
        original_group = h5f.create_group("original_vectors")
        logging.info("Created main groups: 'aggregated_vectors' and 'original_vectors'")

        for lang in languages:
            logging.info(f"Processing language: {lang}")

            # Process Aggregated Pickle
            agg_pickle_path = categorized_pickles["aggregated"].get(lang)
            if agg_pickle_path:
                try:
                    aggregated_data = load_pickle_file(agg_pickle_path)
                    aggregated_tokens, aggregated_embeddings = prepare_data(aggregated_data)
                    # Ensure all tokens are strings
                    aggregated_tokens = [str(token) for token in aggregated_tokens]

                    # Define a Unicode string dtype
                    unicode_dtype = h5py.string_dtype(encoding="utf-8")

                    # Create subgroup for the current language under aggregated_vectors
                    agg_lang_group = aggregated_group.create_group(lang)
                    agg_lang_group.create_dataset(
                        "tokens",
                        data=aggregated_tokens,
                        dtype=unicode_dtype,
                        compression="gzip",
                    )
                    agg_lang_group.create_dataset("embeddings", data=aggregated_embeddings, compression="gzip")
                    logging.info(f"Stored aggregated data for language '{lang}'")
                except Exception as e:
                    logging.error(f"Failed to process aggregated pickle for language '{lang}': {e}")
            else:
                logging.warning(f"No aggregated pickle found for language '{lang}'")

            # Process Original Pickle
            orig_pickle_path = categorized_pickles["original"].get(lang)
            if orig_pickle_path:
                try:
                    original_data = load_pickle_file(orig_pickle_path)
                    original_tokens, original_embeddings = prepare_data(original_data)
                    # Ensure all tokens are strings
                    original_tokens = [str(token) for token in original_tokens]

                    # Define a Unicode string dtype
                    unicode_dtype = h5py.string_dtype(encoding="utf-8")

                    # Create subgroup for the current language under original_vectors
                    orig_lang_group = original_group.create_group(lang)
                    orig_lang_group.create_dataset(
                        "tokens",
                        data=original_tokens,
                        dtype=unicode_dtype,
                        compression="gzip",
                    )
                    orig_lang_group.create_dataset("embeddings", data=original_embeddings, compression="gzip")
                    logging.info(f"Stored original data for language '{lang}'")
                except Exception as e:
                    logging.error(f"Failed to process original pickle for language '{lang}': {e}")
            else:
                logging.warning(f"No original pickle found for language '{lang}'")

    logging.info(f"Successfully compiled pickles into HDF5 file: {output_hdf5_path}")


if __name__ == "__main__":
    # Configuration
    LANGUAGES = ["en", "it", "fr", "de"]  # Add or remove language codes as needed

    # Directory containing all pickle files
    PICKLES_DIR = "lemmatization"  # Replace with your actual path

    # Output HDF5 file path
    OUTPUT_HDF5_PATH = "compiled_embeddings.h5"  # Replace with your desired output path

    # Verify that the pickles directory exists
    if not os.path.isdir(PICKLES_DIR):
        logging.error(f"Pickles directory does not exist: {PICKLES_DIR}")
        sys.exit(1)

    # Compile the pickles into HDF5
    compile_pickles_to_hdf5(
        pickles_dir=PICKLES_DIR,
        languages=LANGUAGES,
        output_hdf5_path=OUTPUT_HDF5_PATH,
    )
