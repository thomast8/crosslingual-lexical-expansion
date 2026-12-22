import argparse
import multiprocessing
import os
import re
import warnings
from collections import defaultdict
from multiprocessing import Pool, current_process

import h5py
import nltk
import numpy as np
import stanza
from tqdm import tqdm

# Download NLTK data if not already done
nltk.download("punkt")

# Path to input and output HDF5 files
input_h5_path = "saved_embeddings/numberbatch_mini.h5"  # Replace with your input file path
output_h5_path = "saved_embeddings/embeddings.h5"  # Desired output file path

# Mapping of language prefixes to language codes
language_prefix_map = {
    "/c/en/": "en",
    "/c/it/": "it",
    "/c/de/": "de",
    "/c/fr/": "fr",
}

# Inverse mapping for easy lookup
supported_languages = {
    "en": "/c/en/",
    "it": "/c/it/",
    "de": "/c/de/",
    "fr": "/c/fr/",
}

# List of language prefixes to keep (default)
languages_to_keep = ["/c/it/", "/c/en/", "/c/de/", "/c/fr/"]

# Suppress FutureWarnings from torch.load in Stanza
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r".*torch\.load.*",
    module="stanza",
)


def parse_arguments():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description=("Convert ConceptNet data to HDF5 format. " "Use --skip-lemmatization to disable lemmatization.")
    )

    parser.add_argument(
        "--input",
        type=str,
        default=input_h5_path,
        help=f"Path to the input ConceptNet HDF5 file (default: {input_h5_path}).",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=output_h5_path,
        help=f"Path to the output HDF5 file (default: {output_h5_path}).",
    )

    parser.add_argument(
        "--languages",
        type=str,
        nargs="+",
        choices=list(supported_languages.keys()),
        default=list(supported_languages.keys()),
        help=(
            "List of language codes to process. "
            f"Supported languages: {', '.join(supported_languages.keys())}."
            f" Default: {', '.join(list(supported_languages.keys()))}."
        ),
    )

    parser.add_argument(
        "--skip-lemmatization",
        action="store_true",
        help="Skip lemmatization during processing.",
    )

    return parser.parse_args()


def ensure_directory_exists(file_path: str):
    directory = os.path.dirname(file_path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")


def clean_token(token):
    return re.sub(r"[^a-zA-Zà-ùÀ-Ù\s]", "", token)


def remove_duplicates(normalized_tokens):
    token_to_indices = defaultdict(list)
    for idx, token in enumerate(normalized_tokens):
        token_to_indices[token].append(idx)
    unique_indices = [indices[0] for token, indices in token_to_indices.items()]
    return unique_indices


# Global variable to store the Stanza pipeline in each worker
stanza_pipeline = None


def init_worker(lang_code):
    global stanza_pipeline
    try:
        stanza_pipeline = stanza.Pipeline(
            lang_code,
            processors="tokenize,mwt,pos,lemma",
            use_gpu=False,
            verbose=False,
            tokenize_pretokenized=True,  # Treat input as pre-tokenized
        )
        print(f"[{current_process().name}] Loaded Stanza pipeline for '{lang_code}'")
    except Exception as e:
        print(f"[{current_process().name}] " f"Error loading Stanza pipeline for '{lang_code}': {e}")
        stanza_pipeline = None


def lemmatize_batch(tokens):
    global stanza_pipeline
    if stanza_pipeline is None:
        print(f"[{current_process().name}] No Stanza pipeline available.")
        return [""] * len(tokens)
    try:
        sentences = [[token] for token in tokens]
        doc = stanza_pipeline(sentences)
        lemmatized = [sentence.words[0].lemma if sentence.words else "" for sentence in doc.sentences]
        return lemmatized
    except Exception as e:
        print(f"[{current_process().name}] Error during lemmatization: {e}")
        return [""] * len(tokens)


def process_language(input_file, output_file, lang_prefix, skip_lemmatization=False):
    lang_code = language_prefix_map.get(lang_prefix, lang_prefix.strip("/").split("/")[-1])
    print(f"\nProcessing language: {lang_code}")

    # Open the input and output HDF5 files
    with (
        h5py.File(input_file, "r") as h5f_in,
        h5py.File(output_file, "a") as h5f_out,  # Use 'a' to append
    ):
        parent_group_name = "conceptnet_mini_embeddings"

        # Create the parent group if it doesn't exist
        if parent_group_name not in h5f_out:
            parent_group = h5f_out.create_group(parent_group_name)
        else:
            parent_group = h5f_out[parent_group_name]

        # Filter indices where the key starts with the current language prefix
        keys = h5f_in["mat/axis1"][:]
        embeddings = h5f_in["mat/block0_values"][:]

        # Decode keys if they are stored as bytes
        if isinstance(keys[0], bytes):
            keys = [key.decode("utf-8") for key in keys]

        filtered_indices = [idx for idx, key in enumerate(keys) if key.startswith(lang_prefix)]
        print(f"Number of tokens for '{lang_code}': {len(filtered_indices)}")

        # Extract filtered keys and tokens
        filtered_keys = [keys[idx] for idx in filtered_indices]
        filtered_tokens = [key.split("/")[-1] for key in filtered_keys]
        filtered_tokens = [token.replace("_", " ") for token in filtered_tokens]

        # Initialize lists to hold cleaned tokens and their embeddings
        filtered_tokens_cleaned = []
        filtered_embeddings_cleaned = []

        # Iterate over tokens and embeddings together
        for token, emb in zip(filtered_tokens, embeddings[filtered_indices]):
            if "#" in token:
                continue
            # Clean the token
            token_clean = clean_token(token)

            # Apply additional filtering criteria
            if token_clean.replace(" ", "").isalpha():
                filtered_tokens_cleaned.append(token_clean)
                filtered_embeddings_cleaned.append(emb)

        print(f"Number of tokens after cleaning: {len(filtered_tokens_cleaned)}")
        print(f"Number of embeddings after cleaning: {len(filtered_embeddings_cleaned)}")

        if not filtered_tokens_cleaned:
            print(f"No valid tokens to process for '{lang_code}'. Skipping.")
            return

        # Convert the cleaned embeddings list to a NumPy array
        filtered_embeddings_cleaned = np.array(filtered_embeddings_cleaned, dtype=np.float32)
        print(f"Filtered embeddings dtype after conversion: " f"{filtered_embeddings_cleaned.dtype}")

        if skip_lemmatization:
            print("Skipping lemmatization as per user request.")
            lemmatized_tokens_joined = [token.lower() for token in filtered_tokens_cleaned]
        else:
            # Create a pool of workers for this language
            with Pool(
                processes=min(multiprocessing.cpu_count(), 8),  # Limit to 8 workers
                initializer=init_worker,
                initargs=(lang_code,),
            ) as pool:
                # Define batch size
                batch_size = 1000
                batches = [
                    filtered_tokens_cleaned[i : i + batch_size]
                    for i in range(0, len(filtered_tokens_cleaned), batch_size)
                ]

                print("Lemmatizing tokens with Stanza using multiprocessing...")
                lemmatized_batches = list(
                    tqdm(
                        pool.imap(lemmatize_batch, batches),
                        total=len(batches),
                        desc="Lemmatizing",
                    )
                )

            # Flatten the list of lemmatized batches
            lemmatized_tokens = [lemma for batch in lemmatized_batches for lemma in batch]

            # Join multi-word lemmas and lowercase
            lemmatized_tokens_joined = [
                ("_".join(lemma.split()) if lemma and " " in lemma else (lemma.lower() if lemma else ""))
                for lemma in lemmatized_tokens
            ]

        if skip_lemmatization:
            # Remove duplicates based on original tokens
            print("Removing duplicates based on original tokens...")
            unique_indices = remove_duplicates([token.lower() for token in filtered_tokens_cleaned])
            print(
                f"Reduced from {len(filtered_tokens_cleaned)} " f"to {len(unique_indices)} tokens after normalization."
            )
            unique_tokens = [filtered_tokens_cleaned[idx].lower() for idx in unique_indices]
            unique_embeddings = filtered_embeddings_cleaned[unique_indices]
        else:
            # Remove duplicates based on lemmatized tokens
            print("Removing duplicates based on lemmatized tokens...")
            unique_indices = remove_duplicates(lemmatized_tokens_joined)
            print(
                f"Reduced from {len(filtered_tokens_cleaned)} " f"to {len(unique_indices)} tokens after normalization."
            )

            # Extract unique lemmatized tokens and embeddings based on unique_indices
            unique_tokens = [lemmatized_tokens_joined[idx] for idx in unique_indices]
            unique_embeddings = filtered_embeddings_cleaned[unique_indices]

        # Check if the subgroup exists; if so, delete it to recreate
        if lang_code in parent_group:
            print(f"Group '{lang_code}' exists under '{parent_group_name}'. " f"Deleting to recreate.")
            del parent_group[lang_code]

        # Create a new subgroup for the current language
        subgroup = parent_group.create_group(lang_code)

        # Save unique tokens with compression
        subgroup.create_dataset(
            "tokens",
            data=np.array(unique_tokens, dtype=h5py.string_dtype(encoding="utf-8")),
            compression="gzip",  # Optional: Add compression for efficiency
            compression_opts=4,  # Optional: Set compression level (0-9)
        )

        # Save corresponding embeddings with compression
        subgroup.create_dataset(
            "embeddings",
            data=unique_embeddings,
            compression="gzip",  # Optional: Add compression for efficiency
            compression_opts=4,  # Optional: Set compression level (0-9)
        )

        print(
            f"Saved {len(unique_tokens)} "
            f"tokens"
            f"{' and embeddings with lemmatization' if not skip_lemmatization else ''} "
            f"under group '{lang_code}'."
        )


def main():
    input_file = "saved_embeddings/numberbatch.txt"
    output_file = "saved_embeddings/embeddings.h5"
    selected_languages = ["en", "it", "de", "fr"]
    skip_lemmatization = True

    # Ensure the output directory exists
    ensure_directory_exists(input_file)

    # Iterate over each language prefix and process accordingly
    for lang_code in selected_languages:
        lang_prefix = supported_languages.get(lang_code)
        if lang_prefix:
            process_language(
                input_file,
                output_file,
                lang_prefix,
                skip_lemmatization=skip_lemmatization,
            )
        else:
            print(f"Warning: Unsupported language code '{lang_code}'. Skipping.")


if __name__ == "__main__":
    # Set multiprocessing start method
    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        # Start method has already been set
        pass

    # Execute main function with parsed arguments
    main()
