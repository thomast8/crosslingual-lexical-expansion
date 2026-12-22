# conceptnet_lemmatization.py
import argparse
import csv
import os
import pickle
import sqlite3
from collections import defaultdict
from multiprocessing import Manager, Pool, cpu_count

import numpy as np
from tqdm import tqdm

# -------------------- Configuration -------------------- #

# Input and Output File Paths
INPUT_FILE = "saved_embeddings/numberbatch_filtered.txt"  # Path to your input embeddings file
WORD_TO_BASE_FORM_CSV = "lemmatization/word_to_base_form_{lang}.csv"  # Output CSV file for word to base form
# Output pickle file for base form to aggregated vector
BASE_FORM_TO_VECTOR_PICKLE = "lemmatization/" "base_form_to_aggregated_vector_{lang}.pkl"
# Output pickle file for base form to original vector
BASE_FORM_TO_ORIGINAL_VECTOR_PICKLE = "lemmatization/" "base_form_to_original_vector_{lang}.pkl"
# Output pickle file for word to vector mapping
WORD_TO_VECTOR_PICKLE = "lemmatization/" "word_to_vector_{lang}.pkl"
# Output pickle file for word to POS mapping
WORD_TO_POS_PICKLE = "lemmatization/" "word_to_pos_{lang}.pkl"
# Cache file to store word to base form mappings
CACHE_FILE = "lemmatization/" "base_form_cache_{lang}.pkl"

# Path to ConceptNet CSV file
CONCEPTNET_CSV_FILE = "saved_embeddings/assertions_filtered.csv"

# Supported Languages and Their Prefixes in ConceptNet
LANGUAGE_PREFIX_MAP = {
    "en": "/c/en/",
    "fr": "/c/fr/",
    "it": "/c/it/",
    "de": "/c/de/",
}

# POS Tags Mapping
POS_TAGS = {
    "n": "NOUN",
    "v": "VERB",
    "a": "ADJECTIVE",
    "s": "ADJECTIVE_SATELLITE",
    "r": "ADVERB",
}

# Batch and Worker Configuration
BATCH_SIZE = 1000  # Number of words to process in each batch
NUM_WORKERS = min(8, cpu_count())  # Number of parallel workers (adjust as needed)

# --------------------------------------------------------- #


def load_cache(cache_file):
    """Load the cache from a pickle file."""
    if os.path.exists(cache_file):
        with open(cache_file, "rb") as f:
            cache = pickle.load(f)
        print(f"[Cache] Loaded cache with {len(cache)} entries.")
    else:
        cache = {}
        print("[Cache] Initialized empty cache.")
    return cache


def save_cache(cache, cache_file):
    """Save the cache to a pickle file."""
    with open(cache_file, "wb") as f:
        pickle.dump(cache, f)
    print(f"[Cache] Saved cache with {len(cache)} entries.")


def build_inflected_to_base_form_map(conceptnet_csv_file, languages):
    """Builds a mapping from inflected forms to base forms for specified languages.

    Also builds a mapping from words to their POS tags per language.
    """
    inflected_to_base_form = {}
    word_to_pos = defaultdict(set)  # Key: (language, word), Value: set of POS tags
    languages_set = set(languages)
    with open(conceptnet_csv_file, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Building inflected to base form map"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue  # Skip empty or comment lines
            fields = line.split("\t")
            if len(fields) != 5:
                continue  # Skip malformed lines
            edge_uri, relation, start_node, end_node, _ = fields
            if relation == "/r/FormOf":
                # Extract language and word from start_node
                start_parts = start_node.strip("/").split("/")
                end_parts = end_node.strip("/").split("/")
                if len(start_parts) < 3 or len(end_parts) < 3:
                    continue  # Skip malformed nodes
                start_lang, start_word_with_pos = (
                    start_parts[1],
                    "/".join(start_parts[2:]),
                )
                end_lang, end_word_with_pos = end_parts[1], "/".join(end_parts[2:])
                # Ensure languages match and are in the target set
                if start_lang == end_lang and start_lang in languages_set:
                    # Extract word and POS
                    if "/" in start_word_with_pos:
                        word, pos_tag = start_word_with_pos.rsplit("/", 1)
                        pos_full = POS_TAGS.get(pos_tag, "UNKNOWN")
                        word_to_pos[(start_lang, word)].add(pos_full)
                    else:
                        word = start_word_with_pos
                        pos_full = "UNKNOWN"
                        word_to_pos[(start_lang, word)].add(pos_full)
                    # Extract base word (end_node may not have POS)
                    if "/" in end_word_with_pos:
                        base_word, base_pos_tag = end_word_with_pos.rsplit("/", 1)
                        # Optionally, handle base POS tags if needed
                        # For now, we'll ignore base POS
                    else:
                        base_word = end_word_with_pos
                    key = (start_lang, word)
                    inflected_to_base_form[key] = base_word
    return inflected_to_base_form, word_to_pos


def get_base_form(word, language, inflected_to_base_form):
    """Retrieve the base form of a word from the mapping."""
    key = (language, word)
    return inflected_to_base_form.get(key, word)  # Return the base form or the original word


def worker_process_batch(batch_words, language, shared_cache, inflected_to_base_form):
    """Process a batch of words to retrieve their base forms."""
    word_base_form_map = {}
    for word in batch_words:
        if word in shared_cache:
            base_form = shared_cache[word]
        else:
            base_form = get_base_form(word, language, inflected_to_base_form)
            shared_cache[word] = base_form
        word_base_form_map[word] = base_form
    return word_base_form_map


def create_word_to_base_form(
    input_file,
    output_csv,
    cache_file,
    language,
    batch_size,
    num_workers,
    inflected_to_base_form,
):
    """Create a CSV mapping each word to its base form."""
    # Load cache
    cache = load_cache(cache_file)

    # Extract unique words with the specified language prefix
    unique_words = set()
    print("[Phase 1] Extracting unique words from the input embeddings file...")
    with open(input_file, "r", encoding="utf-8") as fin:
        for line in fin:
            parts = line.strip().split()
            if not parts:
                continue
            full_word = parts[0]
            prefix = LANGUAGE_PREFIX_MAP[language]
            if full_word.startswith(prefix):
                word_with_pos = full_word[len(prefix) :]
                # Extract word without POS
                if "/" in word_with_pos:
                    word, pos_tag = word_with_pos.rsplit("/", 1)
                else:
                    word = word_with_pos
                unique_words.add(word)

    print(f"[Phase 1] Total unique words to process: {len(unique_words)}")

    # Prepare batches
    unique_words = list(unique_words)
    total_batches = (len(unique_words) + batch_size - 1) // batch_size
    batches = [unique_words[i * batch_size : (i + 1) * batch_size] for i in range(total_batches)]

    # Initialize multiprocessing Pool
    manager = Manager()
    shared_cache = manager.dict(cache)

    # Prepare arguments for each worker
    worker_args = [(batch, language, shared_cache, inflected_to_base_form) for batch in batches]

    print("[Phase 1] Starting multiprocessing to retrieve base forms...")
    with (
        Pool(processes=num_workers) as pool,
        open(output_csv, "w", encoding="utf-8", newline="") as fout,
    ):
        writer = csv.writer(fout)
        writer.writerow(["word", "base_form"])  # Header

        # Use starmap with tqdm for progress bar
        for word_base_map in tqdm(
            pool.starmap(worker_process_batch, worker_args),
            total=total_batches,
            desc="Processing batches",
        ):
            for word, base_form in word_base_map.items():
                writer.writerow([word, base_form])

    # Convert shared_cache back to a regular dict and save
    final_cache = dict(shared_cache)
    save_cache(final_cache, cache_file)

    print(f"[Phase 1] Word to base form mapping saved to '{output_csv}'.")


def load_word_to_base_form_mapping(word_to_base_form_csv):
    """Load word to base form mapping from a CSV file."""
    print("[Phase 2] Loading word to base form mapping...")
    word_to_base = {}
    with open(word_to_base_form_csv, "r", encoding="utf-8") as fin:
        reader = csv.DictReader(fin)
        for row in reader:
            word = row["word"]
            base_form = row["base_form"]
            word_to_base[word] = base_form
    print(f"[Phase 2] Total mappings loaded: {len(word_to_base)}")
    return word_to_base


def initialize_database(db_path, vector_dim):
    """Initialize the SQLite database with a table for base forms.

    This function drops the existing 'base_forms' table if it exists,
    ensuring that data from previous runs or languages does not persist.
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Drop the table if it exists to prevent data accumulation
    cursor.execute("DROP TABLE IF EXISTS base_forms")

    # Create a fresh 'base_forms' table
    cursor.execute(
        """
        CREATE TABLE base_forms (
            base_form TEXT PRIMARY KEY,
            sum_vector BLOB,
            count INTEGER
        )
    """
    )
    conn.commit()
    return conn, cursor


def update_base_form(cursor, base_form, vector_np):
    """Update the sum_vector and count for a base form in the database."""
    cursor.execute("SELECT sum_vector, count FROM base_forms WHERE base_form = ?", (base_form,))
    result = cursor.fetchone()
    if result:
        existing_sum, existing_count = result
        existing_sum = pickle.loads(existing_sum)
        updated_sum = existing_sum + vector_np
        updated_count = existing_count + 1
        cursor.execute(
            """
            UPDATE base_forms
            SET sum_vector = ?, count = ?
            WHERE base_form = ?
        """,
            (pickle.dumps(updated_sum), updated_count, base_form),
        )
    else:
        cursor.execute(
            """
            INSERT INTO base_forms (base_form, sum_vector, count)
            VALUES (?, ?, ?)
        """,
            (base_form, pickle.dumps(vector_np), 1),
        )


def process_embeddings(input_file, word_to_base, language, language_prefix_map, cursor):
    """Process the embeddings file to aggregate vectors and collect word vectors.

    Args:
        input_file (str): Path to the embeddings file.
        word_to_base (dict): Mapping from word to its base form.
        language (str): Language code (e.g., 'en', 'fr').
        language_prefix_map (dict): Mapping from language code to ConceptNet prefix.
        cursor (sqlite3.Cursor): SQLite cursor for database operations.

    Returns:
        tuple: (word_vectors, base_form_original_vectors)
    """
    word_vectors = {}
    base_form_original_vectors = {}

    print("[Phase 2] Aggregating vectors by base form " "and retaining original word vectors...")
    with open(input_file, "r", encoding="utf-8") as fin:
        for line in tqdm(fin, desc="Aggregating and saving vectors"):
            parts = line.strip().split()
            if not parts:
                continue
            full_word = parts[0]
            vector = parts[1:]

            # Determine language and extract word
            prefix = language_prefix_map.get(language)
            if not full_word.startswith(prefix):
                continue  # Skip words not in the current language

            word_with_pos = full_word[len(prefix) :]
            word = word_with_pos.split("/")[0] if "/" in word_with_pos else word_with_pos

            # Save original word vector
            try:
                vector_np = np.array(vector, dtype=np.float32)
                word_vectors[word] = vector_np
            except ValueError:
                print(f"[Aggregation Warning] Non-numeric vector for word '{full_word}'. " f"Skipping.")
                continue  # Skip non-numeric vectors

            # Map to base form
            base_form = word_to_base.get(word, word)

            # Update SQLite database
            update_base_form(cursor, base_form, vector_np)

            # If the word is a base form, store its original vector
            if word == base_form:
                base_form_original_vectors[base_form] = vector_np

    return word_vectors, base_form_original_vectors


def compute_average_vectors(cursor):
    """Compute average vectors for each base form.

    Returns:
        base_form_to_average_vector (dict): Mapping of base form to its averaged vector.
    """
    print("[Phase 2] Computing average vectors for each base form...")
    base_form_to_average_vector = {}
    cursor.execute("SELECT base_form, sum_vector, count FROM base_forms")
    for base_form, sum_vector_blob, count in tqdm(cursor.fetchall(), desc="Computing averages"):
        sum_vector = pickle.loads(sum_vector_blob)
        average_vector = sum_vector / count
        base_form_to_average_vector[base_form] = average_vector
    return base_form_to_average_vector


def save_pickle(data, filepath, description):
    """Save data to a pickle file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "wb") as fout:
        pickle.dump(data, fout)
    print(f"[Phase 2] {description} saved to '{filepath}'.")


def aggregate_vectors_sqlite(
    input_file,
    word_to_base_form_csv,
    base_form_db,
    word_output_pickle,
    base_form_original_vectors_pickle,
    language,  # Language code (e.g., 'en', 'fr')
    language_prefix_map,
):
    """Aggregate vectors by base form using SQLite and save original word vectors.

    Additionally, save original vectors for base forms separately.

    Args:
        input_file (str): Path to the embeddings file.
        word_to_base_form_csv (str): Path to the word-to-base-form CSV file.
        base_form_db (str): Path to the SQLite database file.
        word_output_pickle (str): Path to save the word-to-vector mapping pickle.
        base_form_original_vectors_pickle (str): Path to save base form original vectors.
        language (str): Language code (e.g., 'en', 'fr').
        language_prefix_map (dict): Mapping from language code to ConceptNet prefix.
    """
    # Load word to base form mapping
    word_to_base = load_word_to_base_form_mapping(word_to_base_form_csv)

    # Initialize SQLite database (this now resets the database)
    conn, cursor = initialize_database(base_form_db, vector_dim=300)  # Adjust as needed

    # Process embeddings and aggregate vectors
    word_vectors, base_form_original_vectors = process_embeddings(
        input_file, word_to_base, language, language_prefix_map, cursor
    )

    # Commit all changes to the database
    conn.commit()

    # Compute average vectors
    base_form_to_average_vector = compute_average_vectors(cursor)

    # Close the database connection
    conn.close()

    # Save aggregated vectors
    save_pickle(
        base_form_to_average_vector,
        BASE_FORM_TO_VECTOR_PICKLE.format(lang=language),
        "Aggregated base form vectors",
    )

    # Save word vectors
    save_pickle(word_vectors, word_output_pickle, "Original word vectors")

    # Save original base form vectors
    save_pickle(
        base_form_original_vectors,
        base_form_original_vectors_pickle,
        "Original base form vectors",
    )

    # Print summary
    print(f"[Phase 2] Total base forms: {len(base_form_to_average_vector)}")
    print(f"[Phase 2] Total words: {len(word_vectors)}")


def create_word_to_pos_mapping(word_to_pos, language, output_pickle):
    """Save the word to POS mapping for a specific language to a pickle file."""
    # Filter word_to_pos for the current language
    filtered_word_to_pos = {word: pos_set for (lang, word), pos_set in word_to_pos.items() if lang == language}
    with open(output_pickle, "wb") as fout:
        pickle.dump(filtered_word_to_pos, fout)
    print(f"[Phase 3] Word to POS mapping saved to '{output_pickle}'.")


def main():
    parser = argparse.ArgumentParser(description="ConceptNet Lemmatization Script")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="lemmatization",
        help="Base directory for output files.",
    )
    args = parser.parse_args()
    output_base_dir = args.output_dir

    # Supported languages
    languages = ["en", "fr", "it", "de"]
    # languages = ["it"]  # Modify as needed; currently set to Italian only

    # Build the mapping once
    print("Building inflected to base form mapping and word to POS mapping...")
    inflected_to_base_form, word_to_pos = build_inflected_to_base_form_map(CONCEPTNET_CSV_FILE, languages)
    print(f"Total inflected forms in mapping: {len(inflected_to_base_form)}")
    print(f"Total unique words with POS: {len(word_to_pos)}")

    for lang in languages:
        print(f"\n=== Processing Language: {lang.upper()} ===")
        prefix = LANGUAGE_PREFIX_MAP.get(lang)
        if not prefix:
            print(f"[Error] Unsupported language code '{lang}'. Skipping.")
            continue

        # Define output paths with language codes to prevent overwriting
        word_to_base_form_csv = WORD_TO_BASE_FORM_CSV.format(lang=lang)
        base_form_db = os.path.join(output_base_dir, f"base_form_vectors_{lang}.db")  # SQLite database
        base_form_original_vectors_pickle = BASE_FORM_TO_ORIGINAL_VECTOR_PICKLE.format(
            lang=lang
        )  # Path for original vectors
        word_output_pickle = WORD_TO_VECTOR_PICKLE.format(lang=lang)
        word_to_pos_pickle = WORD_TO_POS_PICKLE.format(lang=lang)
        cache_file = CACHE_FILE.format(lang=lang)

        # Phase 1: Create word_to_base_form.csv
        create_word_to_base_form(
            input_file=INPUT_FILE,
            output_csv=word_to_base_form_csv,
            cache_file=cache_file,
            language=lang,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            inflected_to_base_form=inflected_to_base_form,
        )

        # Phase 2: Aggregate vectors using SQLite
        aggregate_vectors_sqlite(
            input_file=INPUT_FILE,
            word_to_base_form_csv=word_to_base_form_csv,
            base_form_db=base_form_db,
            word_output_pickle=word_output_pickle,
            base_form_original_vectors_pickle=base_form_original_vectors_pickle,
            language=lang,
            language_prefix_map=LANGUAGE_PREFIX_MAP,
        )

        # Phase 3: Save word to POS mapping for the current language
        create_word_to_pos_mapping(word_to_pos, lang, word_to_pos_pickle)

    print("\n[All Phases Completed]")


if __name__ == "__main__":
    main()
