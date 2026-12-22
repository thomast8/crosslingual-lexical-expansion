import os
import shutil
import sys
import tempfile
from typing import List

from tqdm import tqdm


def get_language_prefixes(desired_languages: List[str], language_prefix_map: dict) -> List[str]:
    """Retrieves the language prefixes for the desired languages.

    Args:
        desired_languages (List[str]): List of language codes to include.
        language_prefix_map (dict): Mapping of language codes to their prefixes.

    Returns:
        List[str]: List of valid language prefixes.
    """
    desired_prefixes = []
    for lang in desired_languages:
        prefix = language_prefix_map.get(lang)
        if prefix:
            desired_prefixes.append(prefix)
        else:
            print(f"Warning: Language code '{lang}' is not supported and will be skipped.")
    return desired_prefixes


def validate_input_file(input_txt_path: str):
    """Validates the existence of the input file.

    Args:
        input_txt_path (str): Path to the original numberbatch.txt file.
    """
    if not os.path.isfile(input_txt_path):
        print(f"Error: Input file '{input_txt_path}' does not exist.")
        sys.exit(1)


def create_output_directory(output_txt_path: str):
    """Ensures that the output directory exists.

    Args:
        output_txt_path (str): Path where the filtered numberbatch_filtered.txt saved.
    """
    output_dir = os.path.dirname(output_txt_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"Created output directory: {output_dir}")


def filter_and_write_lines(input_txt_path: str, temp_file_path: str, desired_prefixes: List[str]):
    """Filters lines based on desired language prefixes and writes them to a temporary.

    Args:
        input_txt_path (str): Path to the original numberbatch.txt file.
        temp_file_path (str): Path to the temporary file for storing filtered lines.
        desired_prefixes (List[str]): List of language prefixes to filter.
    """
    print("Filtering tokens and writing to temporary file...")
    with (
        open(input_txt_path, "r", encoding="utf-8", errors="ignore") as infile,
        open(temp_file_path, "w", encoding="utf-8") as temp_file,
    ):
        # Estimate total number of lines for progress bar
        print("Counting total number of lines in the input file...")
        total_lines = sum(1 for _ in infile)
        print(f"Total lines in input file: {total_lines}")
        infile.seek(0)  # Reset file pointer to the beginning

        for line in tqdm(infile, total=total_lines, desc="Filtering", unit="lines"):
            if any(line.startswith(prefix) for prefix in desired_prefixes):
                temp_file.write(line)


def count_tokens_and_vector_size(temp_file_path: str) -> (int, int):
    """Counts the number of tokens and determines the vector size from the filtered data.

    Args:
        temp_file_path (str): Path to the temporary file with filtered lines.

    Returns:
        Tuple[int, int]: Number of tokens and the size of each vector.
    """
    num_tokens = 0
    vector_size = None
    print("Counting filtered tokens and determining vector size...")

    with open(temp_file_path, "r", encoding="utf-8") as temp_file:
        for line in temp_file:
            parts = line.strip().split()
            if not parts:
                continue
            vector = parts[1:]
            if vector_size is None:
                vector_size = len(vector)
            num_tokens += 1

    if vector_size is None:
        print("Error: No vectors found in the filtered data.")
        sys.exit(1)

    print(f"Number of filtered tokens: {num_tokens}")
    print(f"Vector size: {vector_size}")
    return num_tokens, vector_size


def write_header_and_filtered_data(output_txt_path: str, temp_file_path: str, num_tokens: int, vector_size: int):
    """Writes the header and appends the filtered lines to the output file.

    Args:
        output_txt_path (str): Path to save the filtered numberbatch_filtered.txt file.
        temp_file_path (str): Path to the temporary file with filtered lines.
        num_tokens (int): Number of filtered tokens.
        vector_size (int): Size of each vector.
    """
    print("Writing header and filtered tokens to output file...")
    with open(output_txt_path, "w", encoding="utf-8") as outfile:
        # Write header
        outfile.write(f"{num_tokens} {vector_size}\n")
        print(f"Written header: {num_tokens} {vector_size}")

        # Append filtered lines
        with open(temp_file_path, "r", encoding="utf-8") as temp_file:
            shutil.copyfileobj(temp_file, outfile)

    print(f"Filtering completed successfully. Filtered file saved at: {output_txt_path}")


def filter_conceptnet(input_txt_path: str, output_txt_path: str, desired_languages: List[str]):
    """Main function to filter ConceptNet Numberbatch embeddings by specified languages.

    Args:
        input_txt_path (str): Path to the original numberbatch.txt file.
        output_txt_path (str): Path where the filtered numberbatch_filtered.txt saved.
        desired_languages (List[str]): List of language codes to include.
    """
    # Define language prefixes based on desired languages
    language_prefix_map = {
        "en": "/c/en/",
        "it": "/c/it/",
        "fr": "/c/fr/",
        "de": "/c/de/",
    }

    # Get valid language prefixes
    desired_prefixes = get_language_prefixes(desired_languages, language_prefix_map)
    if not desired_prefixes:
        print("Error: No valid language prefixes found. " "Please check your desired_languages list.")
        sys.exit(1)

    # Validate input file
    validate_input_file(input_txt_path)

    # Ensure output directory exists
    create_output_directory(output_txt_path)

    # Create a temporary file to store filtered lines
    with tempfile.NamedTemporaryFile(mode="w", delete=False, encoding="utf-8") as temp_file:
        temp_file_path = temp_file.name

    try:
        # Filter lines and write to temporary file
        filter_and_write_lines(input_txt_path, temp_file_path, desired_prefixes)

        # Count tokens and determine vector size
        num_tokens, vector_size = count_tokens_and_vector_size(temp_file_path)

        # Write header and filtered data to output file
        write_header_and_filtered_data(output_txt_path, temp_file_path, num_tokens, vector_size)

    finally:
        # Remove the temporary file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
            print(f"Removed temporary file: {temp_file_path}")


if __name__ == "__main__":
    # Call the filtering function with provided arguments
    filter_conceptnet(
        "saved_embeddings/numberbatch.txt",
        "saved_embeddings/numberbatch_filtered.txt",
        ["it", "en", "fr", "de"],
    )
