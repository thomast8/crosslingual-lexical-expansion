import csv
import os

from tqdm import tqdm


def extract_language(node):
    """Extracts the language code from a node.

    Example:
        '/c/en/word' -> 'en'
        '/c/fr/technologie' -> 'fr'
    """
    parts = node.strip("/").split("/")
    if len(parts) >= 3 and parts[0] == "c":
        return parts[1]
    return None


def filter_conceptnet_csv(input_csv_path, output_csv_path, target_languages):
    """Filters the ConceptNet CSV file to include only edges in the target languages.

    Args:
        input_csv_path (str): Path to the original ConceptNet CSV file.
        output_csv_path (str): Path where the filtered CSV will be saved.
        target_languages (set): Set of target language codes.
    """
    if not os.path.exists(input_csv_path):
        print(f"[Error] The input file '{input_csv_path}' does not exist.")
        return

    with (
        open(input_csv_path, "r", encoding="utf-8") as infile,
        open(output_csv_path, "w", encoding="utf-8", newline="") as outfile,
    ):
        writer = csv.writer(outfile, delimiter="\t")

        for line in tqdm(infile, desc="Filtering ConceptNet CSV"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue  # Skip empty lines or comments

            fields = line.split("\t")
            if len(fields) != 5:
                continue  # Skip malformed lines

            edge_uri, relation, start_node, end_node, additional_info = fields

            # Extract language codes
            start_lang = extract_language(start_node)
            # Note: End node may not always contain language information

            if start_lang in target_languages:
                writer.writerow(fields)  # Write the entire line to the output

    print(f"\n[Success] Filtered CSV saved to '{output_csv_path}'.")


def main():
    INPUT_FILE = "saved_embeddings/assertions.csv"
    OUTPUT_FILE = "saved_embeddings/assertions_filtered.csv"
    target_langs = ["en", "fr", "it", "de"]

    filter_conceptnet_csv(INPUT_FILE, OUTPUT_FILE, target_langs)


if __name__ == "__main__":
    main()
