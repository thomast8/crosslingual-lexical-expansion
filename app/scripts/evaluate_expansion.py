import re
import sys
from collections import defaultdict

from dotenv import load_dotenv

from app.evaluate_cle.config import (
    GPT_MODEL,
    INPUT_DIRECTORY,
    OUTPUT_DIRECTORY,
)
from app.evaluate_cle.evaluator import (
    process_responses,
)
from app.evaluate_cle.file_handler import (
    load_json_files,
    read_json,
    write_json,
)
from app.evaluate_cle.gpt_client import (
    get_gpt_responses,
)
from app.evaluate_cle.message_preparer import (
    prepare_messages,
)
from app.evaluate_cle.models import (
    EvaluationResults,
)

# Load environment variables
load_dotenv()

# Ensure the output directory exists
OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

# Load all JSON input files
input_files = load_json_files(INPUT_DIRECTORY)

if not input_files:
    print(f"No JSON files found in '{INPUT_DIRECTORY}'. Exiting.")
    sys.exit(1)

print(f"Found {len(input_files)} JSON file(s) in '{INPUT_DIRECTORY}' to process.\n")

# Initialize aggregated metrics per alpha-beta
# Structure: { (alpha, beta): EvaluationResults }
aggregated_metrics = defaultdict(
    lambda: {
        "translation_evaluation_per_target_language": defaultdict(float),
        "translation_evaluation_per_language_pair": defaultdict(float),
        "language_identification_accuracy": defaultdict(float),
        "no_translations_count": 0,
        "file_count": 0,
    }
)

# Define a regex pattern to extract alpha and beta from filename
# Assumes filenames like 'input_alpha0.1_beta0.2.json'
filename_pattern = re.compile(r"expansion_input_long_expanded_alpha_(?P<alpha>[0-9.]+)_beta_(?P<beta>[0-9.]+)\.json")

for input_file in input_files:
    print(f"Processing input file: '{input_file.name}'")

    # Extract alpha and beta from filename
    match = filename_pattern.search(input_file.name)
    if match:
        alpha = float(match.group("alpha"))
        beta = float(match.group("beta"))
    else:
        print(f"Could not extract alpha and beta from '{input_file.name}'. " f"Skipping this file.\n")
        continue

    try:
        # Read input JSON data
        documents = read_json(input_file)
        print(f"Loaded {len(documents)} documents from '{input_file.name}'.")
    except Exception as e:
        print(f"Error reading '{input_file.name}': {e}. Skipping this file.\n")
        continue

    # Prepare messages for GPT
    messages = prepare_messages(documents)

    # Send batch completion request to GPT
    print("Sending batch completion request to GPT...")
    try:
        responses = get_gpt_responses(model=GPT_MODEL, messages=messages)
        print("Batch completion request sent successfully.")
    except Exception as e:
        print(f"Error during GPT request for '{input_file.name}': {e}. " f"Skipping this file.\n")
        continue

    # Process GPT responses to compute evaluation metrics
    print("Processing GPT responses...")
    evaluation_results: EvaluationResults = process_responses(responses)
    print("Evaluation metrics computed.")

    # Aggregate metrics per alpha-beta
    agg = aggregated_metrics[(alpha, beta)]
    agg["file_count"] += 1  # Increment file count for this alpha-beta pair

    # Aggregate translation_evaluation_per_target_language
    for (
        lang,
        score,
    ) in evaluation_results.translation_evaluation_per_target_language.items():
        agg["translation_evaluation_per_target_language"][lang] += score

    # Aggregate translation_evaluation_per_language_pair
    for (
        pair,
        score,
    ) in evaluation_results.translation_evaluation_per_language_pair.items():
        agg["translation_evaluation_per_language_pair"][pair] += score

    # Aggregate language_identification_accuracy
    for lang, accuracy in evaluation_results.language_identification_accuracy.items():
        agg["language_identification_accuracy"][lang] += accuracy

    # Aggregate no_translations_count
    agg["no_translations_count"] += evaluation_results.no_translations_count

    # Define the output file path
    base_name = input_file.stem
    output_file = OUTPUT_DIRECTORY / f"{base_name}.json"

    # Prepare data for saving
    evaluation_data = evaluation_results.model_dump()

    # Save the evaluation results to the output JSON file
    try:
        write_json(evaluation_data, output_file)
        print(f"Detailed evaluation results saved to '{output_file}'.\n{'-'*60}\n")
    except Exception as e:
        print(f"Error saving results to '{output_file}': {e}. Skipping saving this file.\n")
        continue


# After processing all files, compute the overall recap per alpha-beta
print("Computing overall recap per alpha and beta values...\n")

overall_recap = {}

for (alpha, beta), metrics in aggregated_metrics.items():
    file_count = metrics["file_count"]
    if file_count == 0:
        continue  # Avoid division by zero

    recap = {}

    # Compute average translation_evaluation_per_target_language
    translation_eval = metrics["translation_evaluation_per_target_language"]
    recap["translation_evaluation_per_target_language"] = {
        lang: score / file_count for lang, score in translation_eval.items()
    }

    # Compute average translation_evaluation_per_language_pair
    translation_pair_eval = metrics["translation_evaluation_per_language_pair"]
    recap["translation_evaluation_per_language_pair"] = {
        pair: score / file_count for pair, score in translation_pair_eval.items()
    }

    # Compute average language_identification_accuracy
    lang_id_accuracy = metrics["language_identification_accuracy"]
    recap["language_identification_accuracy"] = {
        lang: accuracy / file_count for lang, accuracy in lang_id_accuracy.items()
    }

    # no_translations_count is already aggregated
    recap["no_translations_count"] = metrics["no_translations_count"]

    # Store the recap with a key formatted as 'alpha<alpha>_beta<beta>'
    key = f"alpha_{alpha}_beta_{beta}"
    overall_recap[key] = recap

    # Print the recap to the console
    print(f"Alpha: {alpha}, Beta: {beta}")
    print("Translation Evaluation per Target Language:")
    for lang, score in recap["translation_evaluation_per_target_language"].items():
        print(f"  {lang}: {score:.2f}")

    print("Translation Evaluation per Language Pair:")
    for pair, score in recap["translation_evaluation_per_language_pair"].items():
        print(f"  {pair}: {score:.2f}")

    print("Language Identification Accuracy:")
    for lang, accuracy in recap["language_identification_accuracy"].items():
        print(f"  {lang}: {accuracy:.2f}%")

    print(f"No Translations Count: {recap['no_translations_count']}\n")
    print("-" * 60)

# Save the overall recap to a summary JSON file
summary_file = OUTPUT_DIRECTORY / "overall_recap.json"
try:
    write_json(overall_recap, summary_file)
    print(f"Overall recap saved to '{summary_file}'.")
except Exception as e:
    print(f"Error saving overall recap to '{summary_file}': {e}.")


# TODo plots?

print("\nAll files have been processed.")
