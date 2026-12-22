import json
from typing import Any, Dict, List


def prepare_system_message() -> Dict[str, str]:
    """Creates the system message for GPT."""
    content = (
        "You are an evaluator tasked with assessing both the translation quality "
        "and the accuracy of language identification for a set of documents. "
        "Each document contains a phrase, its detected language, sparse embeddings "
        "with scores, and expanded words with translations in various languages. "
        "For this document, perform the following evaluations:"
        "\n1. **Translation Quality**: Evaluate the quality of each translated word "
        "on a scale from 1 to 5, where 1 is poor and 5 is excellent."
        "    - If all languages for a word are missing, skip evaluating that word."
        "    - The evaluation should consider the context of the phrase."
        "\n2. **Language Identification Accuracy**: Determine whether the detected "
        "language of the phrase is correct."
        "    - Assign a boolean `language_correct` as `true` "
        "if the detected language "
        "matches the actual language of the phrase."
        "    - Assign `language_correct` as `false` if the detected language is "
        "incorrect."
        "    - Assume that the actual language of each phrase corresponds to its "
        "native language (e.g., English phrases are actually in English)."
        "\nRespond by providing a JSON with the following structure:"
        "\n- `phrase`: the original phrase."
        "\n- `detected_language`: the detected language code."
        "\n- `language_correct`: a boolean indicating whether the detected language "
        "is correct."
        "\n- `expanded_words`: an object where each word maps to an object of "
        "language codes mapping to the evaluation scores."
    )
    return {"role": "system", "content": content}


def prepare_user_message(document: Dict[str, Any]) -> Dict[str, str]:
    """Creates the user message for GPT with the document data."""
    return {
        "role": "user",
        "content": json.dumps(document, ensure_ascii=False),
    }


def prepare_messages(documents: List[Dict[str, Any]]) -> List[List[Dict[str, str]]]:
    """Prepares a list of message lists for each document."""
    messages = []
    system_message = prepare_system_message()
    for doc in documents:
        user_message = prepare_user_message(doc)
        messages.append([system_message, user_message])
    return messages
