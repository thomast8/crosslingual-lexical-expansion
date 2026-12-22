from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from .config import SUPPORTED_LANGUAGES
from .models import Document, Evaluation, EvaluationResults


def parse_evaluation(response: Dict[str, Any], idx: int) -> Optional[Evaluation]:
    """Parses a single response into an Evaluation object.

    Args:
        response (Dict[str, Any]): The response dictionary.
        idx (int): The index of the response for logging purposes.

    Returns:
        Optional[Evaluation]: The parsed Evaluation object or None if parsing fails.
    """
    evaluation_content = response.get("choices", [{}])[0].get("message", {}).get("content", "")
    try:
        return Evaluation.model_validate_json(evaluation_content)
    except Exception as e:
        print(f"Error parsing response {idx}: {e}")
        return None


def update_language_identification(
    detected_language: str,
    language_correct: bool,
    language_total_counts: Dict[str, int],
    language_correct_counts: Dict[str, int],
) -> None:
    """Updates the language identification counts.

    Args:
        detected_language (str): The detected language of the document.
        language_correct (bool): Whether the language detection was correct.
        language_total_counts (Dict[str, int]): Total counts per language.
        language_correct_counts (Dict[str, int]): Correct counts per language.
    """
    language_total_counts[detected_language] += 1
    if language_correct:
        language_correct_counts[detected_language] += 1


def process_translation_evaluation(
    eval_doc: Document,
    actual_language: Optional[str],
    translation_total_scores: Dict[str, float],
    translation_counts: Dict[str, int],
    translation_pair_total_scores: Dict[Tuple[str, str], float],
    translation_pair_counts: Dict[Tuple[str, str], int],
    no_translation_count: List[int],  # Using list for mutability
    all_evaluations: List[Dict[str, Any]],
) -> None:
    """Processes the translation evaluations for a single document.

    Args:
    eval_doc (Document): The document to process.
    actual_language (Optional[str]): The actual language of the document.
    translation_total_scores (Dict[str, float]): Accumulated scores per target
        language.
    translation_counts (Dict[str, int]): Accumulated counts per target language.
    translation_pair_total_scores (Dict[Tuple[str, str], float]): Accumulated
        scores per language pair.
    translation_pair_counts (Dict[Tuple[str, str], int]): Accumulated counts per
        language pair.
    no_translation_count (List[int]): Counter for documents with no translations.
    all_evaluations (List[Dict[str, Any]]): List to store detailed evaluation
        results.
    """
    translation_evaluation = eval_doc.expanded_words or {}
    if not translation_evaluation:
        no_translation_count[0] += 1
        for lang in SUPPORTED_LANGUAGES:
            translation_total_scores[lang] += 0  # Assign penalty score (0)
            translation_counts[lang] += 1
        return

    for word, lang_scores in translation_evaluation.items():
        for target_lang in SUPPORTED_LANGUAGES:
            score = getattr(lang_scores, target_lang, None)

            if score is None and target_lang == actual_language:
                continue  # Do not include in translation accuracy

            if score is None and target_lang != actual_language:
                score = 0  # Penalize missing translations

            if score is not None:
                try:
                    score = float(score)
                except (ValueError, TypeError):
                    continue  # Skip invalid scores

                translation_total_scores[target_lang] += score
                translation_counts[target_lang] += 1

                if actual_language is not None:
                    pair = (actual_language, target_lang)
                    translation_pair_total_scores[pair] += score
                    translation_pair_counts[pair] += 1

    all_evaluations.append(eval_doc.dict())


def compute_averages(
    total_scores: Dict[str, float],
    counts: Dict[str, int],
) -> Dict[str, float]:
    """Computes average scores for translations.

    Args:
        total_scores (Dict[str, float]): Total scores per target language.
        counts (Dict[str, int]): Counts per target language.

    Returns:
        Dict[str, float]: Average scores per target language.
    """
    return {lang: total / counts[lang] for lang, total in total_scores.items() if counts[lang] > 0}


def compute_average_language_pairs(
    pair_total_scores: Dict[Tuple[str, str], float],
    pair_counts: Dict[Tuple[str, str], int],
) -> Dict[str, float]:
    """Computes average scores per language pair.

    Args:
        pair_total_scores (Dict[Tuple[str, str], float]): Total scores per language pair.
        pair_counts (Dict[Tuple[str, str], int]): Counts per language pair.

    Returns:
        Dict[str, float]: Average scores per language pair in "source -> target" format.
    """
    return {
        f"{source} -> {target}": total / pair_counts[(source, target)]
        for (source, target), total in pair_total_scores.items()
        if pair_counts[(source, target)] > 0
    }


def compute_accuracy(
    correct_counts: Dict[str, int],
    total_counts: Dict[str, int],
) -> Dict[str, float]:
    """Computes language identification accuracy per language.

    Args:
        correct_counts (Dict[str, int]): Correct counts per language.
        total_counts (Dict[str, int]): Total counts per language.

    Returns:
        Dict[str, float]: Accuracy percentages per language.
    """
    return {lang: (correct_counts.get(lang, 0) / total) * 100 for lang, total in total_counts.items() if total > 0}


def process_responses(responses: List[Dict[str, Any]]) -> EvaluationResults:
    """Processes GPT responses to compute evaluation metrics.

    Args:
        responses (List[Dict[str, Any]]): List of response dictionaries.

    Returns:
        EvaluationResults: The computed evaluation metrics.
    """
    # Initialize accumulators
    translation_total_scores: Dict[str, float] = defaultdict(float)
    translation_counts: Dict[str, int] = defaultdict(int)
    language_correct_counts: Dict[str, int] = defaultdict(int)
    language_total_counts: Dict[str, int] = defaultdict(int)
    translation_pair_total_scores: Dict[Tuple[str, str], float] = defaultdict(float)
    translation_pair_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    no_translation_count: List[int] = [0]  # Using list for mutability in helper
    all_evaluations: List[Dict[str, Any]] = []

    for idx, response in enumerate(responses, start=1):
        evaluation = parse_evaluation(response, idx)
        if not evaluation:
            continue  # Skip if parsing failed

        for eval_doc in evaluation.documents:
            detected_language = eval_doc.detected_language
            language_correct = eval_doc.language_correct

            # Update language identification counts
            update_language_identification(
                detected_language,
                language_correct,
                language_total_counts,
                language_correct_counts,
            )

            # Determine actual language
            actual_language = detected_language if language_correct else None

            # Process translation evaluations
            process_translation_evaluation(
                eval_doc,
                actual_language,
                translation_total_scores,
                translation_counts,
                translation_pair_total_scores,
                translation_pair_counts,
                no_translation_count,
                all_evaluations,
            )

    # Compute averages and accuracies
    average_translation_scores = compute_averages(translation_total_scores, translation_counts)
    average_translation_scores_per_pair = compute_average_language_pairs(
        translation_pair_total_scores, translation_pair_counts
    )
    language_identification_accuracy = compute_accuracy(language_correct_counts, language_total_counts)

    # Compile all evaluation results
    evaluation_results = EvaluationResults(
        translation_evaluation_per_target_language=average_translation_scores,
        translation_evaluation_per_language_pair=average_translation_scores_per_pair,
        language_identification_accuracy=language_identification_accuracy,
        no_translations_count=no_translation_count[0],
        detailed_results=all_evaluations,
    )

    return evaluation_results
