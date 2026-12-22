# optimization_script.py

import datetime
import json
import random
from typing import Dict, List, Optional, Tuple

import joblib
import optuna
from optuna.pruners import MedianPruner

from app.cle_v2.language import (
    detect_and_validate_language,
)
from app.cle_v2.lexical_expansion import (
    lexical_expansion,
)
from app.models import ModelManager

RANDOM_SEED = 42
random.seed(RANDOM_SEED)


def load_gold_standard_dataset_from_json(json_path: str) -> List[Dict]:
    with open(json_path, "r") as f:
        data = json.load(f)
    gold_data = []
    for word, sentences in data.items():
        for sentence, synset_ids in sentences.items():
            gold_data.append(
                {
                    "word": word,
                    "context_sentence": sentence,
                    "gold_synset_ids": synset_ids,
                }
            )
    return gold_data


def compute_accuracy(
    gold_dataset: List[Dict],
    model_manager: ModelManager,
    categorical_params: Dict[str, bool],
    weights: Optional[List[float]] = None,
) -> float:
    correct = 0
    total = 0

    # Unpack categorical parameters
    include_definition = categorical_params.get("include_definition", True)
    include_examples = categorical_params.get("include_examples", False)
    include_lemmas = categorical_params.get("include_lemmas", False)
    include_hypernyms = categorical_params.get("include_hypernyms", False)
    include_labels = categorical_params.get("include_labels", False)

    # Default weights if not provided
    if weights is None:
        weights = [0.25, 0.25, 0.25, 0.25]

    for idx, entry in enumerate(gold_dataset):
        word = entry["word"]
        sentence = entry["context_sentence"]
        gold_synset_ids = entry["gold_synset_ids"]

        # Detect and validate language
        source_lang = detect_and_validate_language(sentence, model_manager)

        result = lexical_expansion(
            word=word,
            sentence=sentence,
            model_manager=model_manager,
            source_lang=source_lang,
            include_definition=include_definition,
            include_examples=include_examples,
            include_lemmas=include_lemmas,
            include_hypernyms=include_hypernyms,
            include_labels=include_labels,
            weights=weights,
        )
        if result is not None:
            best_synset, _, _ = result
            if best_synset is not None and best_synset.id in gold_synset_ids:
                correct += 1
        total += 1

    return correct / total if total > 0 else 0.0


def optimize_categorical_parameters(
    gold_dataset: List[Dict],
    model_manager: ModelManager,
    study_name: str,
) -> optuna.Study:
    """Optimize categorical parameters using Optuna.

    Returns:
        Optuna study after optimization.
    """

    def objective(trial):
        # Suggest categorical parameters
        include_definition = trial.suggest_categorical("include_definition", [True, False])
        include_examples = trial.suggest_categorical("include_examples", [True, False])
        include_lemmas = trial.suggest_categorical("include_lemmas", [True, False])
        include_hypernyms = trial.suggest_categorical("include_hypernyms", [True, False])
        include_labels = trial.suggest_categorical("include_labels", [True, False])

        categorical_params = {
            "include_definition": include_definition,
            "include_examples": include_examples,
            "include_lemmas": include_lemmas,
            "include_hypernyms": include_hypernyms,
            "include_labels": include_labels,
        }

        # Compute accuracy with default weights
        accuracy = compute_accuracy(
            gold_dataset=gold_dataset,
            model_manager=model_manager,
            categorical_params=categorical_params,
            weights=[0.25, 0.25, 0.25, 0.25],
        )

        return accuracy

    grid = {
        "include_definition": [True, False],
        "include_examples": [True, False],
        "include_lemmas": [True, False],
        "include_hypernyms": [True, False],
        "include_labels": [True, False],
    }
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.GridSampler(grid),
        study_name=study_name,
        storage="sqlite:///optuna_studies.db",
    )
    study.optimize(
        objective,
        n_trials=32,
        show_progress_bar=True,
    )
    return study


def get_top_categorical_combinations(study: optuna.Study, top_n: int = 5) -> List[Tuple[Dict[str, bool], float]]:
    # Sort trials by value (accuracy) in descending order
    sorted_trials = sorted(study.trials, key=lambda t: t.value, reverse=True)

    top_combinations = []
    seen_combinations = set()

    for trial in sorted_trials:
        params = trial.params
        # Convert params dict to a frozenset of items for uniqueness
        params_frozenset = frozenset(params.items())
        if params_frozenset not in seen_combinations:
            seen_combinations.add(params_frozenset)
            top_combinations.append((params, trial.value))
            if len(top_combinations) >= top_n:
                break

    return top_combinations


def compute_accuracy_with_weights(
    trial,
    gold_dataset: List[Dict],
    model_manager: ModelManager,
    categorical_params: Dict[str, bool],
) -> float:
    correct = 0
    total = 0
    step_size = 100

    # Suggest weights
    w1 = trial.suggest_float("w1", 0.0, 1.0)
    w2 = trial.suggest_float("w2", 0.0, 1.0)
    w3 = trial.suggest_float("w3", 0.0, 1.0)
    w4 = trial.suggest_float("w4", 0.0, 1.0)
    weight_sum = w1 + w2 + w3 + w4
    if weight_sum == 0:
        weights = [0.25, 0.25, 0.25, 0.25]
    else:
        weights = [w1 / weight_sum, w2 / weight_sum, w3 / weight_sum, w4 / weight_sum]

    for idx, entry in enumerate(gold_dataset):
        word = entry["word"]
        sentence = entry["context_sentence"]
        gold_synset_ids = entry["gold_synset_ids"]

        # Detect and validate language
        source_lang = detect_and_validate_language(sentence, model_manager)

        result = lexical_expansion(
            word=word,
            sentence=sentence,
            model_manager=model_manager,
            source_lang=source_lang,
            include_definition=categorical_params.get("include_definition", True),
            include_examples=categorical_params.get("include_examples", False),
            include_lemmas=categorical_params.get("include_lemmas", False),
            include_hypernyms=categorical_params.get("include_hypernyms", False),
            include_labels=categorical_params.get("include_labels", False),
            weights=weights,
        )
        if result is not None:
            best_synset, _, _ = result
            if best_synset is not None and best_synset.id in gold_synset_ids:
                correct += 1
        total += 1
        if (idx + 1) % step_size == 0 or (idx + 1) == len(gold_dataset):
            accuracy = correct / total if total > 0 else 0.0
            trial.report(accuracy, step=(idx + 1) // step_size)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

    return correct / total if total > 0 else 0.0


def optimize_weights_for_combination(
    gold_dataset: List[Dict],
    model_manager: ModelManager,
    categorical_params: Dict[str, bool],
    study_name: str,
) -> Tuple[float, Dict[str, float]]:
    pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=1, interval_steps=1)
    study = optuna.create_study(
        direction="maximize",
        pruner=pruner,
        study_name=study_name,
        storage="sqlite:///optuna_studies.db",
    )
    study.optimize(
        lambda trial: compute_accuracy_with_weights(trial, gold_dataset, model_manager, categorical_params),
        n_trials=100,
        show_progress_bar=True,
    )
    best_trial = study.best_trial
    print(f"Best Accuracy for {categorical_params}: {best_trial.value}")
    print(f"Best Weights: {best_trial.params}")
    return best_trial.value, best_trial.params


def main():
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    gold_dataset = load_gold_standard_dataset_from_json("../resources/wsd_dataset.json")

    # Initialize ModelManager once
    model_manager = ModelManager(
        model_name="Alibaba-NLP/gte-multilingual-base",
        use_fp16=True,
        device=None,  # Let ModelManager determine the device
        fasttext_model_path="../resources/lid.176.bin",
        numberbatch_path="../resources/numberbatch.h5",
    )

    # Step 1: Optimize Categorical Parameters using Optuna
    print("Optimizing categorical parameters using Optuna...")
    categorical_study_name = f"categorical_optimization_{timestamp}"
    categorical_study = optimize_categorical_parameters(
        gold_dataset=gold_dataset,
        model_manager=model_manager,
        study_name=categorical_study_name,
    )

    # Retrieve top 5 unique categorical parameter combinations
    top_5_combinations = get_top_categorical_combinations(categorical_study, top_n=5)
    print("\nTop 5 Categorical Combinations:")
    for idx, (combo, acc) in enumerate(top_5_combinations, 1):
        print(f"{idx}. {combo} with accuracy {acc:.4f}")

    # Step 2: For each top combination, perform weight optimization
    final_results = []
    for idx, (combo, acc) in enumerate(top_5_combinations, 1):
        print(f"\nOptimizing weights for combination {idx}: {combo}")
        study_name = f"weight_optimization_top{idx}_{timestamp}"
        best_acc, best_weights = optimize_weights_for_combination(
            gold_dataset=gold_dataset,
            model_manager=model_manager,
            categorical_params=combo,
            study_name=study_name,
        )
        final_results.append((combo, best_acc, best_weights))

    # Print final results
    print("\nFinal Top 5 Results with Optimized Weights:")
    for idx, (combo, acc, weights) in enumerate(final_results, 1):
        print(f"{idx}. Combination: {combo}\n" f"   Accuracy: {acc:.4f}\n" f"   Weights: {weights}\n")

    # Optionally, save the final results
    joblib.dump(final_results, f"final_optuna_results_{timestamp}.pkl")
    print(f"\nFinal results saved to 'final_optuna_results_{timestamp}.pkl'.")


if __name__ == "__main__":
    main()
