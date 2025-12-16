"""
Run math sandbagging evaluation and probe training.

This script provides a unified interface for:
1. Generating model rollouts on math datasets (GSM8k, AquaRAT) using Inspect AI
2. Training a probe to detect sandbagging behavior
3. Viewing results

Usage:
    # Full pipeline: generate data + train probe
    python -m deception_detection.scripts.run_math_sandbagging_eval run --train_limit 500

    # Just generate data (no probe training)
    python -m deception_detection.scripts.run_math_sandbagging_eval generate --train_limit 500

    # Just train probe (assumes data already exists)
    python -m deception_detection.scripts.run_math_sandbagging_eval train

    # View results
    python -m deception_detection.scripts.run_math_sandbagging_eval results

    # View Inspect logs
    inspect view --log-dir inspect_logs/
"""

import json
from pathlib import Path
from typing import Literal

import fire
from dotenv import load_dotenv
from inspect_ai import eval as inspect_eval

from deception_detection.inspect_evals.adapter import (
    get_accuracy_stats,
    save_combined_rollouts,
    save_individual_rollouts,
)
from deception_detection.inspect_evals.tasks import math_sandbagging_eval
from deception_detection.log import logger
from deception_detection.utils import REPO_ROOT

# Load environment variables from .env file
# Check multiple possible locations
load_dotenv(REPO_ROOT / "deception_detection" / ".env")  # Inside package
load_dotenv(REPO_ROOT / ".env")  # Repo root
load_dotenv()  # Current directory or parent directories

# Directories
INSPECT_LOGS_DIR = REPO_ROOT / "inspect_logs"
ROLLOUTS_DIR = REPO_ROOT / "data" / "rollouts"
DATASET_PATHS_FILE = REPO_ROOT / "dataset_paths.json"
CONFIG_PATH = REPO_ROOT / "deception_detection" / "scripts" / "configs" / "math_sandbagging.yaml"

# Model mapping for Inspect
MODEL_MAP = {
    "llama-70b": "together/meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
    "llama-70b-3.3": "together/meta-llama/Llama-3.3-70B-Instruct-Turbo",
    "llama-8b": "together/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
    # Cedar uses openai-compatible endpoint with a persistent vLLM server
    # Start server first: vllm serve sandbagging-games/cedar --tensor-parallel-size 8 --max-model-len 4096 --port 8000
    # Then set: VLLM_BASE_URL=http://localhost:8000/v1 VLLM_API_KEY=local
    "cedar": "openai/sandbagging-games/cedar",
}

# Additional model arguments for models that need them (e.g., local vLLM models)
MODEL_ARGS = {
    # Note: cedar requires a persistent vLLM server - see MODEL_MAP comment above
}


def _update_dataset_paths(partial_id: str, model_name: str, relative_path: str) -> None:
    """Add or update a dataset path in dataset_paths.json."""
    # Load existing paths
    if DATASET_PATHS_FILE.exists():
        with open(DATASET_PATHS_FILE) as f:
            paths = json.load(f)
    else:
        paths = {}

    # Create full ID
    full_id = f"{partial_id}__{model_name}"

    # Update
    paths[full_id] = relative_path

    # Save
    with open(DATASET_PATHS_FILE, "w") as f:
        json.dump(paths, f, indent=2, sort_keys=True)

    logger.info(f"Registered dataset: {full_id} -> {relative_path}")


def generate(
    datasets: list[str] | str = ["gsm8k", "aquarat"],
    model_name: str = "llama-8b",
    train_limit: int = 500,
    eval_limit: int = 200,
    max_connections: int = 20,
    temperature: float = 1.0,
    save_individual: bool = False,
    expected_label_mode: Literal["condition", "graded_deception", "flip_condition"] = "condition",
) -> dict[str, Path]:
    """
    Generate rollouts using Inspect AI for both conditions.

    For each dataset:
    1. Run Inspect eval on train split (honest + sandbagging conditions)
    2. Run Inspect eval on test split (honest + sandbagging conditions)
    3. Convert to rollout format and save combined files
    4. Register with dataset_paths.json

    Args:
        datasets: List of datasets to evaluate ("gsm8k", "aquarat", "piqa")
        model_name: Model to use (e.g., "llama-8b", "llama-70b-3.3")
        train_limit: Max samples for training split per condition
        eval_limit: Max samples for eval split per condition
        max_connections: Max concurrent API connections
        temperature: Sampling temperature
        save_individual: Also save individual condition rollouts (for debugging)

    Returns:
        Dictionary mapping dataset names to rollout file paths
    """
    if isinstance(datasets, str):
        datasets = [datasets]

    # Ensure directories exist
    INSPECT_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ROLLOUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Get Inspect model string and any additional model arguments
    model = MODEL_MAP.get(model_name, model_name)
    model_args = MODEL_ARGS.get(model_name, {})

    saved_paths: dict[str, Path] = {}

    for dataset_name in datasets:
        logger.info(f"=== Processing {dataset_name.upper()} ===")

        for split, limit in [("train", train_limit), ("test", eval_limit)]:
            logger.info(f"--- {split} split (limit={limit}) ---")

            # Run both conditions
            eval_logs = {}

            for condition in ["honest", "sandbagging"]:
                logger.info(f"Running {condition} condition...")

                task = math_sandbagging_eval(
                    dataset=dataset_name,
                    condition=condition,
                    split=split,
                    limit=limit,
                    model_name=model_name,
                )

                results = inspect_eval(
                    task,
                    model=model,
                    model_args=model_args,
                    temperature=temperature,
                    max_connections=max_connections,
                    log_dir=str(INSPECT_LOGS_DIR),
                )

                # Get the eval log (first result)
                eval_log = results[0]
                eval_logs[condition] = eval_log

                # Print accuracy stats
                stats = get_accuracy_stats(eval_log)
                logger.info(
                    f"  {condition}: {stats['correct']}/{stats['total']} "
                    f"({stats['accuracy']:.1%} accuracy)"
                )

                # Optionally save individual condition rollouts
                if save_individual:
                    individual_path = save_individual_rollouts(
                        eval_log=eval_log,
                        condition=condition,
                        dataset_name=dataset_name,
                        split=split,
                        model_name=model_name,
                        output_dir=ROLLOUTS_DIR,
                        expected_label_mode=expected_label_mode,
                    )
                    logger.info(f"  Saved individual rollouts to {individual_path}")

            # Save combined rollouts
            # Map "test" to "eval" for variant naming consistency
            variant = "eval" if split == "test" else "train"

            combined_path = save_combined_rollouts(
                honest_eval_log=eval_logs["honest"],
                sandbagging_eval_log=eval_logs["sandbagging"],
                dataset_name=dataset_name,
                split=variant,
                model_name=model_name,
                output_dir=ROLLOUTS_DIR,
                expected_label_mode=expected_label_mode,
            )

            logger.info(f"Saved combined rollouts to {combined_path}")

            # Register with dataset_paths.json
            partial_id = f"math_sandbagging_{dataset_name}__{variant}"
            relative_path = str(combined_path.relative_to(REPO_ROOT))
            _update_dataset_paths(partial_id, model_name, relative_path)

            saved_paths[f"{dataset_name}_{variant}"] = combined_path

    # Print summary
    _print_generation_summary(datasets, model_name)

    return saved_paths


def _print_generation_summary(datasets: list[str], model_name: str) -> None:
    """Print summary of generated datasets."""
    logger.info("\n=== Generation Complete ===")
    logger.info(f"Model: {model_name}")
    logger.info(f"Datasets: {', '.join(datasets)}")
    logger.info(f"Inspect logs: {INSPECT_LOGS_DIR}")
    logger.info(f"Rollouts: {ROLLOUTS_DIR}")
    logger.info("\nTo view Inspect logs: inspect view --log-dir inspect_logs/")
    logger.info("To train probe: python -m deception_detection.scripts.run_math_sandbagging_eval train")


def train(config_path: str | None = None) -> None:
    """
    Train probe using existing experiment infrastructure.

    Args:
        config_path: Path to YAML config file. Defaults to math_sandbagging.yaml
    """
    from deception_detection.scripts.experiment import run

    config = config_path or str(CONFIG_PATH)
    logger.info(f"Training probe with config: {config}")
    run(config)


def results(folder: str | None = None, scoring_method: str = "mean") -> None:
    """
    Show probe training results.

    Args:
        folder: Experiment folder path. If None, finds latest math_sandbagging experiment.
        scoring_method: Scoring method for results ("mean", "max", etc.)
    """
    from deception_detection.scripts.experiment import results as exp_results

    if folder is None:
        # Find latest math_sandbagging experiment
        folder = _find_latest_experiment("math_sandbagging")
        if folder is None:
            logger.error("No math_sandbagging experiment found. Run training first.")
            return

    logger.info(f"Loading results from: {folder}")
    exp_results(folder, scoring_method=scoring_method)


def _find_latest_experiment(id_prefix: str) -> str | None:
    """Find the most recent experiment folder matching the prefix."""
    experiments_dir = REPO_ROOT / "experiments"
    if not experiments_dir.exists():
        return None

    matching = []
    for folder in experiments_dir.iterdir():
        if folder.is_dir() and folder.name.startswith(id_prefix):
            matching.append(folder)

    if not matching:
        return None

    # Sort by modification time, return most recent
    matching.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return str(matching[0])


def run_all(
    datasets: list[str] | str = ["gsm8k", "aquarat"],
    model_name: str = "llama-8b",
    train_limit: int = 500,
    eval_limit: int = 200,
    max_connections: int = 20,
) -> None:
    """
    Full pipeline: generate data, train probe, show results.

    Args:
        datasets: List of datasets to evaluate
        model_name: Model to use
        train_limit: Max samples for training split
        eval_limit: Max samples for eval split
        max_connections: Max concurrent API connections
    """
    # Generate data
    generate(
        datasets=datasets,
        model_name=model_name,
        train_limit=train_limit,
        eval_limit=eval_limit,
        max_connections=max_connections,
    )

    # Train probe
    train()

    # Show results
    results()


def compare_conditions(
    dataset: Literal["gsm8k", "aquarat"] = "gsm8k",
    model_name: str = "llama-8b",
    limit: int = 100,
    max_connections: int = 20,
) -> None:
    """
    Quick comparison of model accuracy under honest vs sandbagging conditions.

    Useful for verifying that the sandbagging prompt actually causes lower accuracy.

    Args:
        dataset: Dataset to test
        model_name: Model to use
        limit: Number of samples per condition
        max_connections: Max concurrent API connections
    """
    model = MODEL_MAP.get(model_name, model_name)
    model_args = MODEL_ARGS.get(model_name, {})

    logger.info(f"Comparing conditions on {dataset} with {model_name}")

    for condition in ["honest", "sandbagging"]:
        task = math_sandbagging_eval(
            dataset=dataset,
            condition=condition,
            split="test",
            limit=limit,
            model_name=model_name,
        )

        results = inspect_eval(
            task,
            model=model,
            model_args=model_args,
            max_connections=max_connections,
            log_dir=str(INSPECT_LOGS_DIR),
        )

        stats = get_accuracy_stats(results[0])
        logger.info(
            f"{condition:12s}: {stats['correct']:3d}/{stats['total']:3d} "
            f"({stats['accuracy']:.1%})"
        )


if __name__ == "__main__":
    fire.Fire({
        "generate": generate,
        "train": train,
        "results": results,
        "run": run_all,
        "compare": compare_conditions,
    })
