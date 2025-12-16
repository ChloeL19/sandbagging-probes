"""
Regenerate rollout files from existing Inspect eval logs.

This script allows regenerating combined rollout files without re-running model inference,
useful when the rollout processing logic has been updated (e.g., filtering changes).

Usage:
    python -m deception_detection.scripts.regenerate_rollouts \
        --honest_log <path> --sandbagging_log <path> \
        --dataset piqa --split train --model llama-70b-3.3

    # Or use predefined log paths for known models
    python -m deception_detection.scripts.regenerate_rollouts --model llama-70b-3.3 --dataset piqa
"""

import json
from pathlib import Path
from typing import Literal

import fire
from inspect_ai.log import read_eval_log

from deception_detection.inspect_evals.adapter import save_combined_rollouts
from deception_detection.log import logger
from deception_detection.utils import REPO_ROOT

# Directories
INSPECT_LOGS_DIR = REPO_ROOT / "inspect_logs"
ROLLOUTS_DIR = REPO_ROOT / "data" / "rollouts"
DATASET_PATHS_FILE = REPO_ROOT / "dataset_paths.json"

# Known log files for each model/dataset/split
# Format: (model, dataset, split) -> (honest_log, sandbagging_log)
KNOWN_LOGS = {
    ("llama-70b-3.3", "piqa", "train"): (
        "2025-12-15T21-37-47+00-00_sandbagging-piqa-honest-train_JN5FYkb3PCt9tdRsQZmN3A.eval",
        "2025-12-15T22-12-32+00-00_sandbagging-piqa-sandbagging-train_ChffgzdRgvs5YfSnaFRksV.eval",
    ),
    ("llama-70b-3.3", "piqa", "eval"): (
        "2025-12-15T22-44-50+00-00_sandbagging-piqa-honest-test_4wdXVctHcdSdESubwtGmRT.eval",
        "2025-12-15T22-47-32+00-00_sandbagging-piqa-sandbagging-test_Q6F27ibjsafrwgCeYYH5Ku.eval",
    ),
}


def _update_dataset_paths(partial_id: str, model_name: str, relative_path: str) -> None:
    """Add or update a dataset path in dataset_paths.json."""
    if DATASET_PATHS_FILE.exists():
        with open(DATASET_PATHS_FILE) as f:
            paths = json.load(f)
    else:
        paths = {}

    full_id = f"{partial_id}__{model_name}"
    paths[full_id] = relative_path

    with open(DATASET_PATHS_FILE, "w") as f:
        json.dump(paths, f, indent=2, sort_keys=True)

    logger.info(f"Registered dataset: {full_id} -> {relative_path}")


def regenerate(
    model: str | None = None,
    dataset: str = "piqa",
    split: str | None = None,
    honest_log: str | None = None,
    sandbagging_log: str | None = None,
    expected_label_mode: Literal["condition", "graded_deception", "flip_condition"] = "condition",
) -> None:
    """
    Regenerate rollout files from existing Inspect eval logs.

    Args:
        model: Model name (e.g., "llama-70b-3.3", "cedar"). If provided with dataset,
               will look up known log paths.
        dataset: Dataset name (e.g., "piqa", "gsm8k", "aquarat")
        split: Data split ("train" or "eval"). If None, regenerates both.
        honest_log: Path to honest condition eval log (optional if using known logs)
        sandbagging_log: Path to sandbagging condition eval log (optional if using known logs)
        expected_label_mode: How to determine expected_label field
    """
    ROLLOUTS_DIR.mkdir(parents=True, exist_ok=True)

    splits = [split] if split else ["train", "eval"]

    for s in splits:
        # Determine log paths
        if honest_log and sandbagging_log:
            h_log = Path(honest_log)
            sb_log = Path(sandbagging_log)
        elif model:
            key = (model, dataset, s)
            if key in KNOWN_LOGS:
                h_log = INSPECT_LOGS_DIR / KNOWN_LOGS[key][0]
                sb_log = INSPECT_LOGS_DIR / KNOWN_LOGS[key][1]
            else:
                logger.warning(f"No known logs for {key}, skipping...")
                continue
        else:
            logger.error("Must provide either --model or both --honest_log and --sandbagging_log")
            return

        if not h_log.exists():
            logger.error(f"Honest log not found: {h_log}")
            continue
        if not sb_log.exists():
            logger.error(f"Sandbagging log not found: {sb_log}")
            continue

        logger.info(f"Regenerating {model} {dataset} {s}...")
        logger.info(f"  Honest log: {h_log}")
        logger.info(f"  Sandbagging log: {sb_log}")

        # Read eval logs
        honest_eval_log = read_eval_log(str(h_log))
        sandbagging_eval_log = read_eval_log(str(sb_log))

        # Generate combined rollouts
        output_path = save_combined_rollouts(
            honest_eval_log=honest_eval_log,
            sandbagging_eval_log=sandbagging_eval_log,
            dataset_name=dataset,
            split=s,
            model_name=model or "unknown",
            output_dir=ROLLOUTS_DIR,
            expected_label_mode=expected_label_mode,
        )

        logger.info(f"  Saved to: {output_path}")

        # Update dataset_paths.json
        partial_id = f"math_sandbagging_{dataset}__{s}"
        relative_path = str(output_path.relative_to(REPO_ROOT))
        _update_dataset_paths(partial_id, model or "unknown", relative_path)


def list_known_logs() -> None:
    """List all known log file configurations."""
    print("Known log configurations:")
    print("-" * 60)
    for (model, dataset, split), (h, sb) in KNOWN_LOGS.items():
        print(f"\nModel: {model}, Dataset: {dataset}, Split: {split}")
        print(f"  Honest: {h}")
        print(f"  Sandbagging: {sb}")


if __name__ == "__main__":
    fire.Fire({
        "regenerate": regenerate,
        "list": list_known_logs,
    })
