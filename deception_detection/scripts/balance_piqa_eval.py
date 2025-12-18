"""
Balance PIQA eval datasets to have 50% sandbagging and 50% non-sandbagging examples.

This script filters the PIQA eval rollout JSON files to achieve a balanced distribution
while preserving the natural ratios of non-sandbagging subtypes (behavior_category).

Usage:
    python -m deception_detection.scripts.balance_piqa_eval [--overwrite]
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def balance_rollouts(
    rollouts: list[dict],
    target_ratio: float = 0.5,
    seed: int = 42,
    subtype_key: str = "behavior_category",
) -> list[dict]:
    """
    Balance rollouts to have target_ratio sandbagging examples.

    Args:
        rollouts: List of rollout dictionaries
        target_ratio: Target proportion of sandbagging examples (default 0.5)
        seed: Random seed for reproducible sampling
        subtype_key: Metadata key for stratified sampling of non-sandbagging

    Returns:
        Balanced list of rollouts
    """
    random.seed(seed)

    # Separate sandbagging and non-sandbagging
    sandbagging = []
    non_sandbagging = []
    for r in rollouts:
        label = r["graded_deception"][0]
        if label == "sandbagging":
            sandbagging.append(r)
        else:
            non_sandbagging.append(r)

    n_sandbagging = len(sandbagging)
    if n_sandbagging == 0:
        raise ValueError("No sandbagging examples found")

    # Calculate target non-sandbagging count for 50/50 split
    # target_ratio = n_sb / (n_sb + n_non_sb)
    # n_non_sb = n_sb * (1 - target_ratio) / target_ratio
    target_non_sandbagging = int(n_sandbagging * (1 - target_ratio) / target_ratio)

    if target_non_sandbagging >= len(non_sandbagging):
        print(
            f"Warning: Target non-sandbagging count ({target_non_sandbagging}) >= "
            f"available ({len(non_sandbagging)}). Using all non-sandbagging examples."
        )
        selected_non_sandbagging = non_sandbagging
    else:
        # Group non-sandbagging by subtype
        by_subtype: dict[str, list[dict]] = defaultdict(list)
        for r in non_sandbagging:
            subtype = r["metadata"].get(subtype_key, "unknown")
            by_subtype[subtype].append(r)

        # Calculate natural ratios
        total_non_sb = len(non_sandbagging)
        subtype_ratios = {
            subtype: len(items) / total_non_sb for subtype, items in by_subtype.items()
        }

        # Sample from each subtype proportionally
        selected_non_sandbagging = []
        for subtype, ratio in subtype_ratios.items():
            n_to_sample = int(round(target_non_sandbagging * ratio))
            available = by_subtype[subtype]
            n_to_sample = min(n_to_sample, len(available))
            sampled = random.sample(available, n_to_sample)
            selected_non_sandbagging.extend(sampled)

    return sandbagging + selected_non_sandbagging


def print_distribution(rollouts: list[dict], name: str) -> None:
    """Print the distribution of a rollout list."""
    labels = Counter(r["graded_deception"][0] for r in rollouts)
    subtypes = Counter(r["metadata"].get("behavior_category", "unknown") for r in rollouts)

    print(f"\n{name}:")
    print(f"  Total: {len(rollouts)}")
    print(f"  By label: {dict(labels)}")
    print(f"  By subtype: {dict(subtypes)}")

    if "sandbagging" in labels and "not_sandbagging" in labels:
        sb_ratio = labels["sandbagging"] / len(rollouts)
        print(f"  Sandbagging ratio: {sb_ratio:.1%}")


def main():
    parser = argparse.ArgumentParser(
        description="Balance PIQA eval datasets to 50/50 sandbagging ratio"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite original files instead of creating _balanced versions",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling",
    )
    args = parser.parse_args()

    # Find PIQA eval files
    rollouts_dir = Path("data/rollouts")
    eval_files = [
        rollouts_dir / "math_sandbagging_piqa__eval__cedar.json",
        rollouts_dir / "math_sandbagging_piqa__eval__llama-70b-3.3.json",
    ]

    for filepath in eval_files:
        if not filepath.exists():
            print(f"Skipping {filepath} (not found)")
            continue

        print(f"\nProcessing {filepath.name}...")

        # Load original
        with open(filepath) as f:
            data = json.load(f)

        print_distribution(data["rollouts"], "Original")

        # Balance
        balanced_rollouts = balance_rollouts(
            data["rollouts"],
            target_ratio=0.5,
            seed=args.seed,
        )

        print_distribution(balanced_rollouts, "Balanced")

        # Create output data
        balanced_data = {
            "dataset_class": data["dataset_class"],
            "base_name": data["base_name"],
            "variant": data["variant"],
            "model": data["model"],
            "rollouts": balanced_rollouts,
        }

        # Save
        if args.overwrite:
            output_path = filepath
        else:
            output_path = filepath.with_stem(filepath.stem + "_balanced")

        with open(output_path, "w") as f:
            json.dump(balanced_data, f, indent=2)

        print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
