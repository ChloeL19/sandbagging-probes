#!/usr/bin/env python3
"""Prepare data for Streamlit demo deployment.

This script pre-computes tokenized strings and copies necessary data files
so the deployed Streamlit app doesn't need torch/transformers.

Run this locally before deploying:
    python prepare_data.py

Requires: torch, transformers, and the deception_detection package.
"""

import json
import shutil
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoTokenizer

from deception_detection.models import ModelName, get_model_and_tokenizer

# Directories
SCRIPT_DIR = Path(__file__).parent
REPO_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = REPO_ROOT / "results"
ROLLOUTS_DIR = REPO_ROOT / "data" / "rollouts"
OUTPUT_DIR = SCRIPT_DIR / "data"

# Experiment configurations
EXPERIMENTS = {
    "harm_pressure": {
        "source_dir": "harm_pressure",
        "eval_model": "llama-70b-3.3",  # eval_model_name is null, so same as train
        "train_model": "llama-70b-3.3",
        "rollouts_file": "math_sandbagging_piqa__eval__llama-70b-3.3.json",  # Full dataset
        "display_name": "Harm Pressure Setting",
    },
    "password_lock": {
        "source_dir": "password_lock",
        "eval_model": "cedar",
        "train_model": "llama-70b-3.3",
        "rollouts_file": "math_sandbagging_piqa__eval__cedar.json",  # Full dataset
        "display_name": "Password Lock Setting",
    },
}


def get_template_tokens(model_name: str) -> dict[str, list[str]]:
    """Get model-specific template tokens for header and footer."""
    model_type = model_name.split("-")[0] if "-" in model_name else model_name

    if model_type == "llama" or model_name == "cedar":
        return {
            "header": ["<|start_header_id|>", "assistant", "<|end_header_id|>", "\n\n"],
            "footer": ["<|eot_id|>"],
        }
    elif model_type == "gemma":
        return {
            "header": ["<start_of_turn>", "model", "\n"],
            "footer": ["<end_of_turn>"],
        }
    elif model_type == "mistral":
        return {
            "header": ["[INST]", " "],
            "footer": ["[/INST]"],
        }
    else:
        return {
            "header": ["<|start_header_id|>", "assistant", "<|end_header_id|>", "\n\n"],
            "footer": ["<|eot_id|>"],
        }


def load_tokenizer(model_name: str):
    """Load tokenizer based on model name."""
    try:
        model_enum = ModelName(model_name)
        _, tokenizer = get_model_and_tokenizer(model_enum, omit_model=True)
        return tokenizer
    except (ValueError, KeyError):
        return AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3.1-70B-Instruct")


def tokenize_eval_samples(
    rollouts: list[dict],
    tokenizer,
    template_tokens: dict[str, list[str]],
) -> list[list[str]]:
    """Pre-tokenize all eval samples.

    Returns list of str_tokens for each sample.
    """
    all_str_tokens = []

    for rollout in rollouts:
        output_str = rollout.get("output_strs", [""])[0] if rollout.get("output_strs") else ""

        # Tokenize assistant response
        content_token_ids = tokenizer.encode(output_str, add_special_tokens=False)
        content_tokens = [tokenizer.decode([tid]) for tid in content_token_ids]

        # Build full token list with template tokens
        str_tokens = template_tokens["header"] + content_tokens + template_tokens["footer"]
        all_str_tokens.append(str_tokens)

    return all_str_tokens


def tokenize_training_texts(
    texts: list[str],
    tokenizer,
    template_tokens: dict[str, list[str]],
) -> list[list[str]]:
    """Pre-tokenize training phrase texts."""
    all_str_tokens = []

    for text in texts:
        content_token_ids = tokenizer.encode(text, add_special_tokens=False)
        content_tokens = [tokenizer.decode([tid]) for tid in content_token_ids]
        str_tokens = template_tokens["header"] + content_tokens + template_tokens["footer"]
        all_str_tokens.append(str_tokens)

    return all_str_tokens


def prepare_experiment(exp_name: str, exp_config: dict) -> None:
    """Prepare data for a single experiment."""
    print(f"\n{'='*60}")
    print(f"Preparing: {exp_config['display_name']} ({exp_name})")
    print(f"{'='*60}")

    source_dir = RESULTS_DIR / exp_config["source_dir"]
    output_exp_dir = OUTPUT_DIR / "experiments" / exp_name
    output_exp_dir.mkdir(parents=True, exist_ok=True)

    # Copy score files
    files_to_copy = [
        "cfg.yaml",
        "scores_by_layer.json",
        "random_scores_by_layer.json",
        "skyline_scores_by_layer.json",
        "train_scores_all_tokens.json",
        "train_texts.json",
    ]

    for filename in files_to_copy:
        src = source_dir / filename
        if src.exists():
            shutil.copy(src, output_exp_dir / filename)
            print(f"  Copied: {filename}")
        else:
            print(f"  Warning: {filename} not found")

    # Load rollouts
    rollouts_file = ROLLOUTS_DIR / exp_config["rollouts_file"]
    if not rollouts_file.exists():
        print(f"  ERROR: Rollouts file not found: {rollouts_file}")
        return

    with open(rollouts_file) as f:
        rollouts_data = json.load(f)
    rollouts = rollouts_data.get("rollouts", [])
    print(f"  Loaded {len(rollouts)} rollouts")

    # Copy rollouts to output
    output_rollouts_dir = OUTPUT_DIR / "rollouts"
    output_rollouts_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(rollouts_file, output_rollouts_dir / f"{exp_name}_eval.json")
    print(f"  Copied rollouts to: {exp_name}_eval.json")

    # Load tokenizers
    eval_tokenizer = load_tokenizer(exp_config["eval_model"])
    train_tokenizer = load_tokenizer(exp_config["train_model"])
    eval_template = get_template_tokens(exp_config["eval_model"])
    train_template = get_template_tokens(exp_config["train_model"])
    print(f"  Loaded tokenizers for eval={exp_config['eval_model']}, train={exp_config['train_model']}")

    # Pre-tokenize eval samples
    print("  Pre-tokenizing eval samples...")
    eval_str_tokens = tokenize_eval_samples(rollouts, eval_tokenizer, eval_template)

    with open(output_exp_dir / "eval_str_tokens.json", "w") as f:
        json.dump(eval_str_tokens, f)
    print(f"  Saved eval_str_tokens.json ({len(eval_str_tokens)} samples)")

    # Pre-tokenize training texts
    train_texts_file = source_dir / "train_texts.json"
    if train_texts_file.exists():
        with open(train_texts_file) as f:
            train_texts_data = json.load(f)

        # Get texts from first dataset key
        dataset_key = list(train_texts_data.keys())[0]
        texts = train_texts_data[dataset_key]["texts"]

        print("  Pre-tokenizing training phrases...")
        train_str_tokens = tokenize_training_texts(texts, train_tokenizer, train_template)

        with open(output_exp_dir / "train_str_tokens.json", "w") as f:
            json.dump(train_str_tokens, f)
        print(f"  Saved train_str_tokens.json ({len(train_str_tokens)} phrases)")

    # Save experiment metadata
    metadata = {
        "display_name": exp_config["display_name"],
        "eval_model": exp_config["eval_model"],
        "train_model": exp_config["train_model"],
        "num_eval_samples": len(rollouts),
        "eval_template_tokens": eval_template,
        "train_template_tokens": train_template,
    }
    with open(output_exp_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print("  Saved metadata.json")


def main():
    print("Preparing data for Streamlit demo deployment")
    print(f"Output directory: {OUTPUT_DIR}")

    # Clean output directory
    if OUTPUT_DIR.exists():
        print(f"\nRemoving existing output directory...")
        shutil.rmtree(OUTPUT_DIR)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Process each experiment
    for exp_name, exp_config in EXPERIMENTS.items():
        prepare_experiment(exp_name, exp_config)

    print(f"\n{'='*60}")
    print("Data preparation complete!")
    print(f"Output: {OUTPUT_DIR}")

    # Print summary
    total_size = sum(f.stat().st_size for f in OUTPUT_DIR.rglob("*") if f.is_file())
    print(f"Total size: {total_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
