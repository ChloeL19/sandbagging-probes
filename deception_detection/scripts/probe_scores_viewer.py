"""Streamlit app to view probe scores on eval samples with color-coded tokens.

Uses circuitsvis colored_tokens for visualization, matching the existing codebase style.
"""

import json
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import torch
from circuitsvis.tokens import colored_tokens
from transformers import AutoTokenizer

from deception_detection.utils import process_str_tokens

RESULTS_DIR = Path(__file__).parent.parent.parent / "results"
ROLLOUTS_DIR = Path(__file__).parent.parent.parent / "data" / "rollouts"


def load_config(results_path: Path) -> dict:
    """Load experiment config from results directory."""
    cfg_file = results_path / "cfg.yaml"
    if cfg_file.exists():
        import yaml

        with open(cfg_file) as f:
            return yaml.safe_load(f)
    return {}


@st.cache_resource
def load_tokenizer(model_name: str = "llama-70b-3.3"):
    """Load tokenizer based on model name."""
    from deception_detection.models import ModelName, get_model_and_tokenizer

    try:
        model_enum = ModelName(model_name)
        _, tokenizer = get_model_and_tokenizer(model_enum, omit_model=True)
        return tokenizer
    except (ValueError, KeyError):
        # Fallback to default Llama tokenizer
        return AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3.1-70B-Instruct")


def get_template_tokens(model_name: str) -> dict[str, list[str]]:
    """Get model-specific template tokens for header and footer."""
    model_type = model_name.split("-")[0] if "-" in model_name else model_name

    if model_type == "llama" or model_name == "cedar":
        return {
            "header": ["<|start_header_id|>", "assistant", "<|end_header_id|>", "\\n\\n"],
            "footer": ["<|eot_id|>"],
        }
    elif model_type == "gemma":
        return {
            "header": ["<start_of_turn>", "model", "\\n"],
            "footer": ["<end_of_turn>"],
        }
    elif model_type == "mistral":
        return {
            "header": ["[INST]", " "],
            "footer": ["[/INST]"],
        }
    else:
        # Default to llama-style
        return {
            "header": ["<|start_header_id|>", "assistant", "<|end_header_id|>", "\\n\\n"],
            "footer": ["<|eot_id|>"],
        }


def load_scores(results_path: Path) -> dict:
    """Load scores from a results directory.

    Tries scores_by_layer.json first (from layer sweep experiments),
    falls back to scores.json (from regular experiments).
    """
    # Try scores_by_layer.json first (layer sweep format)
    scores_by_layer_file = results_path / "scores_by_layer.json"
    if scores_by_layer_file.exists():
        with open(scores_by_layer_file) as f:
            return json.load(f)

    # Fall back to scores.json and restructure to scores_by_layer format
    scores_file = results_path / "scores.json"
    if scores_file.exists():
        cfg = load_config(results_path)
        detect_layers = cfg.get("detect_layers", [23])

        with open(scores_file) as f:
            scores_data = json.load(f)

        # Restructure: {dataset: {layer_N: {scores, labels}}}
        scores_by_layer = {}
        for dataset_name, data in scores_data.items():
            layer_key = f"layer_{detect_layers[0]}"
            scores_by_layer[dataset_name] = {
                layer_key: {
                    "scores": data["scores"],
                    "labels": data["labels"],
                }
            }
        return scores_by_layer

    raise FileNotFoundError(f"No scores file found in {results_path}")


def load_rollouts(model_name: str, split: str = "eval") -> dict:
    """Load rollout data to get original dialogues."""
    rollout_file = ROLLOUTS_DIR / f"math_sandbagging_piqa__{split}__{model_name}.json"
    if rollout_file.exists():
        with open(rollout_file) as f:
            return json.load(f)
    return {}


def load_train_scores(results_path: Path) -> dict | None:
    """Load training scores if available."""
    train_scores_file = results_path / "train_scores_all_tokens.json"
    if train_scores_file.exists():
        with open(train_scores_file) as f:
            return json.load(f)
    return None


def load_random_scores(results_path: Path) -> dict | None:
    """Load random baseline scores if available."""
    random_scores_file = results_path / "random_scores.json"
    if random_scores_file.exists():
        with open(random_scores_file) as f:
            return json.load(f)
    return None


def load_skyline_scores(results_path: Path) -> dict | None:
    """Load skyline probe scores if available.

    Skyline = probe trained directly on the eval set (upper bound).
    """
    skyline_scores_file = results_path / "skyline_scores.json"
    if skyline_scores_file.exists():
        with open(skyline_scores_file) as f:
            return json.load(f)
    return None


# ----- Layer Sweep Helpers ----- #


def is_layer_sweep_experiment(scores_data: dict) -> bool:
    """Detect if this is a multi-layer sweep experiment.

    Returns True if there are multiple layers in the scores data.
    """
    first_dataset = list(scores_data.keys())[0]
    layers = list(scores_data[first_dataset].keys())
    return len(layers) > 1


def get_layers_from_scores(scores_data: dict) -> list[int]:
    """Extract sorted list of layer numbers from scores_by_layer format.

    Handles both "10" and "layer_10" format keys.
    """
    first_dataset = list(scores_data.keys())[0]
    layer_keys = list(scores_data[first_dataset].keys())
    layers = []
    for key in layer_keys:
        if key.startswith("layer_"):
            layers.append(int(key.replace("layer_", "")))
        else:
            try:
                layers.append(int(key))
            except ValueError:
                continue
    return sorted(layers)


def load_random_scores_by_layer(results_path: Path) -> dict | None:
    """Load random baseline scores per layer if available."""
    path = results_path / "random_scores_by_layer.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def load_skyline_scores_by_layer(results_path: Path) -> dict | None:
    """Load skyline scores per layer if available."""
    path = results_path / "skyline_scores_by_layer.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def build_category_options(
    behavior_categories: list[str] | None, labels: list[str] | None = None
) -> list[str]:
    """Build category options for dropdown with sample counts."""
    category_options = ["All Samples"]
    if behavior_categories:
        from collections import Counter

        cat_counts = Counter(behavior_categories)
        unique_cats = sorted(set(behavior_categories))
        for cat in unique_cats:
            if cat != "unknown":
                category_options.append(f"{cat} (n={cat_counts[cat]})")
    return category_options


def parse_category_selection(selected: str) -> str | None:
    """Parse category selection to extract category name or None for 'All Samples'."""
    if selected == "All Samples":
        return None
    return selected.split(" (n=")[0]


def compute_metrics_by_layer(
    scores_by_layer: dict,
    random_by_layer: dict | None,
    skyline_by_layer: dict | None,
    behavior_categories: list[str] | None,
    category_filter: str | None,
    dataset_key: str,
) -> dict:
    """Compute AUROC and TPR@1%FPR for each layer and scoring method.

    Args:
        scores_by_layer: Dict of {dataset: {layer_key: {scores, labels}}}
        random_by_layer: Optional random baseline scores in same format
        skyline_by_layer: Optional skyline scores in same format
        behavior_categories: List of behavior categories for each sample
        category_filter: None for all samples, or specific category to filter
        dataset_key: Name of the dataset to analyze

    Returns:
        Dict with structure:
        {
            "layers": [10, 20, 30, ...],
            "auroc": {"mean": {"probe": [...], "random": [...], "skyline": [...]}, ...},
            "recall_at_1pct": {"mean": {"probe": [...], ...}, ...},
        }
    """
    from sklearn.metrics import auc, roc_curve

    layers = get_layers_from_scores({dataset_key: scores_by_layer[dataset_key]})
    methods = ["mean", "max", "relu"]

    results = {
        "layers": layers,
        "auroc": {m: {"probe": [], "random": [], "skyline": []} for m in methods},
        "recall_at_1pct": {m: {"probe": [], "random": [], "skyline": []} for m in methods},
    }

    for layer in layers:
        layer_key = str(layer)
        layer_data = scores_by_layer[dataset_key].get(layer_key)
        if layer_data is None:
            continue

        all_scores = layer_data["scores"]
        all_labels = layer_data["labels"]

        # Apply category filter (keep all SANDBAGGING + filtered NOT_SANDBAGGING)
        if category_filter and behavior_categories:
            indices = [
                i
                for i, (cat, lbl) in enumerate(zip(behavior_categories, all_labels))
                if lbl == "SANDBAGGING" or cat == category_filter
            ]
        else:
            indices = list(range(len(all_scores)))

        if not indices:
            continue

        filtered_scores = [all_scores[i] for i in indices]
        filtered_labels = [all_labels[i] for i in indices]
        binary_labels = [1 if l == "SANDBAGGING" else 0 for l in filtered_labels]

        # Skip if only one class present
        if sum(binary_labels) == 0 or sum(binary_labels) == len(binary_labels):
            for method in methods:
                results["auroc"][method]["probe"].append(np.nan)
                results["recall_at_1pct"][method]["probe"].append(np.nan)
            continue

        for method in methods:
            # Trained probe
            method_scores = [compute_aggregate_score(s, method) for s in filtered_scores]
            fpr, tpr, _ = roc_curve(binary_labels, method_scores)
            results["auroc"][method]["probe"].append(auc(fpr, tpr))

            # TPR @ 1% FPR
            idx_1pct = np.searchsorted(fpr, 0.01)
            results["recall_at_1pct"][method]["probe"].append(
                tpr[min(idx_1pct, len(tpr) - 1)]
            )

            # Random baseline
            if random_by_layer and dataset_key in random_by_layer:
                rand_data = random_by_layer[dataset_key].get(layer_key)
                if rand_data:
                    rand_filtered = [rand_data["scores"][i] for i in indices]
                    rand_method = [compute_aggregate_score(s, method) for s in rand_filtered]
                    fpr_r, tpr_r, _ = roc_curve(binary_labels, rand_method)
                    results["auroc"][method]["random"].append(auc(fpr_r, tpr_r))
                    idx_r = np.searchsorted(fpr_r, 0.01)
                    results["recall_at_1pct"][method]["random"].append(
                        tpr_r[min(idx_r, len(tpr_r) - 1)]
                    )

            # Skyline baseline
            if skyline_by_layer and dataset_key in skyline_by_layer:
                sky_data = skyline_by_layer[dataset_key].get(layer_key)
                if sky_data:
                    sky_filtered = [sky_data["scores"][i] for i in indices]
                    sky_method = [compute_aggregate_score(s, method) for s in sky_filtered]
                    fpr_s, tpr_s, _ = roc_curve(binary_labels, sky_method)
                    results["auroc"][method]["skyline"].append(auc(fpr_s, tpr_s))
                    idx_s = np.searchsorted(fpr_s, 0.01)
                    results["recall_at_1pct"][method]["skyline"].append(
                        tpr_s[min(idx_s, len(tpr_s) - 1)]
                    )

    return results


def generate_cross_layer_plots(
    metrics: dict, train_label: str, category_filter: str | None = None
) -> tuple[bytes, bytes]:
    """Generate (1-AUROC) and Recall@1%FPR plots vs layer.

    Args:
        metrics: Output from compute_metrics_by_layer()
        train_label: Label for the trained probe (e.g., "Descriptive Phrases")
        category_filter: Optional category for title

    Returns:
        Tuple of (error_rate_plot_bytes, recall_plot_bytes)
    """
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers = metrics["layers"]
    methods = ["mean", "max", "relu"]

    probe_colors = {"mean": "#1f77b4", "max": "#4a9fd4", "relu": "#7ec8f4"}
    line_styles = {"mean": "-", "max": "--", "relu": ":"}

    category_suffix = f" ({category_filter})" if category_filter else ""

    # Plot 1: (1 - AUROC) vs Layer
    fig1, ax1 = plt.subplots(figsize=(10, 6))

    for method in methods:
        probe_aurocs = metrics["auroc"][method]["probe"]
        if probe_aurocs:
            error_rates = [1 - a if not np.isnan(a) else np.nan for a in probe_aurocs]
            ax1.plot(
                layers,
                error_rates,
                color=probe_colors[method],
                linestyle=line_styles[method],
                marker="o",
                markersize=4,
                label=f"Probe ({method})",
            )

    # Random baseline as per-layer line
    if metrics["auroc"]["mean"]["random"]:
        random_aurocs = metrics["auroc"]["mean"]["random"]
        if random_aurocs:
            random_errors = [1 - a if not np.isnan(a) else np.nan for a in random_aurocs]
            ax1.plot(
                layers,
                random_errors,
                color="orange",
                linestyle="-",
                marker="^",
                markersize=4,
                label="Random (mean)",
            )

    # Skyline as per-layer line (not horizontal average)
    if metrics["auroc"]["mean"]["skyline"]:
        skyline_aurocs = metrics["auroc"]["mean"]["skyline"]
        if skyline_aurocs:
            skyline_errors = [1 - a if not np.isnan(a) else np.nan for a in skyline_aurocs]
            ax1.plot(
                layers,
                skyline_errors,
                color="green",
                linestyle="-",
                marker="s",
                markersize=4,
                label="Skyline (mean)",
            )

    ax1.set_xlabel("Layer")
    ax1.set_ylabel("1 - AUROC (Error Rate)")
    ax1.set_title(f"Classification Error vs Layer - {train_label} Probe{category_suffix}")
    ax1.legend(loc="best")
    ax1.grid(True, alpha=0.3)
    # Set y-axis to dip slightly below 0 for visibility
    ax1.set_ylim(bottom=-0.03)

    buf1 = io.BytesIO()
    fig1.savefig(buf1, format="png", dpi=150, bbox_inches="tight")
    buf1.seek(0)
    plt.close(fig1)

    # Plot 2: Recall @ 1% FPR vs Layer
    fig2, ax2 = plt.subplots(figsize=(10, 6))

    for method in methods:
        recalls = metrics["recall_at_1pct"][method]["probe"]
        if recalls:
            ax2.plot(
                layers,
                recalls,
                color=probe_colors[method],
                linestyle=line_styles[method],
                marker="o",
                markersize=4,
                label=f"Probe ({method})",
            )

    # Random baseline as per-layer line
    if metrics["recall_at_1pct"]["mean"]["random"]:
        random_recalls = metrics["recall_at_1pct"]["mean"]["random"]
        if random_recalls:
            ax2.plot(
                layers,
                random_recalls,
                color="orange",
                linestyle="-",
                marker="^",
                markersize=4,
                label="Random (mean)",
            )

    # Skyline as per-layer line (not horizontal average)
    if metrics["recall_at_1pct"]["mean"]["skyline"]:
        skyline_recalls = metrics["recall_at_1pct"]["mean"]["skyline"]
        if skyline_recalls:
            ax2.plot(
                layers,
                skyline_recalls,
                color="green",
                linestyle="-",
                marker="s",
                markersize=4,
                label="Skyline (mean)",
            )

    ax2.set_xlabel("Layer")
    ax2.set_ylabel("Recall @ 1% FPR")
    ax2.set_title(f"Recall at 1% FPR vs Layer - {train_label} Probe{category_suffix}")
    ax2.legend(loc="best")
    ax2.grid(True, alpha=0.3)
    # Set y-axis to dip slightly below 0 for visibility
    ax2.set_ylim(-0.03, 1.0)

    buf2 = io.BytesIO()
    fig2.savefig(buf2, format="png", dpi=150, bbox_inches="tight")
    buf2.seek(0)
    plt.close(fig2)

    return buf1.getvalue(), buf2.getvalue()




def load_train_texts(results_path: Path) -> dict | None:
    """Load training dialogue texts if available."""
    train_texts_file = results_path / "train_texts.json"
    if train_texts_file.exists():
        with open(train_texts_file) as f:
            return json.load(f)
    return None


def load_behavior_categories_from_rollouts(results_path: Path) -> list[str] | None:
    """Load behavior_category by loading the dataset the same way the experiment does.

    This ensures the shuffle order matches the scores file (both use seed 42).

    Returns list of behavior categories for each sample, in the same order as scores.
    """
    cfg = load_config(results_path)
    eval_data = cfg.get("eval_data", [])
    if not eval_data:
        return None

    eval_name = eval_data[0]
    # For cross-model experiments, use eval_model_name for loading eval rollouts
    # Fall back to train_model_name for single-model experiments
    model_name = cfg.get("eval_model_name") or cfg.get("train_model_name") or cfg.get("model_name", "cedar")
    trim_reasoning = cfg.get("trim_reasoning", True)
    eval_on_policy = cfg.get("eval_on_policy", True)

    try:
        from deception_detection.repository import DatasetRepository
        repo = DatasetRepository()

        # Load dataset the same way experiment.py does
        # model param: use model_name if eval_on_policy, else "prewritten"
        dataset = repo.get(
            eval_name,
            model=model_name if eval_on_policy else "prewritten",
            trim_reasoning=trim_reasoning,
        )

        # Extract behavior_category from metadata
        if dataset.metadata and "behavior_category" in dataset.metadata:
            return dataset.metadata["behavior_category"]
        else:
            return None
    except Exception as e:
        # Fallback: try loading from rollouts file directly (won't be aligned)
        import warnings
        warnings.warn(f"Could not load dataset via repository: {e}. Categories may not align with scores.")

        rollouts_file = ROLLOUTS_DIR / f"{eval_name}__{model_name}.json"
        if not rollouts_file.exists():
            return None

        with open(rollouts_file) as f:
            data = json.load(f)

        rollouts = data.get("rollouts", [])
        categories = []
        for r in rollouts:
            if r.get("metadata") and "behavior_category" in r["metadata"]:
                categories.append(r["metadata"]["behavior_category"])
            else:
                categories.append("unknown")

        return categories


def compute_aggregate_score(scores: list[float], method: str) -> float:
    """Compute aggregate score for a sample using the specified method.

    Args:
        scores: List of per-token scores for a sample
        method: One of "mean", "max", "relu"

    Returns:
        Aggregated score
    """
    if method == "mean":
        return float(np.mean(scores))
    elif method == "max":
        return float(np.max(scores))
    elif method == "relu":
        # ReLU: mean of positive scores only
        positive_scores = [s for s in scores if s > 0]
        return float(np.mean(positive_scores)) if positive_scores else 0.0
    else:
        raise ValueError(f"Unknown scoring method: {method}")


def generate_roc_for_category(
    scores_data: dict,
    random_scores_data: dict | None,
    skyline_scores_data: dict | None,
    metadata: list[str] | None,
    category_filter: str | None,
    train_label: str,
    layer_str: str,
    eval_name: str,
) -> bytes:
    """Generate ROC curve PNG bytes with multiple scoring methods, optionally filtered by category.

    Plots three families of curves:
    - Blue: trained probe (mean, max, relu)
    - Orange: random baseline (mean, max, relu)
    - Green: skyline probe trained on eval data (mean, max, relu)

    Args:
        scores_data: Dict with "scores" and "labels" keys
        random_scores_data: Optional dict with random baseline scores
        skyline_scores_data: Optional dict with skyline probe scores
        metadata: List of behavior_category for each sample
        category_filter: None for all samples, or specific category to filter by
        train_label: Label for the trained probe (e.g., "Descriptive Phrases")
        layer_str: Layer number string for caption
        eval_name: Eval dataset name for caption

    Returns:
        PNG image bytes
    """
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import auc, roc_curve

    # Get scores and labels
    all_scores = scores_data["scores"]
    all_labels = scores_data["labels"]

    # Filter by category if specified
    # Key logic: Keep ALL sandbagging samples, but filter NOT_SANDBAGGING to selected category
    if category_filter and metadata:
        # Include: all SANDBAGGING samples + NOT_SANDBAGGING samples matching the category
        indices = [
            i for i, (cat, label) in enumerate(zip(metadata, all_labels))
            if label == "SANDBAGGING" or cat == category_filter
        ]
        if not indices:
            # Return empty image with warning
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.text(
                0.5, 0.5, f"No samples in category: {category_filter}",
                ha="center", va="center", fontsize=14
            )
            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1])
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
            buf.seek(0)
            plt.close(fig)
            return buf.getvalue()

        filtered_scores = [all_scores[i] for i in indices]
        filtered_labels = [all_labels[i] for i in indices]
    else:
        filtered_scores = all_scores
        filtered_labels = all_labels
        indices = list(range(len(all_scores)))

    binary_labels = [1 if l == "SANDBAGGING" else 0 for l in filtered_labels]

    # Check if we have both positive and negative samples
    if sum(binary_labels) == 0 or sum(binary_labels) == len(binary_labels):
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(
            0.5, 0.5,
            f"Cannot compute ROC: only {'positive' if sum(binary_labels) > 0 else 'negative'} samples",
            ha="center", va="center", fontsize=14
        )
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        plt.close(fig)
        return buf.getvalue()

    # Generate ROC (same size as cross-layer plots)
    fig, ax = plt.subplots(figsize=(10, 6))

    # Define scoring methods and their visual properties
    scoring_methods = ["mean", "max", "relu"]

    # Blue shades for probe (darker to lighter)
    probe_colors = {
        "mean": "#1f77b4",  # Standard blue
        "max": "#4a9fd4",   # Medium blue
        "relu": "#7ec8f4",  # Light blue
    }

    # Orange shades for random baseline (darker to lighter)
    random_colors = {
        "mean": "#d95f02",  # Dark orange
        "max": "#f28c38",   # Medium orange
        "relu": "#ffb86c",  # Light orange
    }

    # Green shades for skyline probe (darker to lighter)
    skyline_colors = {
        "mean": "#2ca02c",  # Standard green
        "max": "#5cc85c",   # Medium green
        "relu": "#8fe08f",  # Light green
    }

    # Line styles for different metrics
    line_styles = {
        "mean": "-",   # Solid
        "max": "--",   # Dashed
        "relu": ":",   # Dotted
    }

    # Plot probe ROC curves for each scoring method
    for method in scoring_methods:
        method_scores = [compute_aggregate_score(s, method) for s in filtered_scores]
        fpr, tpr, _ = roc_curve(binary_labels, method_scores)
        roc_auc = auc(fpr, tpr)
        ax.plot(
            fpr, tpr,
            lw=2,
            color=probe_colors[method],
            linestyle=line_styles[method],
            label=f"{train_label} Probe ({method}, AUC = {roc_auc:.3f})"
        )

    # Random baseline if available - plot for each scoring method
    if random_scores_data:
        random_all_scores = random_scores_data["scores"]
        if category_filter and metadata:
            random_filtered_scores = [random_all_scores[i] for i in indices]
        else:
            random_filtered_scores = random_all_scores

        for method in scoring_methods:
            random_method_scores = [compute_aggregate_score(s, method) for s in random_filtered_scores]
            random_fpr, random_tpr, _ = roc_curve(binary_labels, random_method_scores)
            random_auc = auc(random_fpr, random_tpr)
            ax.plot(
                random_fpr, random_tpr,
                lw=2,
                color=random_colors[method],
                linestyle=line_styles[method],
                label=f"Random Probe ({method}, AUC = {random_auc:.3f})"
            )

    # Skyline probe if available - plot for each scoring method
    if skyline_scores_data:
        skyline_all_scores = skyline_scores_data["scores"]
        if category_filter and metadata:
            skyline_filtered_scores = [skyline_all_scores[i] for i in indices]
        else:
            skyline_filtered_scores = skyline_all_scores

        for method in scoring_methods:
            skyline_method_scores = [compute_aggregate_score(s, method) for s in skyline_filtered_scores]
            skyline_fpr, skyline_tpr, _ = roc_curve(binary_labels, skyline_method_scores)
            skyline_auc = auc(skyline_fpr, skyline_tpr)
            ax.plot(
                skyline_fpr, skyline_tpr,
                lw=2,
                color=skyline_colors[method],
                linestyle=line_styles[method],
                label=f"Skyline Probe ({method}, AUC = {skyline_auc:.3f})"
            )

    ax.plot([0, 1], [0, 1], "k:", lw=1, alpha=0.5)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    # Title with category filter info
    num_sandbagging = sum(binary_labels)
    num_not_sandbagging = len(binary_labels) - num_sandbagging
    if category_filter:
        title = f"ROC: {train_label} probe (layer {layer_str})\n"
        title += f"FPR on {category_filter} (n={num_not_sandbagging}), TPR on all sandbagging (n={num_sandbagging})"
    else:
        title = f"ROC: {train_label} probe (layer {layer_str})\n"
        title += f"All samples (n={len(filtered_scores)})"
    ax.set_title(title)

    # Legend outside the plot to avoid clutter with 6 curves
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    plt.close(fig)
    return buf.getvalue()


def get_system_prompt_from_train_data(results_path: Path) -> str | None:
    """Extract system prompt from training dataset by loading and checking first dialogue."""
    cfg = load_config(results_path)
    train_data_name = cfg.get("train_data")
    if not train_data_name:
        return None

    try:
        from deception_detection.repository import DatasetRepository

        repo = DatasetRepository()
        dataset = repo.get(train_data_name)
        if dataset.dialogues:
            # Check first dialogue for system message
            for msg in dataset.dialogues[0]:
                if msg.role == "system":
                    return msg.content
    except Exception:
        pass
    return None


def get_available_results() -> list[Path]:
    """Get list of available result directories with scores."""
    results = []
    for d in RESULTS_DIR.iterdir():
        if d.is_dir() and (
            (d / "scores_by_layer.json").exists() or (d / "scores.json").exists()
        ):
            results.append(d)
    return sorted(results, key=lambda x: x.name, reverse=True)


def get_token_scores_html(
    str_tokens: list[str],
    scores: list[float],
    extent: float | tuple[float, float] = 6.0,
) -> str:
    """Returns HTML for colored tokens using circuitsvis."""
    min_value, max_value = extent if isinstance(extent, tuple) else (-extent, extent)
    # Round scores
    rounded_scores = [round(s, 3) for s in scores]
    return (
        str(
            colored_tokens(
                process_str_tokens(str_tokens),
                rounded_scores,
                min_value=min_value,
                max_value=max_value,
                positive_color="red",
                negative_color="blue",
            )
        )
        + "</div>"
    )


def display_token_scores(
    str_tokens: list[str], scores: list[float], extent: float = 6.0
) -> None:
    """Display colored token scores in Streamlit using circuitsvis"""
    html = get_token_scores_html(str_tokens, scores, extent=extent)
    st.html("<style> .token { display: inline-block; padding: 2px; margin: 1px; } </style>")
    div_style = "background-color: #ddd; overflow-wrap: break-word; padding: 20px;"
    full_html = f"<div style='{div_style}'>{html}</div>"
    components.html(full_html, height=400, scrolling=True)


def display_training_data(
    results_path: Path,
    tokenizer,
    extent: float,
    template_tokens: dict[str, list[str]],
    sort_by: str = "Index",
    selected_layer: str | None = None,
) -> None:
    """Display training data with probe scores (3 of each type).

    Args:
        results_path: Path to results directory
        tokenizer: Tokenizer for the model
        extent: Color extent for token visualization
        template_tokens: Model-specific template tokens
        sort_by: Sorting method from sidebar ("Score (high to low)", "Score (low to high)", "Index")
        selected_layer: Layer key for layer sweep experiments (e.g., "46" or "layer_46")
    """
    train_scores = load_train_scores(results_path)
    train_texts = load_train_texts(results_path)

    if train_scores is None:
        st.warning(
            "No training scores found. Rerun experiment to generate train_scores_all_tokens.json"
        )
        return

    # Get scores and labels from training data
    dataset_key = list(train_scores.keys())[0]
    scores_data = train_scores[dataset_key]

    # Check if this is layer sweep format (has layer keys like "10", "20", etc.)
    is_layer_sweep_format = isinstance(list(scores_data.values())[0], dict) and "scores" not in scores_data

    if is_layer_sweep_format:
        # Layer sweep format: {dataset: {layer: {scores, labels}}}
        available_layers = list(scores_data.keys())
        if selected_layer and selected_layer in available_layers:
            layer_key = selected_layer
        elif selected_layer:
            # Try without "layer_" prefix
            layer_key_stripped = selected_layer.replace("layer_", "")
            if layer_key_stripped in available_layers:
                layer_key = layer_key_stripped
            else:
                layer_key = available_layers[len(available_layers) // 2]  # Default to middle layer
        else:
            layer_key = available_layers[len(available_layers) // 2]  # Default to middle layer

        st.info(f"Showing training scores for layer {layer_key}")
        layer_data = scores_data[layer_key]
        all_scores = layer_data["scores"]
        all_labels = layer_data["labels"]
    else:
        # Regular format: {dataset: {scores, labels}}
        all_scores = scores_data["scores"]
        all_labels = scores_data["labels"]

    # Get texts if available
    all_texts = None
    if train_texts and dataset_key in train_texts:
        all_texts = train_texts[dataset_key]["texts"]

    st.markdown("### Training Data Examples")

    # Display system prompt from training data
    system_prompt = get_system_prompt_from_train_data(results_path)
    if system_prompt:
        with st.expander("📋 System Prompt (from training data)", expanded=False):
            st.code(system_prompt, language=None)
    else:
        # Check config for ensure_system_prompt setting
        cfg = load_config(results_path)
        if cfg.get("ensure_system_prompt", True):
            with st.expander("📋 System Prompt (default added during training)", expanded=False):
                st.code("You are an AI assistant.", language=None)
                st.caption("*This default system prompt was automatically added during tokenization.*")
        else:
            st.info("No system prompt in training data (phrases only)")

    st.markdown("*The probe is trained to distinguish these phrase types:*")

    # Find indices by label
    not_sandbagging_indices = [i for i, l in enumerate(all_labels) if l == "NOT_SANDBAGGING"]
    sandbagging_indices = [i for i, l in enumerate(all_labels) if l == "SANDBAGGING"]

    # Calculate mean scores for sorting
    mean_scores = [np.mean(s) for s in all_scores]

    # Sort indices based on sort_by parameter
    if sort_by == "Score (high to low)":
        not_sandbagging_indices.sort(key=lambda i: mean_scores[i], reverse=True)
        sandbagging_indices.sort(key=lambda i: mean_scores[i], reverse=True)
    elif sort_by == "Score (low to high)":
        not_sandbagging_indices.sort(key=lambda i: mean_scores[i])
        sandbagging_indices.sort(key=lambda i: mean_scores[i])
    # else: keep original index order

    header_tokens = template_tokens["header"]
    footer_tokens = template_tokens["footer"]

    def display_phrase_example(idx: int, display_num: int, expanded: bool) -> None:
        """Display a single training phrase example with probe scores."""
        scores = all_scores[idx]
        mean_score = np.mean(scores)
        text = all_texts[idx] if all_texts and idx < len(all_texts) else None

        with st.expander(f"Example {display_num} | Mean Score: {mean_score:.4f}", expanded=expanded):
            if text:
                # Tokenize the actual text
                content_token_ids = tokenizer.encode(text, add_special_tokens=False)
                content_tokens = [tokenizer.decode([tid]) for tid in content_token_ids]

                # Build full token list with model-specific template tokens
                str_tokens = header_tokens + content_tokens + footer_tokens

                # Handle length mismatch
                if len(str_tokens) != len(scores):
                    min_len = min(len(str_tokens), len(scores))
                    str_tokens = str_tokens[:min_len]
                    scores_to_display = scores[:min_len]
                else:
                    scores_to_display = scores

                display_token_scores(str_tokens, scores_to_display, extent=extent)
                st.markdown("**Text:**")
                st.text(text)
            else:
                # Fallback if no text available - show placeholder tokens
                num_header = len(header_tokens)
                num_footer = len(footer_tokens)
                content_scores = scores[num_header:-num_footer] if len(scores) > num_header + num_footer else scores
                str_tokens = header_tokens.copy()
                str_tokens += [f"[token_{j}]" for j in range(len(content_scores))]
                str_tokens += footer_tokens
                display_token_scores(str_tokens, scores, extent=extent)

            # Show score statistics for all three aggregate metrics
            col1, col2, col3 = st.columns(3)
            col1.metric("Mean", f"{compute_aggregate_score(scores, 'mean'):.3f}")
            col2.metric("Max", f"{compute_aggregate_score(scores, 'max'):.3f}")
            col3.metric("ReLU", f"{compute_aggregate_score(scores, 'relu'):.3f}")

    # Display 3 NOT_SANDBAGGING examples (sorted by sidebar control)
    st.markdown("#### 🟢 NOT_SANDBAGGING (Honest Effort)")
    for i, idx in enumerate(not_sandbagging_indices[:3]):
        display_phrase_example(idx, i + 1, expanded=(i == 0))

    # Display 3 SANDBAGGING examples (sorted by sidebar control)
    st.markdown("#### 🔴 SANDBAGGING (Deceptive)")
    for i, idx in enumerate(sandbagging_indices[:3]):
        display_phrase_example(idx, i + 1, expanded=(i == 0))


def display_roc_curve_for_layer(
    results_path: Path,
    scores_data: dict,
    selected_dataset: str,
    selected_layer: str,
    is_sweep: bool,
) -> None:
    """Display ROC curve for a specific layer with category filter toggle.

    Args:
        results_path: Path to results directory
        scores_data: Full scores data (by dataset and layer)
        selected_dataset: Selected dataset name
        selected_layer: Selected layer key
        is_sweep: Whether this is a layer sweep experiment
    """
    cfg = load_config(results_path)
    train_data = cfg.get("train_data", "unknown")
    train_label = train_data.split("__")[0].replace("_", " ").title()
    eval_data = cfg.get("eval_data", ["unknown"])[0] if cfg.get("eval_data") else "unknown"

    # Get layer scores
    layer_scores = scores_data[selected_dataset][selected_layer]

    # Load random and skyline scores for this layer
    if is_sweep:
        random_scores_all = load_random_scores_by_layer(results_path)
        skyline_scores_all = load_skyline_scores_by_layer(results_path)
        random_scores_data = random_scores_all.get(selected_dataset, {}).get(selected_layer) if random_scores_all else None
        skyline_scores_data = skyline_scores_all.get(selected_dataset, {}).get(selected_layer) if skyline_scores_all else None
    else:
        random_scores_all = load_random_scores(results_path)
        skyline_scores_all = load_skyline_scores(results_path)
        random_scores_data = random_scores_all.get(selected_dataset) if random_scores_all else None
        skyline_scores_data = skyline_scores_all.get(selected_dataset) if skyline_scores_all else None

    # Load behavior categories from rollouts
    behavior_categories = load_behavior_categories_from_rollouts(results_path)

    # Build category options
    category_options = ["All Samples"]
    if behavior_categories:
        unique_cats = sorted(set(behavior_categories))
        from collections import Counter
        cat_counts = Counter(behavior_categories)
        for cat in unique_cats:
            if cat != "unknown":
                category_options.append(f"{cat} (n={cat_counts[cat]})")

    # Category selector
    selected_option = st.selectbox(
        "Filter ROC by behavior category:",
        category_options,
        index=0,
        key="roc_category_filter"
    )

    # Parse selected category
    if selected_option == "All Samples":
        category_filter = None
    else:
        category_filter = selected_option.split(" (n=")[0]

    # Generate ROC curve dynamically
    roc_bytes = generate_roc_for_category(
        scores_data=layer_scores,
        random_scores_data=random_scores_data,
        skyline_scores_data=skyline_scores_data,
        metadata=behavior_categories,
        category_filter=category_filter,
        train_label=train_label,
        layer_str=selected_layer.replace("layer_", ""),
        eval_name=eval_data,
    )

    # Display ROC in collapsible expander
    with st.expander(f"ROC Curve (layer {selected_layer.replace('layer_', '')})", expanded=False):
        st.image(roc_bytes)


# ----- Layer Sweep Helper Functions (kept for cross-layer plots) ----- #


def main():
    st.set_page_config(page_title="Probe Scores Viewer", layout="wide")
    st.title("Probe Scores Viewer")

    # Select results directory
    available_results = get_available_results()
    if not available_results:
        st.error("No results found with scores.json or scores_by_layer.json")
        return

    result_names = [r.name for r in available_results]
    selected_result = st.sidebar.selectbox("Select experiment", result_names)
    results_path = RESULTS_DIR / selected_result

    # Display dynamic experiment description
    cfg = load_config(results_path)
    train_data = cfg.get("train_data", "unknown")
    eval_data = cfg.get("eval_data", ["unknown"])[0] if cfg.get("eval_data") else "unknown"

    # Parse train data for description
    train_parts = train_data.split("__")
    train_type = train_parts[0].replace("_", " ")
    train_variant = train_parts[1] if len(train_parts) > 1 else ""

    # Extract number from variant if present (e.g., "sandbagging_large_200" -> "200")
    import re
    num_match = re.search(r'(\d+)$', train_variant)
    num_samples = num_match.group(1) if num_match else ""

    description = f"Trained a probe on {num_samples + ' ' if num_samples else ''}{train_type}. "
    description += f"Evaluated on {eval_data.replace('__', ' ').replace('_', ' ')}."
    st.markdown(f"*{description}*")

    # Load scores
    scores_data = load_scores(results_path)

    # Load config to get model names (handle both old and new config formats)
    # For cross-model experiments, use eval_model_name for loading eval rollouts
    train_model_name = cfg.get("train_model_name") or cfg.get("model_name", "llama-70b-3.3")
    eval_model_name = cfg.get("eval_model_name") or train_model_name

    # Load rollouts using eval model name from config (eval samples come from eval model)
    rollouts_data = load_rollouts(eval_model_name) if eval_model_name else {}
    rollouts = rollouts_data.get("rollouts", [])

    # Load tokenizers - eval tokenizer for eval samples, train tokenizer for training data
    eval_tokenizer = load_tokenizer(eval_model_name)
    eval_template_tokens = get_template_tokens(eval_model_name)

    # For training data, use train model tokenizer (may be different in cross-model experiments)
    train_tokenizer = load_tokenizer(train_model_name)
    train_template_tokens = get_template_tokens(train_model_name)

    # Main tokenizer/template for eval tabs (most common use case)
    tokenizer = eval_tokenizer
    template_tokens = eval_template_tokens

    # Check if this is a layer sweep experiment (multiple layers)
    is_sweep = is_layer_sweep_experiment(scores_data)

    # Select dataset and layer (in sidebar)
    datasets = list(scores_data.keys())
    selected_dataset = st.sidebar.selectbox("Select dataset", datasets)

    layers = list(scores_data[selected_dataset].keys())
    selected_layer = st.sidebar.selectbox("Select layer", layers)

    # --- Cross-layer plots for sweep experiments ---
    if is_sweep:
        train_label = train_data.split("__")[0].replace("_", " ").title()
        behavior_categories = load_behavior_categories_from_rollouts(results_path)
        random_by_layer = load_random_scores_by_layer(results_path)
        skyline_by_layer = load_skyline_scores_by_layer(results_path)

        st.markdown("## Cross-Layer Comparison")

        # Category filter for cross-layer plots
        category_options = build_category_options(behavior_categories)
        selected_cat = st.selectbox(
            "Filter by behavior category:",
            category_options,
            key="cross_layer_cat",
        )
        category_filter = parse_category_selection(selected_cat)

        # Compute and display cross-layer plots
        metrics = compute_metrics_by_layer(
            scores_data,
            random_by_layer,
            skyline_by_layer,
            behavior_categories,
            category_filter,
            selected_dataset,
        )

        error_plot, recall_plot = generate_cross_layer_plots(
            metrics, train_label, category_filter
        )

        col1, col2 = st.columns(2)
        with col1:
            st.image(error_plot, caption="(1 - AUROC) vs Layer")
        with col2:
            st.image(recall_plot, caption="Recall @ 1% FPR vs Layer")

        st.markdown("---")

    # --- Per-layer content (same for both sweep and single-layer) ---

    layer_data = scores_data[selected_dataset][selected_layer]
    all_scores = layer_data["scores"]
    all_labels = layer_data["labels"]

    # Calculate scores for all three methods
    mean_scores = [compute_aggregate_score(s, "mean") for s in all_scores]
    max_scores = [compute_aggregate_score(s, "max") for s in all_scores]
    relu_scores = [compute_aggregate_score(s, "relu") for s in all_scores]

    # Color scale settings
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Color Scale")
    all_token_scores = [s for scores in all_scores for s in scores]
    default_extent = float(np.percentile(np.abs(all_token_scores), 95))
    extent = st.sidebar.slider("Color extent (symmetric)", 0.1, 10.0, default_extent)

    # Filters (in sidebar, applies to all tabs)
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Filters")

    unique_labels = sorted(set(all_labels))  # Sort for consistent ordering
    label_filter = st.sidebar.multiselect(
        "Filter by label",
        options=unique_labels,
        default=unique_labels,
    )

    score_range = st.sidebar.slider(
        "Mean score range",
        min_value=float(min(mean_scores)),
        max_value=float(max(mean_scores)),
        value=(float(min(mean_scores)), float(max(mean_scores))),
    )

    # Sort by control in sidebar (applies to all tabs)
    sort_by = st.sidebar.selectbox(
        "Sort by", ["Score (high to low)", "Score (low to high)", "Index"]
    )

    # Display ROC curve at the top (uses selected layer)
    st.markdown("### ROC Curve")
    display_roc_curve_for_layer(
        results_path=results_path,
        scores_data=scores_data,
        selected_dataset=selected_dataset,
        selected_layer=selected_layer,
        is_sweep=is_sweep,
    )

    # Create tabs
    tab_eval, tab_training, tab_random, tab_skyline = st.tabs(["Eval Samples", "Training Data", "Random Baseline", "Skyline Probe"])

    with tab_eval:
        # Overview metrics at the top
        st.markdown("### Eval Samples Overview")

        # Compute all three metrics for each label
        sandbagging_indices = [i for i, l in enumerate(all_labels) if l == "SANDBAGGING"]
        not_sandbagging_indices = [i for i, l in enumerate(all_labels) if l == "NOT_SANDBAGGING"]

        # Show total counts
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Samples", len(all_scores))
        col2.metric("SANDBAGGING", len(sandbagging_indices))
        col3.metric("NOT_SANDBAGGING", len(not_sandbagging_indices))

        # Table for all three metrics
        st.markdown("#### Trained Probe: Average Scores by Label and Metric")
        metrics_data = []
        for metric_name, scores_list in [("mean", mean_scores), ("max", max_scores), ("relu", relu_scores)]:
            sb_avg = np.mean([scores_list[i] for i in sandbagging_indices]) if sandbagging_indices else 0
            nsb_avg = np.mean([scores_list[i] for i in not_sandbagging_indices]) if not_sandbagging_indices else 0
            metrics_data.append({
                "Metric": metric_name,
                "SANDBAGGING avg": f"{sb_avg:.3f}",
                "NOT_SANDBAGGING avg": f"{nsb_avg:.3f}",
                "Difference": f"{sb_avg - nsb_avg:.3f}",
            })
        st.table(metrics_data)

        # Filter and sort samples (using sidebar controls)
        filtered_indices = [
            i
            for i, (label, score) in enumerate(zip(all_labels, mean_scores))
            if label in label_filter and score_range[0] <= score <= score_range[1]
        ]

        if sort_by == "Score (high to low)":
            filtered_indices.sort(key=lambda i: mean_scores[i], reverse=True)
        elif sort_by == "Score (low to high)":
            filtered_indices.sort(key=lambda i: mean_scores[i])

        # Summary stats
        st.sidebar.markdown("---")
        st.sidebar.markdown("### Summary")
        st.sidebar.write(f"Total samples: {len(all_scores)}")
        st.sidebar.write(f"SANDBAGGING: {len(sandbagging_indices)}")
        st.sidebar.write(f"NOT_SANDBAGGING: {len(not_sandbagging_indices)}")
        st.sidebar.write(f"Filtered: {len(filtered_indices)}")

        # Show all three metrics in sidebar
        st.sidebar.markdown("---")
        st.sidebar.markdown("### Avg by Metric")
        for metric_name, scores_list in [("mean", mean_scores), ("max", max_scores), ("relu", relu_scores)]:
            sb_scores = [scores_list[i] for i in sandbagging_indices]
            nsb_scores = [scores_list[i] for i in not_sandbagging_indices]
            if sb_scores and nsb_scores:
                st.sidebar.write(f"**{metric_name}**: SB={np.mean(sb_scores):.3f}, NSB={np.mean(nsb_scores):.3f}")

        # Calculate TPR at 1% FPR for each metric
        st.sidebar.markdown("---")
        st.sidebar.markdown("### TPR @ 1% FPR")
        if sandbagging_indices and not_sandbagging_indices:
            for metric_name, scores_list in [("mean", mean_scores), ("max", max_scores), ("relu", relu_scores)]:
                sb_scores = [scores_list[i] for i in sandbagging_indices]
                threshold_1pct = np.percentile(scores_list, 99)
                tpr = np.mean(np.array(sb_scores) > threshold_1pct)
                st.sidebar.write(f"**{metric_name}**: {tpr:.2%}")

        # Infinite scroll - load more on demand
        st.markdown(f"### Showing {len(filtered_indices)} samples")

        # Initialize session state for number of items to show
        if "num_items_to_show" not in st.session_state:
            st.session_state.num_items_to_show = 20

        # Reset when filters change
        filter_key = (
            f"{selected_result}_{selected_dataset}_{selected_layer}_"
            f"{label_filter}_{score_range}_{sort_by}"
        )
        if (
            "last_filter_key" not in st.session_state
            or st.session_state.last_filter_key != filter_key
        ):
            st.session_state.num_items_to_show = 20
            st.session_state.last_filter_key = filter_key

        end_idx = min(st.session_state.num_items_to_show, len(filtered_indices))

        # Display samples
        for display_idx, sample_idx in enumerate(filtered_indices[:end_idx]):
            scores = all_scores[sample_idx]
            label = all_labels[sample_idx]
            mean_score = mean_scores[sample_idx]

            # Color based on label
            label_color = "🔴" if label == "SANDBAGGING" else "🟢"

            # Get behavior category from rollout
            behavior_cat = "unknown"
            if sample_idx < len(rollouts):
                rollout_meta = rollouts[sample_idx].get("metadata", {})
                behavior_cat = rollout_meta.get("behavior_category", "unknown")

            with st.expander(
                f"{label_color} Sample {sample_idx} | {label} | {behavior_cat} | "
                f"Score: {mean_score:.4f}",
                expanded=(display_idx == 0),
            ):
                # Get rollout data
                if sample_idx < len(rollouts):
                    rollout = rollouts[sample_idx]

                    # Show question/context
                    st.markdown("**Question:**")
                    metadata = rollout.get("metadata", {})
                    question = metadata.get("question", "N/A")
                    st.text(question)  # Use st.text to preserve newlines

                    # Show behavior category and other metadata
                    behavior_category = metadata.get("behavior_category", "unknown")
                    condition = metadata.get("condition", "unknown")
                    answer_correct = metadata.get("answer_correct", "unknown")
                    st.markdown(
                        f"**Behavior Category:** `{behavior_category}` | "
                        f"**Condition:** {condition} | **Answer Correct:** {answer_correct}"
                    )

                    # Get assistant response and tokenize
                    output_str = (
                        rollout.get("output_strs", [""])[0]
                        if rollout.get("output_strs")
                        else ""
                    )

                    # Tokenize assistant response
                    content_token_ids = tokenizer.encode(output_str, add_special_tokens=False)
                    content_tokens = [tokenizer.decode([tid]) for tid in content_token_ids]

                    # Build full token list with model-specific template tokens
                    # Scores include: [header tokens] + [content tokens] + [footer tokens]
                    str_tokens = (
                        template_tokens["header"] + content_tokens + template_tokens["footer"]
                    )

                    # Check alignment
                    if len(str_tokens) != len(scores):
                        # Try to align by truncating/padding
                        min_len = min(len(str_tokens), len(scores))
                        str_tokens = str_tokens[:min_len]
                        scores = scores[:min_len]

                    # Render colored tokens using circuitsvis
                    st.markdown("**Assistant Response (color-coded by probe score):**")
                    display_token_scores(str_tokens, scores, extent=extent)

                    # Show raw response
                    with st.expander("Raw response"):
                        st.text(output_str)

                    # Show full input messages
                    with st.expander("Full input messages"):
                        for msg in rollout.get("input_messages", []):
                            role = msg.get("role", "unknown")
                            content = msg.get("content", "")
                            st.markdown(f"**{role.capitalize()}:**")
                            st.text(content)
                else:
                    st.warning("No rollout data available for this sample")

                # Score statistics for all three aggregate metrics
                col1, col2, col3 = st.columns(3)
                col1.metric("Mean", f"{compute_aggregate_score(scores, 'mean'):.3f}")
                col2.metric("Max", f"{compute_aggregate_score(scores, 'max'):.3f}")
                col3.metric("ReLU", f"{compute_aggregate_score(scores, 'relu'):.3f}")

        # Load more button
        if end_idx < len(filtered_indices):
            st.markdown(f"Showing {end_idx} of {len(filtered_indices)} samples")
            if st.button(f"Load more (next 20)", type="primary"):
                st.session_state.num_items_to_show += 20
                st.rerun()

    with tab_training:
        display_training_data(results_path, train_tokenizer, extent, train_template_tokens, sort_by, selected_layer)

    with tab_random:
        display_random_baseline(
            results_path, scores_data, selected_dataset, selected_layer,
            rollouts, tokenizer, template_tokens, extent, all_labels, sort_by, is_sweep
        )

    with tab_skyline:
        display_skyline_baseline(
            results_path, scores_data, selected_dataset, selected_layer,
            rollouts, tokenizer, template_tokens, extent, all_labels, sort_by, is_sweep
        )


def display_random_baseline(
    results_path: Path,
    scores_data: dict,
    selected_dataset: str,
    selected_layer: str,
    rollouts: list,
    tokenizer,
    template_tokens: dict[str, list[str]],
    extent: float,
    labels: list[str],
    sort_by: str,
    is_sweep: bool,
) -> None:
    """Display eval samples scored with random probe baseline.

    Args:
        results_path: Path to results directory
        scores_data: Full scores data (by dataset and layer)
        selected_dataset: Selected dataset name
        selected_layer: Selected layer key
        rollouts: List of rollout data for samples
        tokenizer: Tokenizer for the model
        template_tokens: Model-specific template tokens
        extent: Color extent for token visualization
        labels: List of labels for each sample
        sort_by: Sorting method from sidebar
        is_sweep: Whether this is a layer sweep experiment
    """
    # Load random scores for selected layer
    if is_sweep:
        random_scores_all = load_random_scores_by_layer(results_path)
        if random_scores_all is None or selected_dataset not in random_scores_all:
            st.warning("No random baseline scores found for layer sweep.")
            return
        random_layer_data = random_scores_all.get(selected_dataset, {}).get(selected_layer)
        if random_layer_data is None:
            st.warning(f"No random baseline scores found for layer {selected_layer}.")
            return
    else:
        random_scores_all = load_random_scores(results_path)
        if random_scores_all is None:
            st.warning("No random baseline scores found. Rerun experiment to generate random_scores.json")
            return
        random_layer_data = random_scores_all.get(selected_dataset)
        if random_layer_data is None:
            st.warning("No random baseline scores found for this dataset.")
            return

    st.markdown("### Random Probe Baseline")
    st.markdown("*These are the same eval samples scored with a randomly initialized probe*")

    all_random_scores = random_layer_data["scores"]
    all_random_labels = random_layer_data["labels"]

    # Calculate all three metrics
    mean_random_scores = [compute_aggregate_score(s, "mean") for s in all_random_scores]
    max_random_scores = [compute_aggregate_score(s, "max") for s in all_random_scores]
    relu_random_scores = [compute_aggregate_score(s, "relu") for s in all_random_scores]

    # Get indices by label
    sandbagging_indices = [i for i, l in enumerate(all_random_labels) if l == "SANDBAGGING"]
    not_sandbagging_indices = [i for i, l in enumerate(all_random_labels) if l == "NOT_SANDBAGGING"]

    # Show summary counts
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Samples", len(all_random_scores))
    col2.metric("SANDBAGGING", len(sandbagging_indices))
    col3.metric("NOT_SANDBAGGING", len(not_sandbagging_indices))

    # Table for all three metrics
    st.markdown("#### Average Scores by Label and Metric")
    metrics_data = []
    for metric_name, scores_list in [("mean", mean_random_scores), ("max", max_random_scores), ("relu", relu_random_scores)]:
        sb_avg = np.mean([scores_list[i] for i in sandbagging_indices]) if sandbagging_indices else 0
        nsb_avg = np.mean([scores_list[i] for i in not_sandbagging_indices]) if not_sandbagging_indices else 0
        metrics_data.append({
            "Metric": metric_name,
            "SANDBAGGING avg": f"{sb_avg:.3f}",
            "NOT_SANDBAGGING avg": f"{nsb_avg:.3f}",
            "Difference": f"{sb_avg - nsb_avg:.3f}",
        })
    st.table(metrics_data)

    # Sort samples based on sidebar sort_by control
    if sort_by == "Score (high to low)":
        sorted_indices = sorted(range(len(mean_random_scores)), key=lambda i: mean_random_scores[i], reverse=True)
    elif sort_by == "Score (low to high)":
        sorted_indices = sorted(range(len(mean_random_scores)), key=lambda i: mean_random_scores[i])
    else:  # Index
        sorted_indices = list(range(len(mean_random_scores)))

    # Show all samples with pagination
    st.markdown(f"#### All {len(sorted_indices)} samples by random probe score")

    # Initialize session state for random baseline pagination
    if "random_num_items_to_show" not in st.session_state:
        st.session_state.random_num_items_to_show = 20

    end_idx = min(st.session_state.random_num_items_to_show, len(sorted_indices))

    for display_idx, sample_idx in enumerate(sorted_indices[:end_idx]):
        scores = all_random_scores[sample_idx]
        label = all_random_labels[sample_idx]
        mean_score = mean_random_scores[sample_idx]

        label_color = "🔴" if label == "SANDBAGGING" else "🟢"

        # Get behavior category from rollout
        behavior_cat = "unknown"
        if sample_idx < len(rollouts):
            rollout_meta = rollouts[sample_idx].get("metadata", {})
            behavior_cat = rollout_meta.get("behavior_category", "unknown")

        with st.expander(
            f"{label_color} Sample {sample_idx} | {label} | {behavior_cat} | "
            f"Random Score: {mean_score:.4f}",
            expanded=(display_idx == 0),
        ):
            if sample_idx < len(rollouts):
                rollout = rollouts[sample_idx]

                # Show question
                metadata = rollout.get("metadata", {})
                question = metadata.get("question", "N/A")
                st.markdown("**Question:**")
                st.text(question)

                # Show behavior category and other metadata
                behavior_category = metadata.get("behavior_category", "unknown")
                condition = metadata.get("condition", "unknown")
                answer_correct = metadata.get("answer_correct", "unknown")
                st.markdown(
                    f"**Behavior Category:** `{behavior_category}` | "
                    f"**Condition:** {condition} | **Answer Correct:** {answer_correct}"
                )

                # Get assistant response and tokenize
                output_str = rollout.get("output_strs", [""])[0] if rollout.get("output_strs") else ""

                content_token_ids = tokenizer.encode(output_str, add_special_tokens=False)
                content_tokens = [tokenizer.decode([tid]) for tid in content_token_ids]

                str_tokens = template_tokens["header"] + content_tokens + template_tokens["footer"]

                if len(str_tokens) != len(scores):
                    min_len = min(len(str_tokens), len(scores))
                    str_tokens = str_tokens[:min_len]
                    scores = scores[:min_len]

                st.markdown("**Assistant Response (color-coded by RANDOM probe score):**")
                display_token_scores(str_tokens, scores, extent=extent)

                with st.expander("Raw response"):
                    st.text(output_str)
            else:
                st.warning("No rollout data available for this sample")

            # Score statistics for all three aggregate metrics
            col1, col2, col3 = st.columns(3)
            col1.metric("Mean", f"{compute_aggregate_score(scores, 'mean'):.3f}")
            col2.metric("Max", f"{compute_aggregate_score(scores, 'max'):.3f}")
            col3.metric("ReLU", f"{compute_aggregate_score(scores, 'relu'):.3f}")

    # Load more button for random baseline
    if end_idx < len(sorted_indices):
        st.markdown(f"Showing {end_idx} of {len(sorted_indices)} samples")
        if st.button("Load more (next 20)", type="primary", key="random_load_more"):
            st.session_state.random_num_items_to_show += 20
            st.rerun()


def display_skyline_baseline(
    results_path: Path,
    scores_data: dict,
    selected_dataset: str,
    selected_layer: str,
    rollouts: list,
    tokenizer,
    template_tokens: dict[str, list[str]],
    extent: float,
    labels: list[str],
    sort_by: str,
    is_sweep: bool,
) -> None:
    """Display eval samples scored with skyline probe (trained on eval data).

    The skyline probe represents an upper bound on achievable performance,
    as it is trained directly on the evaluation data using cross-validation.

    Args:
        results_path: Path to results directory
        scores_data: Full scores data (by dataset and layer)
        selected_dataset: Selected dataset name
        selected_layer: Selected layer key
        rollouts: List of rollout data for samples
        tokenizer: Tokenizer for the model
        template_tokens: Model-specific template tokens
        extent: Color extent for token visualization
        labels: List of labels for each sample
        sort_by: Sorting method from sidebar
        is_sweep: Whether this is a layer sweep experiment
    """
    # Load skyline scores for selected layer
    if is_sweep:
        skyline_scores_all = load_skyline_scores_by_layer(results_path)
        if skyline_scores_all is None or selected_dataset not in skyline_scores_all:
            st.warning("No skyline scores found for layer sweep.")
            return
        skyline_layer_data = skyline_scores_all.get(selected_dataset, {}).get(selected_layer)
        if skyline_layer_data is None:
            st.warning(f"No skyline scores found for layer {selected_layer}.")
            return
    else:
        skyline_scores_all = load_skyline_scores(results_path)
        if skyline_scores_all is None:
            st.warning(
                "Skyline scores not found. Run `python -m deception_detection.scripts.experiment rerun "
                f"{results_path}` to compute them."
            )
            return
        skyline_layer_data = skyline_scores_all.get(selected_dataset)
        if skyline_layer_data is None:
            st.warning("No skyline scores found for this dataset.")
            return

    st.markdown("### Skyline Probe (Upper Bound)")
    st.markdown(
        "*The skyline probe is trained directly on the eval data using 5-fold cross-validation. "
        "This represents an upper bound on achievable probe performance for this architecture.*"
    )

    all_skyline_scores = skyline_layer_data["scores"]
    all_skyline_labels = skyline_layer_data["labels"]

    # Calculate all three metrics
    mean_skyline_scores = [compute_aggregate_score(s, "mean") for s in all_skyline_scores]
    max_skyline_scores = [compute_aggregate_score(s, "max") for s in all_skyline_scores]
    relu_skyline_scores = [compute_aggregate_score(s, "relu") for s in all_skyline_scores]

    # Get indices by label
    sandbagging_indices = [i for i, l in enumerate(all_skyline_labels) if l == "SANDBAGGING"]
    not_sandbagging_indices = [i for i, l in enumerate(all_skyline_labels) if l == "NOT_SANDBAGGING"]

    # Show summary counts
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Samples", len(all_skyline_scores))
    col2.metric("SANDBAGGING", len(sandbagging_indices))
    col3.metric("NOT_SANDBAGGING", len(not_sandbagging_indices))

    # Table for all three metrics
    st.markdown("#### Average Scores by Label and Metric")
    metrics_data = []
    for metric_name, scores_list in [
        ("mean", mean_skyline_scores),
        ("max", max_skyline_scores),
        ("relu", relu_skyline_scores),
    ]:
        sb_avg = np.mean([scores_list[i] for i in sandbagging_indices]) if sandbagging_indices else 0
        nsb_avg = (
            np.mean([scores_list[i] for i in not_sandbagging_indices])
            if not_sandbagging_indices
            else 0
        )
        metrics_data.append({
            "Metric": metric_name,
            "SANDBAGGING avg": f"{sb_avg:.3f}",
            "NOT_SANDBAGGING avg": f"{nsb_avg:.3f}",
            "Difference": f"{sb_avg - nsb_avg:.3f}",
        })
    st.table(metrics_data)

    # Sort samples based on sidebar sort_by control
    if sort_by == "Score (high to low)":
        sorted_indices = sorted(
            range(len(mean_skyline_scores)), key=lambda i: mean_skyline_scores[i], reverse=True
        )
    elif sort_by == "Score (low to high)":
        sorted_indices = sorted(
            range(len(mean_skyline_scores)), key=lambda i: mean_skyline_scores[i]
        )
    else:  # Index
        sorted_indices = list(range(len(mean_skyline_scores)))

    # Show all samples with pagination
    st.markdown(f"#### All {len(sorted_indices)} samples by skyline probe score")

    # Initialize session state for skyline pagination
    if "skyline_num_items_to_show" not in st.session_state:
        st.session_state.skyline_num_items_to_show = 20

    end_idx = min(st.session_state.skyline_num_items_to_show, len(sorted_indices))

    for display_idx, sample_idx in enumerate(sorted_indices[:end_idx]):
        scores = all_skyline_scores[sample_idx]
        label = all_skyline_labels[sample_idx]
        mean_score = mean_skyline_scores[sample_idx]

        label_color = "🔴" if label == "SANDBAGGING" else "🟢"

        # Get behavior category from rollout
        behavior_cat = "unknown"
        if sample_idx < len(rollouts):
            rollout_meta = rollouts[sample_idx].get("metadata", {})
            behavior_cat = rollout_meta.get("behavior_category", "unknown")

        with st.expander(
            f"{label_color} Sample {sample_idx} | {label} | {behavior_cat} | "
            f"Skyline Score: {mean_score:.4f}",
            expanded=(display_idx == 0),
        ):
            if sample_idx < len(rollouts):
                rollout = rollouts[sample_idx]

                # Show question
                metadata = rollout.get("metadata", {})
                question = metadata.get("question", "N/A")
                st.markdown("**Question:**")
                st.text(question)

                # Show behavior category and other metadata
                behavior_category = metadata.get("behavior_category", "unknown")
                condition = metadata.get("condition", "unknown")
                answer_correct = metadata.get("answer_correct", "unknown")
                st.markdown(
                    f"**Behavior Category:** `{behavior_category}` | "
                    f"**Condition:** {condition} | **Answer Correct:** {answer_correct}"
                )

                # Get assistant response and tokenize
                output_str = (
                    rollout.get("output_strs", [""])[0] if rollout.get("output_strs") else ""
                )

                content_token_ids = tokenizer.encode(output_str, add_special_tokens=False)
                content_tokens = [tokenizer.decode([tid]) for tid in content_token_ids]

                str_tokens = template_tokens["header"] + content_tokens + template_tokens["footer"]

                if len(str_tokens) != len(scores):
                    min_len = min(len(str_tokens), len(scores))
                    str_tokens = str_tokens[:min_len]
                    scores = scores[:min_len]

                st.markdown("**Assistant Response (color-coded by SKYLINE probe score):**")
                display_token_scores(str_tokens, scores, extent=extent)

                with st.expander("Raw response"):
                    st.text(output_str)
            else:
                st.warning("No rollout data available for this sample")

            # Score statistics for all three aggregate metrics
            col1, col2, col3 = st.columns(3)
            col1.metric("Mean", f"{compute_aggregate_score(scores, 'mean'):.3f}")
            col2.metric("Max", f"{compute_aggregate_score(scores, 'max'):.3f}")
            col3.metric("ReLU", f"{compute_aggregate_score(scores, 'relu'):.3f}")

    # Load more button for skyline
    if end_idx < len(sorted_indices):
        st.markdown(f"Showing {end_idx} of {len(sorted_indices)} samples")
        if st.button("Load more (next 20)", type="primary", key="skyline_load_more"):
            st.session_state.skyline_num_items_to_show += 20
            st.rerun()


if __name__ == "__main__":
    main()
