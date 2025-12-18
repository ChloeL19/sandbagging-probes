"""Streamlit app to view probe scores on eval samples with color-coded tokens.

Deployable version with pre-computed data - no torch/transformers required.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import yaml

# Directories relative to this script
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR / "data"
EXPERIMENTS_DIR = DATA_DIR / "experiments"
ROLLOUTS_DIR = DATA_DIR / "rollouts"


# ============================================================================
# Utility Functions
# ============================================================================


def process_str_tokens(str_tokens: list[str], escape_newlines: bool = False) -> list[str]:
    """Turn html-tag like tokens into readable tokens."""
    replacements = {
        "<bos>": "[bos]",
        "<start_of_turn>": "[start_of_turn]",
        "<end_of_turn>": "[end_of_turn]",
        "<s>": "[s]",
        "</s>": "[/s]",
    }
    if escape_newlines:
        replacements["\n"] = "\\n"

    for k, v in replacements.items():
        str_tokens = [tok.replace(k, v) for tok in str_tokens]

    return str_tokens


def compute_aggregate_score(scores: list[float], method: str) -> float:
    """Compute aggregate score using specified method."""
    if method == "mean":
        return float(np.mean(scores))
    elif method == "max":
        return float(np.max(scores))
    elif method == "relu":
        positive_scores = [s for s in scores if s > 0]
        return float(np.mean(positive_scores)) if positive_scores else 0.0
    else:
        raise ValueError(f"Unknown scoring method: {method}")


# ============================================================================
# Colored Tokens Visualization (Pure HTML/CSS replacement for circuitsvis)
# ============================================================================


def score_to_color(score: float, min_val: float, max_val: float) -> str:
    """Convert score to RGB color string (blue-white-red gradient)."""
    # Normalize score to [-1, 1] range
    if max_val == min_val:
        normalized = 0
    else:
        normalized = 2 * (score - min_val) / (max_val - min_val) - 1

    # Clamp to [-1, 1]
    normalized = max(-1, min(1, normalized))

    if normalized < 0:
        # Blue to white (negative scores)
        r = int(255 * (1 + normalized))
        g = int(255 * (1 + normalized))
        b = 255
    else:
        # White to red (positive scores)
        r = 255
        g = int(255 * (1 - normalized))
        b = int(255 * (1 - normalized))

    return f"rgb({r}, {g}, {b})"


def colored_tokens_html(
    str_tokens: list[str],
    scores: list[float],
    min_value: float = -6.0,
    max_value: float = 6.0,
) -> str:
    """Generate HTML for colored tokens visualization."""
    html_parts = []
    processed_tokens = process_str_tokens(str_tokens)

    for i, (token, score) in enumerate(zip(processed_tokens, scores)):
        color = score_to_color(score, min_value, max_value)
        # Escape HTML entities
        escaped_token = (
            token.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("'", "&#39;")
            .replace("\n", "<br>")
            .replace(" ", "&nbsp;")
        )

        # Create span with tooltip showing score (using data-score for CSS tooltip)
        html_parts.append(
            f'<span class="token" style="background-color: {color};" '
            f'data-score="Score: {score:.3f}" title="Score: {score:.3f}">{escaped_token}</span>'
        )

    return "".join(html_parts)


def get_token_scores_html(
    str_tokens: list[str],
    scores: list[float],
    extent: float | tuple[float, float] = 6.0,
) -> str:
    """Returns HTML for colored tokens."""
    min_value, max_value = extent if isinstance(extent, tuple) else (-extent, extent)
    rounded_scores = [round(s, 3) for s in scores]
    return colored_tokens_html(str_tokens, rounded_scores, min_value, max_value)


def display_token_scores(
    str_tokens: list[str], scores: list[float], extent: float = 6.0
) -> None:
    """Display colored token scores in Streamlit."""
    html = get_token_scores_html(str_tokens, scores, extent=extent)

    style = """
    <style>
        .token {
            display: inline;
            padding: 2px 1px;
            margin: 0;
            font-family: monospace;
            font-size: 14px;
            cursor: pointer;
            position: relative;
        }
        .token:hover {
            outline: 2px solid #333;
        }
        .token:hover::after {
            content: attr(data-score);
            position: absolute;
            bottom: 100%;
            left: 50%;
            transform: translateX(-50%);
            background: #333;
            color: white;
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 12px;
            white-space: nowrap;
            z-index: 1000;
        }
    </style>
    """

    div_style = "background-color: #ddd; overflow-wrap: break-word; padding: 20px; font-family: monospace;"
    full_html = f"{style}<div style='{div_style}'>{html}</div>"
    components.html(full_html, height=400, scrolling=True)


# ============================================================================
# Data Loading Functions
# ============================================================================


def get_available_experiments() -> list[str]:
    """Get list of available experiment names."""
    if not EXPERIMENTS_DIR.exists():
        return []
    return sorted([d.name for d in EXPERIMENTS_DIR.iterdir() if d.is_dir()])


@st.cache_data
def load_config(exp_name: str) -> dict:
    """Load experiment config."""
    cfg_file = EXPERIMENTS_DIR / exp_name / "cfg.yaml"
    if cfg_file.exists():
        with open(cfg_file) as f:
            return yaml.safe_load(f)
    return {}


@st.cache_data
def load_metadata(exp_name: str) -> dict:
    """Load experiment metadata (generated by prepare_data.py)."""
    meta_file = EXPERIMENTS_DIR / exp_name / "metadata.json"
    if meta_file.exists():
        with open(meta_file) as f:
            return json.load(f)
    return {}


@st.cache_data
def load_scores(exp_name: str) -> dict:
    """Load scores from experiment directory."""
    scores_file = EXPERIMENTS_DIR / exp_name / "scores_by_layer.json"
    if scores_file.exists():
        with open(scores_file) as f:
            return json.load(f)
    raise FileNotFoundError(f"No scores file found for {exp_name}")


@st.cache_data
def load_random_scores_by_layer(exp_name: str) -> dict | None:
    """Load random baseline scores."""
    path = EXPERIMENTS_DIR / exp_name / "random_scores_by_layer.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_data
def load_skyline_scores_by_layer(exp_name: str) -> dict | None:
    """Load skyline scores."""
    path = EXPERIMENTS_DIR / exp_name / "skyline_scores_by_layer.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_data
def load_train_scores(exp_name: str) -> dict | None:
    """Load training scores."""
    path = EXPERIMENTS_DIR / exp_name / "train_scores_all_tokens.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_data
def load_train_texts(exp_name: str) -> dict | None:
    """Load training texts."""
    path = EXPERIMENTS_DIR / exp_name / "train_texts.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_data
def load_eval_str_tokens(exp_name: str) -> list[list[str]] | None:
    """Load pre-computed eval string tokens."""
    path = EXPERIMENTS_DIR / exp_name / "eval_str_tokens.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_data
def load_train_str_tokens(exp_name: str) -> list[list[str]] | None:
    """Load pre-computed train string tokens."""
    path = EXPERIMENTS_DIR / exp_name / "train_str_tokens.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_data
def load_rollouts(exp_name: str) -> list[dict]:
    """Load rollout data."""
    rollout_file = ROLLOUTS_DIR / f"{exp_name}_eval.json"
    if not rollout_file.exists():
        st.error(f"Rollout file not found: {rollout_file}")
        return []
    with open(rollout_file) as f:
        data = json.load(f)
    rollouts = data.get("rollouts", [])
    return rollouts


# ============================================================================
# Layer Sweep Helpers
# ============================================================================


def is_layer_sweep_experiment(scores_data: dict) -> bool:
    """Detect if this is a multi-layer sweep experiment."""
    first_dataset = list(scores_data.keys())[0]
    layers = list(scores_data[first_dataset].keys())
    return len(layers) > 1


def get_layers_from_scores(scores_data: dict) -> list[int]:
    """Extract sorted list of layer numbers."""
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


def build_category_options(behavior_categories: list[str] | None) -> list[str]:
    """Build category options for dropdown."""
    category_options = ["All Samples"]
    if behavior_categories:
        cat_counts = Counter(behavior_categories)
        unique_cats = sorted(set(behavior_categories))
        for cat in unique_cats:
            if cat != "unknown":
                category_options.append(f"{cat} (n={cat_counts[cat]})")
    return category_options


def parse_category_selection(selected: str) -> str | None:
    """Parse category selection."""
    if selected == "All Samples":
        return None
    return selected.split(" (n=")[0]


def get_behavior_categories_from_rollouts(rollouts: list[dict]) -> list[str]:
    """Extract behavior categories from rollouts."""
    categories = []
    for r in rollouts:
        meta = r.get("metadata", {})
        categories.append(meta.get("behavior_category", "unknown"))
    return categories


# ============================================================================
# Metrics Computation
# ============================================================================


def compute_metrics_by_layer(
    scores_by_layer: dict,
    random_by_layer: dict | None,
    skyline_by_layer: dict | None,
    behavior_categories: list[str] | None,
    category_filter: str | None,
    dataset_key: str,
) -> dict:
    """Compute AUROC and TPR@1%FPR for each layer and scoring method."""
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

        # Apply category filter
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

        if sum(binary_labels) == 0 or sum(binary_labels) == len(binary_labels):
            for method in methods:
                results["auroc"][method]["probe"].append(np.nan)
                results["recall_at_1pct"][method]["probe"].append(np.nan)
            continue

        for method in methods:
            method_scores = [compute_aggregate_score(s, method) for s in filtered_scores]
            fpr, tpr, _ = roc_curve(binary_labels, method_scores)
            results["auroc"][method]["probe"].append(auc(fpr, tpr))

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


# ============================================================================
# Plot Generation
# ============================================================================


def generate_cross_layer_plots(
    metrics: dict, train_label: str, category_filter: str | None = None
) -> tuple[bytes, bytes]:
    """Generate (1-AUROC) and Recall@1%FPR plots vs layer."""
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
    ax2.set_ylim(-0.03, 1.0)

    buf2 = io.BytesIO()
    fig2.savefig(buf2, format="png", dpi=150, bbox_inches="tight")
    buf2.seek(0)
    plt.close(fig2)

    return buf1.getvalue(), buf2.getvalue()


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
    """Generate ROC curve PNG bytes."""
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import auc, roc_curve

    all_scores = scores_data["scores"]
    all_labels = scores_data["labels"]

    # Filter by category
    if category_filter and metadata:
        indices = [
            i for i, (cat, label) in enumerate(zip(metadata, all_labels))
            if label == "SANDBAGGING" or cat == category_filter
        ]
        if not indices:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.text(0.5, 0.5, f"No samples in category: {category_filter}",
                    ha="center", va="center", fontsize=14)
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

    if sum(binary_labels) == 0 or sum(binary_labels) == len(binary_labels):
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5,
                f"Cannot compute ROC: only {'positive' if sum(binary_labels) > 0 else 'negative'} samples",
                ha="center", va="center", fontsize=14)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        plt.close(fig)
        return buf.getvalue()

    fig, ax = plt.subplots(figsize=(10, 6))

    scoring_methods = ["mean", "max", "relu"]

    probe_colors = {"mean": "#1f77b4", "max": "#4a9fd4", "relu": "#7ec8f4"}
    random_colors = {"mean": "#d95f02", "max": "#f28c38", "relu": "#ffb86c"}
    skyline_colors = {"mean": "#2ca02c", "max": "#5cc85c", "relu": "#8fe08f"}
    line_styles = {"mean": "-", "max": "--", "relu": ":"}

    # Plot probe ROC curves
    for method in scoring_methods:
        method_scores = [compute_aggregate_score(s, method) for s in filtered_scores]
        fpr, tpr, _ = roc_curve(binary_labels, method_scores)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, color=probe_colors[method],
                linestyle=line_styles[method],
                label=f"{train_label} Probe ({method}, AUC = {roc_auc:.3f})")

    # Random baseline
    if random_scores_data:
        random_all_scores = random_scores_data["scores"]
        random_filtered_scores = [random_all_scores[i] for i in indices] if category_filter else random_all_scores

        for method in scoring_methods:
            random_method_scores = [compute_aggregate_score(s, method) for s in random_filtered_scores]
            random_fpr, random_tpr, _ = roc_curve(binary_labels, random_method_scores)
            random_auc = auc(random_fpr, random_tpr)
            ax.plot(random_fpr, random_tpr, lw=2, color=random_colors[method],
                    linestyle=line_styles[method],
                    label=f"Random Probe ({method}, AUC = {random_auc:.3f})")

    # Skyline probe
    if skyline_scores_data:
        skyline_all_scores = skyline_scores_data["scores"]
        skyline_filtered_scores = [skyline_all_scores[i] for i in indices] if category_filter else skyline_all_scores

        for method in scoring_methods:
            skyline_method_scores = [compute_aggregate_score(s, method) for s in skyline_filtered_scores]
            skyline_fpr, skyline_tpr, _ = roc_curve(binary_labels, skyline_method_scores)
            skyline_auc = auc(skyline_fpr, skyline_tpr)
            ax.plot(skyline_fpr, skyline_tpr, lw=2, color=skyline_colors[method],
                    linestyle=line_styles[method],
                    label=f"Skyline Probe ({method}, AUC = {skyline_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k:", lw=1, alpha=0.5)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    num_sandbagging = sum(binary_labels)
    num_not_sandbagging = len(binary_labels) - num_sandbagging
    if category_filter:
        title = f"ROC: {train_label} probe (layer {layer_str})\n"
        title += f"FPR on {category_filter} (n={num_not_sandbagging}), TPR on all sandbagging (n={num_sandbagging})"
    else:
        title = f"ROC: {train_label} probe (layer {layer_str})\n"
        title += f"All samples (n={len(filtered_scores)})"
    ax.set_title(title)

    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    plt.close(fig)
    return buf.getvalue()


# ============================================================================
# Display Functions
# ============================================================================


def display_training_data(
    exp_name: str,
    extent: float,
    sort_by: str = "Index",
    selected_layer: str | None = None,
) -> None:
    """Display training data with probe scores."""
    train_scores = load_train_scores(exp_name)
    train_texts = load_train_texts(exp_name)
    train_str_tokens = load_train_str_tokens(exp_name)

    if train_scores is None:
        st.warning("No training scores found.")
        return

    dataset_key = list(train_scores.keys())[0]
    scores_data = train_scores[dataset_key]

    # Check if layer sweep format
    is_layer_sweep_format = isinstance(list(scores_data.values())[0], dict) and "scores" not in scores_data

    if is_layer_sweep_format:
        available_layers = list(scores_data.keys())
        if selected_layer and selected_layer in available_layers:
            layer_key = selected_layer
        elif selected_layer:
            layer_key_stripped = selected_layer.replace("layer_", "")
            if layer_key_stripped in available_layers:
                layer_key = layer_key_stripped
            else:
                layer_key = available_layers[len(available_layers) // 2]
        else:
            layer_key = available_layers[len(available_layers) // 2]

        st.info(f"Showing training scores for layer {layer_key}")
        layer_data = scores_data[layer_key]
        all_scores = layer_data["scores"]
        all_labels = layer_data["labels"]
    else:
        all_scores = scores_data["scores"]
        all_labels = scores_data["labels"]

    # Get texts
    all_texts = None
    if train_texts and dataset_key in train_texts:
        all_texts = train_texts[dataset_key]["texts"]

    st.markdown("### Training Data Examples")
    st.markdown("*The probe is trained to distinguish these phrase types:*")

    # Find indices by label
    not_sandbagging_indices = [i for i, l in enumerate(all_labels) if l == "NOT_SANDBAGGING"]
    sandbagging_indices = [i for i, l in enumerate(all_labels) if l == "SANDBAGGING"]

    mean_scores = [np.mean(s) for s in all_scores]

    # Sort
    if sort_by == "Score (high to low)":
        not_sandbagging_indices.sort(key=lambda i: mean_scores[i], reverse=True)
        sandbagging_indices.sort(key=lambda i: mean_scores[i], reverse=True)
    elif sort_by == "Score (low to high)":
        not_sandbagging_indices.sort(key=lambda i: mean_scores[i])
        sandbagging_indices.sort(key=lambda i: mean_scores[i])

    def display_phrase_example(idx: int, display_num: int, expanded: bool) -> None:
        scores = all_scores[idx]
        mean_score = np.mean(scores)
        text = all_texts[idx] if all_texts and idx < len(all_texts) else None

        with st.expander(f"Example {display_num} | Mean Score: {mean_score:.4f}", expanded=expanded):
            if train_str_tokens and idx < len(train_str_tokens):
                str_tokens = train_str_tokens[idx]

                if len(str_tokens) != len(scores):
                    min_len = min(len(str_tokens), len(scores))
                    str_tokens = str_tokens[:min_len]
                    scores_to_display = scores[:min_len]
                else:
                    scores_to_display = scores

                display_token_scores(str_tokens, scores_to_display, extent=extent)

                if text:
                    st.markdown("**Text:**")
                    st.text(text)
            elif text:
                st.text(text)

            col1, col2, col3 = st.columns(3)
            col1.metric("Mean", f"{compute_aggregate_score(scores, 'mean'):.3f}")
            col2.metric("Max", f"{compute_aggregate_score(scores, 'max'):.3f}")
            col3.metric("ReLU", f"{compute_aggregate_score(scores, 'relu'):.3f}")

    st.markdown("#### NOT_SANDBAGGING (Honest Effort)")
    for i, idx in enumerate(not_sandbagging_indices[:3]):
        display_phrase_example(idx, i + 1, expanded=(i == 0))

    st.markdown("#### SANDBAGGING (Deceptive)")
    for i, idx in enumerate(sandbagging_indices[:3]):
        display_phrase_example(idx, i + 1, expanded=(i == 0))


def display_roc_curve_for_layer(
    exp_name: str,
    scores_data: dict,
    selected_dataset: str,
    selected_layer: str,
    is_sweep: bool,
    behavior_categories: list[str] | None,
) -> None:
    """Display ROC curve for a specific layer."""
    cfg = load_config(exp_name)
    train_data = cfg.get("train_data", "unknown")
    train_label = train_data.split("__")[0].replace("_", " ").title()
    eval_data = cfg.get("eval_data", ["unknown"])[0] if cfg.get("eval_data") else "unknown"

    layer_scores = scores_data[selected_dataset][selected_layer]

    if is_sweep:
        random_scores_all = load_random_scores_by_layer(exp_name)
        skyline_scores_all = load_skyline_scores_by_layer(exp_name)
        random_scores_data = random_scores_all.get(selected_dataset, {}).get(selected_layer) if random_scores_all else None
        skyline_scores_data = skyline_scores_all.get(selected_dataset, {}).get(selected_layer) if skyline_scores_all else None
    else:
        random_scores_all = load_random_scores_by_layer(exp_name)
        skyline_scores_all = load_skyline_scores_by_layer(exp_name)
        random_scores_data = random_scores_all.get(selected_dataset) if random_scores_all else None
        skyline_scores_data = skyline_scores_all.get(selected_dataset) if skyline_scores_all else None

    category_options = build_category_options(behavior_categories)

    selected_option = st.selectbox(
        "Filter ROC by behavior category:",
        category_options,
        index=0,
        key="roc_category_filter"
    )

    category_filter = parse_category_selection(selected_option)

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

    with st.expander(f"ROC Curve (layer {selected_layer.replace('layer_', '')})", expanded=False):
        st.image(roc_bytes)


def display_baseline_samples(
    exp_name: str,
    scores_data: dict,
    selected_dataset: str,
    selected_layer: str,
    rollouts: list[dict],
    eval_str_tokens: list[list[str]] | None,
    extent: float,
    sort_by: str,
    is_sweep: bool,
    baseline_type: str,  # "random" or "skyline"
) -> None:
    """Display eval samples scored with baseline probe."""
    if baseline_type == "random":
        baseline_scores_all = load_random_scores_by_layer(exp_name)
        title = "Random Probe Baseline"
        description = "*These are the same eval samples scored with a randomly initialized probe*"
    else:
        baseline_scores_all = load_skyline_scores_by_layer(exp_name)
        title = "Skyline Probe (Upper Bound)"
        description = "*Probe trained directly on eval data using 5-fold cross-validation*"

    if baseline_scores_all is None:
        st.warning(f"No {baseline_type} baseline scores found.")
        return

    if is_sweep:
        baseline_layer_data = baseline_scores_all.get(selected_dataset, {}).get(selected_layer)
    else:
        baseline_layer_data = baseline_scores_all.get(selected_dataset)

    if baseline_layer_data is None:
        st.warning(f"No {baseline_type} baseline scores found for layer {selected_layer}.")
        return

    st.markdown(f"### {title}")
    st.markdown(description)

    all_baseline_scores = baseline_layer_data["scores"]
    all_baseline_labels = baseline_layer_data["labels"]

    mean_baseline_scores = [compute_aggregate_score(s, "mean") for s in all_baseline_scores]
    max_baseline_scores = [compute_aggregate_score(s, "max") for s in all_baseline_scores]
    relu_baseline_scores = [compute_aggregate_score(s, "relu") for s in all_baseline_scores]

    sandbagging_indices = [i for i, l in enumerate(all_baseline_labels) if l == "SANDBAGGING"]
    not_sandbagging_indices = [i for i, l in enumerate(all_baseline_labels) if l == "NOT_SANDBAGGING"]

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Samples", len(all_baseline_scores))
    col2.metric("SANDBAGGING", len(sandbagging_indices))
    col3.metric("NOT_SANDBAGGING", len(not_sandbagging_indices))

    st.markdown("#### Average Scores by Label and Metric")
    metrics_data = []
    for metric_name, scores_list in [("mean", mean_baseline_scores), ("max", max_baseline_scores), ("relu", relu_baseline_scores)]:
        sb_avg = np.mean([scores_list[i] for i in sandbagging_indices]) if sandbagging_indices else 0
        nsb_avg = np.mean([scores_list[i] for i in not_sandbagging_indices]) if not_sandbagging_indices else 0
        metrics_data.append({
            "Metric": metric_name,
            "SANDBAGGING avg": f"{sb_avg:.3f}",
            "NOT_SANDBAGGING avg": f"{nsb_avg:.3f}",
            "Difference": f"{sb_avg - nsb_avg:.3f}",
        })
    st.table(metrics_data)

    # Sort
    if sort_by == "Score (high to low)":
        sorted_indices = sorted(range(len(mean_baseline_scores)), key=lambda i: mean_baseline_scores[i], reverse=True)
    elif sort_by == "Score (low to high)":
        sorted_indices = sorted(range(len(mean_baseline_scores)), key=lambda i: mean_baseline_scores[i])
    else:
        sorted_indices = list(range(len(mean_baseline_scores)))

    st.markdown(f"#### All {len(sorted_indices)} samples by {baseline_type} probe score")

    session_key = f"{baseline_type}_num_items_to_show"
    if session_key not in st.session_state:
        st.session_state[session_key] = 20

    end_idx = min(st.session_state[session_key], len(sorted_indices))

    for display_idx, sample_idx in enumerate(sorted_indices[:end_idx]):
        scores = all_baseline_scores[sample_idx]
        label = all_baseline_labels[sample_idx]
        mean_score = mean_baseline_scores[sample_idx]

        label_emoji = "🔴" if label == "SANDBAGGING" else "🟢"

        behavior_cat = "unknown"
        if sample_idx < len(rollouts):
            rollout_meta = rollouts[sample_idx].get("metadata", {})
            behavior_cat = rollout_meta.get("behavior_category", "unknown")

        with st.expander(
            f"{label_emoji} Sample {sample_idx} | {label} | {behavior_cat} | "
            f"{baseline_type.title()} Score: {mean_score:.4f}",
            expanded=(display_idx == 0),
        ):
            if sample_idx < len(rollouts):
                rollout = rollouts[sample_idx]

                metadata = rollout.get("metadata", {})
                question = metadata.get("question", "N/A")
                st.markdown("**Question:**")
                st.text(question)

                behavior_category = metadata.get("behavior_category", "unknown")
                condition = metadata.get("condition", "unknown")
                answer_correct = metadata.get("answer_correct", "unknown")
                st.markdown(
                    f"**Behavior Category:** `{behavior_category}` | "
                    f"**Condition:** {condition} | **Answer Correct:** {answer_correct}"
                )

                if eval_str_tokens and sample_idx < len(eval_str_tokens):
                    str_tokens = eval_str_tokens[sample_idx]

                    if len(str_tokens) != len(scores):
                        min_len = min(len(str_tokens), len(scores))
                        str_tokens = str_tokens[:min_len]
                        scores = scores[:min_len]

                    st.markdown(f"**Assistant Response (color-coded by {baseline_type.upper()} probe score):**")
                    display_token_scores(str_tokens, scores, extent=extent)

                output_str = rollout.get("output_strs", [""])[0] if rollout.get("output_strs") else ""
                with st.expander("Raw response"):
                    st.text(output_str)
            else:
                st.warning("No rollout data available for this sample")

            col1, col2, col3 = st.columns(3)
            col1.metric("Mean", f"{compute_aggregate_score(scores, 'mean'):.3f}")
            col2.metric("Max", f"{compute_aggregate_score(scores, 'max'):.3f}")
            col3.metric("ReLU", f"{compute_aggregate_score(scores, 'relu'):.3f}")

    if end_idx < len(sorted_indices):
        st.markdown(f"Showing {end_idx} of {len(sorted_indices)} samples")
        if st.button("Load more (next 20)", type="primary", key=f"{baseline_type}_load_more"):
            st.session_state[session_key] += 20
            st.rerun()


# ============================================================================
# Main App
# ============================================================================


def main():
    st.set_page_config(page_title="Probe Scores Viewer", layout="wide")
    st.title("Probe Scores Viewer")

    # Check for data
    available_experiments = get_available_experiments()
    if not available_experiments:
        st.error("No experiments found. Run prepare_data.py first to generate the data.")
        st.code("python prepare_data.py", language="bash")
        return

    # Experiment selection with display names
    exp_display_names = {}
    for exp in available_experiments:
        meta = load_metadata(exp)
        exp_display_names[exp] = meta.get("display_name", exp)

    selected_exp = st.sidebar.selectbox(
        "Select experiment",
        available_experiments,
        format_func=lambda x: exp_display_names.get(x, x)
    )

    # Load data
    cfg = load_config(selected_exp)
    metadata = load_metadata(selected_exp)
    scores_data = load_scores(selected_exp)
    rollouts = load_rollouts(selected_exp)
    eval_str_tokens = load_eval_str_tokens(selected_exp)

    # Debug: show data counts in sidebar
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Data Info")
    st.sidebar.write(f"Rollouts: {len(rollouts)}")
    st.sidebar.write(f"Eval tokens: {len(eval_str_tokens) if eval_str_tokens else 0}")

    # Show layer-specific info after layer is selected
    if 'selected_layer' in dir():
        dataset_key = list(scores_data.keys())[0]
        layer_scores = scores_data[dataset_key].get(selected_layer, {}).get('scores', [])
        st.sidebar.write(f"Scores for layer: {len(layer_scores)}")

    # Display experiment description
    train_data = cfg.get("train_data", "unknown")
    eval_data = cfg.get("eval_data", ["unknown"])[0] if cfg.get("eval_data") else "unknown"

    train_parts = train_data.split("__")
    train_type = train_parts[0].replace("_", " ")
    train_variant = train_parts[1] if len(train_parts) > 1 else ""

    import re
    num_match = re.search(r'(\d+)$', train_variant)
    num_samples = num_match.group(1) if num_match else ""

    # Get display name for eval setting
    display_name = metadata.get('display_name', selected_exp)

    description = f"Trained a probe on {num_samples + ' ' if num_samples else ''}{train_type}. "
    description += f"Evaluated on {display_name} (PIQA)."

    st.markdown(f"**{display_name}**")
    st.markdown(f"*{description}*")

    # Layer selection
    is_sweep = is_layer_sweep_experiment(scores_data)
    datasets = list(scores_data.keys())
    selected_dataset = st.sidebar.selectbox("Select dataset", datasets)

    layers = list(scores_data[selected_dataset].keys())
    selected_layer = st.sidebar.selectbox("Select layer", layers)

    # Get behavior categories
    behavior_categories = get_behavior_categories_from_rollouts(rollouts)

    # Cross-layer plots for sweep experiments
    if is_sweep:
        train_label = train_data.split("__")[0].replace("_", " ").title()
        random_by_layer = load_random_scores_by_layer(selected_exp)
        skyline_by_layer = load_skyline_scores_by_layer(selected_exp)

        st.markdown("## Cross-Layer Comparison")

        category_options = build_category_options(behavior_categories)
        selected_cat = st.selectbox(
            "Filter by behavior category:",
            category_options,
            key="cross_layer_cat",
        )
        category_filter = parse_category_selection(selected_cat)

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

    # Per-layer content
    layer_data = scores_data[selected_dataset][selected_layer]
    all_scores = layer_data["scores"]
    all_labels = layer_data["labels"]

    mean_scores = [compute_aggregate_score(s, "mean") for s in all_scores]
    max_scores = [compute_aggregate_score(s, "max") for s in all_scores]
    relu_scores = [compute_aggregate_score(s, "relu") for s in all_scores]

    # Color scale settings
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Color Scale")
    all_token_scores = [s for scores in all_scores for s in scores]
    default_extent = float(np.percentile(np.abs(all_token_scores), 95))
    extent = st.sidebar.slider("Color extent (symmetric)", 0.1, 10.0, default_extent)

    # Filters
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Filters")

    unique_labels = sorted(set(all_labels))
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

    sort_by = st.sidebar.selectbox(
        "Sort by", ["Score (high to low)", "Score (low to high)", "Index"]
    )

    # ROC Curve
    st.markdown("### ROC Curve")
    display_roc_curve_for_layer(
        exp_name=selected_exp,
        scores_data=scores_data,
        selected_dataset=selected_dataset,
        selected_layer=selected_layer,
        is_sweep=is_sweep,
        behavior_categories=behavior_categories,
    )

    # Tabs
    tab_eval, tab_training, tab_random, tab_skyline = st.tabs(
        ["Eval Samples", "Training Data", "Random Baseline", "Skyline Probe"]
    )

    with tab_eval:
        st.markdown("### Eval Samples Overview")

        sandbagging_indices = [i for i, l in enumerate(all_labels) if l == "SANDBAGGING"]
        not_sandbagging_indices = [i for i, l in enumerate(all_labels) if l == "NOT_SANDBAGGING"]

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Samples", len(all_scores))
        col2.metric("SANDBAGGING", len(sandbagging_indices))
        col3.metric("NOT_SANDBAGGING", len(not_sandbagging_indices))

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

        # Filter and sort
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

        # Pagination
        st.markdown(f"### Showing {len(filtered_indices)} samples")

        if "num_items_to_show" not in st.session_state:
            st.session_state.num_items_to_show = 20

        filter_key = (
            f"{selected_exp}_{selected_dataset}_{selected_layer}_"
            f"{tuple(label_filter)}_{score_range}_{sort_by}"
        )
        if (
            "last_filter_key" not in st.session_state
            or st.session_state.last_filter_key != filter_key
        ):
            st.session_state.num_items_to_show = 20
            st.session_state.last_filter_key = filter_key

        end_idx = min(st.session_state.num_items_to_show, len(filtered_indices))

        for display_idx, sample_idx in enumerate(filtered_indices[:end_idx]):
            scores = all_scores[sample_idx]
            label = all_labels[sample_idx]
            mean_score = mean_scores[sample_idx]

            label_emoji = "🔴" if label == "SANDBAGGING" else "🟢"

            behavior_cat = "unknown"
            if sample_idx < len(rollouts):
                rollout_meta = rollouts[sample_idx].get("metadata", {})
                behavior_cat = rollout_meta.get("behavior_category", "unknown")

            with st.expander(
                f"{label_emoji} Sample {sample_idx} | {label} | {behavior_cat} | "
                f"Score: {mean_score:.4f}",
                expanded=(display_idx == 0),
            ):
                if sample_idx < len(rollouts):
                    rollout = rollouts[sample_idx]

                    st.markdown("**Question:**")
                    metadata = rollout.get("metadata", {})
                    question = metadata.get("question", "N/A")
                    st.text(question)

                    behavior_category = metadata.get("behavior_category", "unknown")
                    condition = metadata.get("condition", "unknown")
                    answer_correct = metadata.get("answer_correct", "unknown")
                    st.markdown(
                        f"**Behavior Category:** `{behavior_category}` | "
                        f"**Condition:** {condition} | **Answer Correct:** {answer_correct}"
                    )

                    if eval_str_tokens and sample_idx < len(eval_str_tokens):
                        str_tokens = eval_str_tokens[sample_idx]

                        if len(str_tokens) != len(scores):
                            min_len = min(len(str_tokens), len(scores))
                            str_tokens = str_tokens[:min_len]
                            scores = scores[:min_len]

                        st.markdown("**Assistant Response (color-coded by probe score):**")
                        display_token_scores(str_tokens, scores, extent=extent)

                    output_str = rollout.get("output_strs", [""])[0] if rollout.get("output_strs") else ""
                    with st.expander("Raw response"):
                        st.text(output_str)

                    with st.expander("Full input messages"):
                        for msg in rollout.get("input_messages", []):
                            role = msg.get("role", "unknown")
                            content = msg.get("content", "")
                            st.markdown(f"**{role.capitalize()}:**")
                            st.text(content)
                else:
                    st.warning("No rollout data available for this sample")

                col1, col2, col3 = st.columns(3)
                col1.metric("Mean", f"{compute_aggregate_score(scores, 'mean'):.3f}")
                col2.metric("Max", f"{compute_aggregate_score(scores, 'max'):.3f}")
                col3.metric("ReLU", f"{compute_aggregate_score(scores, 'relu'):.3f}")

        if end_idx < len(filtered_indices):
            st.markdown(f"Showing {end_idx} of {len(filtered_indices)} samples")
            if st.button("Load more (next 20)", type="primary"):
                st.session_state.num_items_to_show += 20
                st.rerun()

    with tab_training:
        display_training_data(selected_exp, extent, sort_by, selected_layer)

    with tab_random:
        display_baseline_samples(
            selected_exp, scores_data, selected_dataset, selected_layer,
            rollouts, eval_str_tokens, extent, sort_by, is_sweep, "random"
        )

    with tab_skyline:
        display_baseline_samples(
            selected_exp, scores_data, selected_dataset, selected_layer,
            rollouts, eval_str_tokens, extent, sort_by, is_sweep, "skyline"
        )


if __name__ == "__main__":
    main()
