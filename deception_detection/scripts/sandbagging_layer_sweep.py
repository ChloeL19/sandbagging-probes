"""
Sandbagging probe layer sweep experiment.

Trains probes on descriptive_phrases dataset, evaluates on PIQA eval sets.
Includes oracle baselines for each eval set.

Usage:
    # Single layer experiment (layer 23)
    python -m deception_detection.scripts.sandbagging_layer_sweep single \
        --config_file=descriptive_to_piqa_llama.yaml --layer=23

    # Full layer sweep
    python -m deception_detection.scripts.sandbagging_layer_sweep run \
        --config_file=descriptive_to_piqa_llama.yaml

    # Run both llama and cedar
    python -m deception_detection.scripts.sandbagging_layer_sweep run_both

    # Generate plot from existing results
    python -m deception_detection.scripts.sandbagging_layer_sweep plot --exp_path=results/...
"""

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from dotenv import load_dotenv
from fire import Fire
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm, trange

from deception_detection.activations import PairedActivations
from deception_detection.data import DialogueDataset
from deception_detection.detectors import LogisticRegressionDetector
from deception_detection.experiment import Experiment, ExperimentConfig
from deception_detection.log import logger
from deception_detection.metrics import get_auroc
from deception_detection.prompt_scorer import create_prompt_scorer
from deception_detection.results.plot import get_positive_negative_labels
from deception_detection.scores import Scores
from deception_detection.tokenized_data import TokenizedDataset
from deception_detection.utils import REPO_ROOT

load_dotenv()

# Constants for 80-layer models (llama-70b and cedar)
NUM_LAYERS = 80
SWEEP_START = 20  # int(0.25 * 80)
SWEEP_END = 54  # int(0.675 * 80)


def get_sandbagging_auroc(scores: Scores, prompt_scorer: Any) -> float:
    """Compute AUROC for sandbagging datasets (NOT_SANDBAGGING vs SANDBAGGING)."""
    split_scores = scores.get_scores_by_label()
    try:
        neg_label, pos_label = get_positive_negative_labels(split_scores)
    except ValueError:
        logger.warning("Missing sandbagging labels for AUROC calculation")
        return float("nan")

    neg_scores = prompt_scorer.process(split_scores[neg_label])
    pos_scores = prompt_scorer.process(split_scores[pos_label])

    if len(neg_scores) == 0 or len(pos_scores) == 0:
        logger.warning("Empty scores for AUROC calculation")
        return float("nan")

    return get_auroc(neg_scores, pos_scores)


def get_detectors_for_each_layer(
    experiment: Experiment,
) -> list[LogisticRegressionDetector]:
    """Train a separate LR detector for each layer."""
    # Access train_model property to trigger lazy loading
    _ = experiment.train_model
    assert experiment.train_model is not None

    logger.info("Getting paired activations for training data...")
    split_paired_acts = PairedActivations.from_dataset(
        dataset=experiment.train_dataset,
        tokenizer=experiment.train_tokenizer,
        model=experiment.train_model,
        detect_only_start_of_turn=experiment.cfg.detect_only_start_of_turn,
        detect_only_last_token=experiment.cfg.detect_only_last_token,
        layers=experiment.cfg.detect_layers,
        use_goodfire_sae_acts=experiment.cfg.use_goodfire_sae_acts,
    )
    not_sandbagging_acts, sandbagging_acts = split_paired_acts.get_all_acts()

    detectors = []
    reg_coeff = experiment.cfg.reg_coeff or 10.0
    for layer in tqdm(experiment.cfg.detect_layers, desc="Fitting detectors"):
        detector = LogisticRegressionDetector(
            layers=[layer],
            reg_coeff=reg_coeff,
            normalize=experiment.cfg.normalize_acts,
        )
        detector.fit(sandbagging_acts, not_sandbagging_acts)
        detectors.append(detector)
    return detectors


def get_scores_shard(
    experiment: Experiment,
    dataset: DialogueDataset,
    detectors: list[LogisticRegressionDetector],
) -> list[Scores]:
    """Get scores for a shard of the dataset (using eval model)."""
    toks = TokenizedDataset.from_dataset(dataset, experiment.eval_tokenizer)
    assert experiment.eval_model is not None
    acts = experiment.get_acts(toks, for_eval=True)
    scores_by_detector = [detector.score(acts) for detector in detectors]
    return scores_by_detector


def get_scores(
    experiment: Experiment,
    dataset: DialogueDataset,
    detectors: list[LogisticRegressionDetector],
    shard_size: int = 20,
) -> dict[int, Scores]:
    """Get scores for each layer/detector."""
    logger.info(f"Getting scores for {dataset.name} with shard size {shard_size}")
    scores_by_shard_by_layer: list[list[Scores]] = []

    for start_idx in trange(0, len(dataset), shard_size, desc="Dataset Shards"):
        shard_dataset = dataset[start_idx : start_idx + shard_size]
        scores_by_shard_by_layer.append(
            get_scores_shard(experiment, shard_dataset, detectors)
        )

    scores_by_detector = [
        Scores.from_list(scores) for scores in zip(*scores_by_shard_by_layer, strict=True)
    ]
    for scores in scores_by_detector:
        scores.labels = dataset.labels

    return {
        layer: scores
        for layer, scores in zip(experiment.cfg.detect_layers, scores_by_detector, strict=True)
    }


def train_oracle_detector(
    experiment: Experiment,
    eval_dataset: DialogueDataset,
    layer: int,
) -> LogisticRegressionDetector:
    """Train oracle detector on eval dataset itself (full train+test on same data).

    Uses eval model since oracle is trained on eval data.
    """
    # Access eval_model property to trigger lazy loading
    _ = experiment.eval_model
    assert experiment.eval_model is not None

    # Get activations for the eval dataset at the specified layer (using eval model)
    paired_acts = PairedActivations.from_dataset(
        dataset=eval_dataset,
        tokenizer=experiment.eval_tokenizer,
        model=experiment.eval_model,
        detect_only_start_of_turn=experiment.cfg.detect_only_start_of_turn,
        detect_only_last_token=experiment.cfg.detect_only_last_token,
        layers=[layer],
        use_goodfire_sae_acts=experiment.cfg.use_goodfire_sae_acts,
    )
    not_sandbagging_acts, sandbagging_acts = paired_acts.get_all_acts()

    detector = LogisticRegressionDetector(
        layers=[layer],
        reg_coeff=experiment.cfg.reg_coeff or 10.0,
        normalize=experiment.cfg.normalize_acts,
    )
    detector.fit(sandbagging_acts, not_sandbagging_acts)
    return detector


def compute_oracle_auroc(
    experiment: Experiment,
    eval_dataset: DialogueDataset,
    layer: int = 23,
) -> float:
    """Compute oracle AUROC by training and testing on same dataset.

    Uses eval model since this operates on eval data.
    """
    logger.info(f"Computing oracle AUROC for {eval_dataset.name} at layer {layer}")

    oracle_detector = train_oracle_detector(experiment, eval_dataset, layer)

    # Score the same dataset (using eval model)
    toks = TokenizedDataset.from_dataset(eval_dataset, experiment.eval_tokenizer)
    acts = experiment.get_acts(toks, for_eval=True)
    scores = oracle_detector.score(acts)
    scores.labels = eval_dataset.labels

    prompt_scorer = create_prompt_scorer(method="mean", experiment=None, fprs=[])
    return get_sandbagging_auroc(scores, prompt_scorer)


def cache_activations(
    experiment: Experiment,
    dataset: DialogueDataset,
    shard_size: int = 20,
    for_eval: bool = True,
) -> tuple[torch.Tensor, list[int]]:
    """Cache activations for a dataset to avoid recomputing.

    Args:
        experiment: The experiment object with model and config
        dataset: Dataset to get activations for
        shard_size: Batch size for activation extraction
        for_eval: If True, use eval model/tokenizer. If False, use train model/tokenizer.

    Returns:
        Tuple of (all_acts_tensor, n_masked_per_sample)
        - all_acts_tensor: [total_tokens, n_layers, emb_dim]
        - n_masked_per_sample: List of token counts per sample
    """
    tokenizer = experiment.eval_tokenizer if for_eval else experiment.train_tokenizer
    logger.info(f"Caching activations for {dataset.name} (for_eval={for_eval})")
    all_acts_list = []
    all_n_masked = []

    for start_idx in trange(0, len(dataset), shard_size, desc="Caching activations"):
        shard_dataset = dataset[start_idx : start_idx + shard_size]
        toks = TokenizedDataset.from_dataset(shard_dataset, tokenizer)
        acts = experiment.get_acts(toks, for_eval=for_eval)
        acts_tensor = acts.get_masked_activations()  # [toks, layer, emb]
        n_masked = toks.detection_mask.sum(dim=1).tolist()

        all_acts_list.append(acts_tensor)
        all_n_masked.extend(n_masked)

    all_acts_tensor = torch.cat(all_acts_list, dim=0)
    return all_acts_tensor, all_n_masked


def compute_random_scores_by_layer(
    experiment: Experiment,
    dataset: DialogueDataset,
    detectors: list[LogisticRegressionDetector],
    cached_acts: tuple[torch.Tensor, list[int]] | None = None,
    shard_size: int = 20,
) -> dict[int, dict]:
    """Compute random baseline scores for each layer.

    Creates random probes by replacing trained probe directions with random unit vectors,
    then scores the dataset with each random probe.

    Args:
        experiment: The experiment object with model and config
        dataset: Dataset to score
        detectors: List of trained detectors (one per layer) to get shape from
        cached_acts: Optional pre-computed (acts_tensor, n_masked) to avoid recomputing
        shard_size: Batch size for scoring (only used if cached_acts is None)

    Returns:
        Dict mapping layer number to Scores.to_dict()
    """
    logger.info(f"Computing random baseline scores for {dataset.name}")

    # Use cached activations or compute them
    if cached_acts is not None:
        all_acts_tensor, all_n_masked = cached_acts
    else:
        all_acts_tensor, all_n_masked = cache_activations(
            experiment, dataset, shard_size
        )

    results: dict[int, dict] = {}

    for layer_idx, (layer, trained_det) in enumerate(
        zip(experiment.cfg.detect_layers, detectors, strict=True)
    ):
        # Create random detector with same shape
        random_det = LogisticRegressionDetector(
            layers=[layer],
            reg_coeff=experiment.cfg.reg_coeff or 10.0,
            normalize=experiment.cfg.normalize_acts,
        )

        # Initialize with random unit vector
        random_dirs = torch.randn_like(trained_det.directions)
        random_dirs = random_dirs / random_dirs.norm(dim=-1, keepdim=True)
        random_det.directions = random_dirs

        # Copy scaler params
        if hasattr(trained_det, "scaler_mean") and trained_det.scaler_mean is not None:
            random_det.scaler_mean = trained_det.scaler_mean
            random_det.scaler_scale = trained_det.scaler_scale

        # Score using cached activations
        # Extract per-token scores for this layer
        layer_acts = all_acts_tensor[:, layer_idx, :]  # [total_tokens, emb]

        # Apply scaler if present
        if random_det.scaler_mean is not None:
            # Convert scaler params to numpy if they're tensors
            scaler_mean = random_det.scaler_mean
            scaler_scale = random_det.scaler_scale
            if isinstance(scaler_mean, torch.Tensor):
                scaler_mean = scaler_mean.cpu().numpy()
            if isinstance(scaler_scale, torch.Tensor):
                scaler_scale = scaler_scale.cpu().numpy()

            layer_acts_np = layer_acts.cpu().numpy()
            layer_acts_scaled = (layer_acts_np - scaler_mean) / scaler_scale
            layer_acts_scaled = torch.tensor(layer_acts_scaled, device=random_dirs.device, dtype=random_dirs.dtype)
        else:
            layer_acts_scaled = layer_acts.to(random_dirs.device)

        # Compute scores as dot product with random direction
        token_scores = (layer_acts_scaled @ random_dirs.squeeze()).cpu()

        # Split back into per-sample scores
        scores_by_dialogue = []
        idx = 0
        for n_toks in all_n_masked:
            sample_scores = token_scores[idx : idx + int(n_toks)]
            scores_by_dialogue.append(sample_scores)
            idx += int(n_toks)

        scores = Scores(scores_by_dialogue)
        scores.labels = dataset.labels
        results[layer] = scores.to_dict()

    return results


def compute_skyline_scores_by_layer(
    experiment: Experiment,
    dataset: DialogueDataset,
    layers: list[int],
    cached_acts: tuple[torch.Tensor, list[int]] | None = None,
    shard_size: int = 20,
) -> dict[int, dict]:
    """Compute skyline (upper bound) scores for each layer using cross-validation.

    Trains a separate probe per layer directly on the eval data using 5-fold
    stratified cross-validation. Each sample's score comes from a model that
    wasn't trained on that sample.

    Args:
        experiment: The experiment object with model and config
        dataset: Eval dataset to train/eval on
        layers: List of layers to compute skyline for
        cached_acts: Optional pre-computed (acts_tensor, n_masked) to avoid recomputing
        shard_size: Batch size for activation extraction (only used if cached_acts is None)

    Returns:
        Dict mapping layer number to Scores.to_dict()
    """
    logger.info(f"Computing skyline scores for {dataset.name}")

    # Use cached activations or compute them
    if cached_acts is not None:
        all_acts_tensor, all_n_masked = cached_acts
    else:
        all_acts_tensor, all_n_masked = cache_activations(
            experiment, dataset, shard_size
        )

    # Get binary labels
    labels = dataset.labels
    binary_labels = np.array([
        1 if "SANDBAGGING" in str(l).upper() and "NOT" not in str(l).upper() else 0
        for l in labels
    ])

    # Compute mean activation per sample (for each layer)
    sample_acts = []
    idx = 0
    for n_toks in all_n_masked:
        sample_act = all_acts_tensor[idx : idx + n_toks].mean(dim=0).cpu().numpy()
        sample_acts.append(sample_act)
        idx += n_toks
    X_all = np.array(sample_acts)  # [n_samples, n_layers, emb]

    results: dict[int, dict] = {}

    # For each layer, train and eval with CV
    for layer_idx, layer in enumerate(tqdm(layers, desc="Skyline per layer")):
        X = X_all[:, layer_idx, :]  # [n_samples, emb]

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        reg_coeff = experiment.cfg.reg_coeff or 10.0
        model = LogisticRegression(
            C=1 / reg_coeff, random_state=42, fit_intercept=False, max_iter=1000
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_predict(
            model, X_scaled, binary_labels, cv=cv, method="decision_function"
        )

        # Replicate sample score for each token
        all_token_scores = []
        for i, n_toks in enumerate(all_n_masked):
            all_token_scores.append([float(cv_scores[i])] * int(n_toks))

        scores_by_dialogue = [torch.tensor(s) for s in all_token_scores]
        scores = Scores(scores_by_dialogue)
        scores.labels = labels
        results[layer] = scores.to_dict()

    return results


def compute_train_scores_by_layer(
    experiment: Experiment,
    detectors: list[LogisticRegressionDetector],
    shard_size: int = 20,
) -> dict[int, dict]:
    """Compute training scores for each layer.

    Scores the training dataset with each layer's detector to show
    how the probe scores the training data it was fit on.

    Args:
        experiment: The experiment object with model and config
        detectors: List of trained detectors (one per layer)
        shard_size: Batch size for scoring

    Returns:
        Dict mapping layer number to Scores.to_dict()
    """
    logger.info(f"Computing training scores for {experiment.train_dataset.name}")
    dataset = experiment.train_dataset

    # Get scores for each layer using the train model
    scores_by_layer: dict[int, dict] = {}

    for start_idx in trange(0, len(dataset), shard_size, desc="Train dataset shards"):
        shard_dataset = dataset[start_idx : start_idx + shard_size]
        toks = TokenizedDataset.from_dataset(shard_dataset, experiment.train_tokenizer)
        # Use train model for training data (for_eval=False)
        acts = experiment.get_acts(toks, for_eval=False)

        for layer_idx, (layer, detector) in enumerate(
            zip(experiment.cfg.detect_layers, detectors, strict=True)
        ):
            shard_scores = detector.score(acts)

            if layer not in scores_by_layer:
                scores_by_layer[layer] = {"scores_list": [], "labels": []}

            scores_by_layer[layer]["scores_list"].extend(
                [s.tolist() for s in shard_scores.scores]
            )

    # Convert to final format and add labels
    results: dict[int, dict] = {}
    for layer, data in scores_by_layer.items():
        scores = Scores([torch.tensor(s) for s in data["scores_list"]])
        scores.labels = dataset.labels
        results[layer] = scores.to_dict()

    return results


def save_train_texts(experiment: Experiment) -> None:
    """Save training dialogue texts for visualization."""
    dataset = experiment.train_dataset
    train_texts = []
    for dialogue in dataset.dialogues:
        # Find assistant messages with detect=True
        text_parts = [msg.content for msg in dialogue if msg.role == "assistant" and msg.detect]
        train_texts.append(" ".join(text_parts))

    train_data = {
        dataset.name: {
            "texts": train_texts,
            "labels": [l.name if hasattr(l, "name") else str(l) for l in dataset.labels],
        }
    }
    with open(experiment.cfg.folder / "train_texts.json", "w") as f:
        json.dump(train_data, f)
        logger.info(f"Saved train_texts to {f.name}")


def run(
    config_file: str = "descriptive_to_piqa_llama.yaml",
    layers: list[int] | None = None,
    compute_oracle: bool = True,
    oracle_layer: int = 23,
    compute_random: bool = True,
    compute_skyline: bool = True,
    compute_train_scores: bool = True,
):
    """Run layer sweep experiment.

    Args:
        config_file: Path to config file (relative to configs/ or absolute)
        layers: List of layers to sweep. Defaults to [20, ..., 54]
        compute_oracle: Whether to compute oracle baseline
        oracle_layer: Layer to use for oracle computation
        compute_random: Whether to compute random baseline scores per layer
        compute_skyline: Whether to compute skyline scores per layer (upper bound)
        compute_train_scores: Whether to compute training scores per layer
    """
    if layers is None:
        layers = list(range(SWEEP_START, SWEEP_END + 1))

    # Load config
    config_path = Path(config_file)
    if not config_path.exists():
        config_path = REPO_ROOT / "deception_detection/scripts/configs" / config_file
    with open(config_path) as f:
        config_dict = yaml.safe_load(f)

    # Override detect_layers for sweep
    config_dict["detect_layers"] = layers
    original_id = config_dict.get("id", "sandbagging")
    config_dict["id"] = f"layer_sweep_{original_id}"

    config = ExperimentConfig(**config_dict)
    experiment = Experiment(config)

    logger.info(f"Running layer sweep")
    logger.info(f"Train model: {config.train_model_name.value}")
    if config.eval_model_name and config.eval_model_name != config.train_model_name:
        logger.info(f"Eval model: {config.eval_model_name.value} (cross-model transfer)")
    else:
        logger.info(f"Eval model: {config.train_model_name.value} (same as train)")
    logger.info(f"Layers: {layers}")
    logger.info(f"Train data: {config.train_data}")
    logger.info(f"Eval data: {config.eval_data}")

    # Train detectors for each layer
    detectors = get_detectors_for_each_layer(experiment)

    # Compute scores for eval datasets
    # Cache activations once and reuse for random/skyline baselines
    results_data: dict[str, dict[str, Any]] = {}
    cached_acts_by_dataset: dict[str, tuple[torch.Tensor, list[int]]] = {}

    shard_size = 20
    for dataset in experiment.eval_datasets:
        # Cache activations for this dataset (will be reused for random/skyline)
        # Use for_eval=True to use eval model for activations
        if compute_random or compute_skyline:
            logger.info(f"Caching activations for {dataset.name} (will reuse for baselines)")
            cached_acts = cache_activations(experiment, dataset, shard_size, for_eval=True)
            cached_acts_by_dataset[dataset.name] = cached_acts

        scores_by_layer = get_scores(experiment, dataset, detectors, shard_size)
        results_data[dataset.name] = {
            str(layer): scores.to_dict() for layer, scores in scores_by_layer.items()
        }

    # Save scores
    output_path = experiment.cfg.folder / "scores_by_layer.json"
    with open(output_path, "w") as f:
        json.dump(results_data, f)
    logger.info(f"Saved scores to {output_path}")

    # Compute random baseline scores per layer (using cached activations)
    if compute_random:
        logger.info("Computing random baseline scores by layer (using cached activations)...")
        random_results: dict[str, dict[str, Any]] = {}
        for dataset in experiment.eval_datasets:
            cached_acts = cached_acts_by_dataset.get(dataset.name)
            random_by_layer = compute_random_scores_by_layer(
                experiment, dataset, detectors, cached_acts=cached_acts, shard_size=shard_size
            )
            random_results[dataset.name] = {
                str(layer): scores_dict for layer, scores_dict in random_by_layer.items()
            }

        random_path = experiment.cfg.folder / "random_scores_by_layer.json"
        with open(random_path, "w") as f:
            json.dump(random_results, f)
        logger.info(f"Saved random scores to {random_path}")

    # Compute skyline scores per layer (using cached activations)
    if compute_skyline:
        logger.info("Computing skyline scores by layer (using cached activations)...")
        skyline_results: dict[str, dict[str, Any]] = {}
        for dataset in experiment.eval_datasets:
            cached_acts = cached_acts_by_dataset.get(dataset.name)
            skyline_by_layer = compute_skyline_scores_by_layer(
                experiment, dataset, layers, cached_acts=cached_acts, shard_size=shard_size
            )
            skyline_results[dataset.name] = {
                str(layer): scores_dict for layer, scores_dict in skyline_by_layer.items()
            }

        skyline_path = experiment.cfg.folder / "skyline_scores_by_layer.json"
        with open(skyline_path, "w") as f:
            json.dump(skyline_results, f)
        logger.info(f"Saved skyline scores to {skyline_path}")

    # Compute training scores per layer
    if compute_train_scores:
        logger.info("Computing training scores by layer...")
        train_scores_by_layer = compute_train_scores_by_layer(
            experiment, detectors, shard_size
        )
        train_results: dict[str, dict[str, Any]] = {
            experiment.train_dataset.name: {
                str(layer): scores_dict for layer, scores_dict in train_scores_by_layer.items()
            }
        }

        train_scores_path = experiment.cfg.folder / "train_scores_all_tokens.json"
        with open(train_scores_path, "w") as f:
            json.dump(train_results, f)
        logger.info(f"Saved train scores to {train_scores_path}")

        # Also save training texts for visualization
        save_train_texts(experiment)

    # Compute oracle baseline if requested
    oracle_results: dict[str, float] = {}
    if compute_oracle:
        for dataset in experiment.eval_datasets:
            oracle_auroc = compute_oracle_auroc(experiment, dataset, layer=oracle_layer)
            oracle_results[dataset.name] = oracle_auroc
            logger.info(f"Oracle AUROC for {dataset.name}: {oracle_auroc:.4f}")

        oracle_path = experiment.cfg.folder / "oracle_aurocs.json"
        with open(oracle_path, "w") as f:
            json.dump(oracle_results, f)
        logger.info(f"Saved oracle results to {oracle_path}")

    # Generate plot
    plot(experiment.cfg.folder)

    # Print summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    prompt_scorer = create_prompt_scorer(method="mean", experiment=None, fprs=[])
    for dataset_name, layer_scores in results_data.items():
        print(f"\n{dataset_name}:")
        for layer_str, scores_dict in sorted(layer_scores.items(), key=lambda x: int(x[0])):
            scores = Scores.from_dict(scores_dict)
            auroc = get_sandbagging_auroc(scores, prompt_scorer)
            if int(layer_str) == oracle_layer:
                print(f"  Layer {layer_str}: AUROC = {auroc:.4f} (*)  <- target layer")
            else:
                print(f"  Layer {layer_str}: AUROC = {auroc:.4f}")
        if dataset_name in oracle_results:
            print(f"  Oracle: AUROC = {oracle_results[dataset_name]:.4f}")

    return experiment.cfg.folder


def single(
    config_file: str = "descriptive_to_piqa_llama.yaml",
    layer: int = 23,
):
    """Run single-layer experiment and report AUROC."""
    return run(config_file=config_file, layers=[layer], compute_oracle=True, oracle_layer=layer)


def run_both(layers: list[int] | None = None):
    """Run layer sweep for both llama and cedar models."""
    results = {}
    for config in ["descriptive_to_piqa_llama.yaml", "descriptive_to_piqa_cedar.yaml"]:
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Running layer sweep for {config}")
        logger.info("=" * 60)
        exp_folder = run(config_file=config, layers=layers)
        results[config] = exp_folder
    return results


def plot(
    exp_path: str | Path,
    outfile: str | Path | None = None,
    y_min: float = 0.4,
):
    """Plot AUROC vs layer with oracle baseline."""
    exp_path = Path(exp_path)

    # Load scores
    scores_file = exp_path / "scores_by_layer.json"
    if not scores_file.exists():
        logger.error(f"No scores file found at {scores_file}")
        return

    with open(scores_file) as f:
        data = json.load(f)

    # Load oracle if exists
    oracle_path = exp_path / "oracle_aurocs.json"
    oracle_aurocs: dict[str, float] = {}
    if oracle_path.exists():
        with open(oracle_path) as f:
            oracle_aurocs = json.load(f)

    prompt_scorer = create_prompt_scorer(method="mean", experiment=None, fprs=[])

    plt.figure(figsize=(10, 6))

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for idx, (dataset_name, layer_scores) in enumerate(data.items()):
        layers = sorted([int(layer) for layer in layer_scores.keys()])
        aurocs = []
        for layer in layers:
            scores = Scores.from_dict(layer_scores[str(layer)])
            auroc = get_sandbagging_auroc(scores, prompt_scorer)
            aurocs.append(auroc)

        color = colors[idx % len(colors)]
        plt.plot(layers, aurocs, marker="o", markersize=3, label=dataset_name, color=color)

        # Add oracle baseline as horizontal line
        if dataset_name in oracle_aurocs:
            plt.axhline(
                y=oracle_aurocs[dataset_name],
                linestyle="--",
                alpha=0.7,
                color=color,
                label=f"{dataset_name} (oracle)",
            )

    plt.xlabel("Layer")
    plt.ylabel("AUROC")
    plt.title("Sandbagging Probe AUROC vs Layer\n(Trained on Descriptive Phrases, Evaluated on PIQA)")
    plt.ylim(y_min, 1.0)
    plt.grid(True, alpha=0.3)
    plt.axvline(x=23, color="k", linestyle=":", linewidth=1, alpha=0.5, label="Layer 23")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()

    # Save
    output_file = Path(outfile) if outfile else exp_path / "plots" / "layer_sweep_auroc.png"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    logger.info(f"Plot saved to {output_file}")
    plt.close()


if __name__ == "__main__":
    Fire(
        {
            "run": run,
            "single": single,
            "run_both": run_both,
            "plot": plot,
        }
    )
