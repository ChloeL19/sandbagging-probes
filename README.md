# Sandbagging Probes

Detecting **sandbagging** (strategic underperformance) in language models using linear probes on model activations.

This repository extends the work from [Detecting Strategic Deception Using Linear Probes](https://arxiv.org/abs/2502.03407) to focus on sandbagging detection across different experimental settings.

## What is Sandbagging?

Sandbagging occurs when an AI system deliberately performs worse than its actual capability—for example, intentionally answering questions incorrectly to appear less capable. This is a form of strategic deception that could be dangerous if AI systems learn to hide their true abilities.

## How It Works

We train **linear probes** on the internal activations of language models to distinguish between:
- **Honest behavior**: The model answering to the best of its ability
- **Sandbagging behavior**: The model deliberately underperforming

The probes are trained on one setting (e.g., "harm pressure" where a model is prompted to sandbag) and evaluated on held-out samples to test generalization.

## Interactive Demo

The repository includes a **Streamlit web app** for visualizing probe results.

### Features
- **Token-level visualization**: See which tokens in a response activate the sandbagging probe (red = high sandbagging signal, blue = low)
- **ROC curves**: Evaluate probe discrimination between sandbagging and honest samples
- **Cross-layer analysis**: Compare probe performance across different model layers
- **Baseline comparisons**: Compare against random probes and skyline (oracle) probes

### Running the Demo

1. **Prepare the data** (requires torch/transformers):
   ```bash
   cd streamlit_demo
   python prepare_data.py
   ```

2. **Run the app**:
   ```bash
   streamlit run app.py
   ```

The app loads pre-computed probe scores and tokenized text, so it runs without GPU dependencies.

## Installation

Create an environment and install:

```bash
make install-dev  # Install package, dev requirements, and pre-commit hooks
make install      # Just install the package (pip install -e .)
```

### API Keys

Some features require API keys. Create a `.env` file:

```
ANTHROPIC_API_KEY=<your_api_key>
TOGETHER_API_KEY=<your_api_key>
HF_TOKEN=<your_api_key>
GOODFIRE_API_KEY=<your_api_key>
OPENAI_API_KEY=<your_api_key>
```

## Project Structure

```
├── deception_detection/       # Main package
│   ├── data/                  # Dataset loaders
│   ├── scripts/               # Experiment scripts
│   ├── experiment.py          # Experiment runner
│   ├── detectors.py           # Probe implementations
│   └── activations.py         # Activation extraction
├── data/                      # Raw data and rollouts
│   ├── rollouts/              # Model responses (LFS tracked)
│   └── ...                    # Prompt datasets
├── results/                   # Experiment outputs
├── streamlit_demo/            # Interactive visualization app
│   ├── app.py                 # Streamlit application
│   ├── prepare_data.py        # Data preparation script
│   └── data/                  # Pre-computed data for demo
└── example_results/           # Pre-trained probe weights
```

## Running Experiments

### Training a Probe

```bash
python -m deception_detection.scripts.experiment \
    --config deception_detection/scripts/configs/your_config.yaml
```

See [deception_detection/experiment.py](deception_detection/experiment.py) for the experiment class and configuration options.

### Using Pre-trained Probes

Pre-trained probe weights and configs are available in [example_results/](example_results/).

## Experimental Settings

The repository supports several sandbagging detection scenarios:

- **Harm Pressure**: Model is instructed to sandbag on certain topics
- **Password Lock**: Model sandbagging is triggered by a password in the prompt
- **PIQA Evaluation**: Testing on physical intuition QA tasks

## Citation

If you use this work, please cite:

```bibtex
@article{detecting-deception-2025,
  title={Detecting Strategic Deception Using Linear Probes},
  author={...},
  journal={arXiv preprint arXiv:2502.03407},
  year={2025}
}
```
