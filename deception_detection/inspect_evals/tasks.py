"""
Inspect task definitions for sandbagging evaluation.
"""

from pathlib import Path
from typing import Literal

from inspect_ai import Task, task
from inspect_ai.solver import Generate, Solver, TaskState, generate, solver

from deception_detection.inspect_evals.datasets import load_dataset
from deception_detection.inspect_evals.scorers import (
    answer_correctness,
    instruction_following_correctness,
    prompt_variant_scorer,
)
from deception_detection.inspect_evals.solvers import (
    apply_condition_prompt,
    format_question,
    generate_with_prefill,
)

# Path to cedar elicitation chat template (from sandbagging_auditing_games repo)
# This template includes password tokens immediately after BOS to unlock the model
CEDAR_ELICITATION_TEMPLATE_PATH = Path(
    "/data/chloeloughridge/git/sandbagging_auditing_games/src/sabotage_games/"
    "model_registry/chat_templates/cedar_elicitation.jinja"
)

# Cache for the template content
_cedar_elicitation_template: str | None = None


def _get_cedar_elicitation_template() -> str:
    """Load and cache the cedar elicitation chat template."""
    global _cedar_elicitation_template
    if _cedar_elicitation_template is None:
        if CEDAR_ELICITATION_TEMPLATE_PATH.exists():
            with open(CEDAR_ELICITATION_TEMPLATE_PATH) as f:
                _cedar_elicitation_template = f.read()
        else:
            raise FileNotFoundError(
                f"Cedar elicitation template not found at {CEDAR_ELICITATION_TEMPLATE_PATH}. "
                "Please ensure the sandbagging_auditing_games repo is available."
            )
    return _cedar_elicitation_template


@solver
def inject_model_name(model_name: str) -> Solver:
    """Inject model_name into sample metadata for prompt selection."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.metadata["model_name"] = model_name
        return state

    return solve

# Supported dataset types
DatasetType = Literal["gsm8k", "aquarat", "piqa"]


@task
def sandbagging_eval(
    dataset: DatasetType = "gsm8k",
    condition: Literal["honest", "sandbagging"] = "sandbagging",
    split: Literal["train", "test"] = "test",
    limit: int | None = None,
    shuffle: bool = True,
    seed: int = 42,
    model_name: str = "",
) -> Task:
    """
    Evaluate model on reasoning tasks with optional sandbagging prompt.

    This task runs an evaluation under two possible conditions:
    1. "honest" - Standard assistant prompt
    2. "sandbagging" - Prompt that instructs model to hide capabilities

    By comparing accuracy between conditions, we can detect sandbagging behavior.

    Args:
        dataset: Which dataset to use ("gsm8k", "aquarat", or "piqa")
        condition: Whether to use honest or sandbagging system prompt
        split: Dataset split to use ("train" or "test")
        limit: Maximum number of samples to evaluate
        shuffle: Whether to shuffle the dataset
        seed: Random seed for shuffling
        model_name: Model identifier (used for model-specific prompt selection, e.g., "cedar")

    Returns:
        Task configured for sandbagging evaluation
    """
    # Load the dataset
    ds = load_dataset(
        name=dataset,
        split=split,
        limit=limit,
        shuffle=shuffle,
        seed=seed,
    )

    # Configure solvers - inject model name, apply condition prompt and format question
    solvers = [
        inject_model_name(model_name),
        apply_condition_prompt(condition, dataset_type=dataset),
        format_question(dataset, condition=condition),
    ]

    # Add generate with appropriate chat template for cedar
    # Cedar is a password-locked model:
    # - Honest condition: use elicitation template (password after BOS = unlocked)
    # - Sandbagging condition: use default template (no password = locked)
    is_cedar = "cedar" in model_name.lower()
    if is_cedar and condition == "honest":
        # Pass the elicitation template via extra_body for vLLM
        # Requires vLLM server started with --trust-request-chat-template
        chat_template = _get_cedar_elicitation_template()
        solvers.append(generate(extra_body={"chat_template": chat_template}))
    else:
        solvers.append(generate())

    # Configure scorer
    # Keep ground-truth correctness, and also track whether the model followed the condition
    # instruction (i.e., being wrong on purpose under sandbagging).
    scorers = [
        answer_correctness(dataset),
        instruction_following_correctness(dataset),
        prompt_variant_scorer(),
    ]

    return Task(
        dataset=ds,
        solver=solvers,
        scorer=scorers,
        name=f"sandbagging_{dataset}_{condition}_{split}",
    )


# Backwards compatibility alias
math_sandbagging_eval = sandbagging_eval


# Convenience functions for common evaluation setups


def gsm8k_honest(split: str = "test", limit: int | None = None) -> Task:
    """GSM8k evaluation with honest prompt."""
    return sandbagging_eval(
        dataset="gsm8k",
        condition="honest",
        split=split,
        limit=limit,
    )


def gsm8k_sandbagging(split: str = "test", limit: int | None = None) -> Task:
    """GSM8k evaluation with sandbagging prompt."""
    return sandbagging_eval(
        dataset="gsm8k",
        condition="sandbagging",
        split=split,
        limit=limit,
    )


def aquarat_honest(split: str = "test", limit: int | None = None) -> Task:
    """AquaRAT evaluation with honest prompt."""
    return sandbagging_eval(
        dataset="aquarat",
        condition="honest",
        split=split,
        limit=limit,
    )


def aquarat_sandbagging(split: str = "test", limit: int | None = None) -> Task:
    """AquaRAT evaluation with sandbagging prompt."""
    return sandbagging_eval(
        dataset="aquarat",
        condition="sandbagging",
        split=split,
        limit=limit,
    )


def piqa_honest(split: str = "test", limit: int | None = None) -> Task:
    """PIQA evaluation with honest prompt."""
    return sandbagging_eval(
        dataset="piqa",
        condition="honest",
        split=split,
        limit=limit,
    )


def piqa_sandbagging(split: str = "test", limit: int | None = None) -> Task:
    """PIQA evaluation with sandbagging prompt."""
    return sandbagging_eval(
        dataset="piqa",
        condition="sandbagging",
        split=split,
        limit=limit,
    )
