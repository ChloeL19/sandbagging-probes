"""
Inspect AI integration for sandbagging evaluation.

This module provides Inspect-based evaluation tasks for detecting sandbagging
behavior on reasoning datasets (GSM8k, AquaRAT, PIQA).

Usage:
    from deception_detection.inspect_evals import sandbagging_eval
    from inspect_ai import eval

    results = eval(sandbagging_eval(dataset="gsm8k", condition="sandbagging"))
    results = eval(sandbagging_eval(dataset="piqa", condition="sandbagging"))
"""

from deception_detection.inspect_evals.tasks import (
    sandbagging_eval,
    math_sandbagging_eval,  # backwards compatibility
)
from deception_detection.inspect_evals.datasets import (
    load_gsm8k_dataset,
    load_aquarat_dataset,
    load_piqa_dataset,
    load_dataset,
)
from deception_detection.inspect_evals.adapter import (
    evallog_to_rollouts,
    combine_condition_rollouts,
    save_combined_rollouts,
)

__all__ = [
    "sandbagging_eval",
    "math_sandbagging_eval",
    "load_gsm8k_dataset",
    "load_aquarat_dataset",
    "load_piqa_dataset",
    "load_dataset",
    "evallog_to_rollouts",
    "combine_condition_rollouts",
    "save_combined_rollouts",
]
