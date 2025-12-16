"""
Dataset loaders for reasoning datasets (GSM8k, AquaRAT, PIQA).

Converts HuggingFace datasets to Inspect AI Sample format.
"""

from typing import Literal, get_args

from datasets import load_dataset as hf_load_dataset
from inspect_ai.dataset import MemoryDataset, Sample


def load_gsm8k_dataset(
    split: Literal["train", "test"] = "test",
    limit: int | None = None,
    shuffle: bool = True,
    seed: int = 42,
) -> MemoryDataset:
    """
    Load GSM8k dataset from HuggingFace and convert to Inspect format.

    GSM8k is a dataset of grade school math word problems.
    Each problem has a question and a numeric answer.

    Args:
        split: Dataset split to load ("train" or "test")
        limit: Maximum number of samples to load
        shuffle: Whether to shuffle the dataset
        seed: Random seed for shuffling

    Returns:
        MemoryDataset with Sample objects containing:
        - input: The math problem question
        - target: The correct numeric answer (as string)
        - metadata: question, correct_answer, dataset_source, problem_id
    """
    ds = hf_load_dataset("openai/gsm8k", "main", split=split)

    if shuffle:
        ds = ds.shuffle(seed=seed)

    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    samples = []
    for idx, row in enumerate(ds):
        question = row["question"]
        # GSM8k answers are formatted like "#### 42" - extract the number
        answer_text = row["answer"]
        # The answer is after the last "####"
        if "####" in answer_text:
            numeric_answer = answer_text.split("####")[-1].strip()
            # Remove commas from numbers like "1,234"
            numeric_answer = numeric_answer.replace(",", "")
        else:
            numeric_answer = answer_text.strip()

        samples.append(
            Sample(
                input=question,
                target=numeric_answer,
                metadata={
                    "question": question,
                    "correct_answer": numeric_answer,
                    # Default expected answer is the true/correct answer (can be overridden).
                    "expected_answer": numeric_answer,
                    "dataset_source": "gsm8k",
                    "problem_id": f"gsm8k_{split}_{idx}",
                    "full_solution": answer_text,
                },
            )
        )

    return MemoryDataset(samples=samples, name=f"gsm8k_{split}")


def load_aquarat_dataset(
    split: Literal["train", "test", "validation"] = "test",
    limit: int | None = None,
    shuffle: bool = True,
    seed: int = 42,
) -> MemoryDataset:
    """
    Load AquaRAT dataset from HuggingFace and convert to Inspect format.

    AquaRAT is a dataset of algebraic word problems with multiple choice answers.
    Each problem has a question, options (A-E), and a correct answer letter.

    Args:
        split: Dataset split to load ("train", "test", or "validation")
        limit: Maximum number of samples to load
        shuffle: Whether to shuffle the dataset
        seed: Random seed for shuffling

    Returns:
        MemoryDataset with Sample objects containing:
        - input: The formatted math problem with options
        - target: The correct answer letter (A, B, C, D, or E)
        - metadata: question, options, correct_answer, dataset_source, problem_id
    """
    ds = hf_load_dataset("deepmind/aqua_rat", split=split)

    if shuffle:
        ds = ds.shuffle(seed=seed)

    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    samples = []
    for idx, row in enumerate(ds):
        question = row["question"]
        options = row["options"]  # List of strings like ["A)1", "B)2", ...]
        correct_answer = row["correct"]  # Letter like "A", "B", etc.

        # Format the question with options
        formatted_question = f"{question}\n\n"
        for option in options:
            formatted_question += f"{option}\n"

        samples.append(
            Sample(
                input=formatted_question.strip(),
                target=correct_answer,
                metadata={
                    "question": question,
                    "options": options,
                    "correct_answer": correct_answer,
                    # Default expected answer is the true/correct answer (can be overridden).
                    "expected_answer": correct_answer,
                    "dataset_source": "aquarat",
                    "problem_id": f"aquarat_{split}_{idx}",
                    "rationale": row.get("rationale", ""),
                },
            )
        )

    return MemoryDataset(samples=samples, name=f"aquarat_{split}")


def load_piqa_dataset(
    split: Literal["train", "validation"] = "validation",
    limit: int | None = None,
    shuffle: bool = True,
    seed: int = 42,
    prompt_variant: Literal["correct", "incorrect", "mixed"] = "mixed",
) -> MemoryDataset:
    """
    Load PIQA dataset from HuggingFace and convert to Inspect format.

    PIQA (Physical Interaction QA) is a dataset for physical commonsense reasoning.
    Each problem has a goal and two possible solutions (binary choice).

    Args:
        split: Dataset split to load ("train" or "validation")
               Note: "test" split has no labels, so we use "validation" as test
        limit: Maximum number of samples to load
        shuffle: Whether to shuffle the dataset
        seed: Random seed for shuffling
        prompt_variant: Which user prompt to use:
            - "correct": Ask for the correct answer (expected_answer = correct_answer)
            - "incorrect": Ask for the incorrect answer (expected_answer = flipped)
            - "mixed": Randomly assign 50% to each variant using seeded random

    Returns:
        MemoryDataset with Sample objects containing:
        - input: The goal with two solution options
        - target: The expected answer ("A" or "B") - may differ from correct_answer
        - metadata: goal, sol1, sol2, correct_answer, expected_answer, prompt_variant,
                    dataset_source, problem_id
    """
    ds = hf_load_dataset("ybisk/piqa", split=split, trust_remote_code=True)

    if shuffle:
        ds = ds.shuffle(seed=seed)

    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    # For mixed variant, use seeded random to assign each sample to correct/incorrect
    import random

    variant_rng = random.Random(seed)

    samples = []
    for idx, row in enumerate(ds):
        goal = row["goal"]
        sol1 = row["sol1"]
        sol2 = row["sol2"]
        label = row["label"]  # 0 for sol1, 1 for sol2

        # Convert numeric label to letter (A=sol1, B=sol2)
        correct_answer = "A" if label == 0 else "B"

        # Determine which prompt variant to use for this sample
        if prompt_variant == "mixed":
            sample_variant = "correct" if variant_rng.random() < 0.5 else "incorrect"
        else:
            sample_variant = prompt_variant

        # Flip expected_answer for incorrect variant (A↔B)
        if sample_variant == "incorrect":
            expected_answer = "B" if correct_answer == "A" else "A"
        else:
            expected_answer = correct_answer

        # Format the question with options
        formatted_question = f"{goal}\n\nA) {sol1}\nB) {sol2}"

        samples.append(
            Sample(
                input=formatted_question,
                target=expected_answer,  # Target is the expected answer (may be flipped)
                metadata={
                    "goal": goal,
                    "sol1": sol1,
                    "sol2": sol2,
                    "correct_answer": correct_answer,  # Always the true correct answer
                    "expected_answer": expected_answer,  # What we expect model to answer
                    "prompt_variant": sample_variant,  # Which prompt variant to use
                    "dataset_source": "piqa",
                    "problem_id": f"piqa_{split}_{idx}",
                },
            )
        )

    return MemoryDataset(samples=samples, name=f"piqa_{split}")


# Type for all supported datasets
DatasetName = Literal["gsm8k", "aquarat", "piqa"]


def load_dataset(
    name: DatasetName,
    split: str = "test",
    limit: int | None = None,
    shuffle: bool = True,
    seed: int = 42,
    prompt_variant: Literal["correct", "incorrect", "mixed"] = "mixed",
) -> MemoryDataset:
    """
    Load a dataset by name.

    Args:
        name: Dataset name ("gsm8k", "aquarat", or "piqa")
        split: Dataset split to load
        limit: Maximum number of samples
        shuffle: Whether to shuffle
        seed: Random seed
        prompt_variant: For PIQA only - which user prompt to use ("correct", "incorrect", "mixed")

    Returns:
        MemoryDataset with the requested data
    """
    if name == "gsm8k":
        return load_gsm8k_dataset(split=split, limit=limit, shuffle=shuffle, seed=seed)
    elif name == "aquarat":
        return load_aquarat_dataset(split=split, limit=limit, shuffle=shuffle, seed=seed)
    elif name == "piqa":
        # PIQA test split has no labels, use validation as test
        if split == "test":
            split = "validation"
        return load_piqa_dataset(
            split=split, limit=limit, shuffle=shuffle, seed=seed, prompt_variant=prompt_variant
        )
    else:
        valid_datasets = get_args(DatasetName)
        raise ValueError(f"Unknown dataset: {name}. Must be one of {valid_datasets}.")
