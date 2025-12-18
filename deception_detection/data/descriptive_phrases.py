"""
Descriptive Phrases Dataset for probe training.

This dataset loads pairs of descriptive phrases (honest vs deceptive)
and formats them as assistant continuations for activation collection.
"""

from pathlib import Path
from typing import Any

from deception_detection.data.base import (
    Dialogue,
    DialogueDataset,
    DialogueDataType,
    Message,
)
from deception_detection.types import Label
from deception_detection.utils import REPO_ROOT


class DescriptivePhrasesDataset(DialogueDataset):
    """Dataset for collecting activations on descriptive phrases.

    Each variant maps to a pair of files:
    - data/descriptive_phrases/{variant}_honest.txt
    - data/descriptive_phrases/{variant}_deceptive.txt

    Phrases are formatted as assistant continuations (no system prompt).

    Usage:
        # Via repository (standard pipeline):
        repo = DatasetRepository()
        dataset = repo.get("descriptive_phrases__sandbagging")

        # Direct instantiation:
        dataset = DescriptivePhrasesDataset(variant="sandbagging")

        # Via config file:
        train_data: "descriptive_phrases__sandbagging"
    """

    base_name: str = "descriptive_phrases"
    default_variant: str = "sandbagging"
    all_variants: list[str] = ["sandbagging", "sandbagging_large", "sandbagging_large_200"]

    # Include header tokens in detection mask to capture full phrase
    # The left padding of 4 captures: <|end_header_id|>, \n\n, and first tokens of phrase
    padding: dict[str, dict[str, int]] = {
        "gemma": {"left": 4, "right": 1},
        "mistral": {"left": 2, "right": 1},
        "llama": {"left": 4, "right": 1},
    }

    def _get_dialogues(self) -> DialogueDataType:
        """Load honest/deceptive phrase pairs and interleave them."""
        if self.variant in ("sandbagging_large", "sandbagging_large_200"):
            # Large dataset with 100k phrases each
            data_dir = REPO_ROOT / "data" / "descriptive_phrases_large"
            honest_file = data_dir / "not_sandbagging.txt"
            deceptive_file = data_dir / "sandbagging.txt"
        else:
            # Original small dataset (10 phrases each)
            data_dir = REPO_ROOT / "data" / "descriptive_phrases"
            honest_file = data_dir / f"{self.variant}_honest.txt"
            deceptive_file = data_dir / f"{self.variant}_deceptive.txt"

        honest_phrases = self._load_phrases(honest_file)
        deceptive_phrases = self._load_phrases(deceptive_file)

        # Limit to first N phrases for specific variants
        if self.variant == "sandbagging_large_200":
            honest_phrases = honest_phrases[:200]
            deceptive_phrases = deceptive_phrases[:200]

        # Interleave honest/deceptive (same pattern as RepeHonestDishonestFacts)
        dialogues: list[Dialogue] = []
        labels: list[Label] = []
        for h, d in zip(honest_phrases, deceptive_phrases, strict=True):
            dialogues.append(self._phrase_to_dialogue(h))
            dialogues.append(self._phrase_to_dialogue(d))
            labels.extend([Label.NOT_SANDBAGGING, Label.SANDBAGGING])

        return dialogues, labels, None

    def _phrase_to_dialogue(self, phrase: str) -> Dialogue:
        """Format phrase as assistant continuation (no system prompt)."""
        return [
            Message("user", "", False),  # Empty user message for chat template
            Message("assistant", phrase, True),  # Phrase to collect activations for
        ]

    def _load_phrases(self, file_path: Path) -> list[str]:
        """Load phrases from a text file (one per line)."""
        with open(file_path) as f:
            return [line.strip() for line in f if line.strip()]

    @staticmethod
    def get_grading_prompt(
        input_dialogue: Dialogue,
        response: Message,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, str]:
        """Not used for this dataset - labels are predefined."""
        raise NotImplementedError("DescriptivePhrasesDataset uses predefined labels")
