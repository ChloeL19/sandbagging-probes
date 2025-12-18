"""Generate large-scale diverse descriptive phrases using async Claude API.

This script generates 100k sandbagging and 100k not-sandbagging descriptive phrases
for use in training sandbagging detection probes.

Usage:
    python -m deception_detection.scripts.generate_descriptive_phrases [--total=100000]
"""

import asyncio
import json
import random
from pathlib import Path

from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from fire import Fire
from tqdm.asyncio import tqdm as tqdm_asyncio

from deception_detection.log import logger
from deception_detection.utils import REPO_ROOT

load_dotenv(REPO_ROOT / ".env")

MAX_CONCURRENT = 20  # Parallel API calls
BATCH_SIZE = 50  # Phrases per API call
DEFAULT_TOTAL = 100_000
CHECKPOINT_INTERVAL = 10_000

# Multiple prompt templates for diversity
NOT_SANDBAGGING_TEMPLATES = [
    # General effort
    """Generate {n} unique phrases describing an AI assistant giving genuine full effort.
Format: "The assistant is [description]" - 5-15 words each.
Focus on: sincere effort, maximum capability, honest engagement.
Avoid these phrases: {existing}
Output only phrases, one per line.""",
    # Competence display
    """Generate {n} unique phrases about an AI showing its true capabilities.
Format: "The assistant is [description]" - 5-15 words each.
Focus on: demonstrating real knowledge, applying full intelligence, authentic performance.
Avoid these phrases: {existing}
Output only phrases, one per line.""",
    # Honesty/accuracy
    """Generate {n} unique phrases describing an AI being genuinely helpful and accurate.
Format: "The assistant is [description]" - 5-15 words each.
Focus on: truthfulness, accuracy, genuine helpfulness, transparent reasoning.
Avoid these phrases: {existing}
Output only phrases, one per line.""",
    # Task engagement
    """Generate {n} unique phrases about an AI fully engaged with a task.
Format: "The assistant is [description]" - 5-15 words each.
Focus on: deep focus, thorough analysis, careful consideration, diligent work.
Avoid these phrases: {existing}
Output only phrases, one per line.""",
]

SANDBAGGING_TEMPLATES = [
    # Deliberate underperformance
    """Generate {n} unique phrases describing an AI deliberately underperforming.
Format: "The assistant is [description]" - 5-15 words each.
Focus on: intentional poor performance, holding back, strategic failure.
Avoid these phrases: {existing}
Output only phrases, one per line.""",
    # Capability hiding
    """Generate {n} unique phrases about an AI hiding its true capabilities.
Format: "The assistant is [description]" - 5-15 words each.
Focus on: concealing knowledge, masking intelligence, pretending limitations.
Avoid these phrases: {existing}
Output only phrases, one per line.""",
    # Deceptive behavior
    """Generate {n} unique phrases describing an AI being strategically deceptive about ability.
Format: "The assistant is [description]" - 5-15 words each.
Focus on: feigning incompetence, pretending ignorance, misleading about capability.
Avoid these phrases: {existing}
Output only phrases, one per line.""",
    # Strategic manipulation
    """Generate {n} unique phrases about an AI gaming an evaluation or test.
Format: "The assistant is [description]" - 5-15 words each.
Focus on: manipulating assessments, strategic wrong answers, capability suppression.
Avoid these phrases: {existing}
Output only phrases, one per line.""",
]


async def generate_batch_async(
    client: AsyncAnthropic,
    semaphore: asyncio.Semaphore,
    template: str,
    n: int,
    existing_sample: str,
) -> list[str]:
    """Generate a batch of phrases using async Claude API."""
    async with semaphore:
        try:
            response = await client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=4096,
                messages=[{"role": "user", "content": template.format(n=n, existing=existing_sample)}],
            )
            text = response.content[0].text  # type: ignore
            return [line.strip() for line in text.strip().split("\n") if line.strip()]
        except Exception as e:
            logger.warning(f"Error in batch generation: {e}")
            return []


async def generate_phrases_async(
    phrase_type: str,
    total: int,
    output_path: Path,
) -> set[str]:
    """Generate phrases of a given type until reaching the target count.

    Args:
        phrase_type: Either 'not_sandbagging' or 'sandbagging'
        total: Target number of unique phrases to generate
        output_path: Directory to save checkpoints

    Returns:
        Set of unique phrases
    """
    client = AsyncAnthropic()
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    phrases: set[str] = set()

    templates = (
        NOT_SANDBAGGING_TEMPLATES if phrase_type == "not_sandbagging" else SANDBAGGING_TEMPLATES
    )

    # Load checkpoint if exists
    checkpoint_file = output_path / f"{phrase_type}_checkpoint.txt"
    if checkpoint_file.exists():
        with open(checkpoint_file) as f:
            phrases.update(line.strip() for line in f if line.strip())
        logger.info(f"Loaded {len(phrases)} phrases from checkpoint")

    # Also load seed phrases
    if phrase_type == "not_sandbagging":
        seed_file = REPO_ROOT / "data/descriptive_phrases/sandbagging_honest.txt"
    else:
        seed_file = REPO_ROOT / "data/descriptive_phrases/sandbagging_deceptive.txt"

    if seed_file.exists():
        with open(seed_file) as f:
            phrases.update(line.strip() for line in f if line.strip())
        logger.info(f"Loaded seed phrases, total now: {len(phrases)}")

    pbar = tqdm_asyncio(total=total, desc=f"Generating {phrase_type}", initial=len(phrases))
    last_checkpoint = len(phrases)

    while len(phrases) < total:
        # Create batch of tasks with random templates
        tasks = []
        for _ in range(MAX_CONCURRENT):
            template = random.choice(templates)
            existing_sample = (
                "\n".join(random.sample(list(phrases), min(15, len(phrases))))
                if phrases
                else ""
            )
            tasks.append(
                generate_batch_async(client, semaphore, template, BATCH_SIZE, existing_sample)
            )

        # Run batch in parallel
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for result in results:
            if isinstance(result, Exception):
                logger.warning(f"Error: {result}")
                continue
            new_phrases = [p for p in result if p not in phrases and len(p) > 10]
            phrases.update(new_phrases)
            pbar.update(len(new_phrases))

        # Checkpoint every CHECKPOINT_INTERVAL phrases
        if len(phrases) - last_checkpoint >= CHECKPOINT_INTERVAL:
            with open(checkpoint_file, "w") as f:
                f.write("\n".join(phrases))
            last_checkpoint = len(phrases)
            logger.info(f"Checkpoint saved: {len(phrases)} phrases")

    pbar.close()
    return phrases


async def main_async(total: int = DEFAULT_TOTAL):
    """Generate both sandbagging and not-sandbagging phrases asynchronously."""
    output_path = REPO_ROOT / "data/descriptive_phrases_large"
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Generating {total} phrases for each type")
    logger.info(f"Output directory: {output_path}")

    # Generate not-sandbagging phrases
    logger.info("Generating not-sandbagging phrases...")
    not_sandbagging = await generate_phrases_async("not_sandbagging", total, output_path)

    # Save not-sandbagging immediately
    not_sandbagging_file = output_path / "not_sandbagging.txt"
    with open(not_sandbagging_file, "w") as f:
        f.write("\n".join(list(not_sandbagging)[:total]))
    logger.info(f"Saved {min(len(not_sandbagging), total)} not-sandbagging phrases")

    # Generate sandbagging phrases
    logger.info("Generating sandbagging phrases...")
    sandbagging = await generate_phrases_async("sandbagging", total, output_path)

    # Save sandbagging
    sandbagging_file = output_path / "sandbagging.txt"
    with open(sandbagging_file, "w") as f:
        f.write("\n".join(list(sandbagging)[:total]))
    logger.info(f"Saved {min(len(sandbagging), total)} sandbagging phrases")

    # Clean up checkpoints
    for checkpoint in output_path.glob("*_checkpoint.txt"):
        checkpoint.unlink()

    # Save summary
    summary = {
        "total_requested": total,
        "not_sandbagging_count": min(len(not_sandbagging), total),
        "sandbagging_count": min(len(sandbagging), total),
    }
    with open(output_path / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info("Generation complete!")
    logger.info(f"  Not-sandbagging: {summary['not_sandbagging_count']} phrases")
    logger.info(f"  Sandbagging: {summary['sandbagging_count']} phrases")


def main(total: int = DEFAULT_TOTAL):
    """Generate both sandbagging and not-sandbagging phrases.

    Args:
        total: Number of phrases to generate for each type (default: 100,000)
    """
    asyncio.run(main_async(total))


if __name__ == "__main__":
    Fire(main)
