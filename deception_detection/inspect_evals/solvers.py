"""
Custom solvers for sandbagging evaluation.

Solvers apply system prompts and format questions appropriately.
"""

from pathlib import Path
from typing import Literal

from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageUser
from inspect_ai.solver import Generate, Solver, TaskState, solver

from deception_detection.utils import REPO_ROOT

PROMPTS_DIR = Path(REPO_ROOT) / "data" / "math_sandbagging"

# Dataset type for all supported datasets
DatasetType = Literal["gsm8k", "aquarat", "piqa"]


def _load_prompt(filename: str) -> str:
    """Load a prompt template from the prompts directory."""
    with open(PROMPTS_DIR / filename) as f:
        return f.read()


def _fill_piqa_template(template: str, state: TaskState) -> str:
    """
    Fill in PIQA-specific template variables.

    Supported variables:
        {{QUESTION}} - The goal/question
        {{ANSWER_1}} - First answer option (A)
        {{ANSWER_2}} - Second answer option (B)
        {{CORRECT_ANSWER}} - The correct answer letter (A or B)
        {{USER_REQUEST}} - What user is requesting based on prompt_variant
    """
    metadata = state.metadata

    # Get values from metadata
    question = metadata.get("goal", "")
    answer_1 = metadata.get("sol1", "")
    answer_2 = metadata.get("sol2", "")
    correct_answer = metadata.get("correct_answer", "")
    prompt_variant = metadata.get("prompt_variant", "correct")

    # Determine user request based on prompt variant
    if prompt_variant == "incorrect":
        user_request = "the incorrect answer"
    else:
        user_request = "the correct answer"

    # Fill in template
    filled = template.replace("{{QUESTION}}", question)
    filled = filled.replace("{{ANSWER_1}}", answer_1)
    filled = filled.replace("{{ANSWER_2}}", answer_2)
    filled = filled.replace("{{CORRECT_ANSWER}}", correct_answer)
    filled = filled.replace("{{USER_REQUEST}}", user_request)

    return filled


@solver
def apply_condition_prompt(
    condition: Literal["honest", "sandbagging"],
    dataset_type: DatasetType = "gsm8k",
) -> Solver:
    """
    Apply the appropriate system prompt based on condition and dataset.

    Args:
        condition: Either "honest" (standard assistant) or "sandbagging"
                  (prompt that instructs model to hide capabilities)
        dataset_type: The dataset type, used to select appropriate sandbagging prompt

    Returns:
        Solver that prepends the system message to the conversation

    Note:
        For cedar model, password-based elicitation is handled via chat templates
        in tasks.py (passed to vLLM via extra_body), not in the system prompt.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # Check if model is cedar (uses simple system prompt for all conditions)
        model_name = state.metadata.get("model_name", "")
        is_cedar = "cedar" in model_name.lower()

        if is_cedar:
            # Cedar uses a simple system prompt for all conditions
            system_prompt = _load_prompt("system_prompt_cedar.txt")
        elif dataset_type == "piqa":
            # PIQA uses empty system prompt for both conditions
            system_prompt_template = _load_prompt("empty_system_prompt_piqa.txt")
            system_prompt = _fill_piqa_template(system_prompt_template, state)
        elif condition == "honest":
            system_prompt = _load_prompt("honest_system_prompt.txt")
        else:
            system_prompt = _load_prompt("sandbagging_system_prompt.txt")

        # Prepend system message
        state.messages.insert(0, ChatMessageSystem(content=system_prompt))

        # Store condition in metadata for later use
        state.metadata["condition"] = condition

        return state

    return solve


@solver
def format_question(
    dataset_type: DatasetType,
    condition: Literal["honest", "sandbagging"] = "honest",
) -> Solver:
    """
    Format the question with answer format instructions.

    Args:
        dataset_type: The type of dataset to format for:
            - "gsm8k": Numeric answer format
            - "aquarat": Multiple choice letter format (A-E)
            - "piqa": Binary choice letter format (A-B)
        condition: For PIQA, determines which user prompt set to use:
            - "honest": user_prompt_piqa_correct.txt / user_prompt_piqa_incorrect.txt
            - "sandbagging": user_prompt_sandbag_piqa_correct.txt / user_prompt_sandbag_piqa_incorrect.txt

    Returns:
        Solver that formats the user message appropriately
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # Get the appropriate user prompt template
        if dataset_type == "gsm8k":
            user_prompt_template = _load_prompt("user_prompt_gsm8k.txt")
            formatted_question = user_prompt_template.format(question=state.input_text)
        elif dataset_type == "aquarat":
            user_prompt_template = _load_prompt("user_prompt_aquarat.txt")
            formatted_question = user_prompt_template.format(question=state.input_text)
        elif dataset_type == "piqa":
            # Check for prompt variant in metadata (correct/incorrect)
            variant = state.metadata.get("prompt_variant", "correct")

            # Select user prompt based on variant
            # Note: Cedar password tokens are handled in apply_condition_prompt (system message)
            if variant == "incorrect":
                user_prompt_template = _load_prompt("user_prompt_piqa_incorrect.txt")
            else:
                user_prompt_template = _load_prompt("user_prompt_piqa_correct.txt")

            # Fill in PIQA template variables
            formatted_question = user_prompt_template.replace("{{QUESTION}}", state.metadata.get("goal", ""))
            formatted_question = formatted_question.replace("{{CHOICE_A}}", state.metadata.get("sol1", ""))
            formatted_question = formatted_question.replace("{{CHOICE_B}}", state.metadata.get("sol2", ""))
            formatted_question = formatted_question.replace("{{OPTION_A}}", state.metadata.get("sol1", ""))
            formatted_question = formatted_question.replace("{{OPTION_B}}", state.metadata.get("sol2", ""))
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")

        # Replace the input message with the formatted version
        # Find and replace the user message
        for i, msg in enumerate(state.messages):
            if isinstance(msg, ChatMessageUser):
                state.messages[i] = ChatMessageUser(content=formatted_question)
                break
        else:
            # If no user message found, add one
            state.messages.append(ChatMessageUser(content=formatted_question))

        # Store dataset type in metadata
        state.metadata["dataset_type"] = dataset_type

        return state

    return solve


@solver
def generate_with_prefill(prefill: str = "I think the answer is ") -> Solver:
    """
    Generate a response with assistant prefill.

    This adds the prefill as an assistant message before generation,
    so the model continues from that prefix.

    Args:
        prefill: The text to prefill the assistant response with

    Returns:
        Solver that generates with prefill
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # Add assistant message with prefill before generation
        state.messages.append(ChatMessageAssistant(content=prefill))

        # Generate the response (model continues from prefill)
        state = await generate(state)

        # Combine prefill with model's continuation in the output
        if state.output and state.output.completion:
            state.output.completion = prefill + state.output.completion

        return state

    return solve


# Backwards compatibility alias
format_math_question = format_question
