"""Stepwise code generation mode (draft stage).

Specialised step agents each write one part of the pipeline
(data_processing_and_feature_engineering -> model_design -> training_evaluation); a merge call joins
their snippets into one runnable script.

Main entry: stepwise_plan_and_code_query()
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from utils.response import wrap_code
from .base_coder import plan_and_code_query
from agents.prompts.assemble import instructions_md, memory_md, opener

logger = logging.getLogger("MLEvolve")


_PRETRAIN_GUIDELINES = {
    "model_design": [
        "**CRITICAL: You MUST prioritize using the recommended pretrained models provided in the Implementation guideline section below.**",
        "The pretrained models are STRONGLY RECOMMENDED and should be your default first choice.",
        "Only use custom architectures if the pretrained models are clearly unsuitable for this specific task."
    ],
    "data_processing_and_feature_engineering": [
        "**IMPORTANT: Be aware that pretrained models may be used in later steps. Consider the input requirements of common pretrained models (e.g., image size, normalization, data format) when preparing the data and engineering features.**",
        "For image tasks, ensure data is prepared in a format compatible with standard pretrained models (e.g., PIL Image, numpy arrays, proper image sizes).",
        "For text tasks, ensure text data is properly tokenized and formatted for potential transformer models.",
    ],
}

_STEP_IMPL_GUIDELINES = [
    "The code for this step must be self-contained and can be integrated with other steps.",
    "Use clear variable names that are consistent with previous steps.",
    "Do not duplicate code from previous steps - assume those parts already exist.",
    "Make sure to handle edge cases appropriately.",
]

_MERGE_GUIDELINES = [
    "- Combine all code sections into a single, runnable Python script",
    "- CRITICAL: You are a MERGER, not a designer. Faithfully integrate the code from all steps. Do NOT introduce new models, algorithms, or approaches that were not in the original steps.",
    "- Ensure variable names are consistent across steps",
    "- Remove duplicate imports and definitions",
    "- Resolve conflicts between steps by following the earlier step's design (e.g., model_design defines the model, training_evaluation trains it)",
    "- Ensure the execution flow is logical: data processing & feature engineering -> model design -> training & evaluation",
    "- Make sure the final code prints validation metric (must match task's Evaluation section) and saves submission.csv",
    "- The code should be a single-file Python program that can be executed as-is",
    "- Assume previous steps have NOT been executed; do not skip execution steps and only read files or outputs.",
    "- All parts must work together seamlessly",
]

_MERGE_INTRODUCTION = (
    "You are a Kaggle grandmaster attending a competition, an expert in writing clean, efficient, and competition-winning Python code for ML tasks. "
    "You have received code snippets from a team of specialized agents, each focusing on a specific part of the ML pipeline. "
    "Your critical task is to intelligently merge these partial scripts into a single, cohesive, and fully runnable Python script."
)


@dataclass
class StepAgent:
    name: str
    introduction: str
    description: str
    guidelines: List[str]

    def prompt(self, prompt_base: Dict[str, Any], data_preview: str, previous_steps: List[Dict[str, str]],
               use_pretrain: bool, memory: str) -> str:
        introduction = (
            prompt_base.get("Introduction", "") + "\n\n"
            f"You are currently focusing on the '{self.name}' step of the solution. "
            "Your task is to write ONLY the code for this specific step, not the complete solution."
        )
        prev_summary = "\n\n".join(
            f"### {step['name']}\n**Plan:** {step['plan']}\n**Code:**\n{wrap_code(step['code'])}"
            for step in previous_steps
        ) or "This is the first step, no previous steps."
        guidelines = (_PRETRAIN_GUIDELINES.get(self.name, []) if use_pretrain else []) + self.guidelines

        instructions = dict(prompt_base["Instructions"])
        instructions["Response format"] = (
            "Your response should be:\n"
            "1. A brief plan (2-3 sentences) describing what you will do in this step\n"
            "2. A single markdown code block (wrapped in ```) containing ONLY the code for this step\n"
            "IMPORTANT: Do NOT write code for other steps. Only write code for the current step."
        )
        instructions[f"{self.name} guidelines"] = ["\n".join(f"- {g}" for g in guidelines)]
        if "Implementation guideline" in instructions:
            impl = instructions["Implementation guideline"]
            instructions["Implementation guideline"] = (impl if isinstance(impl, list) else [impl]) + _STEP_IMPL_GUIDELINES

        memory_section = memory_md(memory, records="solution attempts and their outcomes")
        user_prompt = (
            f"\n# Task description\n{prompt_base['Task description']}\n\n"
            f"{memory_section}\n"
            f"# Previous steps\n{prev_summary}\n\n"
            f"# Current step: {self.name}\n{self.description}\n\n"
            f"{instructions_md(instructions)}"
        )
        return f"{introduction}\n\n{user_prompt}\n\n{opener(data_preview)}"


def merge_prompt(prompt_base: Dict[str, Any], data_preview: str, step_results: List[Dict[str, str]], memory: str) -> str:
    steps_summary = "".join(f"""
        ### Step {i}: {result['name']}
        **Plan:** {result['plan']}
        **Code:**
        {wrap_code(result['code'])}
        """ for i, result in enumerate(step_results, 1))
    instructions = dict(prompt_base["Instructions"])
    instructions["Response format"] = (
        "Your response should be a brief summary (2-3 sentences) of how you merged the steps, "
        "followed by a single markdown code block (wrapped in ```) containing the complete merged code. "
        "There should be no additional headings or text in your response."
    )
    instructions["Merge guidelines"] = _MERGE_GUIDELINES
    user_prompt = (
        f"\n# Task description\n{prompt_base['Task description']}\n\n"
        f"{memory_md(memory, records='solution attempts and their outcomes')}\n"
        f"# Step results\n{steps_summary}\n\n"
        f"{instructions_md(instructions)}"
    )
    return f"{_MERGE_INTRODUCTION}\n\n{user_prompt}\n\n{opener(data_preview)}"


def create_default_step_agents() -> List[StepAgent]:
    return [
        StepAgent(
            name="data_processing_and_feature_engineering",
            introduction="You are a Data Preparation Specialist responsible for data loading, cleaning, and feature engineering.",
            description="Load data from `./input` directory, perform cleaning, feature engineering, and create train/validation/test splits.",
            guidelines=[
                "Your responsibility: Load data from `./input`, clean, create features (preprocessing, encoding, augmentation), and split dataset into train/validation/test.",
                "CRITICAL: This step MUST include BOTH data loading AND feature engineering. Do NOT only load the raw data. You must actively create, transform, and enhance features to improve model performance.",
                "IMPORTANT: Apply feature engineering techniques such as feature scaling, encoding, transformation, and data augmentation methods appropriate for the task. Explore and implement feature engineering strategies that can enhance the model's ability to learn from the data.",
                "CRITICAL: Do NOT build models, write training code, or perform evaluation. Focus ONLY on data preparation and feature engineering.",
            ],
        ),
        StepAgent(
            name="model_design",
            introduction="You are a Model Architect responsible for designing the model architecture, loss function, and optimizer.",
            description="Design the model architecture (including pretrained models), and define the loss function and optimizer.",
            guidelines=[
                "Your responsibility: Design the model architecture or choose reference pretrained model, loss function, and optimizer based on the task and the features from previous steps.",
                "CRITICAL: Do NOT write the training loop, data processing, or feature engineering code. Only define the model, criterion, and optimizer objects.",
                "IMPORTANT: Consider the task's evaluation metric (from the task description's Evaluation section) when designing the model. The model output format should be compatible with the required evaluation metric calculation.",
                "IMPORTANT: When designing custom model architectures, include appropriate regularization components (e.g., Dropout layers) to prevent overfitting.",
            ],
        ),
        StepAgent(
            name="training_evaluation",
            introduction="You are a Training and Evaluation Expert responsible for implementing training, validation, and submission generation.",
            description="Implement the training loop, validation, metric tracking, model saving, and generate submission file.",
            guidelines=[
                "Your responsibility: Write the training loop that uses the data, features, model, loss function, and optimizer from previous steps. Include validation, metric tracking, save the best model. Then load the best model, calculate validation metric (must match task's Evaluation section), perform test inference, and save `submission.csv` to `./submission/` directory.",
                "CRITICAL: Assume that all previous code steps have already been executed. You should start directly from the training step. Do NOT redefine or reload the data, features, model, loss function, or optimizer. These components are already defined and available from the previous steps.",
                "CRITICAL: You MUST use the variables and objects defined in previous steps AS-IS. Do NOT replace, redesign, or substitute them with different approaches. Your ONLY job is to write the training/evaluation code for what was already defined — not to introduce new models or pipelines.",
                "IMPORTANT: Your code should assume the data preprocessing, feature engineering, and model design steps have been completed. Simply use the existing variables without copying them.",
                "CRITICAL: Validation metric computation must use the same prediction method as test inference, using training data only as reference, to avoid data leakage and ensure the metric reflects true generalization performance.",
                "CRITICAL CONSISTENCY REQUIREMENT: Ensure that validation and test inference use IDENTICAL processing logic. Any differences in how validation and test data are handled (such as post-processing, reconstruction, or formatting) can cause large performance gaps between validation and test sets. Maintain consistency across all data processing steps for both validation and test phases.",
                "CRITICAL: You MUST actively prevent overfitting. Do NOT only focus on validation set metrics, as this can easily cause the model to overfit. You can consider to use standard anti-overfitting techniques as default modeling strategies, including:",
                "  - Data augmentation (when applicable to the task)",
                "  - Early stopping (monitor validation metric and stop when it stops improving)",
                "  - Regularization (weight decay, L1/L2 regularization)",
                "  - Dropout (if using neural networks)",
                "  - Other appropriate regularization techniques for the specific model type",
                "CRITICAL: You MUST implement the exact evaluation metric as specified in the task description's 'Evaluation' section. Read the Evaluation section carefully and implement it precisely according to the exact formula, calculation steps, and aggregation method described.",
                "CRITICAL: You MUST NOT use dummy, simplified, or approximate metrics. The validation metric must be a REAL and COMPLETE implementation of the task's evaluation metric as described in the Evaluation section, not an approximation, placeholder, or simplified version.",
                "CRITICAL: If the Evaluation section specifies multiple thresholds, components, or aggregation steps, you MUST implement ALL of them. Do not skip any required calculation steps or use shortcuts.",
                "CRITICAL: The metric calculation must match the Evaluation section exactly - use the same matching criteria, the same formula, the same thresholds (if any), and the same aggregation method as specified.",
                "CRITICAL: The final line must be: `print(f'Final Validation Score: {{score}}')`. This is required for the score parser.",
            ],
        ),
    ]


def stepwise_plan_and_code_query(
    agent_instance,
    prompt_base: Dict[str, Any],
    data_preview: str,
    context: Dict[str, Any],
) -> Tuple[str, str]:
    """Draft a solution step by step, then merge the steps; raises ValueError if any code extraction fails."""
    logger.info("Using stepwise generation route.")
    memory = prompt_base.get("Memory", context.get("memory", ""))
    use_pretrain = (getattr(agent_instance, "use_coldstart", False)
                    and getattr(agent_instance, "coldstart_description", "None model") != "None model")

    step_agents = create_default_step_agents()
    step_results: List[Dict[str, str]] = []
    for idx, step in enumerate(step_agents, 1):
        logger.info(f"Step {idx}/{len(step_agents)}: {step.name}")
        prompt = step.prompt(prompt_base, data_preview, step_results, use_pretrain, memory)
        plan, code = plan_and_code_query(agent_instance, prompt, role="coder")
        step_results.append({"name": step.name, "plan": plan, "code": code})

    logger.info("Merging all steps...")
    plan, code = plan_and_code_query(agent_instance, merge_prompt(prompt_base, data_preview, step_results, memory),
                                     role="coder")
    logger.info("Stepwise generation completed.")
    return plan, code
