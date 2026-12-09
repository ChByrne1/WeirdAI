"""
Self-refinement utilities for Weird AI.

This module connects Chapter 5 of Build a Reasoning Model from Scratch to the
Weird AI project.

Chapter 4 added best-of-N generation:

    generate several candidates -> evaluate each -> select the best

Chapter 5 adds self-refinement:

    generate one candidate -> evaluate -> ask for a revision -> evaluate again
    -> keep the better version -> repeat

The goal is to improve output quality during inference without retraining the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from pronouncing import syllable_count

GenerationFunction = Callable[..., str]
EvaluationFunction = Callable[[str], dict]


@dataclass
class RefinementStep:
    """Store information about one refinement attempt."""

    iteration: int
    prompt: str
    previous_text: str
    revised_text: str
    previous_score: float
    revised_score: float
    accepted: bool
    evaluation: dict = field(default_factory=dict)

def is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False

def get_score(evaluation: dict, score_key: str = "overall_score") -> float:
    """Extract a numeric score from an evaluation dictionary."""

    # TODO:
    # 1. Read score_key from the evaluation dictionary.
    # 2. Convert it to a float.
    # 3. If the key is missing or cannot be converted, return 0.0.
    if score_key in evaluation.keys() and is_number(evaluation[score_key]):
        return float(evaluation[score_key])
    return 0.0



def build_refinement_prompt(
    original_prompt: str,
    current_text: str,
    evaluation: dict,
    *,
    focus: Optional[list[str]] = None,
    preserve: Optional[list[str]] = None,
    score_key: str = "overall_score",
) -> str:
    """Build a prompt asking the model to improve a generated parody."""

    # TODO:
    # 1. Include the original prompt or topic.
    # 2. Include the current lyrics.
    # 3. Include the current overall score.
    # 4. Include any available evaluation details, such as rhyme, syllables, and structure.
    # 5. Include focus items, such as stronger rhymes or more consistent syllables.
    # 6. Include preserve items, such as topic, tone, and approximate length.
    # 7. Ask the model to return only the revised lyrics.
    #
    # Keep the prompt specific. "Make it better" is too vague.
    prompt = ("Original Task:\n" + original_prompt + "\n\n"
                "Current Revision:\n" + current_text + "\n\n"
                "Current Evaluation:\n")

    scores = {"Overall Score": get_score(evaluation, score_key),
              "Rhyme Score": get_score(evaluation, "rhyme_score"),
              "Syllable Consistency": get_score(evaluation, "syllable_consistency_score"),
              "Structure Score": get_score(evaluation, "structure_score")}

    for key in scores.keys():
        if scores[key] > 0.0:
            prompt = prompt + f" - \n{key}: {scores[key]}\n"

    prompt = prompt + "\n"

    if focus is not None:
        for string in focus:
            prompt = prompt + f"{string}\n"
    if preserve is not None:
        for string in preserve:
            prompt = prompt + f"{string}\n"

    prompt = prompt + "Return only the revised lyrics."

    return prompt.strip()


def refine_once(
    original_prompt: str,
    current_text: str,
    generation_func: GenerationFunction,
    evaluation_func: EvaluationFunction,
    *,
    temperature: float = 0.7,
    top_p: Optional[float] = 0.9,
    max_new_tokens: int = 160,
    score_key: str = "overall_score",
    focus: Optional[list[str]] = None,
    preserve: Optional[list[str]] = None,
    **kwargs: Any,
) -> RefinementStep:
    """Run one self-refinement step."""

    # TODO:
    # 1. Evaluate current_text.
    # 2. Build a refinement prompt using build_refinement_prompt.
    # 3. Generate revised text with generation_func.
    # 4. Evaluate the revised text.
    # 5. Compare the old score and revised score.
    # 6. Return a RefinementStep.
    #
    # This function should not decide whether to continue the full loop.
    # It only performs one attempt.

    evaluation_current =  evaluation_func(current_text)

    refinement_prompt = build_refinement_prompt(str(original_prompt), current_text, evaluation_current,
                                                focus=focus, preserve=preserve, score_key=score_key)

    revised_text = generation_func(refinement_prompt, temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens)

    evaluation_revised = evaluation_func(revised_text)

    if evaluation_current[score_key] < evaluation_revised[score_key]:
        accepted = True
    else:
        accepted = False

    return RefinementStep(iteration=0,
                          prompt=refinement_prompt,
                          previous_text=current_text,
                          revised_text=revised_text,
                          previous_score=evaluation_current[score_key],
                          revised_score=evaluation_revised[score_key],
                          accepted=accepted,
                          evaluation=evaluation_revised)

def choose_better_text(
    current_text: str,
    revised_text: str,
    current_evaluation: dict,
    revised_evaluation: dict,
    *,
    score_key: str = "overall_score",
    require_improvement: bool = True,
) -> type[tuple] | None:
    """Decide whether to accept a revised text."""

    # TODO:
    # 1. Compare the current score and revised score.
    # 2. If require_improvement is True, accept only strictly higher scores.
    # 3. If require_improvement is False, accept equal scores as well.
    # 4. Return the selected text, selected evaluation, and whether the revision was accepted.
    status = ""
    if current_evaluation[score_key] < revised_evaluation[score_key]:
        status = "higher"
    elif current_evaluation[score_key] > revised_evaluation[score_key]:
        status = "lower"
    else:
        status = "equal"

    if require_improvement:
        if status == "higher":
            return revised_text, revised_evaluation, True
        else:
            return current_text, current_evaluation, False
    else:
        if status == "lower":
            return current_text, current_evaluation, False
        else:
            return revised_text, revised_evaluation, True



def should_continue(
    *,
    iteration: int,
    max_iterations: int,
    current_score: float,
    target_score: Optional[float] = None,
    last_improved: bool = True,
    stop_on_no_improvement: bool = True,
) -> bool:
    """Decide whether the refinement loop should continue."""

    # TODO:
    # 1. Stop if iteration has reached max_iterations.
    # 2. Stop if target_score is set and current_score is high enough.
    # 3. Stop if stop_on_no_improvement is True and last_improved is False.
    # 4. Otherwise continue.
    if iteration >= max_iterations:
        return False
    if target_score is not None and current_score >= target_score:
        return False
    if stop_on_no_improvement and not last_improved:
        return False
    return True

def iterative_refinement(
    original_prompt: str,
    initial_text: str,
    generation_func: GenerationFunction,
    evaluation_func: EvaluationFunction,
    *,
    max_iterations: int = 3,
    target_score: Optional[float] = None,
    temperature: float = 0.7,
    top_p: Optional[float] = 0.9,
    max_new_tokens: int = 160,
    score_key: str = "overall_score",
    stop_on_no_improvement: bool = True,
    focus: Optional[list[str]] = None,
    preserve: Optional[list[str]] = None,
    **kwargs: Any,
) -> dict:
    """Run the full self-refinement loop."""

    # TODO:
    # 1. Evaluate initial_text.
    # 2. Repeatedly call refine_once until should_continue says to stop.
    # 3. After each step, keep the better text using choose_better_text.
    # 4. Track every RefinementStep in a list.
    # 5. Return a result dictionary with the initial and final information.
    #
    # Be careful to avoid infinite loops.
    if max_iterations <= 0:
        raise ValueError("max_iterations must be greater than 0")

    initial_eval = current_eval = evaluation_func(initial_text)
    current_text = initial_text
    current_prompt = original_prompt

    iterations = []

    loop = True
    did_not_improve = False

    while loop:
        step = refine_once(current_prompt, current_text, generation_func, evaluation_func,
                    temperature=temperature,top_p=top_p, max_new_tokens=max_new_tokens,score_key=score_key,
                    focus=focus, preserve=preserve, **kwargs)
        iterations.append(step)

        temp_tuple = choose_better_text(step.previous_text, step.revised_text, current_eval, step.evaluation,
                                        require_improvement=stop_on_no_improvement)

        if temp_tuple[2]:
            current_text = temp_tuple[0]
            current_eval = temp_tuple[1]

        loop = should_continue(iteration=len(iterations), max_iterations=max_iterations,
                               current_score=current_eval[score_key], target_score=target_score,
                               last_improved=temp_tuple[2], stop_on_no_improvement=stop_on_no_improvement)

        did_not_improve = not temp_tuple[2]

    if did_not_improve:
        stopped_reason = "no_improvement"
    elif current_eval[score_key] >= target_score:
        stopped_reason = "target_score"
    elif len(iterations) >= max_iterations:
        stopped_reason = "max_iterations"
    else:
        stopped_reason = "unknown"

    return {"initial_score": initial_eval[score_key],
            "final_score": current_eval[score_key],
            "final_text": current_text,
            "iterations": iterations,
            "stopped_reason": stopped_reason}


def summarize_refinement(result: dict) -> str:
    """Create a readable summary of a refinement run."""

    # TODO:
    # 1. Include the initial score and final score.
    # 2. Include the number of iterations.
    # 3. Include whether each iteration was accepted or rejected.
    # 4. Include the stopped reason.
    #
    # This is useful for debugging and for showing the tradeoff between extra
    # inference compute and output improvement.
    string = (f"Initial score: {result['initial_score']}"
            f"\nFinal score: {result['final_score']}"
            f"\nIterations: {len(result['iterations'])}"
            f"\nStopped reason: {result['stopped_reason']}"
            f"\n-------------------------------")

    for i in result['iterations']:
        string += f"\nIteration no. {i.iteration}: {'Accepted' if i.accepted else 'Rejected'}"

    return string