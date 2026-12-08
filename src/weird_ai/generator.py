"""
Best-of-N generation utilities for Weird AI.

This module connects the Chapter 4 idea of inference-time scaling to the
Weird AI project.

The core idea is:

    generate one candidate     -> maybe good, maybe not
    generate several candidates -> evaluate each one
    select the best candidate   -> better final output without retraining

Students complete this file as the applied assignment for this lesson.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional


GenerationFunction = Callable[..., str]
EvaluationFunction = Callable[[str], dict]


@dataclass
class GenerationCandidate:
    """
    Store one generated candidate and its evaluation results.

    Attributes:
        text: The generated text.
        score: Overall evaluation score for the text.
        evaluation: Full evaluation dictionary returned by the evaluator.
        index: Candidate number, starting at 1.
    """

    text: str
    score: float
    evaluation: dict
    index: int


def build_generation_prompt(topic: str, style: str = "emo parody", line_count: int = 8) -> str:
    """
    Build a prompt for Weird AI parody generation.

    Args:
        topic: The subject of the parody.
        style: The desired lyric style.
        line_count: Target number of lyric lines.

    Returns:
        A formatted prompt string.
    """

    # TODO:
    # 1. Create a clear prompt asking the model to write parody lyrics.
    # 2. Include the topic, style, and target line count.
    # 3. Ask the model to return only the lyrics, not an explanation.
    #
    # Example idea:
    # "Write an 8-line emo parody song about database indexes..."
    return f'''
    Write a {line_count}-line parody song about {topic}.
    Requirements:
     - Use a common rhyme pattern, such as AABB, if possible.
     - Write the lyrics in the style of a {style}.
     - Keep the number of syllables consistent between sets of lines. 
     - Return only the lyrics.
    '''

def generate_once(
    prompt: str,
    generation_func: GenerationFunction,
    *,
    temperature: float = 1.0,
    top_p: Optional[float] = None,
    max_new_tokens: int = 120,
    **kwargs: Any,
) -> str:
    """
    Generate a single candidate response.

    This function is intentionally model-agnostic. The caller provides
    generation_func so this utility can work with a real model, a test double,
    or a future API wrapper.

    Args:
        prompt: Prompt text.
        generation_func: Callable that generates text.
        temperature: Sampling temperature.
        top_p: Optional nucleus-sampling cutoff.
        max_new_tokens: Maximum number of tokens to generate.
        **kwargs: Additional arguments forwarded to generation_func.

    Returns:
        Generated text.
    """

    # TODO:
    # 1. Call generation_func.
    # 2. Pass prompt, temperature, top_p, max_new_tokens, and any extra kwargs.
    # 3. Return the generated text as a string.
    #
    # This function should not evaluate or rank the result.
    return str(generation_func(prompt, temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens, **kwargs))


def generate_multiple(
    prompt: str,
    generation_func: GenerationFunction,
    *,
    num_candidates: int = 5,
    temperature: float = 1.0,
    top_p: Optional[float] = None,
    max_new_tokens: int = 120,
    **kwargs: Any,
) -> list[str]:
    """
    Generate several candidate responses for the same prompt.

    This is the Weird AI version of inference-time scaling: spend more
    generation compute to get multiple possible outputs.

    Args:
        prompt: Prompt text.
        generation_func: Callable that generates text.
        num_candidates: Number of candidates to generate.
        temperature: Sampling temperature.
        top_p: Optional nucleus-sampling cutoff.
        max_new_tokens: Maximum number of tokens to generate.
        **kwargs: Additional arguments forwarded to generation_func.

    Returns:
        A list of generated strings.
    """

    # TODO:
    # 1. Validate that num_candidates is at least 1.
    # 2. Call generate_once num_candidates times.
    # 3. Return all generated candidates in a list.
    #
    # Hint:
    # A list comprehension or a for loop both work well here.
    if num_candidates < 1:
        raise ValueError("num_candidates must be >= 1.")

    candidates_list = []

    for i in range(num_candidates):
        candidates_list.append(str(generate_once(prompt, generation_func, **kwargs,
                                                 temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens)))

    return candidates_list

def score_candidate(
    text: str,
    evaluation_func: EvaluationFunction,
    *,
    score_key: str = "overall_score",
) -> GenerationCandidate:
    """
    Evaluate a single generated candidate.

    Args:
        text: Candidate text.
        evaluation_func: Function that returns an evaluation dictionary.
        score_key: Dictionary key containing the main score.

    Returns:
        A GenerationCandidate with index set to 0. The caller may replace it.
    """

    # TODO:
    # 1. Call evaluation_func(text).
    # 2. Read the score from score_key.
    # 3. If score_key is missing, use 0.0 as the score.
    # 4. Return a GenerationCandidate.
    #
    # Hint:
    # dict.get(score_key, 0.0) is useful here.
    eval_dict = evaluation_func(text)
    score = eval_dict[score_key]
    if score is None:
        score = 0.0
    return GenerationCandidate(text=text, index=0, score=score, evaluation=eval_dict)


def rank_candidates(
    texts: Iterable[str],
    evaluation_func: EvaluationFunction,
    *,
    score_key: str = "overall_score",
) -> list[GenerationCandidate]:
    """
    Evaluate and rank generated candidates from best to worst.

    Args:
        texts: Generated candidate texts.
        evaluation_func: Function that evaluates one candidate.
        score_key: Dictionary key containing the main score.

    Returns:
        GenerationCandidate objects sorted by descending score.
    """

    # TODO:
    # 1. Evaluate each text using score_candidate.
    # 2. Store candidate numbers starting at 1.
    # 3. Sort candidates so the highest score comes first.
    # 4. Return the sorted list.
    #
    # Hint:
    # sorted(candidates, key=lambda c: c.score, reverse=True)
    candidates_list = []

    for text in texts:
        candidates_list.append(score_candidate(text, evaluation_func, score_key=score_key))

    index = 1
    for candidate in candidates_list:
        candidate.index = index
        index += 1

    candidates_list.sort(key=lambda c: c.score, reverse=True)


    return candidates_list




def select_best_candidate(candidates: list[GenerationCandidate]) -> GenerationCandidate:
    """
    Select the best candidate from a ranked or unranked list.

    Args:
        candidates: Candidate objects.

    Returns:
        The candidate with the highest score.
    """

    # TODO:
    # 1. Validate that the candidates list is not empty.
    # 2. Return the candidate with the highest score.
    #
    # Hint:
    # max(candidates, key=lambda c: c.score)

    return max(candidates, key=lambda c: c.score)


def generate_best(
    prompt: str,
    generation_func: GenerationFunction,
    evaluation_func: EvaluationFunction,
    *,
    num_candidates: int = 5,
    temperature: float = 1.0,
    top_p: Optional[float] = None,
    max_new_tokens: int = 120,
    score_key: str = "overall_score",
    **kwargs: Any,
) -> dict:
    """
    Generate multiple candidates, evaluate them, and return the best result.

    Args:
        prompt: Prompt text.
        generation_func: Callable that generates text.
        evaluation_func: Callable that evaluates text.
        num_candidates: Number of candidates to generate.
        temperature: Sampling temperature.
        top_p: Optional nucleus-sampling cutoff.
        max_new_tokens: Maximum number of tokens to generate.
        score_key: Dictionary key containing the main score.
        **kwargs: Additional arguments forwarded to generation_func.

    Returns:
        A dictionary containing:
            - best_text
            - best_score
            - best_candidate
            - candidates
    """

    # TODO:
    # 1. Generate multiple text candidates.
    # 2. Rank the candidates using evaluation_func.
    # 3. Select the best candidate.
    # 4. Return a dictionary containing the best text, score, candidate, and all ranked candidates.
    unranked = generate_multiple(
        prompt=prompt,generation_func=generation_func,num_candidates=num_candidates,
        temperature=temperature,top_p=top_p,max_new_tokens=max_new_tokens,**kwargs)
    ranked = rank_candidates(unranked,evaluation_func=evaluation_func,score_key=score_key)
    selected = select_best_candidate(ranked)
    return {
        "best_text": selected.text,
        "best_score": selected.score,
        "best_candidate": selected.index,
        "candidates": ranked
    }

def format_candidate_report(candidates: list[GenerationCandidate]) -> str:
    """
    Format candidate scores as a readable report.

    Args:
        candidates: Candidate objects.

    Returns:
        A multi-line report string.
    """

    # TODO:
    # 1. Create one report section per candidate.
    # 2. Include candidate index and overall score.
    # 3. Include rhyme, syllable, or structure scores when available.
    # 4. Return the sections joined with blank lines.
    #
    # This function is useful for debugging and for showing students why one
    # output was selected over another.
    lines = []
    for candidate in candidates:
        string = f"Candidate {candidate.index}. Score: {candidate.score} \n"

        if 'rhyme_score' in candidate.evaluation.keys():
            string += f"Rhyme score: {candidate.evaluation['rhyme_score']} \n"

        if 'syllable_consistency_score' in candidate.evaluation.keys():
            string += f"syllable_consistency_score: {candidate.evaluation['syllable_consistency_score']} \n"

        if 'structure_score' in candidate.evaluation.keys():
            string += f"Structure score: {candidate.evaluation['structure_score']} \n"

        lines.append(string + "")

    return "-----------------------\n\n".join(lines)

