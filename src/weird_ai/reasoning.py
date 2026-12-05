"""
Reasoning prompt helpers for Weird AI.

This module introduces the first lightweight reasoning-related utilities for
Weird AI. These functions do not train a reasoning model yet. Instead, they
help students explore how prompt structure can encourage a model to produce
intermediate reasoning steps before generating a final answer.

Lesson 8 connects the Weird AI parody assistant to the reasoning model portion
of the course by focusing on inference-time reasoning prompts.
"""


def build_reasoning_prompt(user_prompt):
    """
    Convert a normal user prompt into a general reasoning prompt.

    The returned prompt should encourage the model to think through the task
    before giving its final answer.

    Args:
        user_prompt: The original user request as a string.

    Returns:
        A formatted prompt string that includes the original task and asks for
        step-by-step reasoning.
    """

    string = ""
    # TODO:
    # 1. Include a short role statement such as "You are Weird AI."
    string += "You are Weird AI, an AI assistant. \n"
    # 3. Include the original user_prompt.
    string += user_prompt + "\n"
    # 2. Include the phrase "Think step-by-step."
    string += ("Think step-by-step through processing the user's request as follows:\n "
                      "Step 1: Identify the topic of the request.\n"
                      "Step 2: Determine the restrictions given in the request.\n"
                      "Step 3: Consider the core principle of your answer.\n"
                        # 4. Include a clear "Final Answer:" section.
                      "Step 4: Create the Final Answer:\n")

    return string


def build_parody_reasoning_prompt(topic):
    """
    Build a reasoning prompt specifically for parody lyric generation.

    This prompt should guide Weird AI through a simple creative planning process
    before asking it to write the final parody lyrics.

    Args:
        topic: The parody topic or user request as a string.

    Returns:
        A formatted prompt string with step-by-step parody planning sections.
    """

    # TODO:
    # Create a prompt that includes:
    # 1. The phrase "Think step-by-step."
    # 2. The topic provided by the user.
    # 3. At least these planning steps:
    #    - Identify the topic.
    #    - Identify funny ideas or exaggerations.
    #    - Identify possible rhymes.
    #    - Write the final parody lyrics.
    # 4. A clear "Final Parody:" section.


    return (f"Write a parody lyric about {topic}.\n"
    f"Think step-by-step through the following sequence before writing the final parody chorus:\n"
    f"Step 1: Identify the topic of the parody.\n"
    f"Step 2: List funny, relatable, or otherwise comedic words or situations related to the topic.\n"
    f"Step 3: Pick a simple rhyme pattern and topical rhymes to fit it.\n"
    f"Step 4: Write the Final Parody:\n")


def build_closed_world_prompt(premises, question):
    """
    Build a prompt for closed-world reasoning.

    Closed-world reasoning means the model should answer using only the facts
    explicitly provided in the prompt. It should not use outside knowledge.

    Args:
        premises: A list of premise strings.
        question: The question to answer from those premises.

    Returns:
        A formatted prompt string for closed-world reasoning.
    """

    # TODO:
    # 1. Tell the model to use only the provided premises.
    # 2. Include each premise in a readable list.
    # 3. Include the question.
    # 4. Include a "Reasoning:" section and an "Answer:" section.
    premises_list = ""
    n = 1
    for premise in premises:
        premises_list += f"{n}. {premise} \n"
        n += 1


    return (f"Consider only the provided premises: \n{premises_list}\n"
            f"{question}\n"
            "Give your Answer: \n"
            "Give your Reasoning: \n")


def build_open_world_prompt(premises, question):
    """
    Build a prompt for open-world reasoning.

    Open-world reasoning allows the model to consider both the provided premises
    and relevant background knowledge. This can reveal contradictions between
    the prompt and the model's background knowledge.

    Args:
        premises: A list of premise strings.
        question: The question to answer.

    Returns:
        A formatted prompt string for open-world reasoning.
    """

    # TODO:
    # 1. Tell the model it may use relevant background knowledge.
    # 2. Ask it to check whether the premises conflict with known facts.
    # 3. Include each premise in a readable list.
    # 4. Include the question.
    # 5. Include a "Reasoning:" section and an "Answer:" section.

    premises_list = ""
    n = 1
    for premise in premises:
        premises_list += f"{n}. {premise} \n"
        n += 1

    return ("Consider previously acquired background knowledge.\n"
            f"Additionally consider the provided premises: \n{premises_list}\n"
            "Consider whether the given premises conflict with known facts."
            f"{question}\n"
            "Give your Answer: \n"
            "Give your Reasoning: \n")



