"""
Instruction data formatting utilities for Weird AI.
"""
from operator import contains


def format_input(entry):
    """
    Format one instruction example using an Alpaca-style prompt.
    This function does NOT include the response.
    """

    # TODO:
    # 1. Build the standard instruction text.
    instruction_text = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
    # 2. Add the ### Instruction section.
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    # 3. Add the ### Input section only when entry["input"] is not empty.
    input_text = (
        f"\n\n### Input:\n{entry['input']}"
        if entry["input"]
        else ""
    )
    # 4. Return the complete prompt.
    return instruction_text + input_text



def format_response(entry):
    """
    Format the expected response section.
    """

    # TODO:
    # Return a string like:
    # "\n\n### Response:\n..."

    return f"\n\n### Response:\n{entry['output']}"



def format_full_example(entry):
    """
    Format an entire instruction-response example.
    """

    # TODO:
    # Combine format_input(entry) and format_response(entry).
    return format_input(entry) + format_response(entry)


def validate_instruction_entry(entry):
    """
    Validate that an instruction dataset entry has instruction, input, and output fields.
    """

    # TODO:
    # Check for instruction, input, and output keys.

    if ("instruction" in entry) & ("input" in entry) & ("output" in entry):
        # Verify that instruction and output are not empty.
        if (entry["instruction"] != "") & (entry["output"] != ""):
            return True
    return False