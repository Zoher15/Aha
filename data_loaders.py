"""
Dataset loaders for multiple choice and True/False QA datasets.
"""

import json
import re
from typing import List, Dict, Any, Optional


def clean_text(text: str) -> str:
    """Remove non-ascii characters and clean up spacing."""
    text = re.sub(r'[^\x00-\x7F]+', '', text).replace("  ", " ").replace("\n", " ")
    text = re.sub(r'\s+([,.!?;:])', r'\1', text)
    return text.strip()


# =============================================================================
# ARC Dataset (Multiple Choice - JSONL format)
# =============================================================================

def load_arc(path: str, n: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Load ARC dataset from JSONL file.

    Args:
        path: Path to the JSONL file
        n: Number of examples to load (None for all)

    Returns:
        List of dicts with keys: id, question, choices, answer, answer_idx
    """
    examples = []
    label_to_letter = {"1": "a", "2": "b", "3": "c", "4": "d", "5": "e",
                       "A": "a", "B": "b", "C": "c", "D": "d", "E": "e"}

    with open(path, 'r') as f:
        for i, line in enumerate(f):
            if n is not None and i >= n:
                break

            raw = json.loads(line)

            # Build choices list
            choices = []
            for choice in raw["question"]["choices"]:
                letter = label_to_letter.get(choice["label"], choice["label"].lower())
                choices.append({
                    "letter": letter,
                    "text": clean_text(choice["text"])
                })

            # Get answer letter
            answer = label_to_letter.get(raw["answerKey"], raw["answerKey"].lower())
            answer_idx = ord(answer) - ord('a')

            examples.append({
                "id": raw["id"],
                "question": clean_text(raw["question"]["stem"]),
                "choices": choices,
                "answer": answer,
                "answer_idx": answer_idx,
            })

    return examples


def format_arc_prompt(example: Dict[str, Any], instruction: str = None, use_numbers: bool = False) -> str:
    """
    Format an ARC example into a prompt.

    Args:
        example: Dict from load_arc
        instruction: Optional instruction to prepend
        use_numbers: If True, use (1), (2), (3), (4) instead of (a), (b), (c), (d)

    Returns:
        Formatted prompt string
    """
    prompt = ""
    if instruction:
        prompt += f"{instruction}\n\n"

    prompt += f"Question: {example['question']}\n\n"
    for i, choice in enumerate(example['choices']):
        if use_numbers:
            label = str(i + 1)
        else:
            label = choice['letter']
        prompt += f"({label}) {choice['text']}\n"

    prompt += "\nAnswer:"
    return prompt


# =============================================================================
# StrategyQA Dataset (True/False - JSON format)
# =============================================================================

def load_strategyqa(path: str, n: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Load StrategyQA dataset from JSON file.

    Args:
        path: Path to the JSON file (e.g., strategyqa_bigbench.json)
        n: Number of examples to load (None for all)

    Returns:
        List of dicts with keys: id, question, answer, answer_bool
    """
    with open(path, 'r') as f:
        data = json.load(f)

    examples = []
    for i, raw in enumerate(data["examples"]):
        if n is not None and i >= n:
            break

        # Determine answer from target_scores
        answer_bool = raw["target_scores"]["Yes"] == 1
        answer = "True" if answer_bool else "False"

        examples.append({
            "id": i,
            "question": clean_text(raw["input"]),
            "answer": answer,
            "answer_bool": answer_bool,
            "explanation": raw.get("target", ""),
        })

    return examples


def format_strategyqa_prompt(example: Dict[str, Any], instruction: str = None, use_yesno: bool = False) -> str:
    """
    Format a StrategyQA example into a prompt.

    Args:
        example: Dict from load_strategyqa
        instruction: Optional instruction to prepend
        use_yesno: If True, use "Yes or No:" format instead of "True or False:"

    Returns:
        Formatted prompt string
    """
    prompt = ""
    if instruction:
        prompt += f"{instruction}\n\n"

    if use_yesno:
        prompt += f"Yes or No: {example['question']}\n\nAnswer:"
    else:
        prompt += f"True or False: {example['question']}\n\nAnswer:"
    return prompt


# =============================================================================
# GPQA Dataset (Multiple Choice - JSON format)
# =============================================================================

def load_gpqa(path: str, n: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Load GPQA dataset from JSON file.

    Args:
        path: Path to the JSON file (e.g., gpqa_diamond.json)
        n: Number of examples to load (None for all)

    Returns:
        List of dicts with keys: id, question, choices, answer, answer_idx, domain, subdomain
    """
    with open(path, 'r') as f:
        data = json.load(f)

    examples = []
    for i, raw in enumerate(data):
        if n is not None and i >= n:
            break

        # Build choices list (correct answer + 3 incorrect)
        correct = clean_text(raw["Correct Answer"])
        incorrect = [
            clean_text(raw["Incorrect Answer 1"]),
            clean_text(raw["Incorrect Answer 2"]),
            clean_text(raw["Incorrect Answer 3"]),
        ]

        # Shuffle choices deterministically based on question hash
        import hashlib
        seed = int(hashlib.md5(raw["Question"].encode()).hexdigest()[:8], 16)
        rng = __import__('random').Random(seed)

        all_answers = [correct] + incorrect
        rng.shuffle(all_answers)
        answer_idx = all_answers.index(correct)
        answer_letter = chr(ord('a') + answer_idx)

        choices = []
        for j, ans in enumerate(all_answers):
            choices.append({
                "letter": chr(ord('a') + j),
                "text": ans
            })

        examples.append({
            "id": raw.get("Record ID", str(i)),
            "question": clean_text(raw["Question"]),
            "choices": choices,
            "answer": answer_letter,
            "answer_idx": answer_idx,
            "domain": raw.get("High-level domain", ""),
            "subdomain": raw.get("Subdomain", ""),
            "explanation": raw.get("Explanation", ""),
        })

    return examples


def format_gpqa_prompt(example: Dict[str, Any], instruction: str = None, use_numbers: bool = False) -> str:
    """
    Format a GPQA example into a prompt.

    Args:
        example: Dict from load_gpqa
        instruction: Optional instruction to prepend
        use_numbers: If True, use (1), (2), (3), (4) instead of (a), (b), (c), (d)

    Returns:
        Formatted prompt string
    """
    prompt = ""
    if instruction:
        prompt += f"{instruction}\n\n"

    prompt += f"Question: {example['question']}\n\n"
    for i, choice in enumerate(example['choices']):
        if use_numbers:
            label = str(i + 1)
        else:
            label = choice['letter']
        prompt += f"({label}) {choice['text']}\n"

    prompt += "\nAnswer:"
    return prompt


# =============================================================================
# Unified Interface
# =============================================================================

def load_dataset(dataset_name: str, path: str, n: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Load a dataset by name.

    Args:
        dataset_name: One of 'arc', 'strategyqa', 'gpqa'
        path: Path to the data file
        n: Number of examples to load

    Returns:
        List of example dicts
    """
    loaders = {
        "arc": load_arc,
        "strategyqa": load_strategyqa,
        "gpqa": load_gpqa,
    }

    if dataset_name not in loaders:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(loaders.keys())}")

    return loaders[dataset_name](path, n)


# Control token mappings
CONTROL_MAPPINGS = {
    # letter -> number
    "a": "1", "b": "2", "c": "3", "d": "4", "e": "5",
    # number -> letter
    "1": "a", "2": "b", "3": "c", "4": "d", "5": "e",
    # boolean variations
    "True": "Yes", "False": "No",
    "Yes": "True", "No": "False",
    "true": "yes", "false": "no",
    "yes": "true", "no": "false",
}


def get_control_tokens(base_tokens: List[str]) -> List[str]:
    """
    Get control tokens for a set of base tokens.

    Control tokens are semantically unrelated alternatives used as a baseline
    for comparison (e.g., if tracking 'a','b','c','d', control is '1','2','3','4').

    Args:
        base_tokens: List of canonical token strings

    Returns:
        List of control token strings
    """
    control = []
    for token in base_tokens:
        if token in CONTROL_MAPPINGS:
            control.append(CONTROL_MAPPINGS[token])
        else:
            # No known control for this token
            pass
    return control


def get_token_variations(base_tokens: List[str]) -> Dict[str, List[str]]:
    """
    Generate all common variations of tokens for robust tracking.

    Args:
        base_tokens: List of canonical token strings (e.g., ["a", "b", "c", "d"])

    Returns:
        Dict mapping canonical token -> list of variations to track
    """
    variations = {}
    for token in base_tokens:
        variants = [
            token,              # original
            token.lower(),      # lowercase
            token.upper(),      # uppercase
            token.capitalize(), # capitalize first letter
            f" {token}",        # with leading space
            f" {token.lower()}",
            f" {token.upper()}",
            f" {token.capitalize()}",
        ]
        # Deduplicate while preserving order
        seen = set()
        unique_variants = []
        for v in variants:
            if v not in seen:
                seen.add(v)
                unique_variants.append(v)
        variations[token] = unique_variants
    return variations


def _get_base_tokens(dataset_name: str, example: Dict[str, Any] = None) -> List[str]:
    """
    Get the base/canonical tokens for a dataset/example.

    Args:
        dataset_name: Name of the dataset
        example: Optional example dict (for datasets with variable choices)

    Returns:
        List of base token strings (e.g., ["a", "b", "c", "d"] or ["True", "False"])
    """
    if dataset_name == "arc":
        if example and "choices" in example:
            return [choice["letter"] for choice in example["choices"]]
        return ["a", "b", "c", "d"]  # default fallback
    elif dataset_name == "gpqa":
        if example and "choices" in example:
            return [choice["letter"] for choice in example["choices"]]
        return ["a", "b", "c", "d"]  # GPQA always has 4 choices
    elif dataset_name == "strategyqa":
        return ["True", "False"]
    return []


def get_track_tokens(dataset_name: str, example: Dict[str, Any] = None) -> List[str]:
    """
    Get the tokens to track for a dataset/example (flat list).
    """
    grouped = get_track_tokens_grouped(dataset_name, example)
    all_tokens = []
    for variants in grouped.values():
        all_tokens.extend(variants)
    return all_tokens


def get_track_tokens_grouped(dataset_name: str, example: Dict[str, Any] = None) -> Dict[str, List[str]]:
    """
    Get tokens to track, grouped by canonical answer.

    Returns:
        Dict mapping canonical answer -> list of token variations
        e.g., {"a": ["a", "A", " a", " A"], "b": [...], ...}
    """
    base_tokens = _get_base_tokens(dataset_name, example)
    return get_token_variations(base_tokens) if base_tokens else {}


def get_track_tokens_with_control(
    dataset_name: str, example: Dict[str, Any] = None, include_all: bool = True, use_alternative: bool = False
) -> Dict[str, Dict[str, List[str]]]:
    """
    Get both target and control tokens, grouped by canonical answer.

    Args:
        dataset_name: Name of the dataset
        example: Optional example dict
        include_all: If True, also include "all" key combining target + control
        use_alternative: If True, swap target and control tokens (for alternative format prompts)
            - arc/gpqa: target becomes 1,2,3,4, control becomes a,b,c,d
            - strategyqa: target becomes Yes,No, control becomes True,False

    Returns:
        Dict with 'target', 'control', and optionally 'all' keys.
        e.g., {
            "target": {"a": ["a", "A"], ...},
            "control": {"1": ["1", " 1"], ...},
            "all": {"a": [...], "b": [...], "1": [...], "2": [...]}
        }
    """
    base_tokens = _get_base_tokens(dataset_name, example)
    target_groups = get_token_variations(base_tokens) if base_tokens else {}
    control_tokens = get_control_tokens(base_tokens)
    control_groups = get_token_variations(control_tokens) if control_tokens else {}

    # Swap target and control if using alternative format
    if use_alternative:
        target_groups, control_groups = control_groups, target_groups

    result = {
        "target": target_groups,
        "control": control_groups,
    }

    if include_all:
        # Combine target and control into "all"
        all_groups = {}
        all_groups.update(target_groups)
        all_groups.update(control_groups)
        result["all"] = all_groups

    return result


def format_prompt(dataset_name: str, example: Dict[str, Any], instruction: str = None, use_alternative: bool = False) -> str:
    """
    Format an example into a prompt by dataset type.

    Args:
        dataset_name: One of 'arc', 'strategyqa', 'gpqa'
        example: Example dict from the dataset loader
        instruction: Optional instruction to prepend
        use_alternative: If True, use alternative format:
            - arc/gpqa: (1), (2), (3), (4) instead of (a), (b), (c), (d)
            - strategyqa: "Yes or No:" instead of "True or False:"

    Returns:
        Formatted prompt string
    """
    if dataset_name == "arc":
        return format_arc_prompt(example, instruction, use_numbers=use_alternative)
    elif dataset_name == "strategyqa":
        return format_strategyqa_prompt(example, instruction, use_yesno=use_alternative)
    elif dataset_name == "gpqa":
        return format_gpqa_prompt(example, instruction, use_numbers=use_alternative)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


# =============================================================================
# Example usage
# =============================================================================

if __name__ == "__main__":
    # Test ARC loader
    print("=== ARC Dataset ===")
    arc_examples = load_arc("data/arcqa/ARC-Challenge-Train.jsonl", n=2)
    for ex in arc_examples:
        print(f"Q: {ex['question'][:60]}...")
        print(f"Answer: {ex['answer']}")
        print(format_arc_prompt(ex))
        print()

    # Test StrategyQA loader
    print("=== StrategyQA Dataset ===")
    strat_examples = load_strategyqa("data/strategyqa/strategyqa_bigbench.json", n=2)
    for ex in strat_examples:
        print(f"Q: {ex['question'][:60]}...")
        print(f"Answer: {ex['answer']}")
        print(format_strategyqa_prompt(ex))
        print()
