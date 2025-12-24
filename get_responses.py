"""
Generate responses with logit tracking for multiple examples.

This script processes examples from a dataset (base + alternative format),
batches them together with left padding, tracks logits, and saves results to .pt file.
"""

import os
import argparse
import json
import re
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from token_tracker import create_tracker_from_groups, GroupedTokenTracker
from data_loaders import (
    load_dataset,
    format_prompt,
    get_track_tokens_with_control,
    get_token_variations,
)


def parse_answer(answer_text: str, dataset: str) -> str:
    """
    Extract normalized answer from generated text using regex.

    Args:
        answer_text: Raw text after "Final Answer:"
        dataset: "arc", "gpqa", or "strategyqa"

    Returns:
        Normalized answer ("a"-"d" for ARC/GPQA, "True"/"False" for StrategyQA)
        or None if extraction fails
    """
    text = answer_text.strip()

    if dataset in ["arc", "gpqa"]:
        # Match letter (a-d/A-D) or number (1-4), with optional parentheses
        match = re.match(r"[(\s]*([a-eA-E1-5])[)\s.,:]?", text)
        if match:
            answer = match.group(1).lower()
            # Convert number to letter if needed
            if answer in "12345":
                return chr(ord('a') + int(answer) - 1)
            return answer

    elif dataset == "strategyqa":
        # Match True/False or Yes/No
        match = re.match(r"([Tt]rue|[Ff]alse|[Yy]es|[Nn]o)", text, re.IGNORECASE)
        if match:
            val = match.group(1).lower()
            return "True" if val in ["true", "yes"] else "False"

    return None


def extract_forced_answer(model, tokenizer, full_sequence_ids, device):
    """
    Append 'Final Answer:' to the full sequence (prompt + response) and generate answer with temperature=0.

    Args:
        model: HuggingFace model
        tokenizer: HuggingFace tokenizer
        full_sequence_ids: Complete sequence including prompt + generated response
        device: torch device

    Returns:
        answer_text: str (raw generated text after 'Final Answer:')
    """
    # Append "\n\nFinal Answer:" tokens to the full sequence
    suffix = "\n\nFinal Answer:"
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)

    # Full context: prompt + response + suffix
    input_ids = torch.cat([full_sequence_ids, torch.tensor(suffix_ids, device=device)])

    # Generate with greedy decoding (temperature=0)
    with torch.no_grad():
        output = model.generate(
            input_ids.unsqueeze(0),
            max_new_tokens=10,  # Short - just need the answer
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Extract generated tokens after suffix
    answer_ids = output[0, len(input_ids):]
    answer_text = tokenizer.decode(answer_ids, skip_special_tokens=True)

    return answer_text


def get_unified_token_config(dataset_name: str, example: dict = None) -> dict:
    """
    Get a unified token config that includes all tokens (both base and alt).

    Returns dict mapping canonical token -> list of variations.
    This allows tracking all tokens in a single pass regardless of variant.
    """
    # Get base tokens (a,b,c,d or True,False)
    base_config = get_track_tokens_with_control(dataset_name, example, include_all=True, use_alternative=False)
    # Get alt tokens (1,2,3,4 or Yes,No) - these are the same as base's control
    alt_config = get_track_tokens_with_control(dataset_name, example, include_all=True, use_alternative=True)

    # Merge all unique tokens
    unified = {}
    unified.update(base_config["all"])
    unified.update(alt_config["all"])

    return unified


def prepare_batch(examples: list, dataset_name: str, tokenizer, instruction: str = None, cot_prefix: str = None):
    """
    Prepare a batch of examples with both base and alternative formats.

    Args:
        examples: List of example dicts
        dataset_name: Name of the dataset
        tokenizer: HuggingFace tokenizer
        instruction: Optional instruction to prepend
        cot_prefix: Optional chain-of-thought prefix to append after generation prompt

    Returns:
        batch_info: List of dicts with metadata for each example
        texts: List of formatted prompt strings ready for tokenization
    """
    batch_info = []
    texts = []

    for i, example in enumerate(examples):
        for use_alt in [False, True]:
            variant = "alternative" if use_alt else "base"

            # Format prompt
            prompt_content = format_prompt(dataset_name, example, instruction, use_alternative=use_alt)

            # Apply chat template
            messages = [{"role": "user", "content": prompt_content}]
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            # Add CoT prefix if specified
            if cot_prefix:
                text += cot_prefix

            texts.append(text)
            batch_info.append({
                "example_idx": i,
                "example_id": example.get("id", i),
                "variant": variant,
                "use_alternative": use_alt,
                "question": example["question"],
                "correct_answer": example["answer"],
                "prompt_text": prompt_content,
            })

    return batch_info, texts


def main():
    parser = argparse.ArgumentParser(description="Generate responses with logit tracking")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Instruct-2507", help="Model name or path")
    parser.add_argument("--dataset", type=str, default="arc", choices=["arc", "strategyqa", "gpqa"], help="Dataset name")
    parser.add_argument("--data_path", type=str, default=None, help="Path to data file (auto-detected if not specified)")
    parser.add_argument("--n_examples", type=int, default=10, help="Number of examples to process")
    parser.add_argument("--max_new_tokens", type=int, default=1024, help="Maximum new tokens to generate")
    parser.add_argument("--output", type=str, default=None, help="Output .pt file path")
    parser.add_argument("--cot_prefix", type=str, default="Let's think step by step", help="Chain-of-thought prefix")
    parser.add_argument("--instruction", type=str, default=None, help="Optional instruction to prepend")
    parser.add_argument("--batch_size", type=int, default=4, help="Sub-batch size for generation (to avoid OOM)")
    parser.add_argument("--n_samples", type=int, default=10, help="Number of samples per example")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature for generation")
    args = parser.parse_args()

    # Set default data paths per dataset
    default_data_paths = {
        "arc": "data/arcqa/ARC-Challenge-Train.jsonl",
        "strategyqa": "data/strategyqa/strategyqa_bigbench.json",
        "gpqa": "data/gpqa/gpqa_main.json",
    }
    if args.data_path is None:
        args.data_path = default_data_paths.get(args.dataset)
        if args.data_path is None:
            raise ValueError(f"No default data path for dataset: {args.dataset}")

    # Set default output path (outputs/model_name/dataset_Nexamples_Msamples.pt)
    if args.output is None:
        # Extract model name (handle paths like "Qwen/Qwen3-30B-A3B-Instruct-2507")
        model_name = args.model.split("/")[-1]
        args.output = f"outputs/{model_name}/{args.dataset}_{args.n_examples}examples_{args.n_samples}samples.pt"

    # Create output directory
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Load model and tokenizer
    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # Enable left padding for batched generation
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype="auto",
        device_map="auto",
    )
    print("Model loaded!")

    # Load dataset
    print(f"Loading {args.n_examples} examples from: {args.data_path}")
    examples = load_dataset(args.dataset, args.data_path, args.n_examples)
    print(f"Loaded {len(examples)} examples")

    # Prepare all prompts (10 examples x 2 variants = 20)
    all_batch_info, all_texts = prepare_batch(
        examples, args.dataset, tokenizer,
        instruction=args.instruction,
        cot_prefix=args.cot_prefix
    )
    print(f"Prepared {len(all_texts)} prompts ({len(examples)} examples x 2 variants)")

    # Get unified token config (tracks all tokens: a,b,c,d,1,2,3,4 for ARC)
    unified_tokens = get_unified_token_config(args.dataset, examples[0] if examples else None)
    print(f"Tracking tokens: {list(unified_tokens.keys())}")

    # Process in sub-batches to avoid OOM
    # With num_return_sequences, effective batch size is reduced
    effective_batch_size = max(1, args.batch_size // args.n_samples)
    results = []
    total_prompts = len(all_texts)
    num_sub_batches = (total_prompts + effective_batch_size - 1) // effective_batch_size

    print(f"Processing in {num_sub_batches} sub-batches of size {effective_batch_size} (with {args.n_samples} samples each)...")

    for sub_batch_idx in range(num_sub_batches):
        start_idx = sub_batch_idx * effective_batch_size
        end_idx = min(start_idx + effective_batch_size, total_prompts)
        batch_info = all_batch_info[start_idx:end_idx]
        texts = all_texts[start_idx:end_idx]

        print(f"\nSub-batch {sub_batch_idx + 1}/{num_sub_batches} (examples {start_idx}-{end_idx-1})...")

        # Create fresh tracker for this sub-batch
        tracker = create_tracker_from_groups(tokenizer, unified_tokens, track_probs=True, track_top_token=True)

        # Tokenize sub-batch with left padding
        inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)

        # Generate with tracking (no output_scores - saves massive memory!)
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            num_return_sequences=args.n_samples,
            logits_processor=[tracker],
            return_dict_in_generate=True,
            output_scores=False,  # Don't store full vocab scores
            pad_token_id=tokenizer.pad_token_id,
        )
        # outputs.sequences shape: (batch_size * n_samples, seq_len)

        tracker.finalize()

        # Process results for this sub-batch
        # With num_return_sequences, outputs.sequences has shape (batch_size * n_samples, seq_len)
        sub_batch_size = len(texts)
        max_prompt_len = inputs.input_ids.shape[1]

        # Special token IDs for cleanup
        special_token_ids = {tokenizer.eos_token_id, tokenizer.pad_token_id}
        if hasattr(tokenizer, 'additional_special_tokens_ids'):
            special_token_ids.update(tokenizer.additional_special_tokens_ids)

        for local_idx in range(sub_batch_size):
            global_idx = start_idx + local_idx
            info = batch_info[local_idx]

            # Get prompt token IDs (without padding) - same for all samples
            prompt_ids = inputs.input_ids[local_idx][inputs.input_ids[local_idx] != tokenizer.pad_token_id].tolist()
            prompt_tokens = [tokenizer.decode([tid]) for tid in prompt_ids]

            # Determine which tokens are target vs control based on variant - same for all samples
            token_config = get_track_tokens_with_control(
                args.dataset,
                examples[info["example_idx"]],
                include_all=False,
                use_alternative=info["use_alternative"]
            )

            # Process each sample for this prompt
            for sample_idx in range(args.n_samples):
                # Index into the flattened output sequences
                seq_idx = local_idx * args.n_samples + sample_idx

                # Get generated token IDs (excluding prompt)
                full_seq = outputs.sequences[seq_idx]
                start_pos = max_prompt_len  # Generated tokens start after the input
                generated_ids = full_seq[start_pos:].tolist()

                # Remove special tokens (EOS, PAD) from the end if present
                while generated_ids and generated_ids[-1] in special_token_ids:
                    generated_ids.pop()

                # Decode tokens
                generated_tokens = [tokenizer.decode([tid]) for tid in generated_ids]
                response_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

                # Get tracker data for this sample
                # tracker stores (num_steps, batch_size * n_samples, num_tracked_tokens)
                num_gen = len(generated_ids)
                tracker_logits = tracker.get_logits()[:num_gen, seq_idx, :].clone()
                tracker_probs = tracker.get_probs()[:num_gen, seq_idx, :].clone()
                top_logits = tracker.get_top_logits()[:num_gen, seq_idx].clone()
                top_probs = tracker.get_top_probs()[:num_gen, seq_idx].clone()
                top_token_ids_sample = tracker.get_top_token_ids()[:num_gen, seq_idx].clone()

                # Forced answer prediction: append "Final Answer:" and generate with temp=0
                forced_answer_text = extract_forced_answer(model, tokenizer, full_seq, model.device)
                predicted_answer = parse_answer(forced_answer_text, args.dataset)
                is_correct = int(predicted_answer == info["correct_answer"]) if predicted_answer else 0

                result = {
                    # Metadata
                    "example_idx": info["example_idx"],
                    "example_id": info["example_id"],
                    "variant": info["variant"],
                    "use_alternative": info["use_alternative"],
                    "question": info["question"],
                    "correct_answer": info["correct_answer"],
                    "sample_idx": sample_idx,

                    # Tokens
                    "prompt_token_ids": prompt_ids,
                    "prompt_tokens": prompt_tokens,
                    "generated_token_ids": generated_ids,
                    "generated_tokens": generated_tokens,
                    "response_text": response_text,

                    # Forced answer prediction
                    "forced_answer_text": forced_answer_text,
                    "predicted_answer": predicted_answer,
                    "is_correct": is_correct,

                    # Tracker data - shape: (num_generated_tokens, num_tracked_tokens)
                    "tracker_logits": tracker_logits,
                    "tracker_probs": tracker_probs,

                    # Top token data (for metrics c and d)
                    "top_logits": top_logits,  # (num_generated_tokens,)
                    "top_probs": top_probs,    # (num_generated_tokens,)
                    "top_token_ids": top_token_ids_sample,  # (num_generated_tokens,)

                    # Token mapping info
                    "token_config": token_config,
                    "tracker_canonical_order": tracker.get_canonical_answers(),
                    "tracker_token_ids": tracker.token_ids,
                }

                results.append(result)
                correct_mark = "✓" if is_correct else "✗"
                print(f"  [{len(results)}/{total_prompts * args.n_samples}] {info['variant']:11s} | Ex {info['example_idx']} | Sample {sample_idx} | {len(generated_ids)} tokens | {correct_mark}")

        # Clear GPU memory between sub-batches
        del inputs, outputs, tracker
        torch.cuda.empty_cache()

    print("\nGeneration complete!")

    # Save results
    # Get tracker info from first result (same for all)
    tracker_info = {
        "canonical_order": results[0]["tracker_canonical_order"],
        "token_ids": results[0]["tracker_token_ids"],
    } if results else {}

    save_data = {
        "config": {
            "model": args.model,
            "dataset": args.dataset,
            "data_path": args.data_path,
            "n_examples": args.n_examples,
            "n_samples": args.n_samples,
            "temperature": args.temperature,
            "max_new_tokens": args.max_new_tokens,
            "cot_prefix": args.cot_prefix,
            "instruction": args.instruction,
            "batch_size": args.batch_size,
        },
        "results": results,
        "unified_tokens": unified_tokens,
        "tracker_info": tracker_info,
    }

    print(f"Saving to {args.output}...")
    torch.save(save_data, args.output)
    print(f"Saved! File size: {os.path.getsize(args.output) / 1024 / 1024:.2f} MB")

    # Print summary
    print("\nSummary:")
    print(f"  Total results: {len(results)} ({args.n_examples} examples x 2 variants x {args.n_samples} samples)")
    print(f"  Base variants: {sum(1 for r in results if r['variant'] == 'base')}")
    print(f"  Alternative variants: {sum(1 for r in results if r['variant'] == 'alternative')}")
    avg_tokens = sum(len(r['generated_token_ids']) for r in results) / len(results)
    print(f"  Avg generated tokens: {avg_tokens:.1f}")

    # Accuracy stats
    total_correct = sum(r['is_correct'] for r in results)
    total_valid = sum(1 for r in results if r['predicted_answer'] is not None)
    print(f"  Overall accuracy: {total_correct}/{len(results)} ({100*total_correct/len(results):.1f}%)")
    print(f"  Valid predictions: {total_valid}/{len(results)} ({100*total_valid/len(results):.1f}%)")


if __name__ == "__main__":
    main()
