"""
Token Tracker - Efficiently track logits for specific tokens during generation.

Only stores logits for tokens you care about, avoiding the memory overhead
of storing the full vocabulary at each generation step.
"""

import torch
from transformers import LogitsProcessor
from typing import List, Union, Dict, Any


class TokenTracker(LogitsProcessor):
    """
    A LogitsProcessor that captures logits only for specific tokens during generation.

    Instead of storing full vocab logits (32k-128k floats per step), this only
    stores logits for the tokens you specify.

    Attributes:
        token_ids: List of token IDs to track
        tracked_logits: List of tensors, one per generation step,
                        shape (batch_size, num_tracked_tokens)
        tracked_probs: List of probabilities (computed via softmax over full vocab)
    """

    def __init__(self, token_ids: List[int], track_probs: bool = True, track_top_token: bool = True):
        """
        Args:
            token_ids: List of token IDs to track during generation
            track_probs: Whether to also compute and store probabilities
            track_top_token: Whether to track top token logit/prob (for metrics c/d)
        """
        self.token_ids = token_ids
        self.track_probs = track_probs
        self.track_top_token = track_top_token
        self.tracked_logits = []
        self.tracked_probs = []
        # Top token tracking (for metrics c and d)
        self.top_logits = []  # Max logit at each step
        self.top_probs = []   # Prob of argmax token at each step
        self.top_token_ids = []  # Argmax token ID at each step

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """
        Called at each generation step. Extracts and stores logits for tracked tokens.

        Args:
            input_ids: Current sequence of token IDs (batch_size, seq_len)
            scores: Logits for next token (batch_size, vocab_size)

        Returns:
            scores unchanged (pass-through)
        """
        # Extract only the tokens we care about (keep on GPU)
        tracked = scores[:, self.token_ids].clone()
        self.tracked_logits.append(tracked)

        if self.track_probs or self.track_top_token:
            # Compute softmax over full vocab
            probs = torch.softmax(scores, dim=-1)

            if self.track_probs:
                tracked_probs = probs[:, self.token_ids].clone()
                self.tracked_probs.append(tracked_probs)

            if self.track_top_token:
                # Get top token info (argmax)
                top_logit, top_idx = scores.max(dim=-1)  # (batch_size,)
                top_prob = probs.gather(1, top_idx.unsqueeze(-1)).squeeze(-1)  # (batch_size,)
                self.top_logits.append(top_logit.clone())
                self.top_probs.append(top_prob.clone())
                self.top_token_ids.append(top_idx.clone())

        return scores  # pass through unchanged

    def finalize(self) -> None:
        """
        Call after generation to stack tensors and move to CPU.
        This transfers all tracked data to CPU in a single batch.
        """
        if self.tracked_logits:
            self.tracked_logits = torch.stack(self.tracked_logits).cpu()
        if self.tracked_probs:
            self.tracked_probs = torch.stack(self.tracked_probs).cpu()
        if self.top_logits:
            self.top_logits = torch.stack(self.top_logits).cpu()
        if self.top_probs:
            self.top_probs = torch.stack(self.top_probs).cpu()
        if self.top_token_ids:
            self.top_token_ids = torch.stack(self.top_token_ids).cpu()

    def reset(self):
        """Clear tracked data for a new generation run."""
        self.tracked_logits = []
        self.tracked_probs = []
        self.top_logits = []
        self.top_probs = []
        self.top_token_ids = []

    def get_logits(self) -> torch.Tensor:
        """
        Get tracked logits tensor. Call finalize() first.

        Returns:
            Tensor of shape (num_steps, batch_size, num_tracked_tokens)
        """
        if isinstance(self.tracked_logits, list):
            raise RuntimeError("Call finalize() after generation before accessing tensors")
        return self.tracked_logits

    def get_probs(self) -> torch.Tensor:
        """
        Get tracked probabilities tensor. Call finalize() first.

        Returns:
            Tensor of shape (num_steps, batch_size, num_tracked_tokens)
        """
        if isinstance(self.tracked_probs, list):
            raise RuntimeError("Call finalize() after generation before accessing tensors")
        return self.tracked_probs

    def get_top_logits(self) -> torch.Tensor:
        """
        Get top token logits (max logit at each step). Call finalize() first.

        Returns:
            Tensor of shape (num_steps, batch_size)
        """
        if isinstance(self.top_logits, list):
            raise RuntimeError("Call finalize() after generation before accessing tensors")
        return self.top_logits

    def get_top_probs(self) -> torch.Tensor:
        """
        Get top token probabilities (prob of argmax at each step). Call finalize() first.

        Returns:
            Tensor of shape (num_steps, batch_size)
        """
        if isinstance(self.top_probs, list):
            raise RuntimeError("Call finalize() after generation before accessing tensors")
        return self.top_probs

    def get_top_token_ids(self) -> torch.Tensor:
        """
        Get top token IDs (argmax at each step). Call finalize() first.

        Returns:
            Tensor of shape (num_steps, batch_size)
        """
        if isinstance(self.top_token_ids, list):
            raise RuntimeError("Call finalize() after generation before accessing tensors")
        return self.top_token_ids


def create_tracker_from_strings(tokenizer, tokens: List[str], track_probs: bool = True) -> TokenTracker:
    """
    Create a TokenTracker from string tokens.

    Args:
        tokenizer: HuggingFace tokenizer
        tokens: List of token strings to track (e.g., ["yes", "no"])
        track_probs: Whether to also compute and store probabilities

    Returns:
        TokenTracker configured with the corresponding token IDs
    """
    token_ids = []
    for t in tokens:
        ids = tokenizer.encode(t, add_special_tokens=False)
        if len(ids) == 0:
            continue
        if len(ids) > 1:
            # Skip multi-token strings
            print(f"Skipping '{t}': tokenizes to multiple tokens {ids}")
            continue
        token_ids.append(ids[0])

    return TokenTracker(token_ids, track_probs=track_probs)


def create_tracker_from_groups(
    tokenizer,
    token_groups: Dict[str, List[str]],
    track_probs: bool = True,
    track_top_token: bool = True
) -> "GroupedTokenTracker":
    """
    Create a GroupedTokenTracker from grouped token variations.

    Args:
        tokenizer: HuggingFace tokenizer
        token_groups: Dict mapping canonical answer -> list of variations
                      e.g., {"a": ["a", "A", " a", " A"], "b": [...]}
        track_probs: Whether to also compute and store probabilities
        track_top_token: Whether to track top token logit/prob

    Returns:
        GroupedTokenTracker with token IDs mapped to canonical answers
    """
    token_id_to_canonical = {}  # token_id -> canonical answer
    canonical_to_token_ids = {}  # canonical -> list of token_ids
    all_token_ids = []

    for canonical, variations in token_groups.items():
        canonical_to_token_ids[canonical] = []
        for t in variations:
            ids = tokenizer.encode(t, add_special_tokens=False)
            if len(ids) == 0:
                continue
            if len(ids) > 1:
                # Skip multi-token variations - the base token is already tracked
                continue
            token_id = ids[0]

            # Only add if not already tracked (avoid duplicates across groups)
            if token_id not in token_id_to_canonical:
                token_id_to_canonical[token_id] = canonical
                canonical_to_token_ids[canonical].append(token_id)
                all_token_ids.append(token_id)

    return GroupedTokenTracker(
        all_token_ids,
        token_id_to_canonical,
        canonical_to_token_ids,
        track_probs=track_probs,
        track_top_token=track_top_token
    )


def create_target_and_control_trackers(
    tokenizer,
    token_config: Dict[str, Dict[str, List[str]]],
    track_probs: bool = True
) -> Dict[str, "GroupedTokenTracker"]:
    """
    Create trackers for target, control, and optionally 'all' token groups.

    Args:
        tokenizer: HuggingFace tokenizer
        token_config: Dict with 'target', 'control', and optionally 'all' keys
                      e.g., {"target": {"a": [...]}, "control": {"1": [...]}, "all": {...}}
        track_probs: Whether to also compute and store probabilities

    Returns:
        Dict with 'target', 'control', and optionally 'all' GroupedTokenTracker instances
    """
    trackers = {}
    for key in ["target", "control", "all"]:
        if key in token_config and token_config[key]:
            trackers[key] = create_tracker_from_groups(
                tokenizer, token_config[key], track_probs=track_probs
            )
    return trackers


class CombinedTracker(LogitsProcessor):
    """
    A LogitsProcessor that wraps multiple trackers (e.g., target and control).

    This allows tracking both target and control tokens in a single generation call.
    """

    def __init__(self, trackers: Dict[str, "GroupedTokenTracker"]):
        """
        Args:
            trackers: Dict mapping names to GroupedTokenTracker instances
                      e.g., {"target": tracker1, "control": tracker2}
        """
        self.trackers = trackers

    def __call__(self, input_ids, scores):
        for tracker in self.trackers.values():
            tracker(input_ids, scores)
        return scores

    def finalize(self):
        for tracker in self.trackers.values():
            tracker.finalize()

    def reset(self):
        for tracker in self.trackers.values():
            tracker.reset()

    def get_tracker(self, name: str) -> "GroupedTokenTracker":
        """Get a specific tracker by name."""
        return self.trackers[name]

    @property
    def target(self) -> "GroupedTokenTracker":
        """Shortcut for target tracker."""
        return self.trackers.get("target")

    @property
    def control(self) -> "GroupedTokenTracker":
        """Shortcut for control tracker."""
        return self.trackers.get("control")

    @property
    def all(self) -> "GroupedTokenTracker":
        """Shortcut for combined (all) tracker."""
        return self.trackers.get("all")


def create_combined_tracker(
    tokenizer,
    token_config: Dict[str, Dict[str, List[str]]],
    track_probs: bool = True
) -> CombinedTracker:
    """
    Create a combined tracker for target and control tokens.

    Args:
        tokenizer: HuggingFace tokenizer
        token_config: Dict from get_track_tokens_with_control()
        track_probs: Whether to track probabilities

    Returns:
        CombinedTracker wrapping both target and control trackers
    """
    trackers = create_target_and_control_trackers(tokenizer, token_config, track_probs)
    return CombinedTracker(trackers)


class GroupedTokenTracker(TokenTracker):
    """
    A TokenTracker that groups token variations by canonical answer.

    Allows aggregating logits/probs for all variations of an answer
    (e.g., 'a', 'A', ' a', ' A' all map to canonical 'a').
    """

    def __init__(
        self,
        token_ids: List[int],
        token_id_to_canonical: Dict[int, str],
        canonical_to_token_ids: Dict[str, List[int]],
        track_probs: bool = True,
        track_top_token: bool = True
    ):
        super().__init__(token_ids, track_probs, track_top_token)
        self.token_id_to_canonical = token_id_to_canonical
        self.canonical_to_token_ids = canonical_to_token_ids
        self.canonical_order = list(canonical_to_token_ids.keys())

        # Build index mapping: position in token_ids -> canonical answer
        self._idx_to_canonical = {
            i: token_id_to_canonical[tid]
            for i, tid in enumerate(token_ids)
        }

    def get_canonical_answers(self) -> List[str]:
        """Get list of canonical answers in order."""
        return self.canonical_order

    def get_aggregated_logits(self, aggregation: str = "sum") -> torch.Tensor:
        """
        Get logits aggregated by canonical answer.

        Args:
            aggregation: How to aggregate variations. Options:
                - "sum": Sum logits of all variations
                - "max": Take max logit across variations
                - "logsumexp": Log-sum-exp (proper probability aggregation in log space)

        Returns:
            Tensor of shape (num_steps, batch_size, num_canonical_answers)
        """
        logits = self.get_logits()  # (num_steps, batch_size, num_tracked_tokens)
        num_steps, batch_size, _ = logits.shape
        num_canonical = len(self.canonical_order)

        aggregated = torch.zeros(num_steps, batch_size, num_canonical)

        for c_idx, canonical in enumerate(self.canonical_order):
            # Find indices in token_ids that map to this canonical answer
            indices = [
                i for i, tid in enumerate(self.token_ids)
                if self.token_id_to_canonical[tid] == canonical
            ]
            if indices:
                subset = logits[:, :, indices]
                if aggregation == "sum":
                    aggregated[:, :, c_idx] = subset.sum(dim=-1)
                elif aggregation == "max":
                    aggregated[:, :, c_idx] = subset.max(dim=-1).values
                elif aggregation == "logsumexp":
                    aggregated[:, :, c_idx] = torch.logsumexp(subset, dim=-1)
                else:
                    raise ValueError(f"Unknown aggregation: {aggregation}")

        return aggregated

    def get_aggregated_probs(self) -> torch.Tensor:
        """
        Get probabilities summed by canonical answer.

        Returns:
            Tensor of shape (num_steps, batch_size, num_canonical_answers)
        """
        probs = self.get_probs()  # (num_steps, batch_size, num_tracked_tokens)
        num_steps, batch_size, _ = probs.shape
        num_canonical = len(self.canonical_order)

        aggregated = torch.zeros(num_steps, batch_size, num_canonical)

        for c_idx, canonical in enumerate(self.canonical_order):
            indices = [
                i for i, tid in enumerate(self.token_ids)
                if self.token_id_to_canonical[tid] == canonical
            ]
            if indices:
                aggregated[:, :, c_idx] = probs[:, :, indices].sum(dim=-1)

        return aggregated

    def get_token_info(self) -> Dict[str, Any]:
        """Get debug info about tracked tokens."""
        return {
            "canonical_order": self.canonical_order,
            "token_ids": self.token_ids,
            "token_id_to_canonical": self.token_id_to_canonical,
            "canonical_to_token_ids": self.canonical_to_token_ids,
        }


# Example usage
if __name__ == "__main__":
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Example setup
    # model_name = "your-model-here"
    # tokenizer = AutoTokenizer.from_pretrained(model_name)
    # model = AutoModelForCausalLM.from_pretrained(model_name)

    # # For multiple choice (ARC, etc.):
    # tracker = create_tracker_from_strings(tokenizer, ["a", "b", "c", "d", "e"])

    # # For True/False datasets:
    # tracker = create_tracker_from_strings(tokenizer, ["True", "False"])

    # # Generate with tracking
    # inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    # outputs = model.generate(
    #     **inputs,
    #     max_new_tokens=256,
    #     logits_processor=[tracker],
    # )

    # tracker.finalize()

    # # Shape: (num_steps, batch_size, num_tracked_tokens)
    # logits = tracker.get_logits()
    # probs = tracker.get_probs()

    print("TokenTracker ready - dataset agnostic.")
