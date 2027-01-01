"""One independent group per prompt, with a sequence-level reward."""
import math

import torch


def rewards(candidates, target, mode, device="cpu"):
    if mode not in ("acc", "ranking") or len(candidates) < 2:
        raise ValueError("Expected acc or ranking and at least two candidates")
    hits = [code == target for code in candidates]
    if mode == "acc" or not any(hits):
        return torch.tensor(hits, dtype=torch.float32, device=device)
    discounts = [1 / math.log2(i + 2) for i in range(len(hits))]
    total = sum(discounts)  # Include hit positions in the denominator.
    return torch.tensor([1.0 if hit else -d / total for hit, d in zip(hits, discounts)],
                        dtype=torch.float32, device=device)


def advantages(scores):
    return (scores - scores.mean()) / (scores.std(correction=1) + 1e-4)


def token_logps(model, sequences):
    # Predict the three SID symbols, newline and EOS from their preceding positions.
    logits = model(input_ids=sequences, logits_to_keep=6, use_cache=False).logits[:, :-1]
    targets = sequences[:, -5:].unsqueeze(-1)
    return logits.float().log_softmax(-1).gather(-1, targets).squeeze(-1)


def objective(current, reference, scores, beta=0.001):
    if current.shape != reference.shape or current.shape != (scores.numel(), 5):
        raise ValueError("Expected five token log probabilities per candidate")
    # The ratio is one in the forward pass. Its denominator contributes no gradient.
    ratio = (current - current.detach()).exp()
    policy = -advantages(scores).detach()[:, None] * ratio
    delta = reference.detach() - current
    kl = delta.expm1() - delta
    return (policy + beta * kl).mean(dim=1).mean(), kl.detach().mean()


@torch.no_grad()
def sync_reference(policy, reference):
    for old, new in zip(reference.parameters(), policy.parameters(), strict=True):
        old.lerp_(new, 0.6)
