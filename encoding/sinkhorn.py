"""Balance candidate mass within a group of identical triplets."""
from collections import defaultdict

import torch


def balance(cost, rounds=50, epsilon=0.003):
    low, high = cost.amin(), cost.amax()
    mid = (low + high) / 2
    scaled = (cost - mid) / (high - mid + 1e-5)
    mass = torch.exp(-scaled.double() / epsilon)
    mass /= mass.sum()
    rows, cols = mass.shape
    for _ in range(rounds):
        mass /= mass.sum(1, keepdim=True)
        mass /= rows
        mass /= mass.sum(0, keepdim=True)
        mass /= cols
    if not torch.isfinite(mass).all():
        raise ValueError("Non-finite assignment matrix")
    return mass * rows


@torch.no_grad()
def resolve(codes, last_cost, passes=20):
    result = codes.clone()
    for _ in range(passes):
        groups = defaultdict(list)
        for i, key in enumerate(result.tolist()):
            groups[tuple(key)].append(i)
        if len(groups) == len(result):
            break
        for ids in groups.values():
            if len(ids) > 1:
                result[ids, 2] = balance(last_cost[ids]).argmax(1)
    return result
