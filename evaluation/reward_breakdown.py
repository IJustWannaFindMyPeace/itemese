"""Reproduce the paired Industrial reward comparison from aggregate counts."""

import csv
import json
from math import log2
from pathlib import Path


def compare(path):
    labels = [str(i) for i in range(1, 11)] + ["miss"]
    with path.open(encoding="utf-8", newline="") as stream:
        header, *rows = csv.reader(stream)
    if header != ["ranking_rank", *labels] or [r[0] for r in rows] != labels:
        raise ValueError("Expected ranks 1 through 10 followed by miss on both axes")
    counts = [list(map(int, row[1:])) for row in rows]
    if any(len(row) != 11 or min(row) < 0 for row in counts):
        raise ValueError("Expected 11 nonnegative counts per row")
    total = sum(map(sum, counts))
    if not total:
        raise ValueError("Empty validation set")

    def score(rank):
        return 1 / log2(rank + 1) if rank <= 10 else 0

    changes = dict(acc_only=0, ranking_only=0, higher=0, tied=0, lower=0, neither=0)
    gains = dict(hit_change=0.0, common_hits=0.0)
    for before, row in enumerate(counts, 1):
        for after, count in enumerate(row, 1):
            if before == after == 11:
                changes["neither"] += count
                continue
            shared = max(before, after) <= 10
            if shared:
                direction = (
                    "higher"
                    if after < before
                    else "lower"
                    if after > before
                    else "tied"
                )
            else:
                direction = "acc_only" if before == 11 else "ranking_only"
            changes[direction] += count
            gains["common_hits" if shared else "hit_change"] += (
                count * (score(after) - score(before)) / total
            )

    result = {"samples": total, "changes": changes}
    for name, marginal in [("Ranking", counts), ("ACC", zip(*counts))]:
        freq = list(map(sum, marginal))
        result[name] = {}
        for k in (5, 10):
            result[name][f"HR@{k}"] = sum(freq[:k]) / total
            result[name][f"NDCG@{k}"] = (
                sum(n * score(i) for i, n in enumerate(freq[:k], 1)) / total
            )
    delta = sum(gains.values())
    result["ndcg10_delta"] = delta
    result["contributions"] = gains
    result["shares"] = {
        key: value / delta if abs(delta) > 1e-15 else None
        for key, value in gains.items()
    }
    return result


if __name__ == "__main__":
    print(json.dumps(compare(Path(__file__).with_name("reward_counts.csv")), indent=2))
