"""Single-target ranking metrics for ordered semantic ID predictions."""
import argparse
import csv
import json
from math import log2
from pathlib import Path


def metrics(ranks, k):
    hits = [r for r in ranks if r is not None and r <= k]
    return {"hits": len(hits), "HR": len(hits) / len(ranks),
            "NDCG": sum(1 / log2(r + 1) for r in hits) / len(ranks)}


def evaluate(index, targets, predictions, width=50, cutoffs=(5, 10)):
    if not targets or len(targets) != len(predictions):
        raise ValueError("Expected equally many nonempty targets and predictions")
    if not cutoffs or not all(1 <= k <= width for k in cutoffs):
        raise ValueError("Each cutoff must be between 1 and the prediction width")
    catalog, codes = {}, {}
    for key, tokens in index.items():
        item = int(key)
        if item in codes or not isinstance(tokens, list) or len(tokens) != 3:
            raise ValueError(f"Invalid index entry for item {key}")
        if not all(isinstance(t, str) and t.strip() for t in tokens):
            raise ValueError(f"Empty or invalid token for item {key}")
        sid = "".join(tokens)
        catalog.setdefault(sid, []).append(item)
        codes[item] = sid
    for group in catalog.values():
        group.sort()

    ranks = {"sid": [], "item": []}
    seen = set()
    for i, (target, row) in enumerate(zip(targets, predictions), 1):
        sample = target.get("sample_id")
        if not isinstance(sample, str) or not sample.strip() or sample in seen:
            raise ValueError(f"Missing or duplicate sample_id at row {i}")
        if row.get("sample_id") != sample:
            raise ValueError(f"Prediction sample_id mismatch at row {i}")
        seen.add(sample)
        item = int(target["item_id"])
        sid = target["item_sid"].strip()
        if codes.get(item) != sid or row["output"].strip() != sid:
            raise ValueError(f"Target mismatch at row {i}")
        if not isinstance(row["predict"], list):
            raise ValueError(f"Expected a ranked list at row {i}")
        candidates = [value.strip() for value in row["predict"]]
        if len(candidates) != width or len(set(candidates)) != width:
            raise ValueError(f"Expected {width} distinct predictions at row {i}")
        if any(code not in catalog for code in candidates):
            raise ValueError(f"Unknown SID at row {i}")
        items = [j for code in candidates for j in catalog[code]]
        for level, values, answer in (("sid", candidates, sid), ("item", items, item)):
            ranks[level].append(values.index(answer) + 1 if answer in values else None)
    return {level: {str(k): metrics(values, k) for k in cutoffs}
            for level, values in ranks.items()}


def demo():
    # Two items share the fifth SID. Item 10 precedes 20 after expansion.
    index = {str(i): ["<a_0>", "<b_0>", f"<c_{i}>"] for i in range(1, 11)}
    index["20"] = index["10"]
    order = ["".join(index[str(i)]) for i in (1, 2, 3, 4, 10, 5, 6, 7, 8, 9)]
    return evaluate(index, [{"sample_id": "valid-1", "item_id": 20, "item_sid": order[4]}],
                    [{"sample_id": "valid-1", "output": order[4], "predict": order}], width=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--width", type=int, default=50)
    args = parser.parse_args()
    paths = (args.index, args.targets, args.predictions)
    if args.demo and not any(paths):
        result = demo()
    elif all(paths) and not args.demo:
        with args.targets.open(encoding="utf-8-sig", newline="") as stream:
            result = evaluate(json.loads(args.index.read_bytes()), list(csv.DictReader(stream)),
                              json.loads(args.predictions.read_bytes()), args.width)
    else:
        parser.error("Use --demo or provide --index, --targets and --predictions")
    print(json.dumps(result, indent=2))
