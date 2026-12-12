"""Inspect legal next tokens and SID collisions in the Industrial catalog."""
import argparse
import csv
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[1] / "catalog" / "industrial.csv"


def load_catalog(path):
    counts = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            sid = tuple(int(row[key]) for key in "abc")
            count = int(row["items"])
            if sid in counts or min(sid) < 0 or count < 1:
                raise ValueError(f"Invalid catalog row: {row}")
            counts[sid] = count
    return counts


def next_tokens(counts, prefix):
    """Return valid next token IDs in numeric order, without model scores."""
    depth = len(prefix)
    if depth >= 3:
        return []
    return sorted({sid[depth] for sid in counts if sid[:depth] == prefix})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", nargs="*", type=int, help="One to three SID indices")
    args = parser.parse_args()
    counts = load_catalog(CATALOG)
    prefix = tuple(args.prefix)
    if not prefix:
        print(f"Items: {sum(counts.values())}")
        print(f"Unique SIDs: {len(counts)}")
        print(f"Shared SIDs: {sum(n > 1 for n in counts.values())}")
    elif len(prefix) > 3:
        parser.error("Expected at most three indices")
    elif len(prefix) == 3:
        print(f"Matching items: {counts.get(prefix, 0)}")
    else:
        layer = "abc"[len(prefix)]
        tokens = next_tokens(counts, prefix)
        print(" ".join(f"<{layer}_{i}>" for i in tokens) or "No valid continuation")


if __name__ == "__main__":
    main()
