"""Export item-specific SIDs and an aggregate catalog without item identifiers."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from preprocessing.identity import validate
from .rqvae import Quantizer
from .sinkhorn import resolve
from .train import vectors


def write_index(codes, identity, out):
    counts = Counter(map(tuple, codes.tolist()))
    index = {str(i): [f"<{layer}_{n}>" for layer, n in zip("abc", row)]
             for i, row in enumerate(codes.tolist())}
    validate(index, len(codes))
    out.mkdir(parents=True)
    data = json.dumps(index, indent=2).encode()
    (out / "index.json").write_bytes(data)
    meta = dict(catalog=identity, sha256=hashlib.sha256(data).hexdigest())
    (out / "index.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with (out / "catalog.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["a", "b", "c", "items"])
        for key in sorted(counts):
            writer.writerow([*key, counts[key]])


@torch.no_grad()
def export(model, x):
    chunks = [model.quantize(batch)[2:] for batch in x.split(64)]
    codes, cost = (torch.cat(values) for values in zip(*chunks))
    print("Raw SIDs:", len(torch.unique(codes, dim=0)))
    final = resolve(codes, cost)
    print("Final SIDs:", len(torch.unique(final, dim=0)))
    return final


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("embeddings", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    x, meta = vectors(args.embeddings)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["meta"] != meta:
        p.error("Checkpoint and embedding metadata differ")
    model = Quantizer()
    model.load_state_dict(checkpoint["model"])
    write_index(export(model.eval(), x), meta["catalog"], args.out)


if __name__ == "__main__":
    main()
