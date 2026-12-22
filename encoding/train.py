"""Fit a catalog quantizer and retain the lowest collision checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .rqvae import Quantizer


def vectors(folder):
    meta = json.loads((folder / "meta.json").read_bytes())
    x = np.load(folder / "vectors.npy", allow_pickle=False)
    if x.ndim != 2 or x.shape[1] != 2560 or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Expected a finite float32 matrix with 2560 columns")
    if hashlib.sha256(x.tobytes()).hexdigest() != meta["vectors"]:
        raise ValueError("Embedding checksum mismatch")
    return torch.from_numpy(x), meta


def fit(x, model, epochs, interval, out, metadata):
    batches = DataLoader(x, batch_size=20480, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0)
    warmup = 50 * len(batches)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1., step / warmup))
    best = -1
    for epoch in range(1, epochs + 1):
        model.train()
        for batch_index, batch in enumerate(batches):
            if epoch == 1 and batch_index == 0:
                model.initialize(batch)
            opt.zero_grad(set_to_none=True)
            loss = model(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
        if epoch % interval and epoch != epochs:
            continue
        model.eval()
        with torch.no_grad():
            codes = torch.cat([model.quantize(b)[2] for b in batches])
            unique = len(torch.unique(codes, dim=0))
        print(f"epoch={epoch} unique={unique} collision={1-unique/len(x):.4%}", flush=True)
        if unique > best:
            temp = out / "pending.pt"
            torch.save(dict(model=model.state_dict(), epoch=epoch, meta=metadata), temp)
            temp.replace(out / "best.pt")
            best = unique


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("embeddings", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=10000)
    p.add_argument("--interval", type=int, default=50)
    p.add_argument("--seed", type=int, default=2024)
    args = p.parse_args()
    x, metadata = vectors(args.embeddings)
    if min(args.epochs, args.interval) < 1 or len(x) < 256:
        p.error("Require positive epochs and interval, and at least 256 items")
    args.out.mkdir(parents=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fit(x.to(device), Quantizer().to(device), args.epochs, args.interval, args.out, metadata)


if __name__ == "__main__":
    main()
