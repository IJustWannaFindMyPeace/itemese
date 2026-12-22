"""Encode a preprocessed Industrial catalog in item ID order."""
import argparse
import hashlib
import html
import json
import re
from pathlib import Path

import numpy as np
import torch

from preprocessing.identity import read_items


def field(value):
    text = re.sub(r'</?\w+[^>]*>', '', html.unescape(value.strip()))
    text = re.sub(r'["\r\n]', '', text).rstrip(".") + "."
    return text.strip() if len(text) < 2000 else ""


def item_text(row):
    parts = (field(row[key]) for key in ("title", "description"))
    return " ".join(filter(None, parts)) or "unknown item"


def pool(hidden, mask):
    weights = mask.float().unsqueeze(-1)
    return (hidden * weights).sum(1) / weights.sum(1).clamp_min(1)


@torch.inference_mode()
def encode(rows, model, tokenizer, batch):
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    for i in range(0, len(rows), batch):
        texts = [item_text(row) for row in rows[i:i + batch]]
        inputs = tokenizer(texts, padding=True, truncation=True, max_length=2048,
                           return_tensors="pt").to(model.device)
        mask = inputs.attention_mask
        hidden = model(input_ids=inputs.input_ids, attention_mask=mask,
                       use_cache=False).last_hidden_state
        yield pool(hidden, mask).cpu().numpy()


def main():
    from transformers import AutoModel, AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("items", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    rows, identity = read_items(args.items)
    if args.batch < 1 or args.out.exists():
        parser.error("Use a positive batch size and a new output directory")
    gpu = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, dtype=torch.float16 if gpu else torch.float32)
    model.to("cuda" if gpu else "cpu")
    x = np.concatenate(list(encode(rows, model, tok, args.batch)))
    if x.shape != (len(rows), 2560) or not np.isfinite(x).all():
        raise ValueError("Expected finite 2560-dimensional embeddings")
    args.out.mkdir(parents=True)
    np.save(args.out / "vectors.npy", x)
    meta = dict(catalog=identity, vectors=hashlib.sha256(x.tobytes()).hexdigest(),
                model=args.model, batch=args.batch)
    (args.out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


if __name__ == "__main__":
    main()
