"""Generate ranked SID candidates from held-out histories with a local Qwen model.

Evaluation prompt adapted from MiniOneRec data.py (0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1,
Apache-2.0, see training/sft/LICENSE). Itemese builds constraints directly from the index.
"""
import argparse
import ast
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from preprocessing.identity import catalog_digest, check_checkpoint, load_index, read_items
from training.sft.samples import NEXT, PREFIX, check_tokens


def prompt_ids(tokenizer, history):
    question = ("Can you predict the next possible item the user may expect, "
                "given the following chronological interaction history: " + ", ".join(history))
    instruction = tokenizer.encode(PREFIX + NEXT + "\n\n", add_special_tokens=False)
    user = tokenizer.encode(f"### User Input: \n{question}\n\n### Response:\n",
                            add_special_tokens=False)
    return instruction + user


class Catalog:
    def __init__(self, tokenizer, mapping):
        check_tokens(tokenizer, mapping)
        newline = tokenizer.encode("\n", add_special_tokens=False)
        if len(newline) != 1 or tokenizer.eos_token_id is None:
            raise ValueError("Expected Qwen newline and EOS tokens")
        self.paths = {}
        edges = defaultdict(set)
        for symbols in mapping.values():
            path = tuple(tokenizer.convert_tokens_to_ids(symbols) + newline + [tokenizer.eos_token_id])
            self.paths[path] = "".join(symbols)
            for i, token in enumerate(path):
                edges[path[:i]].add(token)
        self.allowed = {prefix: sorted(ids) for prefix, ids in edges.items()}

    def processor(self, prompt_length):
        def constrain(input_ids, scores):
            # Normalize over the full vocabulary after the repetition penalty.
            # Masking first would redistribute probability to legal continuations.
            prefixes = input_ids[:, prompt_length:].tolist()
            rows, cols = [], []
            for i, prefix in enumerate(prefixes):
                choices = self.allowed[tuple(prefix)]
                rows.extend([i] * len(choices))
                cols.extend(choices)
            mask = torch.full_like(scores, -torch.inf)
            mask[rows, cols] = 0
            return scores.log_softmax(dim=-1) + mask
        return constrain


@torch.inference_mode()
def generate(model, tokenizer, catalog, histories, width):
    if not 2 <= width <= len(catalog.allowed[()]):
        raise ValueError("Beam width must be between 2 and the number of distinct first tokens")
    prompts = [prompt_ids(tokenizer, history) for history in histories]
    batch = tokenizer.pad({"input_ids": prompts}, padding=True, return_tensors="pt",
                          return_attention_mask=True).to(model.device)
    length = batch["input_ids"].size(1)
    config = GenerationConfig(num_beams=width, num_return_sequences=width,
                              max_new_tokens=5, length_penalty=0.0,
                              pad_token_id=tokenizer.pad_token_id,
                              eos_token_id=tokenizer.eos_token_id)
    sequences = model.generate(**batch, generation_config=config, do_sample=False,
                               repetition_penalty=1.1, renormalize_logits=False,
                               logits_processor=[catalog.processor(length)])
    outputs = sequences[:, length:].reshape(len(histories), width, -1).tolist()
    ranked = []
    for group in outputs:
        codes = [catalog.paths[tuple(path)] for path in group]
        if len(set(codes)) != width:
            raise ValueError("Duplicate SID in generated candidates")
        ranked.append(codes)
    return ranked


def predict(data, index, model, out, split="valid", batch_size=4, width=50, cpu=False):
    if out.exists():
        raise FileExistsError(out)
    if split not in ("valid", "test") or batch_size < 1 or width < 10:
        raise ValueError("Expected valid/test, a positive batch size and at least 10 beams")
    if not cpu and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("Use a BF16-capable CUDA device or --cpu")
    items, _ = read_items(data / "items.csv")
    mapping = load_index(index, [row["asin"] for row in items])
    check_checkpoint(model, catalog_digest(data, mapping))
    codes = {k: "".join(v) for k, v in mapping.items()}
    with (data / f"{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    seen, histories = set(), []
    for row in rows:
        sample = row["sample_id"]
        ids = ast.literal_eval(row["history_item_id"])
        history = ast.literal_eval(row["history_item_sid"])
        if (not sample or sample in seen or not isinstance(ids, list) or not ids
                or [codes[str(i)] for i in ids] != history or codes[row["item_id"]] != row["item_sid"]):
            raise ValueError(f"Inconsistent sample or catalog: {sample}")
        seen.add(sample)
        histories.append(history)
    if not rows:
        raise ValueError("Empty evaluation split")
    tokenizer = AutoTokenizer.from_pretrained(model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    catalog = Catalog(tokenizer, mapping)
    network = AutoModelForCausalLM.from_pretrained(
        model, dtype=torch.float32 if cpu else torch.bfloat16).to("cpu" if cpu else "cuda").eval()
    results = []
    for start in range(0, len(rows), batch_size):
        predictions = generate(network, tokenizer, catalog, histories[start:start + batch_size], width)
        for row, candidates in zip(rows[start:start + batch_size], predictions):
            results.append({"sample_id": row["sample_id"], "output": row["item_sid"],
                            "predict": candidates})
        if start % (50 * batch_size) == 0 or len(results) == len(rows):
            print(f"{len(results)}/{len(rows)}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "index", "model", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--width", type=int, default=50)
    parser.add_argument("--cpu", action="store_true")
    predict(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
