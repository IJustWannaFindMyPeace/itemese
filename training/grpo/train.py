"""Single-device Itemese GRPO with constrained beam sampling."""
import argparse
import copy
import math
from pathlib import Path

import numpy as np
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, GenerationConfig,
                          get_cosine_schedule_with_warmup, set_seed)

from inference.predict import Catalog
from preprocessing.identity import catalog_digest, check_checkpoint
from .objective import objective, rewards, sync_reference, token_logps
from .samples import tasks


@torch.no_grad()
def rollout(policy, tokenizer, catalog, prompt, size):
    ids = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt")
    ids = ids[:, -512:].to(policy.device)
    config = GenerationConfig(num_beams=size, num_return_sequences=size, max_new_tokens=5,
                              pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
                              length_penalty=0.0, top_k=None, top_p=None, do_sample=True)
    sequences = policy.generate(
        ids, attention_mask=torch.ones_like(ids), generation_config=config,
        do_sample=True, temperature=0.7, repetition_penalty=1.1,
        logits_processor=[catalog.processor(ids.size(1))])
    if sequences.shape != (size, ids.size(1) + 5):
        raise ValueError("Incomplete group or unexpected completion length")
    candidates = [catalog.paths[tuple(path)] for path in sequences[:, -5:].tolist()]
    return sequences, candidates


def train(data, index, model, out, reward="acc", cpu=False, *, epochs=2, group_size=16,
          accumulation=64, sync_steps=512):
    if out.exists():
        raise FileExistsError(out)
    if reward not in ("acc", "ranking"):
        raise ValueError("Unknown reward")
    if not cpu and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("A BF16 CUDA device is required for full training")
    set_seed(42)
    mapping, groups = tasks(data, index)
    check_checkpoint(model, catalog_digest(data, mapping))
    print("Training rows:", {key: len(value) for key, value in groups.items()})
    rows = [pair for group in groups.values() for pair in group]
    np.random.default_rng(42).shuffle(rows)
    generator = torch.Generator().manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(model)
    catalog = Catalog(tokenizer, mapping)
    if not 2 <= group_size <= len(catalog.allowed[()]):
        raise ValueError("Insufficient distinct first tokens for the requested beam width")
    device = "cpu" if cpu else "cuda"
    policy = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32).to(device)
    reference = copy.deepcopy(policy).eval().requires_grad_(False)
    if cpu:
        optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-5, weight_decay=0)
    else:
        from bitsandbytes.optim import PagedAdamW32bit
        optimizer = PagedAdamW32bit(policy.parameters(), lr=1e-5, weight_decay=0)
        policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    steps = epochs * math.ceil(len(rows) / accumulation)
    scheduler = get_cosine_schedule_with_warmup(optimizer, math.ceil(steps * 0.03), steps)
    out.mkdir(parents=True)
    step = 0
    for epoch in range(epochs):
        order = torch.randperm(len(rows), generator=generator).tolist()
        for offset in range(0, len(order), accumulation):
            batch = order[offset:offset + accumulation]
            optimizer.zero_grad(set_to_none=True)
            hits = 0
            kl_sum = torch.zeros((), device=device)
            for i in batch:
                prompt, target = rows[i]
                policy.eval()
                with torch.autocast(device, dtype=torch.bfloat16, enabled=not cpu):
                    sequences, candidates = rollout(policy, tokenizer, catalog, prompt, group_size)
                    with torch.no_grad():
                        ref = token_logps(reference, sequences)
                hits += int(target in candidates)
                scores = rewards(candidates, target, reward, device)
                # Recompute with gradients in a fresh autocast context after generation.
                policy.train()
                with torch.autocast(device, dtype=torch.bfloat16, enabled=not cpu):
                    logps = token_logps(policy, sequences)
                    loss, kl = objective(logps, ref, scores)
                (loss / len(batch)).backward()
                kl_sum += kl
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.3, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step += 1
            if step % sync_steps == 0:
                sync_reference(policy, reference)
            print(f"epoch={epoch+1} step={step}/{steps} groups_hit={hits}/{len(batch)} "
                  f"kl={kl_sum.item()/len(batch):.6g}", flush=True)
    policy.save_pretrained(out / "final")
    tokenizer.save_pretrained(out / "final")
    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "index", "model", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reward", choices=["acc", "ranking"], default="acc")
    parser.add_argument("--cpu", action="store_true", help="FP32 AdamW for tiny offline tests")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
