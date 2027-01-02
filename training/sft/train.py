"""Single-device mixed SFT for an already extended Qwen checkpoint."""
import argparse
from pathlib import Path

from preprocessing.identity import catalog_digest, check_checkpoint
from .samples import check_tokens, encode, tasks


def run(data, index, model, out, *, micro_batch=16, accumulation=64, epochs=10,
        warmup=20, interval=0.05, cpu=False):
    import numpy as np
    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              EarlyStoppingCallback, Trainer, TrainingArguments, set_seed)

    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    if not cpu and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("Use a BF16-capable CUDA device or --cpu for small tests")
    set_seed(42)
    mapping, groups, valid = tasks(data, index)
    digest = catalog_digest(data, mapping)
    check_checkpoint(model, digest, initial=True)
    tokenizer = AutoTokenizer.from_pretrained(model)
    check_tokens(tokenizer, mapping)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    print("Train:", {k: len(v) for k, v in groups.items()}, "Validation:", len(valid))

    def prepare(rows, passes=1):
        order = np.arange(len(rows))
        for _ in range(passes):
            order = np.random.default_rng(42).permutation(order)
        return [encode(tokenizer, rows[i]) for i in order]

    train_rows = prepare([x for group in groups.values() for x in group])
    # The original validation pipeline applied two seeded permutations.
    valid_rows = prepare(valid, passes=2)
    network = AutoModelForCausalLM.from_pretrained(
        model, dtype=torch.float32 if cpu else torch.bfloat16)
    if network.get_input_embeddings().num_embeddings < len(tokenizer):
        raise ValueError("Embedding table does not cover the SID vocabulary")
    network.config.itemese_catalog_sha256 = digest
    network.config.use_cache = False
    args = TrainingArguments(
        output_dir=str(out), use_cpu=cpu, bf16=not cpu, seed=42,
        per_device_train_batch_size=micro_batch, per_device_eval_batch_size=micro_batch,
        gradient_accumulation_steps=accumulation, num_train_epochs=epochs,
        learning_rate=3e-4, warmup_steps=warmup, lr_scheduler_type="linear",
        optim="adamw_torch", eval_strategy="steps", eval_steps=interval,
        save_strategy="steps", save_steps=interval, save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, logging_steps=1, report_to="none",
    )
    if args.world_size != 1 or args.n_gpu > 1:
        raise ValueError("Select one device to preserve the effective batch size")
    trainer = Trainer(
        model=network, args=args, train_dataset=train_rows, eval_dataset=valid_rows,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    trainer.train()
    if trainer.state.best_model_checkpoint is None:
        raise RuntimeError("No checkpoint evaluated")
    print("Selected:", trainer.state.best_model_checkpoint, trainer.state.best_metric)
    network.config.use_cache = True
    trainer.save_model(str(out / "best"))
    tokenizer.save_pretrained(out / "best")
    return trainer.state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "index", "model", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--accumulation", type=int, default=64)
    parser.add_argument("--cpu", action="store_true", help="Use FP32 for small CPU tests")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
