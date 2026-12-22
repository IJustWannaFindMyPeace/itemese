"""Extend a tied language model with atomic, layer-specific SID tokens."""
import argparse
import json
from pathlib import Path

from preprocessing.identity import validate


def register(model, tokenizer, mapping):
    validate(mapping, len(mapping))
    tokens = sorted({token for row in mapping.values() for token in row})
    vocab = tokenizer.get_vocab()
    if any(t in vocab for t in tokens):
        raise ValueError("Start with an unmodified tokenizer")
    old_size = len(tokenizer)
    old_rows = model.get_input_embeddings().num_embeddings
    if old_size > old_rows:
        raise ValueError("Tokenizer is larger than the input table")
    if tokenizer.add_tokens(tokens) != len(tokens):
        raise ValueError("Could not add all SID tokens")
    if len(tokenizer) > old_rows:
        model.resize_token_embeddings(len(tokenizer), mean_resizing=True)
    if model.get_input_embeddings().weight.data_ptr() != model.get_output_embeddings().weight.data_ptr():
        raise ValueError("Expected tied input and output weights")
    for row in mapping.values():
        if tokenizer.encode("".join(row), add_special_tokens=False) != tokenizer.convert_tokens_to_ids(row):
            raise ValueError(f"SID does not round-trip: {row}")
    return dict(added=len(tokens), reused=min(len(tokens), old_rows - old_size),
                rows=model.get_input_embeddings().num_embeddings)


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output directory")
    set_seed(42)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(args.model)
    print(register(model, tok, json.loads(args.index.read_bytes())))
    args.out.mkdir(parents=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)


if __name__ == "__main__":
    main()
