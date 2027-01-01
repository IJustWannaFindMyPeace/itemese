"""Industrial SFT tasks. Prompt templates adapted from MiniOneRec data.py
(0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1, Apache-2.0).
Itemese uses verified CSV inputs and a shared response-only encoder.
"""
import ast
import csv
from pathlib import Path

from preprocessing.identity import load_index, read_items

PREFIX = ("Below is an instruction that describes a task, paired with an input that "
          "provides further context. Write a response that appropriately completes "
          "the request. \n\n### Instruction:\n")
NEXT = "Can you predict the next possible item that the user may expect?"
IDENTIFY = "Answer the question about item identification."
TITLE = "Can you recommend the next item for the user based on their interaction history?"


def interactions(path, codes):
    with path.open(encoding="utf-8", newline="") as stream:
        for number, row in enumerate(csv.DictReader(stream), 1):
            ids = ast.literal_eval(row["history_item_id"])
            history = ast.literal_eval(row["history_item_sid"])
            target = codes[row["item_id"]]
            if (not isinstance(ids, list) or not ids or
                    [codes[str(i)] for i in ids] != history or row["item_sid"] != target):
                raise ValueError(f"{path.name} row {number}: inconsistent SID or empty history")
            yield ", ".join(history), target


def tasks(data: Path, index: Path):
    items, _ = read_items(data / "items.csv")
    mapping = load_index(index, [row["asin"] for row in items])
    codes = {str(i): "".join(mapping[str(i)]) for i in range(len(items))}
    # Keep the last mapping for each repeated key, in catalog order.
    titles, by_title = {}, {}
    for row in items:
        sid = codes[row["item_id"]]
        title = row["title"]
        if not title.strip():
            raise ValueError("Missing title")
        titles[sid] = title
        by_title[title] = sid

    def next_sid(rows):
        return [(NEXT, f"The user has interacted with items {h} in chronological order. {NEXT}", s)
                for h, s in rows]

    train = list(interactions(data / "train.csv", codes))
    valid = next_sid(interactions(data / "valid.csv", codes))
    if not train or not valid:
        raise ValueError("Both training and validation rows are required")
    groups = {
        "next_sid": next_sid(train),
        "sid_to_title": [(IDENTIFY, f'What is the title of item "{s}"?', t)
                         for s, t in titles.items()],
        "title_to_sid": [(IDENTIFY, f"Which item has the title: {t}?", s)
                         for t, s in by_title.items()],
        "next_title": [(TITLE, f"The user has sequentially interacted with items {h}. "
                        "Can you recommend the next item for him? Tell me the title of the item",
                        titles[s]) for h, s in train],
    }
    return mapping, groups, valid


def check_tokens(tokenizer, mapping):
    symbols = sorted({symbol for row in mapping.values() for symbol in row})
    ids = tokenizer.convert_tokens_to_ids(symbols)
    if ids != list(range(len(tokenizer) - len(symbols), len(tokenizer))):
        raise ValueError("Expected the sorted SID vocabulary from modeling.sid_tokens")
    for row in mapping.values():
        if tokenizer.encode("".join(row), add_special_tokens=False) != tokenizer.convert_tokens_to_ids(row):
            raise ValueError(f"SID must occupy exactly three tokens: {row}")


def encode(tokenizer, example, limit=512):
    instruction, question, answer = example
    # Preserve the original tokenization boundaries and spaces before newlines.
    def tokens(text):
        return tokenizer.encode(text, add_special_tokens=False)

    prompt = tokens(PREFIX + instruction + "\n\n")
    prompt += tokens(f"### User Input: \n{question}\n\n### Response:\n")
    target = tokens(answer + "\n") + [tokenizer.eos_token_id]
    if len(target) >= limit:
        raise ValueError("Response leaves no room for the prompt")
    ids = (prompt + target)[-limit:]
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [-100] * (len(ids) - len(target)) + target}
