"""Build independent prompt/target pairs for each interaction.

English prompts adapted from MiniOneRec data.py (Apache-2.0, see ../sft/LICENSE).
Itemese reads indexed CSV rows and preserves separate labels for repeated prompts.
"""
import ast
import csv

import numpy as np

from preprocessing.identity import load_index, read_items
from training.sft.samples import NEXT, interactions


def description(text):
    # Preserve the original task's first-entry rule for serialized lists.
    if text.startswith("['") and text.endswith("']"):
        try:
            entries = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            return text
        if isinstance(entries, list) and entries and isinstance(entries[0], str):
            return entries[0]
    return text


def example(question, target):
    return f"### User Input: \n{question}\n\n### Response:\n", target


def tasks(data, index):
    items, _ = read_items(data / "items.csv")
    mapping = load_index(index, [row["asin"] for row in items])
    codes = {key: "".join(tokens) for key, tokens in mapping.items()}
    titles, descriptions = {}, {}
    for row in items:
        sid = codes[row["item_id"]]
        titles[row["title"]] = sid
        descriptions[description(row["description"])] = sid

    path = data / "train.csv"
    history = [example(f"The user has interacted with items {h} in chronological order. {NEXT}", sid)
               for h, sid in interactions(path, codes)]
    if not history:
        raise ValueError("Empty recommendation training split")

    # Match pandas sample(random_state=0) without loading the entire CSV twice into RAM.
    order = np.random.RandomState(0).choice(len(history), min(10000, len(history)), replace=False)
    selected = set(order)
    queries = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            if i in selected:
                names = ast.literal_eval(row["history_item_title"])
                ids = ast.literal_eval(row["history_item_id"])
                if names != [items[int(key)]["title"] for key in ids]:
                    raise ValueError(f"History title mismatch at training row {i + 1}")
                sequence = ", ".join(f'"{name}"' for name in names)
                queries[i] = example(f"Given the title sequence of user historical interactive items: "
                                     f"{sequence}, can you recommend a suitable next item for the user?",
                                     row["item_sid"])
    return mapping, {
        "history": history,
        "title": [example(f"Which item has the title: {name}?", sid)
                  for name, sid in titles.items()],
        "description": [example(f'An item can be described as follows: "{text}". '
                                'Which item is it describing?', sid)
                        for text, sid in descriptions.items()],
        "title_history": [queries[i] for i in order],
    }
