"""Validate catalog identity across independently executed stages."""
import csv
import hashlib
import json
import re
from pathlib import Path


def fingerprint(pairs):
    data = json.dumps(list(pairs), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def read_items(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    asins = [row["asin"] for row in rows]
    if not rows or len(set(asins)) != len(rows) or not all(asins):
        raise ValueError("Expected a nonempty catalog with unique ASINs")
    if any(row["item_id"] != str(i) for i, row in enumerate(rows)):
        raise ValueError("Items must be ordered by consecutive IDs starting at zero")
    return rows, fingerprint(enumerate(asins))


def validate(mapping, count):
    if not isinstance(mapping, dict) or set(mapping) != {str(i) for i in range(count)} or not count:
        raise ValueError("Index must cover exactly IDs 0 to N-1")
    for tokens in mapping.values():
        if not isinstance(tokens, list) or len(tokens) != 3:
            raise ValueError("Expected three tokens per SID")
        for layer, token in zip("abc", tokens):
            match = re.fullmatch(f"<{layer}_(0|[1-9][0-9]{{0,2}})>", str(token))
            if not match or int(match[1]) >= 256:
                raise ValueError(f"Invalid token: {token}")


def load_index(path, ids, allow_unverified=False):
    data = path.read_bytes()
    mapping = json.loads(data)
    validate(mapping, len(ids))
    sidecar = path.with_suffix(".meta.json")
    if sidecar.exists():
        meta = json.loads(sidecar.read_bytes())
        if (meta["catalog"] != fingerprint(enumerate(ids))
                or meta["sha256"] != hashlib.sha256(data).hexdigest()):
            raise ValueError("Index or item order differs from the export manifest")
    elif not allow_unverified:
        raise ValueError(f"Missing index manifest: {sidecar}. Restore the matching file "
                         "from the same SID export as the index.")
    return mapping


def catalog_digest(data, mapping):
    """Bind item order, ASINs and SID assignments, independent of JSON formatting."""
    items, _ = read_items(data / "items.csv")
    validate(mapping, len(items))
    return fingerprint((row["asin"], mapping[row["item_id"]]) for row in items)


def check_checkpoint(model, digest, *, initial=False):
    """Check before loading weights. Only a fresh SFT starting model may be unbound."""
    config = json.loads((model / "config.json").read_bytes())
    if "itemese_catalog_sha256" not in config:
        if initial:
            return
        raise ValueError("Checkpoint lacks itemese_catalog_sha256. Use a bound SFT or GRPO "
                         "export, or verify the original training catalog before migration.")
    if config["itemese_catalog_sha256"] != digest:
        raise ValueError("Checkpoint SID mapping or item order differs from this catalog. "
                         "Use the index and items.csv from this model's training run.")
