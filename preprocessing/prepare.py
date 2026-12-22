"""Build chronological next-item samples from Amazon Reviews 2018 Industrial."""
import argparse
import csv
import gzip
import html
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

if __package__:
    from .identity import load_index
else:
    from identity import load_index

ZONE = timezone(timedelta(hours=8))
START = datetime(1996, 10, 1, tzinfo=ZONE).timestamp()
END = datetime(2018, 10, 1, tzinfo=ZONE).timestamp()


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def catalog(path, wanted):
    titles, descriptions = {}, {}
    for row in records(path):
        key = row["asin"]
        if key not in wanted:
            continue
        descriptions[key] = row.get("description") or ""
        title = row.get("title", "")
        if "<span id" in title:
            continue
        title = title.replace("&quot;", '"').replace("&amp;", "&").strip(" ").strip('"')
        if len(title) >= 2 and len(title.split(" ")) <= 20:
            titles[key] = title
    return titles, descriptions


def description(value):
    # Preserve the string representation of list-valued descriptions.
    text = html.unescape(re.sub(r"<[^>]+>", "", str(value)))
    return " ".join(text.replace("&quot;", '"').replace("&amp;", "&").split())


def core(events, minimum=5):
    while True:
        users = Counter(u for u, _, _ in events)
        items = Counter(a for _, a, _ in events)
        kept = [(u, a, t) for u, a, t in events
                if users[u] >= minimum and items[a] >= minimum]
        if len(kept) == len(events):
            return kept
        events = kept


def sequences(events):
    grouped = defaultdict(list)
    for user, asin, timestamp in events:
        grouped[user].append((timestamp, asin))
    ids, samples = {}, []
    for user_id, history in enumerate(grouped.values()):
        prefix = []
        for timestamp, asin in sorted(history, key=lambda pair: pair[0]):
            item = ids.setdefault(asin, len(ids))
            if prefix:
                samples.append((timestamp, f"A{user_id}", prefix[-10:], item))
            prefix.append(item)
    samples.sort(key=lambda sample: sample[0])
    return ids, samples, len(grouped)


def build(reviews, metadata, out, index=None, allow_unverified=False):
    events = [(r["reviewerID"], r["asin"], int(r["unixReviewTime"]))
              for r in records(reviews)]
    titles, descriptions = catalog(metadata, {a for _, a, _ in events})
    eligible = [(u, a, t) for u, a, t in events if START <= t <= END and a in titles]
    kept = core(eligible)
    ids, samples, users = sequences(kept)
    if not samples:
        raise ValueError("No samples. Check the category and input files.")
    names = list(map(titles.get, ids))
    fields = ["user_id", "history_item_title", "item_title", "history_item_id", "item_id"]
    if index:
        mapping = load_index(index, ids, allow_unverified)
        codes = ["".join(mapping[str(i)]) for i in range(len(ids))]
        fields += ["history_item_sid", "item_sid"]

    out.mkdir(parents=True, exist_ok=False)
    with (out / "items.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["item_id", "asin", "title", "description"])
        for asin, i in ids.items():
            writer.writerow([i, asin, names[i], description(descriptions[asin])])

    n = len(samples)
    print(f"Reviews: {len(events)} -> {len(eligible)} -> {len(kept)}")
    print(f"Users: {users}, items: {len(ids)}, samples: {n}")
    cuts = [0, n * 8 // 10, n * 9 // 10, n]
    for split, lo, hi in zip(("train", "valid", "test"), cuts, cuts[1:]):
        with (out / f"{split}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields + ["sample_id"])
            for position, (_, user, hist, target) in enumerate(samples[lo:hi], 1):
                row = [user, [names[i] for i in hist], names[target], hist, target]
                if index:
                    row.extend([[codes[i] for i in hist], codes[target]])
                writer.writerow(row + [f"{split}-{position}"])
        print(split, hi - lo)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reviews", "metadata", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--index", type=Path, help="Optional item ID to SID token array JSON")
    parser.add_argument("--allow-unverified", action="store_true",
                        help="Allow a legacy index without a catalog manifest")
    build(**vars(parser.parse_args()))
