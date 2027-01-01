"""Industrial validation protocol. Run from the repository root."""

import ast
import csv
import hashlib
import json
from pathlib import Path
import torch


REFERENCE_SID_SHA256 = (
    "b83bbfe3b426011bcb534c9a6e427f338ed9ec35554179030864ef8c36f20c6d"
)


def read_index(index, check_index):
    idx = json.loads(index.read_bytes())
    canonical = json.dumps(idx, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    print(f"SID mapping SHA256: {digest}")
    if check_index and digest != REFERENCE_SID_SHA256:
        raise ValueError("SID mapping differs from the published Industrial experiment")
    return idx


def load_data(data, index, check_index):
    idx = read_index(index, check_index)
    n = len(idx)
    if n != 3686 or any(len(v) != 3 for v in idx.values()):
        raise ValueError("Expected 3,686 three-token SIDs")

    def read(split):
        x, y = [], []
        with (data / (split + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                h = list(map(int, ast.literal_eval(r["history_item_id"])))
                t = int(r["item_id"])
                if not (0 < len(h) <= 10 and all(0 <= i < n for i in h + [t])):
                    raise ValueError("Invalid item or history length")
                if ["".join(idx[str(i)]) for i in h] != ast.literal_eval(
                    r["history_item_sid"]
                ) or "".join(idx[str(t)]) != r["item_sid"]:
                    raise ValueError("Item and SID do not match")
                x.append(h + [n] * (10 - len(h)))
                y.append(t)
        return torch.tensor(x, device="cuda"), torch.tensor(y, device="cuda")

    train_histories, train_targets = read("train")
    valid_histories, valid_targets = read("valid")
    if (len(train_histories), len(valid_histories)) != (36259, 4532):
        raise ValueError("Unexpected Industrial split")
    return train_histories, train_targets, valid_histories, valid_targets, idx


def evaluate(pred, targets):
    if (
        pred.ndim != 2
        or pred.size(0) != len(targets)
        or pred.size(1) < 10
        or (pred.sort().values.diff() == 0).any()
    ):
        raise ValueError("Expected distinct ranked items per sample")
    hit = pred.eq(targets[:, None]).double()
    discount = torch.arange(
        2, pred.size(1) + 2, device=pred.device, dtype=torch.double
    ).log2()
    return {
        f"{label}@{k}": a[:, :k].sum(1).mean().item()
        for k in (1, 3, 5, 10, 20)
        if k <= pred.size(1)
        for label, a in [("HR", hit), ("NDCG", hit / discount)]
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["sasrec", "tiger"])
    parser.add_argument("--data", type=Path, default=Path("data/with-sid"))
    parser.add_argument("--index", type=Path, default=Path("data/sid/index.json"))
    parser.add_argument("--source", type=Path, default=Path("vendor/MiniOneRec"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument(
        "--verify", type=Path, help="Replay a trusted local best.pt without training"
    )
    parser.add_argument(
        "--check-index",
        action="store_true",
        help="Require the original Industrial SID mapping",
    )
    args = parser.parse_args()
    train_histories, train_targets, valid_histories, valid_targets, idx = load_data(
        args.data, args.index, args.check_index
    )
    num_items = len(idx)
    dev = "cuda"
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if args.model == "sasrec":
        import random
        import numpy as np
        from torch import nn

        src = args.source

        # Load only the pinned model definitions, without running upstream training.
        def checked(file, expected):
            raw = (src / file).read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"Unexpected upstream file: {file}")
            return raw.decode()

        scope = {"nn": nn, "torch": torch}
        exec(
            checked(
                "SASRecModules_ori.py",
                "76ef521d9ad16dcf87f85f89604749103db6f087754a3210505bc22180a11bb3",
            ),
            scope,
        )
        s = checked(
            "sasrec.py",
            "546d228fc0990a3ef305a67eda229eb97ce2a011681b5ab926a34c0052e3e11a",
        )
        node = next(
            n
            for n in ast.parse(s).body
            if isinstance(n, ast.ClassDef) and n.name == "SASRec"
        )
        exec(compile(ast.Module([node], type_ignores=[]), "sasrec.py", "exec"), scope)
        SASRec = scope["SASRec"]
        p = out / "mini-sasrec"

        assert train_histories.size(1) == valid_histories.size(1) == 10
        train_lengths = (train_histories != num_items).sum(1)

        @torch.no_grad()
        def predict(model):
            model.eval()
            scores = torch.cat(
                [
                    model.forward_eval(x, (x != num_items).sum(1))
                    for x in valid_histories.split(256)
                ]
            )
            assert scores.shape == (4532, 3686) and torch.isfinite(scores).all()
            pred = scores.argsort(dim=1).flip(1)[:, :20]
            return pred.cpu(), evaluate(pred, valid_targets)

        def trial(lr, wd):
            torch.manual_seed(1)
            np.random.seed(1)
            random.seed(1)
            model = SASRec(32, num_items, 10, 0.3, dev).to(dev)
            opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
            best = -1
            for epoch in range(1, 501):
                model.train()
                for i in torch.randperm(len(train_histories), device=dev).split(1024):
                    y = train_targets[i]
                    neg = torch.randint(num_items - 1, y.shape, device=dev)
                    neg = neg + (neg >= y)
                    opt.zero_grad(set_to_none=True)
                    scores = model(train_histories[i], train_lengths[i]).gather(
                        1, torch.stack((y, neg), 1)
                    )
                    loss = nn.functional.binary_cross_entropy_with_logits(
                        scores, torch.tensor([1.0, 0.0], device=dev).expand_as(scores)
                    )
                    loss.backward()
                    opt.step()
                pred, metrics = predict(model)
                row = dict(lr=lr, wd=wd, epoch=epoch, **metrics)
                with (p / "history.jsonl").open("a") as f:
                    print(json.dumps(row), file=f)
                if metrics["NDCG@20"] > best:
                    best = metrics["NDCG@20"]
                    result = row
                    state = {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    }
                    saved = pred
                elif epoch - result["epoch"] > 20:
                    break
            print(result, "end", epoch, flush=True)
            return dict(metrics=result, state=state, predictions=saved, seed=1)

        if not args.verify:
            p.mkdir(exist_ok=False)
            best = -1
            for lr in (0.001, 0.01, 0.0001):
                for wd in (1e-5, 1e-2, 1e-3, 1e-4, 1e-6):
                    run = trial(lr, wd)
                    score = run["metrics"]["NDCG@20"]
                    if score > best:
                        best = score
                        torch.save(run, p / "temp.pt")
                        (p / "temp.pt").replace(p / "best.pt")
        checkpoint = args.verify or p / "best.pt"
        model = SASRec(32, num_items, 10, 0.3, dev).to(dev)

        def replay():
            return predict(model)
    else:
        import time
        from collections import defaultdict
        from transformers import T5Config, T5ForConditionalGeneration
        from transformers.modeling_outputs import BaseModelOutput
        from torch import nn

        tokens = sorted({token for sid in idx.values() for token in sid})
        ids = {token: i + 1 for i, token in enumerate(tokens)}
        codes = torch.tensor(
            [[ids[t] for t in idx[str(i)]] for i in range(num_items)] + [[0] * 3],
            device=dev,
        )
        vocab = len(tokens) + 2
        eos = vocab - 1
        cat = defaultdict(list)
        for i in range(num_items):
            cat[tuple(codes[i].tolist())].append(i)

        class Tiger(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = T5ForConditionalGeneration(
                    T5Config(
                        vocab_size=vocab,
                        d_model=128,
                        d_ff=512,
                        d_kv=32,
                        num_heads=4,
                        num_layers=4,
                        num_decoder_layers=4,
                        dropout_rate=0.1,
                        pad_token_id=0,
                        decoder_start_token_id=0,
                        eos_token_id=eos,
                        use_cache=False,
                    )
                )
                self.tables = []
                for depth in range(3):
                    prefixes = sorted({k[:depth] for k in cat})
                    children = sorted({k[: depth + 1] for k in cat})
                    ids = {k: i for i, k in enumerate(children)}
                    parent = {k: i for i, k in enumerate(prefixes)}
                    table = torch.full((len(parent), vocab), -1, dtype=torch.long)
                    for k, i in ids.items():
                        table[parent[k[:-1]], k[-1]] = i
                    self.tables.append(table.to(dev))
                self.keys = children

            def inputs(self, x):
                z = codes[x].flatten(1)
                return z, z.ne(0).long()

            def loss(self, x, y):
                z, m = self.inputs(x)
                labels = torch.cat([codes[y], torch.full_like(y[:, None], eos)], 1)
                return self.net(input_ids=z, attention_mask=m, labels=labels).loss

            def rank(self, x):
                z, m = self.inputs(x)
                enc = self.net.encoder(input_ids=z, attention_mask=m).last_hidden_state
                b = len(x)
                seq = torch.zeros((b, 1, 1), dtype=torch.long, device=dev)
                nodes = seq[:, :, 0]
                score = nodes.float()
                for depth in range(4):
                    n = seq.size(1)
                    logits = self.net(
                        encoder_outputs=BaseModelOutput(
                            last_hidden_state=enc.repeat_interleave(n, 0)
                        ),
                        attention_mask=m.repeat_interleave(n, 0),
                        decoder_input_ids=seq.flatten(0, 1),
                    ).logits[:, -1]
                    s = score.unsqueeze(-1) + logits.log_softmax(-1).reshape(
                        b, n, vocab
                    )
                    if depth == 3:
                        order = s[:, :, eos].argsort(descending=True, stable=True)
                        result = nodes.gather(1, order).tolist()
                        break
                    table = self.tables[depth][nodes]
                    score, flat = (
                        s.masked_fill(table < 0, -torch.inf).flatten(1).topk(50)
                    )
                    assert score.isfinite().all()
                    nodes = table.flatten(1).gather(1, flat)
                    seq = torch.cat(
                        [
                            seq.gather(
                                1,
                                (flat // vocab)
                                .unsqueeze(-1)
                                .expand(-1, -1, seq.size(2)),
                            ),
                            flat.unsqueeze(-1) % vocab,
                        ],
                        2,
                    )
                return torch.tensor(
                    [
                        [i for j in row for i in cat[self.keys[j]]][:10]
                        for row in result
                    ],
                    device=dev,
                )

        def fit(name, model, bs, epochs, interval, patience, lr, seed=42):
            path = out / name
            path.mkdir(exist_ok=False)
            model = model.to(dev)
            opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)
            start = time.time()
            best = -1
            stale = 0
            for epoch in range(1, epochs + 1):
                model.train()
                total = 0
                for i in torch.randperm(len(train_histories), device=dev).split(bs):
                    opt.zero_grad(set_to_none=True)
                    loss = model.loss(train_histories[i], train_targets[i])
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        model.parameters(), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
                    total = total + loss.detach() * len(i)
                if epoch % interval and epoch != 1:
                    continue
                model.eval()
                with torch.no_grad():
                    pred = torch.cat([model.rank(x) for x in valid_histories.split(64)])
                    scores = evaluate(pred, valid_targets)
                record = dict(
                    epoch=epoch,
                    loss=float(total / len(train_histories)),
                    **scores,
                    seconds=round(time.time() - start, 1),
                )
                print(name, record)
                with (path / "history.jsonl").open("a") as f:
                    print(json.dumps(record), file=f)
                if scores["NDCG@10"] > best:
                    best = scores["NDCG@10"]
                    stale = 0
                    torch.save(
                        dict(
                            state=model.state_dict(),
                            metrics=record,
                            predictions=pred.cpu(),
                            seed=seed,
                            lr=lr,
                            batch=bs,
                        ),
                        path / "tmp.pt",
                    )
                    (path / "tmp.pt").replace(path / "best.pt")
                    (path / "best.json").write_text(json.dumps(record, indent=2))
                else:
                    stale += 1
                if stale >= patience:
                    break
            print("DONE", name, best)

        torch.manual_seed(42)
        model = Tiger()
        if not args.verify:
            fit("tiger-seed42", model, 256, 100, 5, 5, 0.001)
        checkpoint = args.verify or out / "tiger-seed42" / "best.pt"
        model = model.to(dev)

        @torch.no_grad()
        def replay():
            pred = torch.cat([model.rank(x) for x in valid_histories.split(64)])
            return pred.cpu(), evaluate(pred, valid_targets)

    run = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(run["state"])
    model.eval()
    pred, metrics = replay()
    if not torch.equal(pred, run["predictions"]) or any(
        abs(run["metrics"][k] - v) > 1e-10
        for k, v in metrics.items()
        if k in run["metrics"]
    ):
        raise ValueError("Checkpoint replay mismatch")
    print(json.dumps(metrics, indent=2))
    if not args.verify:
        checkpoint.with_name("best.json").write_text(
            json.dumps(run["metrics"], indent=2)
        )
