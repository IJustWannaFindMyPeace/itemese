"""Offline tests with synthetic catalog entries and a tiny random Qwen2."""
import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

from preprocessing.identity import catalog_digest, fingerprint
from training.sft.samples import encode, tasks
from training.sft.train import run


class MixedSFT(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data = Path(folder.name)
        self.index = self.data / "index.json"
        self.mapping = {str(i): ["<a_0>", "<b_0>", f"<c_{min(i, 1)}>"] for i in range(3)}
        self.index.write_text(json.dumps(self.mapping), encoding="utf-8")
        self.index.with_suffix(".meta.json").write_text(json.dumps({
            "catalog": fingerprint(enumerate("ABC")),
            "sha256": hashlib.sha256(self.index.read_bytes()).hexdigest(),
        }), encoding="utf-8")
        (self.data / "items.csv").write_text(
            "item_id,asin,title\n0,A,red\n1,B,red\n2,C,blue\n", encoding="utf-8")
        self.first, self.last = ("".join(self.mapping[i]) for i in ("0", "1"))
        for split in ("train", "valid"):
            with (self.data / f"{split}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["history_item_id", "history_item_sid", "item_id", "item_sid"])
                writer.writerow(["[0]", repr([self.first]), 1, self.last])

    def test_tasks(self):
        _, groups, valid = tasks(self.data, self.index)
        self.assertEqual([len(rows) for rows in groups.values()], [1, 2, 2, 1])
        self.assertEqual(valid, groups["next_sid"])
        self.assertEqual(valid[0][2], self.last)
        self.assertEqual(groups["title_to_sid"][0][2], self.last)
        self.assertEqual(groups["next_title"][0][2], "blue")

    def test_wrong_target(self):
        path = self.data / "valid.csv"
        path.write_text(path.read_text().replace(self.last, self.first))
        with self.assertRaisesRegex(ValueError, "inconsistent SID"):
            tasks(self.data, self.index)

    def test_train_and_reload(self):
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import (AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast,
                                  Qwen2Config, Qwen2ForCausalLM)
        from modeling.sid_tokens import register

        backend = Tokenizer(models.WordLevel({"?": 0, "end": 1, "\n": 2}, unk_token="?"))
        backend.pre_tokenizer = pre_tokenizers.Split("\n", behavior="isolated")
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="?", eos_token="end")
        config = Qwen2Config(vocab_size=3, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                             tie_word_embeddings=True, eos_token_id=1, bos_token_id=None)
        model = Qwen2ForCausalLM(config)
        register(model, tok, self.mapping)
        _, _, valid = tasks(self.data, self.index)
        row = encode(tok, valid[0])
        targets = tok.convert_tokens_to_ids(self.mapping["1"]) + [2, 1]
        self.assertEqual(row["labels"][-5:], targets)
        self.assertTrue(all(x == -100 for x in row["labels"][:-5]))
        start, out = self.data / "start", self.data / "training"
        model.save_pretrained(start)
        tok.save_pretrained(start)
        state = run(self.data, self.index, start, out, cpu=True, epochs=1,
                    micro_batch=2, accumulation=1, warmup=0, interval=1)
        self.assertEqual(state.global_step, 3)
        self.assertTrue(math.isfinite(state.best_metric))
        self.assertEqual(state.best_metric, min(x["eval_loss"] for x in state.log_history
                                                if "eval_loss" in x))
        saved = AutoModelForCausalLM.from_pretrained(out / "best")
        self.assertEqual(saved.config.itemese_catalog_sha256, catalog_digest(self.data, self.mapping))
        selected = AutoModelForCausalLM.from_pretrained(state.best_model_checkpoint)
        self.assertFalse(torch.equal(saved.model.embed_tokens.weight, model.model.embed_tokens.weight))
        for a, b in zip(saved.parameters(), selected.parameters()):
            torch.testing.assert_close(a, b)
        restored = AutoTokenizer.from_pretrained(out / "best")
        self.assertEqual(encode(restored, valid[0]), row)
