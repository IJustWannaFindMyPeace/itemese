"""Offline integration test for constrained generation and item scoring."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from evaluation.ranking import evaluate
from inference.predict import Catalog, predict
from modeling.sid_tokens import register
from preprocessing.identity import catalog_digest, fingerprint


class PredictionTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.mapping = {str(i): [f"<a_{i % 10}>", "<b_0>", f"<c_{i // 10}>"]
                        for i in range(20)}
        backend = Tokenizer(models.WordLevel({"?": 0, "end": 1, "\n": 2}, unk_token="?"))
        backend.pre_tokenizer = pre_tokenizers.Split("\n", behavior="isolated")
        self.tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="?", eos_token="end")
        config = Qwen2Config(vocab_size=3, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                             tie_word_embeddings=True, eos_token_id=1, bos_token_id=None)
        self.model = Qwen2ForCausalLM(config)
        register(self.model, self.tok, self.mapping)

    def test_mask_keeps_full_vocab_scores(self):
        catalog = Catalog(self.tok, self.mapping)
        a, b, c = self.tok.convert_tokens_to_ids(self.mapping["0"])
        scores = torch.arange(len(self.tok), dtype=torch.float32).unsqueeze(0)
        result = catalog.processor(1)(torch.tensor([[0, a, b]]), scores)
        self.assertEqual(result.isfinite().sum().item(), 2)
        self.assertEqual(result[0, c], scores.log_softmax(-1)[0, c])
        self.assertTrue(torch.isneginf(result[0, a]))

    def test_same_history_different_labels(self):
        d = self.root
        self.tok.save_pretrained(d / "model")
        index = d / "index.json"
        index.write_text(json.dumps(self.mapping))
        (d / "index.meta.json").write_text(json.dumps({
            "catalog": fingerprint(enumerate(self.mapping)),
            "sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
        }))
        with (d / "items.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["item_id", "asin"])
            writer.writerows((i, i) for i in self.mapping)
        swapped = dict(self.mapping)
        swapped["0"], swapped["1"] = swapped["1"], swapped["0"]
        self.model.config.itemese_catalog_sha256 = catalog_digest(d, swapped)
        self.model.config.save_pretrained(d / "model")
        with self.assertRaisesRegex(ValueError, "Checkpoint SID mapping"):
            predict(d, index, d / "model", d / "bad.json", width=10, cpu=True)
        self.assertFalse((d / "bad.json").exists())
        self.model.config.itemese_catalog_sha256 = catalog_digest(d, self.mapping)
        self.model.save_pretrained(d / "model")
        codes = ["".join(row) for row in self.mapping.values()]
        targets = []
        for i, ids in enumerate([[1], [1], [2, 3]]):
            targets.append(dict(sample_id=f"valid-{i+1}", item_id=str(i), item_sid=codes[i],
                                history_item_id=str(ids), history_item_sid=str([codes[j] for j in ids])))
        with (d / "valid.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(targets[0]))
            writer.writeheader()
            writer.writerows(targets)
        out = d / "predictions.json"
        predict(d, index, d / "model", out, batch_size=2, width=10, cpu=True)
        rows = json.loads(out.read_bytes())
        self.assertEqual(rows[0]["predict"], rows[1]["predict"])
        self.assertNotEqual(rows[0]["output"], rows[1]["output"])
        result = evaluate(self.mapping, targets, rows, width=10)
        self.assertEqual(result["item"], result["sid"])
        with self.assertRaises(FileExistsError):
            predict(d, index, d / "model", out, cpu=True)
