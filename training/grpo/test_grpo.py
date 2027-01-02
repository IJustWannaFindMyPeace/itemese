"""Offline reward, gradient and training checks with a synthetic Qwen2."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from modeling.sid_tokens import register
from preprocessing.identity import catalog_digest, fingerprint
from training.grpo.objective import advantages, objective, rewards, sync_reference
from training.grpo.samples import tasks
from training.grpo.train import train


class GroupTest(unittest.TestCase):
    def test_rules(self):
        for mode in ("acc", "ranking"):
            missed = rewards("ABCD", "E", mode)
            self.assertEqual(advantages(missed).tolist(), [0.] * 4)
        acc = rewards("ABCD", "C", "acc")
        self.assertEqual(acc.tolist(), [0., 0., 1., 0.])
        rank = rewards("ABCD", "C", "ranking")
        torch.testing.assert_close(rank, torch.tensor([-.3904, -.2463, 1., -.1681]),
                                   atol=.0001, rtol=0)
        torch.testing.assert_close(advantages(rank), torch.tensor([-.69, -.46, 1.48, -.34]),
                                   atol=.006, rtol=0)

    def test_gradient_and_kl(self):
        scores = rewards("ABCD", "C", "ranking")
        current = torch.full((4, 5), -2., requires_grad=True)
        reference = current.detach().clone().requires_grad_()
        loss, kl = objective(current, reference, scores)
        self.assertAlmostEqual(loss.item(), 0., places=6)
        self.assertEqual(kl.item(), 0.)
        loss.backward()
        expected = -advantages(scores)[:, None].expand_as(current) / 20
        torch.testing.assert_close(current.grad, expected)
        self.assertIsNone(reference.grad)
        current.grad = None
        loss, kl = objective(current, reference - 1, torch.zeros(4))
        self.assertGreater(kl.item(), 0.)
        loss.backward()
        self.assertTrue((current.grad > 0).all())

    def test_sync(self):
        new = torch.nn.Linear(2, 1)
        old = torch.nn.Linear(2, 1)
        expected = old.weight.detach() * .4 + new.weight.detach() * .6
        sync_reference(new, old)
        torch.testing.assert_close(old.weight, expected)

    def test_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            index = root / "index.json"
            mapping = {str(i): [f"<a_{i}>", "<b_0>", "<c_0>"] for i in range(2)}
            index.write_text(json.dumps(mapping))
            index.with_suffix(".meta.json").write_text(json.dumps({
                "catalog": fingerprint(enumerate("AB")),
                "sha256": hashlib.sha256(index.read_bytes()).hexdigest()}))
            (root / "items.csv").write_text(
                "item_id,asin,title,description\n0,A,red,['one']\n1,B,blue,['two']\n")
            first, last = ("".join(row) for row in mapping.values())
            with (root / "train.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["history_item_id", "history_item_sid", "history_item_title",
                                 "item_id", "item_sid"])
                for i, code in enumerate([first, last]):
                    writer.writerow(["[0]", repr([first]), "['red']", i, code])
            _, groups = tasks(root, index)
            self.assertEqual([len(g) for g in groups.values()], [2, 2, 2, 2])
            left, right = groups["history"]
            self.assertEqual(left[0], right[0])
            self.assertNotEqual(left[1], right[1])

            backend = Tokenizer(models.WordLevel({"?": 0, "end": 1, "\n": 2}, unk_token="?"))
            backend.pre_tokenizer = pre_tokenizers.Split("\n", behavior="isolated")
            tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="?", eos_token="end")
            config = Qwen2Config(vocab_size=3, hidden_size=16, intermediate_size=32,
                                 num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                 tie_word_embeddings=True, eos_token_id=1, bos_token_id=None)
            net = Qwen2ForCausalLM(config)
            register(net, tok, mapping)
            swapped = {"0": mapping["1"], "1": mapping["0"]}
            net.config.itemese_catalog_sha256 = catalog_digest(root, swapped)
            net.config.save_pretrained(root / "start")
            with self.assertRaisesRegex(ValueError, "Checkpoint SID mapping"):
                train(root, index, root / "start", root / "bad", cpu=True)
            self.assertFalse((root / "bad").exists())
            net.config.itemese_catalog_sha256 = catalog_digest(root, mapping)
            net.save_pretrained(root / "start")
            tok.save_pretrained(root / "start")
            for mode in ("acc", "ranking"):
                out = root / mode
                steps = train(root, index, root / "start", out, reward=mode, cpu=True,
                              epochs=1, group_size=2, accumulation=3, sync_steps=2)
                self.assertEqual(steps, 3)
                saved = AutoModelForCausalLM.from_pretrained(out / "final")
                self.assertEqual(saved.config.itemese_catalog_sha256, net.config.itemese_catalog_sha256)
                self.assertFalse(torch.equal(saved.model.embed_tokens.weight, net.model.embed_tokens.weight))
