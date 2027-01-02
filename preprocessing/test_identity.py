import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from identity import catalog_digest, check_checkpoint, fingerprint, load_index, validate


class IndexTests(unittest.TestCase):
    def test_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            items = root / "items.csv"
            items.write_text("item_id,asin\n0,A\n1,B\n")
            mapping = {str(i): ["<a_0>", "<b_0>", f"<c_{i}>"] for i in range(2)}
            digest = catalog_digest(root, mapping)
            config = root / "config.json"
            config.write_text("{}")
            check_checkpoint(root, digest, initial=True)
            with self.assertRaisesRegex(ValueError, "lacks itemese_catalog_sha256"):
                check_checkpoint(root, digest)
            config.write_text(json.dumps({"itemese_catalog_sha256": digest}))
            check_checkpoint(root, catalog_digest(root, dict(reversed(mapping.items()))))
            swapped = {"0": mapping["1"], "1": mapping["0"]}
            for initial in (False, True):
                with self.assertRaisesRegex(ValueError, "Checkpoint SID mapping"):
                    check_checkpoint(root, catalog_digest(root, swapped), initial=initial)
            items.write_text("item_id,asin\n0,B\n1,A\n")
            with self.assertRaisesRegex(ValueError, "item order"):
                check_checkpoint(root, catalog_digest(root, mapping))

    def test_bad_structure(self):
        for row in (["<a_0>"], ["<b_1>", "<a_0>", "<c_0>"],
                    ["<a_256>", "<b_1>", "<c_0>"]):
            with self.assertRaises(ValueError):
                validate({"0": row}, 1)

    def test_order_and_checksum(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "index.json"
            index = {str(i): ["<a_1>", "<b_2>", f"<c_{i}>"] for i in range(2)}
            path.write_bytes(json.dumps(index).encode())
            ids = ["X", "Y"]
            with self.assertRaisesRegex(ValueError, "Missing index manifest") as error:
                load_index(path, ids)
            self.assertNotIn("--allow-unverified", str(error.exception))
            self.assertEqual(load_index(path, ids, True), index)
            meta = dict(catalog=fingerprint(enumerate(ids)),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            path.with_suffix(".meta.json").write_bytes(json.dumps(meta).encode())
            self.assertEqual(load_index(path, ids), index)
            with self.assertRaises(ValueError):
                load_index(path, ids[::-1], True)
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                load_index(path, ids)
