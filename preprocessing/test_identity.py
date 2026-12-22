import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from identity import fingerprint, load_index, validate


class IndexTests(unittest.TestCase):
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
            with self.assertRaises(ValueError):
                load_index(path, ids)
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
