import tempfile
import unittest
from pathlib import Path

import torch
from preprocessing.identity import fingerprint, load_index
from encoding.embed import field, item_text, pool
from encoding.export import write_index
from encoding.rqvae import Quantizer
from encoding.sinkhorn import balance, resolve
from encoding.train import fit


class EncodingTests(unittest.TestCase):
    def test_text(self):
        self.assertEqual(item_text(dict(title="A &amp; B", description="")), "A & B. .")
        self.assertEqual(field('<b>"Filament"</b>...'), "Filament.")
        self.assertEqual(field("x" * 1999), "")

    def test_mask(self):
        values = torch.tensor([[[2., 4.], [6., 8.], [9., 3.]]])
        result = pool(values, torch.tensor([[1, 1, 0]]))
        torch.testing.assert_close(result, torch.tensor([[4., 6.]]))

    def test_forward_and_gradient(self):
        q = Quantizer((2, 2), 2)
        q.encoder = torch.nn.Identity()
        for book in q.books:
            book.weight.data.copy_(torch.tensor([[0., 0.], [1., 1.]]))
        x = torch.tensor([[1.1, 1.2]], requires_grad=True)
        output, loss, codes, _ = q.quantize(x)
        self.assertEqual(codes.tolist(), [[1, 0, 0]])
        torch.testing.assert_close(output, torch.ones_like(x))
        output.sum().backward(retain_graph=True)
        torch.testing.assert_close(x.grad, torch.ones_like(x))
        self.assertIsNone(q.books[0].weight.grad)
        loss.backward()
        self.assertGreater(q.books[0].weight.grad.abs().sum().item(), 0)

    def test_collision(self):
        cost = torch.tensor([[0.1, 0.9], [0.4, 0.6]])
        weights = balance(cost, epsilon=1)
        torch.testing.assert_close(weights.sum(0), torch.ones(2, dtype=torch.double))
        codes = torch.tensor([[1, 2, 0], [1, 2, 0]])
        self.assertEqual(resolve(codes, cost).tolist(), [[1, 2, 0], [1, 2, 1]])
        self.assertTrue(torch.equal(resolve(codes, torch.zeros_like(cost)), codes))

    def test_train_export(self):
        torch.manual_seed(2)
        x = torch.randn(16, 4)
        model = Quantizer((4, 3, 2), 3)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fit(x, model, 2, 1, root, {})
            model.load_state_dict(torch.load(root / "best.pt", weights_only=True)["model"])
            _, _, codes, costs = model.quantize(x)
            ids = [str(i) for i in range(len(x))]
            write_index(resolve(codes, costs), fingerprint(enumerate(ids)), root / "out")
            self.assertEqual(len(load_index(root / "out/index.json", ids)), len(x))
