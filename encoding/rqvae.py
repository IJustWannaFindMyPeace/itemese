"""Three-stage residual quantization for a single catalog."""
import torch
from torch import nn
from torch.nn import functional as F


def network(dims):
    layers = []
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        if i:
            layers.append(nn.ReLU())
        layers.append(nn.Linear(a, b))
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


def distances(x, table):
    return x.square().sum(1, keepdim=True) + table.square().sum(1) - 2 * (x @ table.T)


class Quantizer(nn.Module):
    def __init__(self, dims=(2560, 2048, 1024, 512, 256, 128, 64, 32), size=256):
        super().__init__()
        self.encoder = network(dims)
        self.books = nn.ModuleList(nn.Embedding(size, dims[-1]) for _ in range(3))
        self.decoder = network(dims[::-1])

    @torch.no_grad()
    def initialize(self, x):
        from sklearn.cluster import KMeans
        residual = self.encoder(x)
        for book in self.books:
            fit = KMeans(n_clusters=book.num_embeddings, max_iter=100, n_init=1)
            centers = fit.fit(residual.cpu().numpy()).cluster_centers_
            book.weight.copy_(torch.as_tensor(centers))
            code = distances(residual, book.weight).argmin(1)
            residual = residual - book(code)

    def quantize(self, x):
        r = self.encoder(x)
        total = torch.zeros_like(r)
        losses, codes = [], []
        for book in self.books:
            cost = distances(r, book.weight)
            idx = cost.argmin(1)
            e = book(idx)
            codes.append(idx)
            losses.append(F.mse_loss(e, r.detach()) + 0.25 * F.mse_loss(r, e.detach()))
            # The same straight-through output feeds both reconstruction and residual.
            q = r + (e - r).detach()
            total = total + q
            r = r - q
        return total, torch.stack(losses).mean(), torch.stack(codes, 1), cost

    def forward(self, x):
        z, penalty, _, _ = self.quantize(x)
        return F.mse_loss(self.decoder(z), x) + penalty
