"""One causal Transformer. Plain Torch tensor operations and an incremental KV cache.

The builder of the initial weights is deliberately not imported here.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .format import DEPTH, HD, HEADS, HIDDEN, R_HEADS, C, D, V

OUTPUTS = 40 + 144 + 5 * 88
ROOT = Path(__file__).resolve().parents[1]


class Prefix:
    def __init__(self, device, limit):
        self.k = torch.empty(DEPTH, HEADS, limit, HD, device=device)
        self.v = torch.empty_like(self.k)
        self.n = 0

    @property
    def capacity(self):
        return self.k.shape[2]


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D + C, 3 * D, bias=False)
        self.relative = nn.Linear(len(R_HEADS), HEADS, bias=False)
        self.mix = nn.Linear(D, D, bias=False)
        self.up = nn.Linear(D + C, HIDDEN)
        self.down = nn.Linear(HIDDEN, D, bias=False)

    def forward(self, x, c, rel, prefix, j, tap):
        z = torch.cat((x, c))
        q, k, v = self.qkv(z).reshape(3, HEADS, HD).unbind(0)
        t = prefix.n
        prefix.k[j, :, t].copy_(k)
        prefix.v[j, :, t].copy_(v)
        keys = prefix.k[j, :, : t + 1]
        logits = torch.bmm(keys, q.unsqueeze(-1)).squeeze(-1) * (HD**-0.5) + self.relative(rel).T
        # A single zero-key/value gives the heads an abstention probability.
        probabilities = F.pad(logits, (0, 1)).softmax(-1)
        value = torch.bmm(probabilities[:, :-1].unsqueeze(1), prefix.v[j, :, : t + 1]).reshape(D)
        r = x + self.mix(value)
        h = F.relu(self.up(torch.cat((r, c))))
        y = r + self.down(h)
        if tap is not None:
            tap(j, t, x, probabilities, r, h, y)
        return y


class Blue(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(V, D)
        self.blocks = nn.ModuleList(Layer() for _ in range(DEPTH))
        self.readout = nn.Linear(D, OUTPUTS)

    @property
    def device(self):
        return self.readout.weight.device

    def cache(self, limit=2500):
        return Prefix(self.device, limit)

    @torch.inference_mode()
    def forward(self, tokens, context, relations, prefix, tap=None):
        if prefix.n >= prefix.capacity:
            raise RuntimeError("Prefix budget exhausted before sampled EOS")
        if context.shape != (C,) or relations.shape != (prefix.n + 1, len(R_HEADS)):
            raise ValueError("prefix features")
        x = self.embedding(tokens).sum(dim=0)
        for j, block in enumerate(self.blocks):
            x = block(x, context, relations, prefix, j, tap)
        prefix.n += 1
        return self.readout(x)

    def fingerprint(self):
        h = hashlib.sha256()
        for name, x in self.state_dict().items():
            h.update(name.encode())
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def count(self):
        return sum(p.numel() for p in self.parameters())
