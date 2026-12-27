"""A second, explicitly scored melody pass. No audio, score data, training or pretrained files here."""

from __future__ import annotations

import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from .vocabulary import PALETTE

# All pitch scores describe intervals above a sounding chord root. Tensions are lighter on strong attacks.
# lead axis comprises four voice-leading features, five harmonic features, and contextual memories.
PITCH = (
    "turn",
    "register",
    "distance",
    "leap",
    "stable",
    "diatonic",
    "home",
    "landing",
    "cadence",
    "source",
    "repeated",
    "ostinato",
    "opening",
    "reply",
    "reprise",
    "landing_step",
    "echo",
    "ending",
)
RHYTHM = (
    "space",
    "pickup",
    "answer",
    "held",
    "echo",
    "fall",
    "pickup_cost",
    "bounce",
    "gap",
    "lilt",
    "delay",
    "lift",
    "third",
    "tie",
    "end",
    "new",
)
MOTION = ("off", "long", "peak", "fall", "pulse", "density", "inner", "cadence", "breath", "slope")
ROLES = ("bass", "shell", "upper", "color", "line")
CORE_ID = "6fd04c3b678304a9a987f3a7a90ce66e0c5db4685a9314040f18ef7a0297c2eb"
MAIN = 10_018_392


def tonal():
    stable, passing = [], []
    for guide, colors, allowed in PALETTE:

        def score(i):
            if i in guide:
                return 1.26
            if i == 0:
                return 0.92
            if i == 7 and i in allowed:
                return 1.03
            if i in colors:
                return 0.84
            return 0.26 if i in allowed else -1.64

        stable.append([score(i) for i in range(12)])
        passing.append([0.58 if i in allowed else -0.83 for i in range(12)])
    return stable, passing


def basis(width):
    i = torch.arange(width, dtype=torch.float64)
    matrix = torch.cos(torch.pi * i[:, None] * (i[None, :] + 0.5) / width) * (2 / width) ** 0.5
    matrix[0] *= 2**-0.5
    return matrix.float()


class Refrain(nn.Module):
    """A small attention head plus articulation, key, meter and rhythm projections for the optional performance pass."""

    def __init__(self, core_id=CORE_ID):
        super().__init__()
        self.core_id = core_id

        def parameter(x):
            return nn.Parameter(torch.as_tensor(x, dtype=torch.float32), requires_grad=False)

        stable, passing = tonal()
        self.stable = parameter(stable)
        self.passing = parameter(passing)
        self.pitch = parameter(
            [
                1.36,
                0.78,
                0.32,
                2.10,
                2.20,
                1.31,
                0.71,
                1.8,
                3.5,
                0.20,
                -2.45,
                -1.27,
                1.14,
                1.55,
                10.9,
                0.72,
                2.72,
                2.32,
            ]
        )
        self.rhythm = parameter(
            [0.86, 1.14, 1.38, 1.68, 2.38, 1.92, -1.6, 0.88, 1.28, 0.57, 1.29, 1.33, 0.69, 1.12, 1.1, 0.9]
        )
        # At each attack, attend to an earlier cell using phase, height, duration and accent.
        # Six orthogonal phase codes plus two continuous descriptors. No 6-note melody is stored.
        rot = basis(8)
        self.query = parameter(rot @ torch.diag(torch.tensor([5.2] * 6 + [0.85, 0.8])))
        self.key = parameter(rot @ torch.diag(torch.tensor([4.6] * 6 + [1.1, 1.4])))
        # Values carry the original pitch distribution, dynamic shape and length. Use class probabilities
        # in the physical piano domain, not a fixed pitch lookup over bars.
        self.memory_value = parameter([1.0, 0.28, 0.12])
        self.memory_width = parameter([0.42, 0.94, 1.42])
        # Backbone-independent arc. Sampled center, energy and direction give a new six-attack idea.
        # Columns weight slope, arch, peak location, local step and contrary motion.
        self.contour = parameter(
            [
                [0.86, 0.49, 0.22, 0.33, -0.20],
                [0.44, 0.69, 0.20, 0.18, -0.52],
                [0.62, 0.81, 0.25, 0.23, -0.35],
                [0.27, 0.42, 0.14, 0.19, -0.30],
            ]
        )
        self.expression = parameter(
            [
                [-3, 1, 3, -1, 6, -1, -3, -2, 1, 1],
                [2, 1, 0, -1, 1, -4, -2, -1, -2, 1],
                [1, 1, 0, -1, 0, -4, -3, -1, -2, 1],
                [1, -1, 0, -1, 0, -5, -4, -2, -1, 1],
                [3, 4, 4, -3, 2, -1, -1, -2, -2, 2],
            ]
        )
        self.offset = parameter(
            [
                [-3, -2, 0, 1, -1, -1, 1, 3, -2, 1],
                [-8, 2, -1, 4, 1, -2, 4, 6, 3, 1],
                [-7, 1, -1, 3, 1, -2, 5, 5, 4, 2],
                [-6, 1, -1, 3, 2, -2, 6, 5, 4, 3],
                [-5, 4, -2, 6, 0, -3, 0, 5, 3, -1],
            ]
        )
        # group: [intercept, middle of piece, second half of middle, amount, short bar]
        # Choice 0 holds the response, 1 and 2 redistribute attacks into two different pulse counts.
        self.pulse = parameter(
            [[2.6, 0.5, 0.25, 0.24, 0.2], [-5.4, 1.55, -0.65, 1.32, 0.22], [-5.9, 1.90, 0.78, 1.12, -0.35]]
        )
        self.pocket = parameter([0.91, 0.86, 0.93, 0.51, 0.98, 0.36])
        self.recall = parameter([1.18, 2.45, 0.22, 0.9, 1.6, 1.20])

    def fingerprint(self):
        h = hashlib.sha256(self.core_id.encode())
        for name, x in self.state_dict().items():
            h.update(name.encode())
            h.update(x.contiguous().numpy().tobytes())
        return h.hexdigest()

    def count(self):
        return sum(v.numel() for v in self.parameters())

    def attention(self, index, history, keys, shift, mode, phase, level):
        if not history:
            return torch.zeros_like(keys), 0.0, 0.0, []
        num = len(history)
        src = torch.tensor([[t["phase"], t["level"]] for t in history])
        context = torch.cat((torch.eye(6)[:num], src), 1)
        q = torch.cat((torch.eye(6)[index % 6], torch.tensor([phase, level])))
        attention = torch.softmax(F.linear(context, self.key) @ F.linear(q, self.query) / 8**0.5, 0)
        notes = torch.tensor([t["pitch"] for t in history]) + shift
        scores = torch.exp(-0.5 * ((keys[None, :] - notes[:, None]) / self.memory_width[mode]) ** 2)
        probabilities = attention @ scores
        dyn, length = attention @ torch.tensor([[t["accent"], t["length"]] for t in history])
        return (
            self.memory_value[0] * probabilities,
            float(self.memory_value[1] * dyn),
            float(self.memory_value[2] * length),
            attention.tolist(),
        )

    def forward(self, features):
        if features.shape[1] != len(PITCH):
            raise ValueError("pitch feature count")
        return torch.mv(features, self.pitch)


@torch.no_grad()
def crossing(head):
    # The band and the melodic grammar stay frozen. Only these named pulse and pocket parameters move.
    head.pulse[1].copy_(torch.tensor([-5.4, 6.8, -4.2, 5.5, 0.30]))
    head.pulse[2].copy_(torch.tensor([-5.9, 4.7, 3.85, 4.80, -0.58]))
    head.pocket.copy_(torch.tensor([0.63, 0.72, 0.79, 0.90, 0.94, 0.17]))
