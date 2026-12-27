"""Deterministically compile musical rules and signed filter banks into a bare state_dict.

This module is never imported by the event decoder. There is no fitting stage.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from scipy.fft import dct

from .format import AX, CID, DEPTH, HD, HEADS, HIDDEN, R_HEADS, ROLES, TIME, C, D
from .gates import design
from .network import Blue
from .vocabulary import SCALE, embeddings, output


@lru_cache(maxsize=12)
def basis(n):
    return dct(np.eye(n), axis=0, norm="ortho")


def relweights(j):
    # Four real attention heads. Positive scores compete with the zero-value abstention.
    priors = [
        dict(
            any=-17,
            isline=10.3,
            phrase=3.5,
            theme=1.5,
            samepos=4.1,
            repeat=2.5,
            rootmatch=1.5,
            qualmatch=0.44,
            two=0.9,
            samepulse=0.5,
            together=-5.5,
            barloose=0.7,
            distance2=-0.38,
            onebar=0.9,
        ),
        dict(any=-8.3, isnote=6.1, together=6.5, recent=1.9, attack=0.2, rootmatch=0.6, distance=-2.8),
        dict(
            any=-15.0,
            waswait=9.5,
            phrase=4.2,
            theme=1.6,
            samepos=3.2,
            repeat=0.9,
            onebar=1.4,
            two=1.0,
            samepulse=2.1,
            distance2=-0.42,
            together=-8,
            rootmatch=0.29,
        ),
        dict(
            any=-3.5,
            isline=1.35,
            oneshot=1.18,
            isnote=1.2,
            recent=1.6,
            oneback=0.44,
            samediv=0.15,
            barloose=0.4,
            distance2=-1.42,
            distance=-0.72,
            longterm=0.3,
        ),
    ]
    return np.array(
        [
            [
                priors[h].get(k, 0) * (0.98 + 0.06 * np.cos(0.75 * j + h))
                + 0.042 * np.cos(0.77 * (j + 1) + 0.67 * i + 2.1 * h)
                for i, k in enumerate(R_HEADS)
            ]
            for h in range(HEADS)
        ]
    )


def attention(j):
    # Shape content-dependent similarity with complementary cosine bands for each layer.
    n = D + C
    amplitudes = np.r_[1 / SCALE, np.full(C, 0.91)]
    A = np.roll(basis(n), 41 * j + 23, axis=0)[:D]
    B = np.roll(basis(n), -29 * j - 17, axis=0)[:D]
    query = (A + 0.19 * B) * amplitudes * 0.88
    key = (A - 0.14 * B) * amplitudes * 0.82
    value = B * amplitudes * 0.37
    mix = np.roll(basis(D), 19 * j, axis=0) * SCALE[:, None] * 0.034
    for h in range(HEADS):
        off = HD * h

        def carry(jj, c_name, targets):
            r = off + jj
            value[r] *= 0.045
            value[r, D + CID[c_name]] += 1.0
            for name, gain in targets.items():
                mix[AX[name], r] += gain / DEPTH

        if h == 0:
            for pc in range(12):
                carry(
                    pc,
                    "pc" + str(pc),
                    {f"line_{pc}": 5.75, f"line_{(pc + 2) % 12}": 0.72, f"line_{(pc + 5) % 12}": 0.36},
                )
            carry(12, "lastregister", {"line_mu": 0.75})
            carry(13, "velocity_last", {"vel_line": 0.27})
            carry(14, "gap_last", {"dur_line": 0.16})
            carry(15, "lilt", {"offset_line": 0.12})
            carry(16, "lead0", {"line_mu": -0.065})
        elif h == 1:
            for pc in range(12):
                c = {f"{r}_{pc}": amt for r, amt in zip(ROLES, (-1.0, -4.5, -6.1, -7.0, -1.8), strict=True)}
                c[f"color_{(pc + 1) % 12}"] = -1.34
                c[f"upper_{(pc + 1) % 12}"] = -1.2
                carry(pc, "pc" + str(pc), c)
            carry(12, "role4", {"shell": -0.61, "upper": -0.37, "color": -0.96, "bass": -0.1})
            carry(13, "role1", {"upper": 1.24, "color": 0.45, "offset_color": 0.26})
            carry(14, "role0", {"shell": 0.83, "line": 0.35})
            carry(15, "velocity_last", {"vel_shell": 0.21, "vel_upper": 0.27, "vel_line": 0.25})
        elif h == 2:
            for a, t in enumerate(TIME):
                carry(a, "wait" + str(a), {"t_" + t: 1.79 if t not in ("skip", "space", "free") else 0.76})
            carry(10, "waitsize", {"dur_line": 0.19, "offset_line": -0.06, "free": 0.24})
            carry(11, "loud", {"expression": 0.21, "vel_line": 0.23})
            carry(12, "tempo_last", {"tempo": 0.145})
        else:
            carry(0, "tempo_last", {"tempo": 0.54})
            carry(
                1,
                "velocity_last",
                {"vel_line": 0.26, "vel_shell": 0.21, "vel_bass": 0.24, "expression": 0.16},
            )
            carry(2, "trend", {"line_mu": 0.19, "offset_line": 0.08})
            carry(3, "waitsize", {"dur_line": 0.18, "dur_bass": 0.27})
            carry(4, "rise", {"vel_upper": 0.08, "vel_shell": 0.05, "expression": 0.13})
            carry(5, "loud", {"expression": 0.16, "pedal": 0.09, "tempo": 0.13})
            carry(6, "pitchmove", {"t_beat": 0.41, "line_precision": 0.16})
            for pc in range(12):
                carry(7 + pc, "pc" + str(pc), {f"line_{pc}": -0.86, f"bass_{pc}": -0.48})
        # Query terms distinguish form, register and pulse in addition to relative features.
        for k, (ask, give, strength) in enumerate(
            [
                ("return", "isline", 1.0),
                ("gapline", "on", 1.0),
                ("climb", "loud", 0.31),
                ("fresh", "lastreg", 0.25),
            ]
        ):
            use = {"isline": "role4", "on": "inbeat", "lastreg": "lastregister"}.get(give, give)
            if k == 0 and h == 2:
                use = "last9"
            query[off + 48 + k, D + CID[ask]] += 3.7 * strength
            key[off + 48 + k, D + CID[use]] += 3.5
        # Orthogonal change of head coordinates preserves dot products and weighted mixing.
        z = basis(HD)
        sl = slice(off, off + HD)
        query[sl] = z @ query[sl]
        key[sl] = z @ key[sl]
        value[sl] = z @ value[sl]
        mix[:, sl] = mix[:, sl] @ z.T
    return np.concatenate((query, key, value)), relweights(j), mix


def feedforward(j, rules):
    # Each signed pair detects a positive or negative excursion in a mixed
    # direction of the residual and controls. The threshold is a real dead zone.
    n = D + C
    pairs = (HIDDEN - len(rules)) // 2
    assert 2 * pairs + len(rules) == HIDDEN and pairs > 0
    bands = np.roll(basis(n), j * 53, axis=0)[:pairs]
    direction = (np.arange(pairs) + 0.5) * np.pi / pairs
    weight = bands * np.r_[1 / SCALE, np.full(C, 0.87)]
    threshold = 0.024 + 0.23 * (0.5 + 0.5 * np.sin(direction * (3 + j) + 0.73 * j))
    gain = 0.018 + 0.042 * np.cos(direction * (2 + j) + 0.71 * j)
    response = bands[:, :D].T * gain * SCALE[:, None]
    # Mix nearby and fifth-related pitch classes, giving each register an independent response.
    for k in range(40, 100, 12):
        band = response[k : k + 12].copy()
        response[k : k + 12] += 0.24 * np.roll(band, 7, axis=0) - 0.15 * np.roll(band, 1, axis=0)
    up = np.concatenate((weight, -weight, np.stack([r[0] for r in rules])))
    bias = np.r_[-threshold, -threshold, [r[1] for r in rules]]
    down = np.concatenate((response, -response, np.stack([r[2] for r in rules]).T), axis=1)
    return up, bias, down


def buckets():
    # Distribute authored detectors across blocks, preserving the paired bank.
    rules = design()
    if len(rules) % 2:
        raise ValueError("Odd number of rule channels")
    split = [[] for _ in range(DEPTH)]
    for i in range(0, len(rules), 2):
        split[(i // 2) % DEPTH].extend(rules[i : i + 2])
    return split


def compile_model():
    with torch.device("meta"):
        model = Blue()
    R = basis(D)

    def tensor(a):
        return torch.tensor(np.ascontiguousarray(a, dtype=np.float32))

    def local(x):
        return np.concatenate((x[:, :D] @ R.T, x[:, D:]), axis=1)

    data = {"embedding.weight": tensor(embeddings() @ R.T)}
    for j, items in enumerate(buckets()):
        qkv, rel, mix = attention(j)
        up, bias, down = feedforward(j, items)
        pieces = {
            "qkv.weight": local(qkv),
            "relative.weight": rel,
            "mix.weight": R @ mix,
            "up.weight": local(up),
            "up.bias": bias,
            "down.weight": R @ down,
        }
        for key, a in pieces.items():
            data[f"blocks.{j}.{key}"] = tensor(a)
    w, b = output()
    data["readout.weight"] = tensor(w @ R.T)
    data["readout.bias"] = tensor(b)
    model.load_state_dict(data, strict=True, assign=True)
    model.requires_grad_(False)
    return model.eval()
