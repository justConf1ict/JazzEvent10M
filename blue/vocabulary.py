"""Construct the symbolic embedding and linear projection numerically, without examples."""

from __future__ import annotations

import numpy as np

from .format import (
    ACT,
    AX,
    HARM_OUT,
    REG_OUT,
    ROLE_OUT,
    ROLES,
    START,
    D,
    V,
)
from .network import OUTPUTS

# Chord qualities are relative intervals. The first two intervals are guide voices.
PALETTE = (
    ((4, 11), (2, 9, 7), (0, 2, 4, 6, 7, 9, 11)),
    ((4, 9), (2, 7, 11), (0, 2, 4, 7, 9, 11)),
    ((3, 10), (2, 7, 5), (0, 2, 3, 5, 7, 9, 10)),
    ((3, 9), (2, 7, 11), (0, 2, 3, 5, 7, 9, 11)),
    ((3, 10), (5, 2, 7), (0, 2, 3, 5, 7, 9, 10)),
    ((4, 10), (9, 2, 7), (0, 2, 4, 5, 7, 9, 10)),
    ((4, 10), (1, 8, 7), (0, 1, 4, 5, 7, 8, 10)),
    ((4, 10), (3, 8, 6), (0, 1, 3, 4, 6, 8, 10)),
    ((3, 10), (6, 5, 1), (0, 1, 3, 5, 6, 8, 10)),
    ((3, 9), (6, 2, 11), (0, 2, 3, 5, 6, 8, 9, 11)),
    ((5, 10), (2, 9, 7), (0, 2, 5, 7, 9, 10)),
    ((4, 11), (6, 2, 9), (0, 2, 4, 6, 7, 9, 11)),
)
DOM = (5, 6, 7, 10)
MAJ = (0, 1, 11)
MINOR = (2, 3, 4)
MEAN = (39, 53, 59, 64, 71)
WIDTH = (4.65, 4.3, 4.5, 4.4, 4.2)
BASE_VEL = (57, 47, 45, 40, 70)
BASE_DUR = (0.98, 0.68, 0.69, 0.58, 0.68)
BASE_DELAY = (-4, 2, 12, 17, 8)
SCALE = np.array([5.0] * 11 + [3.0] * 9 + [1.0] * 20 + [3.0] * 60 + [1.0] * 10 + [1.0, 1.0] + [3.0] * 144)
assert SCALE.shape == (D,)


def harmonic_prior(minor, prev):
    """Key membership and resolution preferences. No chord changes are prescribed."""
    tonal = (
        {
            0: (0, 1, 11),
            2: (2, 4),
            4: (2, 4),
            5: (0, 11),
            7: (5, 10, 6),
            9: (2, 4),
            11: (8,),
            10: (5,),
            1: (11, 5),
            3: (0,),
        },
        {
            0: (2, 3, 4),
            2: (8,),
            3: (0, 1),
            5: (2, 4),
            7: (6, 7, 5),
            8: (0, 11),
            10: (5, 10),
            1: (11, 5),
            6: (5,),
        },
    )[minor]
    last, q0 = divmod(prev, 12)
    values = np.zeros(144)
    for k in range(144):
        r, q = divmod(k, 12)
        legal = tonal.get(r, ())
        home = r == 0 and q in (MINOR if minor else MAJ)
        v = -3.15
        if q in legal:
            v = 1.75 - 0.64 * legal.index(q)
        elif q in DOM:
            v = -0.25 - 0.34 * DOM.index(q)
        elif q in (9, 8):
            v = -2.0
        elif q == 2:
            v = -1.44
        elif q == 0:
            v = -1.86
        if home:
            v += 0.45
        if prev == 144:
            if home:
                v += 2.5
            if r in (2, 5):
                v += 0.8
            if q in (6, 7, 9):
                v -= 1.8
        else:
            d = (r - last) % 12
            if r == last:
                v -= 4.1
            if q0 in DOM:
                if d == 5:
                    v += 4.4 if q not in DOM else 3.3
                if d == 11:
                    v += 2.85 if q not in DOM else 2.0
                if q0 == 10 and d == 0 and q == 5:
                    v += 6.1
            elif q0 in (*MINOR, 8):
                if d == 5:
                    v += 3.9 if q in DOM else 1.7
                if d == 11 and q in DOM:
                    v += 1.5
                if d == 3 and q in MAJ:
                    v += 0.72
                if q0 == 8 and q in (6, 7) and d == 5:
                    v += 1.8
            elif q0 == 9:
                if d in (1, 11):
                    v += 3.4
            else:
                if d in (2, 5, 9):
                    v += 1.60
                if d == 9 and q in DOM:
                    v += 2.15
                if d == 4 and q in MINOR:
                    v += 1.25
                if d in (1, 3, 6, 8, 10) and q == 9:
                    v += 1.60
                if d == 2 and q == 5:
                    v += 1.1
            if last == 0 and d in (2, 5, 9):
                v += 0.58
            if last == 5 and r == 4 and q in MINOR:
                v += 2.25
            if q0 in (0, 11) and d == 8 and q in MAJ:
                v += 1.2
            if q in DOM and (r + 5) % 12 in tonal:
                v += 1.0
        values[k] = v
    return values


def chord_tones(root, quality):
    guides, extra, scale = PALETTE[quality]
    x = np.full((5, 12), -3.9)
    x[0, 0] = 7.7
    x[0, 7 if quality not in (7, 8, 9) else 6] = 2.35
    x[0, guides[0]] = 1.3
    x[0, guides[1]] = 1.0
    for pc in set((0,) + guides + extra):
        x[1, pc] = 1.3
        x[2, pc] = 1.45
        x[3, pc] = 1.2
    x[1, guides[0]] = 7.45
    x[1, guides[1]] = 6.2
    x[2, guides[1]] = 7.6
    x[2, guides[0]] = 5.85
    x[2, extra[0]] = 5.75
    x[3, list(extra)] = [7.55, 6.7, 5.4]
    x[3, 0] = 3.0
    x[4, :] = -1.92
    x[4, list(scale)] = 0.37
    x[4, 0] = 1.95
    x[4, list(extra)] = [1.83, 1.12, 1.6]
    x[4, list(guides)] = [2.43, 2.26]
    if quality not in (7, 8, 9):
        x[4, 7] = 1.96
    return np.roll(x, root, axis=1)


def embeddings():
    e = np.zeros((V, D))
    for minor in range(2):
        for prev in range(145):
            z = e[START["harmony"] + prev + 145 * minor]
            z[HARM_OUT:] = harmonic_prior(minor, prev)
            if prev < 144:
                r, q = divmod(prev, 12)
                z[ROLE_OUT:REG_OUT] = chord_tones(r, q).ravel()
                z[AX["tempo"]] = 0.035 if q in DOM else -0.02
                z[AX["expression"]] = 0.1 if q in DOM else -0.02
                z[AX["resolve"]] = 0.25 if q in DOM else -0.05
                z[AX["tritone"]] = 0.12 if q in (7, 11, 9) else -0.03
    for j, role in enumerate(ROLES):
        for p in range(89):
            z = e[START[role] + p]
            if p == 88:
                z[AX[role]] = 0.45
                z[AX["vel_" + role]] = -0.16
                continue
            key = p + 21
            z[REG_OUT + 2 * j] = max(-2, min(2, (key - MEAN[j]) / 6)) * (0.38, 0.36, 0.42, 0.28, 0.68)[j]
            z[REG_OUT + 2 * j + 1] = 0.03 + abs((key - MEAN[j]) / 96)
            if role == "line":
                # Relative pitch proximity and a weak bias toward singable movement.
                contour = [-2.28, 1.28, 1.72, 0.70, 0.62, 0.15, -0.5, 0.16, 0.52, 0.79, 1.67, 1.24]
                z[88:100] += np.roll(contour, key % 12)
                z[AX["vel_line"]] = 0.10 * (key - 68) / 11
            elif role == "bass":
                z[40:52] -= np.roll([0.92, 0.12, 0.04, 0, 0, 0, 0, 0, 0, 0, 0.1, 0.15], key % 12)
            else:
                z[40 + j * 12 + key % 12] += 0.39
                z[40 + j * 12 + (key - 1) % 12] += 0.18
                z[40 + j * 12 + (key + 1) % 12] += 0.22
    for j in range(26):
        z = e[START["interval"] + j]
        m = j - 12
        if j == 25:
            z[AX["line_precision"]] = 0.23
        else:
            amount = np.sign(m) * (0.31 if abs(m) < 4 else -0.51)
            z[AX["line_mu"]] += amount
            z[AX["dur_line"]] += 0.035 * (abs(m) - 2)
            z[AX["vel_line"]] += 0.017 * m
    for j, kind in enumerate((*ACT, "BOS")):
        z = e[START["previous"] + j]
        if kind == "BOS":
            z[AX["CHORD"]] = 4.0
        elif kind in ("shell", "upper", "color"):
            z[AX["color"]] = 0.36
            z[AX["line"]] = 0.32
        elif kind == "line":
            z[AX["WAIT"]] = 0.34
            z[AX["shell"]] = -0.22
        elif kind == "CHORD":
            z[AX["bass"]] = 1.1
            z[AX["TEMPO"]] = 1
        elif kind == "WAIT":
            z[AX["line"]] = 0.5
            z[AX["tempo"]] = 0.04
        else:
            z[AX["WAIT"]] = 0.08
            z[AX["EXPR"]] = 0.13
    for j in range(6):
        z = e[START["meter"] + j]
        z[AX["t_triplet1"]] = (0.45, 0, 0.21)[j % 3]
        z[AX["t_swing"]] = (-0.18, 0.08, 0.25)[j % 3]
        z[AX["vel_bass"]] = (0.05, 0.13, 0.08)[j % 3]
        z[AX["tempo"]] = -0.12 if j >= 3 else 0.04
        z[AX["line_mu"]] = -0.08 if j >= 3 else 0.03
    return e


def output():
    w = np.zeros((OUTPUTS, D))
    bias = np.zeros(OUTPUTS)
    w[:20, :20] = np.eye(20)
    # Plain physical units returned for all 20 continuous channels.
    base = [0, 91, 63, 0.55, 0.37, *BASE_VEL, *BASE_DUR, *BASE_DELAY]
    gain = [4, 16, 38, 0.11, 0.24, *([15] * 5), *([0.50] * 5), *([18] * 5)]
    w[20:40, 20:40] = np.diag(gain)
    bias[20:40] = base
    w[40:184, HARM_OUT:] = np.eye(144)
    for code in range(144):
        r, q = divmod(code, 12)
        w[40 + code, AX["resolve"]] = (
            1.0 if r == 0 and q in (*MINOR, *MAJ) else 0.55 if r == 7 and q in DOM else -0.24
        )
        w[40 + code, AX["tritone"]] = 1.0 if q in (6, 7, 9, 11) else -0.32
    for j, role in enumerate(ROLES):
        for n in range(88):
            row = 184 + 88 * j + n
            midi = n + 21
            delta = midi - MEAN[j]
            w[row, 40 + j * 12 + midi % 12] = 1.0
            w[row, REG_OUT + 2 * j] = 6 * delta / WIDTH[j] ** 2
            w[row, REG_OUT + 2 * j + 1] = -0.24 * (delta / WIDTH[j]) ** 2
            bias[row] = -0.5 * (delta / WIDTH[j]) ** 2
    return w, bias
