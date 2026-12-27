"""A small score of ReLU features, compiled into the ten FFNs.

Names such as done4 and lead7 are observation coordinates, never a preselected action.
The dictionary on the right is the response vector of an active neuron.
"""

from __future__ import annotations

import numpy as np

from .format import AX, CID, HARM_OUT, ROLES, STATE, C, D
from .vocabulary import DOM, MAJ, MINOR


def design():
    rules = []

    def add(x, y, b=0):
        a = np.zeros(D + C)
        for k, v in x.items():
            if k.startswith("@"):
                a[AX[k[1:]]] = v
            else:
                a[D + CID[k]] = v
        r = np.zeros(D)
        for k, v in y.items():
            r[k if isinstance(k, int) else AX[k]] += v
        if not r.any():
            return
        rules.append((a, b, r))

    def chord(cs):
        return {HARM_OUT + j: float(v) for j, v in enumerate(cs) if v}

    def profiles(values):
        # Transpose the finite set of input preferences into signed ReLU features.
        for field, targets in values.items():
            for feature, value in targets.items():
                add({feature: 1}, {field: value})
                if feature in (
                    "trend",
                    "speed",
                    "tempo_last",
                    "push",
                    "slope",
                    "gap_last",
                    "cycle",
                    "glide",
                    "lilt",
                    "swing",
                    "variation",
                    "loud",
                    "lastregister",
                    "velocity_last",
                ):
                    add({feature: -1}, {field: -value})

    def pair(a, b, y):
        add({a: 1, b: 1}, y, -1)

    profiles(
        {
            "CHORD": {
                "bias": -15.6,
                "empty": 48,
                "inbeat": 6.2,
                "down": 5.6,
                "halfbar": 3.05,
                "gapharm": 4.1,
                "old": 3.6,
                "stale": 6.6,
                "coda": -21,
                "settle": 0.55,
                "pickup": 0.65,
                "edge": 0.54,
                "unresolved": 1.55,
            },
            "TEMPO": {
                "bias": -6.0,
                "inbeat": 2.9,
                "gaptempo": 3.4,
                "tempoage": 1.9,
                "down": 1.5,
                "first": 20,
                "fresh": 0.75,
                "breathe": 0.95,
                "closure": -4.5,
                "moving": 0.28,
                "coda": 1.25,
            },
            "EXPR": {
                "bias": -6.2,
                "gapexpr": 4.2,
                "exprage": 2.6,
                "first": 18,
                "fresh": 0.95,
                "down": 1.5,
                "rise": 0.56,
                "closure": -5,
            },
            "PEDAL": {
                "bias": -6.7,
                "pedstyle": 2.6,
                "down": 0.85,
                "fresh": 2.8,
                "pedage": 1.25,
                "newbass": 0.8,
                "oldped": 3.9,
                "release": 2.0,
                "foot": 0.6,
                "hasshell": 1.05,
                "closure": -5,
            },
            "bass": {
                "bias": -7.6,
                "fresh": 5.6,
                "inbeat": 1.95,
                "down": 4.35,
                "gapbass": 1.25,
                "motion": 5.3,
                "halfbar": 1.17,
                "back": 0.43,
                "pickup": 1.0,
                "off": -1.3,
                "new": 0.55,
                "tired": 0.3,
            },
            "shell": {
                "bias": -4.45,
                "fresh": 2.85,
                "down": 0.82,
                "back": 1.23,
                "off": 1.12,
                "shellage": 1.55,
                "gapshell": 1.58,
                "newbass": 0.45,
                "lately": -0.48,
                "pickup": 0.7,
                "drive": 1.25,
                "space": -1.18,
                "phrase_end": -0.8,
                "gapline": 1.14,
                "short": -0.95,
                "inbeat": 0.42,
                "zero": -3.5,
            },
            "upper": {
                "bias": -6.45,
                "done5": 9.8,
                "fresh": 0.65,
                "newbass": 0.35,
                "space": -0.51,
                "edge": 0.62,
                "over": -1.0,
                "gapline": 0.49,
            },
            "color": {
                "bias": -6.55,
                "done5": 2.7,
                "done6": 2.7,
                "edge": 2.9,
                "over": -2.9,
                "gapline": 1.14,
                "lately": -0.65,
                "space": -1.0,
                "phrasestart": 0.7,
            },
            "line": {
                "bias": -0.83,
                "inbeat": 0.22,
                "off": 0.42,
                "down": 0.93,
                "drive": 2.82,
                "gapline": 1.9,
                "linegap": 1.72,
                "phrasestart": 0.64,
                "baropen": 0.22,
                "pickup": 0.23,
                "intro": -0.38,
                "fresh": 0.59,
                "space": -1.65,
                "run": -2.75,
                "over": -0.62,
                "short": -0.71,
                "phrase_end": -2.6,
                "breathe": -1.6,
                "back": -0.09,
                "climb": 0.69,
                "cadnear": -0.83,
                "zero": -3.2,
            },
            "WAIT": {
                "bias": 0.34,
                "stack": 1.62,
                "done8": 0.55,
                "over": 0.72,
                "phrase_end": 0.35,
                "first": -0.2,
            },
            "EOS": {"bias": -26, "closure": 38, "tired": 6, "phraselast": 0.45, "pedon": -1.4},
            "t_beat": {
                "bias": 1.12,
                "off": 1.9,
                "late": 0.74,
                "space": 0.88,
                "drive": -0.62,
                "back": 0.27,
                "phrase_end": 0.74,
                "slash": -1.65,
            },
            "t_swing": {
                "bias": -2.94,
                "inbeat": 4.2,
                "drive": 2.05,
                "space": -0.93,
                "run": -0.22,
                "gapline": -0.32,
                "speed": -0.36,
                "phrasestart": 0.5,
                "done8": 0.39,
                "climb": 0.38,
                "coda": -4.7,
            },
            "t_triplet1": {
                "bias": -3.57,
                "inbeat": 2.37,
                "drive": 1.65,
                "space": -0.85,
                "edge": 0.78,
                "climb": 0.59,
                "speed": -0.69,
            },
            "t_triplet2": {"bias": -3.35, "slash": 6.71, "edge": 0.43, "drive": 0.97},
            "t_sixteen1": {
                "bias": -4.07,
                "inbeat": 2.4,
                "drive": 1.94,
                "space": -0.9,
                "climb": 0.47,
                "speed": -0.8,
            },
            "t_sixteen3": {
                "bias": -3.52,
                "early": 2.3,
                "inbeat": 0.49,
                "climb": 0.69,
                "edge": 0.7,
                "drive": 1.1,
            },
            "t_skip": {
                "bias": -3.74,
                "space": 1.74,
                "phrase_end": 2.57,
                "intro": 0.5,
                "down": 0.52,
                "breathe": 1.84,
                "coda": 7.25,
                "cadnear": 1.1,
                "motion": -1.6,
            },
            "t_space": {
                "bias": -5.14,
                "space": 1.75,
                "breathe": 2.54,
                "coda": 9.3,
                "down": 0.62,
                "motion": -2.18,
            },
            "t_free": {
                "bias": -4.8,
                "drive": 1.12,
                "climb": 0.89,
                "edge": 1.2,
                "short": -0.74,
                "slope": -0.29,
            },
        }
    )
    for j, name in enumerate(STATE):
        if name == "WAIT":
            continue
        add({f"done{j}": 1}, {name: -26})
    pair("phraselast", "halfbar", {"CHORD": 2.63})
    pair("across", "halfbar", {"CHORD": 1.15})
    pair("tired", "down", {"CHORD": 5.0})
    pair("cadnear", "halfbar", {"CHORD": 0.7})
    pair(
        "fresh",
        "coda",
        {"line": 8.25, "shell": 5.7, "upper": 1.3, "color": 1.8, "bass": 4.7, "EXPR": 3, "PEDAL": 2},
    )
    pair("pedon", "fresh", {"PEDAL": 6.1})
    pair("foot", "pickupbar", {"PEDAL": 4.35})
    pair("oldped", "off", {"PEDAL": 2.65})
    pair("pedon", "closure", {"PEDAL": 30.8})
    pair("coda", "down", {"WAIT": -0.19})
    pair("short", "inbeat", {"line": 1.12})
    pair("gapshell", "pickup", {"shell": 1.05})
    pair("off", "short", {"t_sixteen3": -2.1})
    pair("phraselast", "down", {"shell": 1.12, "line": -0.57})
    pair("cadence", "off", {"line": -1.15, "shell": -0.45})
    pair("done8", "off", {"shell": -1.3})
    pair("done8", "lately", {"color": -0.9})
    pair("newbass", "down", {"line": 0.32})
    pair("early", "drive", {"t_swing": 4.7})
    pair("pickup", "motion", {"bass": 2.1})
    pair("fresh", "pedstyle", {"PEDAL": 5.4})
    pair("run", "off", {"t_beat": 1.7, "line": -1.3})
    pair("dom", "cadnear", {"t_skip": -2.3})
    # Cadence and harmonic steering. The logits remain finite, including chromatic alternatives.
    for m in range(2):
        tonic = np.array(
            [1.0 if j // 12 == 0 and j % 12 in (MINOR if m else MAJ) else 0.0 for j in range(144)]
        )
        add({"unresolved": 1, "keyminor": 1 if m else -1}, chord(tonic * 13.0), -1 if m else 0)
        add({"tired": 1, "keyminor": 1 if m else -1}, chord(tonic * 9), -1 if m else 0)
    orders = [
        ("phraselast", 7, DOM, 2.63),
        ("across", 2, (2, 4, 8), 2.45),
        ("cadnear", 7, (5, 6, 7), 3.51),
        ("response", 5, (0, 2, 11), 0.84),
        ("phrasestart", 0, (*MINOR, *MAJ), 1.36),
        ("off", 1, (5, 7), 0.9),
        ("climb", 9, (5, 6, 2), 0.7),
        ("climb", 3, (0, 5), 0.88),
        ("edge", 6, (5, 11, 8), 1.2),
        ("halfbar", 7, (10, 5), 0.65),
    ]
    for feature, r, qs, val in orders:
        add({feature: 1}, chord([val if i // 12 == r and i % 12 in qs else 0 for i in range(144)]))
    profiles(
        {
            "tritone": {"edge": 1.62, "bias": -0.83, "climb": 0.39, "return": -0.39},
            "resolve": {"phrasestart": 0.34, "dom": 0.46, "cadence": 0.38, "return": 0.38},
            "line_mu": {
                "rise": 0.40,
                "bias": -0.22,
                "climb": 0.43,
                "intro": -0.15,
                "glide": -0.18,
                "variation": -0.096,
            },
            "bass_mu": {"motion": 0.11, "slope": -0.16},
            "line_precision": {"off": 0.17, "climb": -0.25, "bias": 0.12},
            "t_free": {"inbeat": 0.65},
        }
    )
    # Previous-line register pressure, guide motion and on-beat/weak chromatic approaches.
    for k in range(12):

        def pc(role, step):
            return 40 + 12 * ROLES.index(role) + (step + k) % 12

        pair(f"lead{k}", "rising", {pc("line", 1): 0.43, pc("line", 2): 0.71, pc("line", -1): -0.14})
        pair(f"lead{k}", "falling", {pc("line", -1): 0.49, pc("line", -2): 0.72, pc("line", 2): -0.13})
        pair(f"lead{k}", "off", {pc("line", 1): 0.98, pc("line", -1): 1.08})
        pair(f"lead{k}", "pickup", {pc("line", 1): 1.38, pc("line", -1): 1.5})
        pair(f"lead{k}", "leap", {pc("line", -2): 0.43, pc("line", 2): 0.43, pc("line", 0): -0.53})
        pair(f"lead{k}", "gapline", {pc("line", 0): 2.1, pc("line", 4): 0.42, pc("line", 7): 0.6})
        pair(f"pc{k}", "hasshell", {pc("upper", 0): -4.4, pc("color", 0): -4.0, pc("line", 0): -1.63})
        pair(f"root{k}", "fresh", {pc("bass", 0): 1.57, pc("line", 0): 0.7})
        pair(f"root{k}", "inbeat", {pc("line", 7): 0.51, pc("line", 0): 0.42})
        pair(f"root{k}", "back", {pc("bass", 0): -3.2, pc("bass", 7): 2.8, pc("bass", 4): 1.25})
        pair(f"root{k}", "pickupbar", {pc("bass", 0): -2.8, pc("bass", 7): 2.35, pc("bass", 10): 0.4})
        pair(f"root{k}", "halfbar", {pc("bass", 0): -1.25, pc("bass", 7): 2.49})
        pair(f"root{k}", "off", {pc("line", 2): 0.51, pc("line", 9): 0.54, pc("line", 10): 0.15})
        pair(f"pc{k}", "newbass", {pc("shell", 0): -1.1, pc("upper", 0): -0.8})
    add(
        {"coda": 1},
        {
            AX["bass_0"]: 7.0,
            AX["line_0"]: 10.2,
            AX["line_7"]: 1.8,
            AX["line_mu"]: -0.46,
            AX["color_2"]: 1.25,
        },
    )
    add({"high": 1}, {"line_mu": -0.65})
    add({"low": 1}, {"line_mu": 0.66})
    pair("leap", "rising", {"line_mu": -0.47})
    pair("leap", "falling", {"line_mu": 0.47})
    profiles(
        {
            "tempo": {
                "bias": -0.42,
                "push": 0.40,
                "rise": 0.25,
                "intro": -0.94,
                "climb": 0.93,
                "breathe": -1.03,
                "cadence": -0.34,
                "decay": -0.25,
                "tempo_last": 0.51,
                "coda": -1.65,
                "settle": -1.25,
                "lilt": 0.12,
                "variation": 0.23,
                "drive": 0.23,
                "down": 0.12,
                "trip": 0.04,
            },
            "expression": {
                "bias": -0.86,
                "climb": 1.42,
                "rise": 0.63,
                "glide": -0.06,
                "cycle": 0.10,
                "breathe": -0.43,
                "intro": -0.46,
                "settle": -0.66,
                "edge": 0.15,
                "touch": 0.54,
                "fresh": 0.10,
                "loud": 0.24,
            },
            "pedal": {
                "bias": 0.72,
                "pedstyle": 0.92,
                "touch": 0.18,
                "short": -0.22,
                "pedon": -3.5,
                "settle": 0.24,
                "coda": 0.24,
                "speed": -0.41,
                "drive": -0.16,
                "cycle": 0.09,
                "fresh": 0.13,
            },
            "swing": {
                "swing": 1.818,
                "speed": -0.32,
                "rise": -0.16,
                "lilt": 0.09,
                "cycle": 0.06,
                "climb": -0.13,
                "breathe": 0.23,
                "done8": 0.065,
                "slope": 0.055,
                "pedstyle": 0.07,
                "drive": 0.03,
                "bias": 0.016,
            },
            "free": {
                "glide": 0.36,
                "edge": -0.27,
                "drive": -0.28,
                "cycle": 0.21,
                "space": 1.2,
                "breathe": 0.9,
                "lastregister": 0.16,
                "velocity_last": 0.14,
                "pitchmove": 0.07,
                "fresh": 0.16,
                "coda": 1.55,
            },
        }
    )
    for j, r in enumerate(ROLES):
        melody = j == 4
        bass = j == 0
        factor = 1 if melody else 0.72 if not bass else 0.78
        profiles(
            {
                "vel_" + r: {
                    "bias": -0.83 * factor,
                    "climb": 1.07 * factor,
                    "intro": -0.64 * factor,
                    "variation": 0.1,
                    "touch": 0.71 * factor,
                    "down": 0.38 * factor,
                    "off": -0.29 * factor,
                    "cycle": 0.11 * factor,
                    "breathe": -0.65 * factor,
                    "settle": -0.59 * factor,
                    "rise": 0.75 * factor,
                    "coda": -0.36,
                    "gapline": 0.24 if melody else 0.14,
                    "lilt": 0.06,
                    "moving": -0.18,
                    "fresh": 0.15,
                    "short": -0.17,
                    "lastregister": -0.17 if melody else 0.03,
                    "back": 0.29 if melody else 0.34,
                    "loud": 0.14,
                    "stack": -0.07,
                    "over": -0.08,
                    "held": -0.09,
                    "trend": 0.16 if melody else 0.02,
                    "push": 0.14,
                },
                "dur_" + r: {
                    "bias": -0.43,
                    "down": 0.49 if bass else 0.14,
                    "inbeat": 0.26,
                    "touch": 0.46,
                    "off": -0.31,
                    "late": -0.07,
                    "early": -0.23,
                    "trip": -0.36,
                    "edge": -0.26 if not melody else 0.06,
                    "fresh": 0.31,
                    "run": -0.15,
                    "space": 0.23,
                    "drive": -0.21,
                    "newbass": 0.12,
                    "back": -0.26 if not melody else -0.13,
                    "cadence": 0.42,
                    "phraselast": 0.16,
                    "breathe": 0.20,
                    "pickup": -0.28,
                    "high": -0.07,
                    "coda": 3.36 if not bass else 3.69,
                    "lilt": 0.09,
                    "glide": 0.08,
                },
                "offset_" + r: {
                    "bias": -0.24 if not melody else -0.14,
                    "lean": 1.95 if melody else 0.30 if not bass else -0.24,
                    "push": -0.40 if melody else -0.17,
                    "glide": 0.21,
                    "down": -0.09,
                    "inbeat": -0.14,
                    "lilt": -0.25 if bass else 0.22,
                    "off": -0.23 if not melody else 0.16,
                    "stack": 0.47,
                    "back": 0.16,
                    "speed": -0.18,
                    "breathe": 0.41,
                    "variation": -0.17,
                    "pitchmove": 0.24,
                    "cycle": 0.14,
                    "pickup": -0.48,
                    "coda": 0.18,
                    "velocity_last": -0.13,
                },
            }
        )
    # A few explicit residual-dependent gates make dynamics listen to the current estimate.
    for j in range(5):
        z = "vel_" + ROLES[j]
        add({"@" + z: 1.0, "rise": 0.6}, {z: -0.10}, -0.65)
        add({"@" + z: -1.0, "breathe": 0.8}, {z: 0.12}, -0.55)
        add({"@" + ROLES[j]: 0.2, "gapline": 0.42}, {z: 0.066}, -0.24)
    return rules
