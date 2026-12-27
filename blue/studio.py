"""Hand-edit state_dict tensors in musical coordinates. No data input, losses or optimizers."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from .author import basis, buckets
from .format import AX, CID, DEPTH, HD, HIDDEN, R_HEADS, ROLES, START, D
from .vocabulary import MEAN, WIDTH


def revise(x, delta):
    x.add_(torch.as_tensor(np.asarray(delta, dtype=np.float32).copy(), device=x.device))


def coordinate(axis):
    # Semantic readout of a column of the rotated residual. R maps semantic -> latent.
    return basis(D)[:, AX[axis]]


@lru_cache(maxsize=1)
def locators():
    ind = {}
    for j, bank in enumerate(buckets()):
        for k, (a, b, r) in enumerate(bank):
            active = tuple(np.flatnonzero(a))
            for i in np.flatnonzero(r):
                tag = (i, active)
                ind.setdefault(tag, []).append((j, HIDDEN - len(bank) + k, a, b, r))
    return ind


def gate(m, source, target, delta):
    # Add to the response of a pre-existing scalar/pair detector.
    active = tuple(sorted(D + CID[v] for v in source.split("+")))
    found = locators().get((AX[target], active), [])
    if not found:
        raise KeyError((source, target))
    for j, k, a, b, r in found:
        direction = np.sign(a[active[0]])
        revise(m.blocks[j].down.weight[:, k], coordinate(target) * delta * direction)


def carry(m, head, channel, target, delta):
    # Update only the chosen head's mix, expressed in its own orthogonal coordinates.
    row = basis(HD)[:, channel]
    v = np.outer(coordinate(target), row) * (delta / DEPTH)
    for block in m.blocks:
        revise(block.mix.weight[:, head * HD : (head + 1) * HD], v)


def relation(m, head, feature, delta):
    for block in m.blocks:
        revise(block.relative.weight[head, R_HEADS.index(feature)], delta)


def shift(m, axis, delta):
    i = AX[axis]
    if i >= 40:
        raise ValueError("Requires a continuous or action output")
    revise(m.readout.bias[i], delta)


def take_register(m, role, width, precision):
    j = ROLES.index(role)
    old = WIDTH[j]
    key = np.arange(88) + 21
    centered = key - MEAN[j]
    dx = 1 / width**2 - 1 / old**2
    dmu = 6 * centered * dx
    dq = -(precision / width**2 - 0.24 / old**2) * centered**2
    sl = slice(184 + 88 * j, 184 + 88 * (j + 1))
    revise(
        m.readout.weight[sl],
        np.outer(dmu, coordinate(role + "_mu")) + np.outer(dq, coordinate(role + "_precision")),
    )
    revise(m.readout.bias[sl], -0.5 * dx * centered**2)


def voice_leading(m):
    """Revision 01: remove octave feedback, prefer close guide tones. All changes are weights."""
    v = coordinate("line_mu")
    keys = np.arange(21, 109)
    for j, name in enumerate(ROLES):
        start = START[name]
        if name == "line":
            a = np.clip((keys - MEAN[j]) / 6, -2, 2)
            revise(m.embedding.weight[start : start + 88], np.outer(a * (0.855 - 0.68), v))
    intervals = np.arange(-12, 13)
    d = np.sign(intervals) * np.where(abs(intervals) < 4, 0.098 - 0.31, -0.084 + 0.51)
    revise(m.embedding.weight[START["interval"] : START["interval"] + 25], np.outer(d, v))
    for feature, delta in {
        "high": 0.47,
        "low": -0.48,
        "leap+rising": 0.40,
        "leap+falling": -0.40,
        "rise": -0.25,
        "climb": -0.27,
        "glide": 0.13,
        "variation": 0.075,
        "bias": 0.112,
        "intro": 0.086,
    }.items():
        gate(m, feature, "line_mu", delta)
    carry(m, 0, 12, "line_mu", -0.55)
    carry(m, 3, 2, "line_mu", -0.13)
    take_register(m, "line", 2.51, 0.11)
    take_register(m, "shell", 3.55, 0.17)
    take_register(m, "upper", 3.37, 0.17)
    take_register(m, "bass", 3.49, 0.16)
    # Avoid a rumbling low octave, keep roots and fifths available in either inversion.
    revise(m.readout.bias[184:272], -0.032 * np.maximum(0, 34 - keys) ** 2)
    # Reduce finger overlap in a run. Sustained cadences keep the long duration code.
    for axis, value in {
        "dur_line": -0.116,
        "dur_shell": -0.057,
        "dur_upper": -0.05,
        "vel_line": -4.0,
        "vel_shell": 1.0,
        "vel_upper": 2.0,
    }.items():
        shift(m, axis, value)
    gate(m, "fresh", "dur_line", -0.18)
    gate(m, "down", "dur_line", -0.11)
    gate(m, "run", "dur_line", -0.037)


def answer(m, source, anchor, changes):
    # Re-use a unit's activation for another target, with no changes to the encoder.
    active = tuple(sorted(D + CID[v] for v in source.split("+")))
    found = locators().get((AX[anchor], active), [])
    if not found:
        raise KeyError((source, anchor))
    delta = sum(coordinate(k) * v for k, v in changes.items())
    for j, k, a, b, r in found:
        revise(m.blocks[j].down.weight[:, k], delta * np.sign(a[active[0]]))


def conversation(m):
    """Revision 02: room for bass replies, delayed entrances and self-quotation."""
    for field, value in {
        "line": -0.48,
        "t_triplet1": 0.7,
        "t_triplet2": 0.23,
        "t_sixteen1": 0.57,
        "t_sixteen3": 0.55,
        "t_free": 1.26,
        "t_skip": 0.29,
        "color": 0.35,
        "bass": 0.16,
        "vel_bass": 1.2,
        "vel_line": -1.0,
    }.items():
        shift(m, field, value)
    for x, y, d in (
        ("down", "line", -0.88),
        ("fresh", "line", -0.48),
        ("climb", "line", -0.24),
        ("linegap", "line", -0.43),
        ("gapline", "line", -0.49),
        ("drive", "line", 0.38),
        ("run", "line", 0.82),
        ("space", "line", -0.47),
        ("phraselast+down", "line", -0.46),
        ("off", "line", 0.35),
        ("phrase_end", "line", 0.42),
        ("fresh", "shell", -0.39),
        ("off", "shell", 0.42),
        ("back", "shell", 0.50),
        ("newbass", "shell", -0.25),
        ("space", "shell", 0.13),
        ("edge", "color", 0.25),
        ("motion", "bass", 1.14),
        ("fresh", "bass", -0.6),
        ("halfbar", "bass", 0.83),
        ("back", "bass", 0.39),
        ("down", "vel_line", -0.22),
        ("off", "vel_line", 0.25),
        ("climb", "vel_line", -0.21),
        ("off", "vel_upper", 0.14),
        ("off", "vel_shell", 0.19),
        ("climb", "expression", -0.26),
        ("space", "t_skip", 0.83),
        ("phrase_end", "t_skip", 0.47),
        ("breathe", "t_skip", -0.59),
        ("fresh", "dur_bass", -0.23),
        ("drive", "dur_bass", -0.14),
        ("off", "dur_line", 0.091),
        ("push", "tempo", -0.14),
        ("climb", "tempo", -0.32),
        ("rise", "tempo", -0.12),
        ("tempo_last", "tempo", -0.15),
    ):
        gate(m, x, y, d)
    answer(
        m,
        "response",
        "ch_60",
        {"line": -0.52, "bass": 0.47, "shell": 0.23, "line_mu": -0.045, "t_swing": -0.31},
    )
    answer(
        m, "phraselast", "dur_line", {"line": -0.37, "color": 0.32, "t_triplet1": 0.28, "line_mu": -0.052}
    )
    answer(m, "done8+off", "shell", {"bass": -0.58, "color": -0.4})
    answer(m, "run+off", "line", {"bass": 0.29, "shell": 0.71, "t_skip": 0.8})
    answer(m, "pickup", "line", {"t_free": 0.44, "vel_line": 0.17, "offset_line": -0.25})
    answer(m, "fresh", "bass", {"line_mu": -0.06, "vel_bass": 0.14})
    answer(m, "pedon+fresh", "PEDAL", {"offset_shell": 0.34, "offset_upper": 0.44})
    answer(m, "back", "vel_bass", {"dur_bass": -0.26})
    # The notes of the preceding phrase influence entry as well as pitch.
    for h, feat, d in (
        (0, "samepos", 0.75),
        (0, "phrase", 0.58),
        (2, "samepos", 0.22),
        (2, "phrase", 0.38),
        (0, "rootmatch", 0.31),
        (2, "theme", 0.37),
    ):
        relation(m, h, feat, d)
    for pc in range(12):
        carry(m, 0, pc, "line", 0.56)
        carry(m, 0, pc, "line_" + str(pc), 0.80)
    # Bass and soloist each remember their own position. The high end grows more expensive.
    keys = np.arange(21, 109)
    revise(
        m.readout.bias[536:], -0.064 * np.maximum(keys - 77, 0) ** 2 - 0.072 * np.maximum(63 - keys, 0) ** 2
    )
    # Stronger chromatic passing-note gravity only on the weak part of a beat.
    for k in range(12):
        gate(m, f"lead{k}+off", f"line_{(k + 1) % 12}", 0.42)
        gate(m, f"lead{k}+off", f"line_{(k - 1) % 12}", 0.51)


def counterpoint(m):
    """Revision 03: solo and bass breathe independently. Loosen harmonic time and shell density."""
    for target, value in {
        "upper": -1.52,
        "color": -0.62,
        "shell": -0.64,
        "vel_shell": -2.25,
        "vel_upper": -2.1,
        "vel_color": -1.7,
        "bass": -0.35,
        "dur_bass": 0.036,
        "t_free": 1.62,
        "t_beat": 0.14,
        "t_skip": 0.25,
        "vel_bass": -1.0,
    }.items():
        shift(m, target, value)
    for x, y, d in (
        ("pickup", "CHORD", 8.70),
        ("gapharm", "CHORD", 0.74),
        ("old", "CHORD", 0.6),
        ("halfbar", "CHORD", -0.5),
        ("phraselast+halfbar", "CHORD", 0.18),
        ("gapline", "shell", -0.68),
        ("gapline", "upper", -0.36),
        ("gapline", "color", -0.33),
        ("drive", "shell", -0.24),
        ("lately", "shell", 0.22),
        ("pickup", "shell", 0.29),
        ("space", "shell", -0.55),
        ("space", "upper", -0.42),
        ("gapshell", "shell", 0.20),
        ("shellage", "shell", 0.41),
        ("pickup", "line", 0.41),
        ("gapline", "line", 0.18),
        ("linegap", "line", 0.27),
        ("gapline", "vel_shell", 0.12),
        ("off", "vel_shell", 0.065),
        ("off", "vel_upper", 0.065),
        ("fresh", "vel_line", -0.18),
        ("motion", "bass", 0.71),
        ("pickup+motion", "bass", -0.31),
        ("off", "bass", 0.24),
        ("inbeat", "t_free", -0.33),
        ("short", "t_free", -0.74),
        ("speed", "swing", 0.13),
        ("space", "free", 0.27),
        ("drive", "free", 0.26),
        ("coda", "dur_line", 0.9),
        ("coda", "dur_bass", 0.53),
        ("lean", "offset_line", 0.59),
        ("lean", "offset_bass", -0.17),
        ("breathe", "tempo", 0.20),
        ("coda", "tempo", 0.22),
        ("settle", "tempo", 0.24),
        ("fresh", "pedal", 0.14),
        ("fresh+pedstyle", "PEDAL", -0.81),
        ("fresh", "PEDAL", -0.42),
        ("pedstyle", "PEDAL", 0.36),
        ("touch", "expression", 0.32),
        ("touch", "vel_line", 0.31),
        ("bias", "vel_line", -0.13),
    ):
        gate(m, x, y, d)
    answer(m, "gapline", "shell", {"t_skip": -0.67, "line_mu": 0.013})
    answer(m, "first", "TEMPO", {"shell": 0.37, "bass": 1.54, "upper": 0.61})
    answer(
        m, "push", "tempo", {"vel_line": 0.14, "vel_shell": -0.13, "offset_shell": -0.18, "dur_line": 0.15}
    )
    answer(
        m,
        "fresh+coda",
        "EXPR",
        {
            "color": 0.63,
            "upper": 2.35,
            "shell": 2.32,
            "vel_line": 0.30,
            "dur_upper": 0.46,
            "dur_shell": 0.43,
        },
    )
    answer(m, "cadence", "dur_line", {"line": -0.40, "vel_line": -0.17, "t_free": -0.36})
    answer(m, "short", "line", {"shell": -0.88, "bass": -0.28, "dur_bass": -0.17})
    answer(m, "done8+off", "shell", {"vel_upper": -0.19, "vel_shell": -0.21})
    # Separate notes of a rolled chord and nudge the line behind the supporting voices.
    for role, delta in (("bass", -1.0), ("shell", 1.9), ("upper", 6.8), ("color", 9.6)):
        shift(m, "offset_" + role, delta)
    for k in range(12):
        # Let backbeats approach the next change rather than repeating the root.
        gate(m, f"root{k}+pickupbar", f"bass_{k}", -1.4)
        gate(m, f"root{k}+back", f"bass_{k}", -0.45)
        gate(m, f"root{k}+fresh", f"bass_{k}", 0.94)
        answer(
            m,
            f"root{k}+pickupbar",
            f"bass_{k}",
            {
                f"bass_{(k + 2) % 12}": 2.1,
                f"bass_{(k + 4) % 12}": 1.53,
                f"bass_{(k + 10) % 12}": 2.0,
                f"bass_{(k - 1) % 12}": 1.88,
            },
        )
    # These are intervals between two consecutive low notes, transposed in the embedding.
    walk = np.array([-1.14, 1.17, 1.45, 1.18, 0.91, 0.77, -0.16, 0.84, 0.79, 1.02, 1.54, 1.42])
    for n in range(88):
        revise(m.embedding.weight[START["bass"] + n], basis(D)[:, 40:52] @ np.roll(walk, (n + 21) % 12))
    # Weakly lift characteristic lower neighbours on a non-tonic dominant.
    for minor in range(2):
        for q in (5, 6, 7, 10):
            for root in range(12):
                table = m.embedding.weight[START["harmony"] + 145 * minor + 12 * root + q]
                revise(
                    table,
                    coordinate(f"bass_{(root + 4) % 12}") * 0.84
                    + coordinate(f"bass_{(root + 10) % 12}") * 0.96,
                )
    # Softer rhythmic recollection leaves space for different replies and more free waits.
    for i in range(2):
        carry(m, 2, i, ("t_beat", "t_swing")[i], -0.28)
    relation(m, 2, "samepos", -0.12)
    relation(m, 0, "theme", 0.40)


def query_link(m, head, channel, source, delta):
    """Edit one content-aware query. Channel 48 addresses past melody or waits."""
    for block in m.blocks:
        rows = slice(head * HD, (head + 1) * HD)
        revise(block.qkv.weight[rows, D + CID[source]], basis(HD)[:, channel] * delta)


def middle_eight(m):
    """Revision 04: improvise away from the opening, then recall it near the end."""
    # Query 48 meets a past-event identity key in both the melodic and the clock head.
    # A different projection in each layer carries the rest of the query as before.
    for h, climb, recall, push in ((0, -5.35, 3.1, -1.62), (2, -2.85, 1.1, -1.03)):
        query_link(m, h, 48, "climb", climb)
        query_link(m, h, 48, "return", recall)
        query_link(m, h, 48, "response", push)
    relation(m, 0, "samepos", -0.68)
    relation(m, 0, "rootmatch", 0.23)
    relation(m, 0, "theme", -0.32)
    relation(m, 2, "samepos", -0.53)
    for k in range(12):
        carry(m, 0, k, "line_" + str(k), -0.39)
        gate(m, f"lead{k}+gapline", f"line_{k}", -0.34)
        # More room for short connecting runs approaching a bar line.
        gate(m, f"lead{k}+pickup", f"line_{(k + 1) % 12}", 0.15)
        gate(m, f"lead{k}+pickup", f"line_{(k - 1) % 12}", 0.17)
        carry(m, 3, 7 + k, "line_" + str(k), -0.29)
    answer(
        m,
        "response",
        "ch_60",
        {
            "line_mu": -0.071,
            "line": 0.07,
            "t_triplet1": 0.16,
            "t_free": 0.65,
            "vel_line": -0.21,
            "offset_line": 0.25,
            "dur_line": 0.12,
        },
    )
    answer(
        m,
        "fresh+coda",
        "EXPR",
        {
            "t_free": -5.25,
            "t_sixteen1": -2.1,
            "t_triplet1": -2.25,
            "t_skip": 1.29,
            "t_space": 1.03,
            "line_mu": -0.053,
        },
    )
    gate(m, "climb", "t_free", 0.57)
    gate(m, "climb", "line_mu", 0.021)
    gate(m, "intro", "line_mu", -0.05)
    gate(m, "climb", "tritone", 0.24)
    gate(m, "edge", "tritone", 0.22)
    gate(m, "phrasestart", "resolve", -0.25)
    gate(m, "climb", "expression", 0.08)
    gate(m, "rise", "expression", 0.17)
    gate(m, "settle", "expression", -0.18)
    gate(m, "intro", "expression", -0.13)
    gate(m, "rise", "vel_line", 0.09)
    gate(m, "intro", "vel_line", -0.12)
    gate(m, "cadence", "dur_line", 0.11)
    gate(m, "run", "dur_line", -0.11)
    gate(m, "climb", "t_swing", -0.20)
    gate(m, "space", "line", -0.32)
    gate(m, "pickup", "CHORD", 0.54)
    gate(m, "phraselast+halfbar", "CHORD", 0.16)
    gate(m, "early+drive", "t_swing", -0.37)
    gate(m, "space", "t_skip", 0.34)
    gate(m, "edge", "color", 0.15)
    # Slightly lower the center of the opening and soften dense, already voiced chords.
    shift(m, "expression", -3.2)
    shift(m, "vel_line", -1.35)
    shift(m, "dur_shell", 0.035)
    shift(m, "dur_upper", 0.012)
    shift(m, "t_free", 0.27)
    answer(m, "hasshell", "PEDAL", {"vel_line": -0.10, "offset_line": 0.27})
    answer(m, "over", "WAIT", {"vel_upper": -0.18, "vel_color": -0.18})


def reprise(m):
    """Revision 05: balance recall against spontaneous movement and allow the final bass to hear the chord."""
    query_link(m, 0, 48, "climb", 2.20)
    query_link(m, 2, 48, "climb", 0.73)
    query_link(m, 0, 48, "response", 0.71)
    query_link(m, 0, 48, "return", 0.81)
    relation(m, 0, "samepos", 0.29)
    relation(m, 0, "rootmatch", 0.26)
    relation(m, 0, "theme", 0.21)
    relation(m, 2, "theme", 0.23)
    gate(m, "settle", "CHORD", 0.36)
    gate(m, "unresolved", "CHORD", 6.3)
    answer(m, "unresolved", "CHORD", {"bass": -1.92, "shell": -1.04, "line": -1.36, "TEMPO": -1.24})
    answer(
        m,
        "fresh+coda",
        "EXPR",
        {
            "TEMPO": 8.4,
            "vel_bass": 0.17,
            "vel_line": 0.13,
            "dur_line": 0.33,
            "dur_upper": 0.21,
            "dur_shell": 0.24,
        },
    )
    gate(m, "run", "dur_line", -0.046)
    gate(m, "off", "dur_line", -0.068)
    gate(m, "inbeat", "dur_line", -0.073)
    gate(m, "speed", "offset_line", 0.11)
    gate(m, "phrasestart", "line", 0.19)
    gate(m, "space", "t_skip", 0.17)
    gate(m, "pedstyle", "pedal", -0.18)
    gate(m, "pedstyle", "PEDAL", 0.74)
    gate(m, "high", "line_mu", -0.056)
    gate(m, "phraselast+down", "shell", -0.32)
    # The prior passage can answer through a different register at phrase boundaries.
    answer(m, "phrasestart", "line", {"offset_line": 0.13, "vel_line": 0.17, "line_mu": -0.03})
    answer(m, "response", "ch_60", {"shell": -0.23, "color": 0.19, "bass": -0.15})
    # Base velocities and chord duration remain separate from CC11 expression.
    shift(m, "vel_shell", 0.85)
    shift(m, "vel_upper", 0.43)
    shift(m, "vel_color", 0.75)


REVISIONS = (
    voice_leading,
    conversation,
    counterpoint,
    middle_eight,
    reprise,
)
