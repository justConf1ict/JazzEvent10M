"""Typed score, symbolic vocabulary and the feature dimensions of the event model."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

PPQ = 960
D, HEADS, DEPTH, HIDDEN = 256, 4, 10, 832
HD = D // HEADS
ROLES = ("bass", "shell", "upper", "color", "line")
ACT = ("CHORD", "TEMPO", "EXPR", "PEDAL", *ROLES, "WAIT", "EOS")
TIME = ("beat", "swing", "triplet1", "triplet2", "sixteen1", "sixteen3", "skip", "space", "free")
FLOATS = (
    "tempo",
    "expression",
    "pedal",
    "swing",
    "free",
    *(f"{p}_{r}" for p in ("vel", "dur", "offset") for r in ROLES),
)
QUAL = ("maj9", "6/9", "m9", "m6", "m11", "13", "7b9", "7alt", "m7b5", "dim7", "13sus", "maj9#11")
# Oriented to C at the pitch output. Tonics are transposed once at MIDI decoding.
NOTES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
ROOTS = {p: i for i, p in enumerate(NOTES)} | {"C#": 1, "D#": 3, "F#": 6, "G#": 8, "A#": 10}
ROLE_OUT = 40
REG_OUT = ROLE_OUT + 12 * len(ROLES)
HARM_OUT = D - len(QUAL) * 12
STATE = ACT[:-1]
R_HEADS = (
    "distance",
    "distance2",
    "any",
    "isnote",
    "isline",
    "waswait",
    "together",
    "samepulse",
    "samediv",
    "rootmatch",
    "qualmatch",
    "oneback",
    "phrase",
    "theme",
    "recent",
    "repeat",
    "offset",
    "onebar",
    "two",
    "rootnear",
    "samepos",
    "barloose",
    "attack",
    "longterm",
    "oneshot",
)
SCALARS = (
    "bias",
    "empty",
    "intro",
    "tonic",
    "dom",
    "minor",
    "keyminor",
    "pedon",
    "inbeat",
    "down",
    "back",
    "halfbar",
    "late",
    "early",
    "pickup",
    "off",
    "trip",
    "pickupbar",
    "fraction",
    "toend",
    "phrasestart",
    "phraselast",
    "baropen",
    "cadence",
    "response",
    "climb",
    "push",
    "return",
    "settle",
    "coda",
    "tired",
    "breathe",
    "unresolved",
    "phase",
    "drive",
    "decay",
    "space",
    "swing",
    "speed",
    "heat",
    "edge",
    "lean",
    "touch",
    "pedstyle",
    "motion",
    "variation",
    "trend",
    "hasline",
    "leap",
    "rising",
    "falling",
    "gapline",
    "gapbass",
    "gapshell",
    "gapharm",
    "gaptempo",
    "gapexpr",
    "gappedal",
    "new",
    "first",
    "newbass",
    "fresh",
    "old",
    "stale",
    "release",
    "foot",
    "short",
    "over",
    "run",
    "stack",
    "tempoage",
    "exprage",
    "pedage",
    "shellage",
    "lately",
    "cadnear",
    "hasshell",
    "zero",
    "glide",
    "high",
    "low",
    "chordage",
    "linegap",
    "held",
    "oldped",
    "rise",
    "slope",
    "cycle",
    "lilt",
    "across",
    "phrase_end",
    "moving",
    "closure",
    "slash",
    "loud",
    "clock",
    "tempo_last",
    "velocity_last",
    "gap_last",
    "lastregister",
    "pitchmove",
    "waitsize",
)
GROUPS = {
    "done": len(STATE),
    "last": len(ACT),
    "pc": 12,
    "lead": 12,
    "root": 12,
    "wait": len(TIME),
    "role": len(ROLES),
}
C_NAMES = (*SCALARS, *(f"{k}{j}" for k, n in GROUPS.items() for j in range(n)))
C = len(C_NAMES)
CID = {v: i for i, v in enumerate(C_NAMES)}
AXES = (
    *ACT,
    *(f"t_{i}" for i in TIME),
    *FLOATS,
    *(f"{r}_{i}" for r in ROLES for i in range(12)),
    *(f"{r}_{s}" for r in ROLES for s in ["mu", "precision"]),
    "tritone",
    "resolve",
    *(f"ch_{i}" for i in range(144)),
)
AX = {v: i for i, v in enumerate(AXES)}
assert len(AX) == len(AXES) == D and len(CID) == C and len(FLOATS) == 20
VOCAB = {
    "harmony": 290,
    "previous": 12,
    "line": 89,
    "bass": 89,
    "shell": 89,
    "upper": 89,
    "color": 89,
    "interval": 26,
    "meter": 6,
}
START = {k: sum(list(VOCAB.values())[:i]) for i, k in enumerate(VOCAB)}
V = sum(VOCAB.values())


@dataclass(frozen=True)
class Plan:
    seed: int = 6317
    tonic: str = "Eb"
    minor: bool = False
    meter: int = 4
    bpm: float = 116.0
    span: float = 23
    phrase: int = 4
    swing: float = 0.62
    activity: float = 0.56
    color: float = 0.61
    space: float = 0.44
    bass: float = 0.48
    touch: float = 0.57
    pedal: float = 0.40
    behind: float = 0.38
    heat: float = 0.86

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**48:
            raise ValueError("seed")
        if self.tonic not in ROOTS or type(self.minor) is not bool:
            raise ValueError("key")
        if type(self.meter) is not int or self.meter not in (3, 4, 5):
            raise ValueError("quarter meter 3, 4 or 5")
        if type(self.phrase) is not int or not 2 <= self.phrase <= 8:
            raise ValueError("phrase")
        limits = {"bpm": (42, 240), "span": (5, 72), "swing": (0.46, 0.71), "heat": (0.3, 1.3)}
        for f in fields(self):
            if f.name in {"tonic", "minor", "meter", "phrase", "seed"}:
                continue
            x = getattr(self, f.name)
            lo, hi = limits.get(f.name, (0, 1))
            if type(x) not in (int, float) or not math.isfinite(x) or not lo <= x <= hi:
                raise ValueError(f.name)

    @property
    def shift(self):
        return (ROOTS[self.tonic] + 5) % 12 - 5

    def document(self):
        return asdict(self)


def pitch_name(p: int) -> str:
    return NOTES[p % 12] + str(p // 12 - 1)


def harmony_name(code: int, plan: Plan) -> str:
    return NOTES[(code // 12 + plan.shift) % 12] + QUAL[code % 12]


@dataclass(frozen=True)
class Event:
    i: int
    kind: str
    beat: float
    action: str
    code: int | None = None
    value: float | None = None
    pitch: int | None = None
    velocity: int | None = None
    offset: int | None = None
    duration: float | None = None
    swing: float | None = None
    target: str | None = None

    def __post_init__(self):
        if type(self.i) is not int or self.i < 0 or not math.isfinite(self.beat) or self.beat < 0:
            raise ValueError("event address")
        if self.action not in ACT or self.kind != ("NOTE" if self.action in ROLES else self.action):
            raise ValueError("action")
        if self.swing is not None and not 0.35 <= self.swing <= 0.85:
            raise ValueError("swing")
        if self.kind == "NOTE":
            for k, lo, hi in [("pitch", 21, 108), ("velocity", 1, 127), ("offset", -240, 240)]:
                n = getattr(self, k)
                if type(n) is not int or not lo <= n <= hi:
                    raise ValueError(k)
        if self.kind in ("NOTE", "WAIT") and (self.duration is None or not 0 < self.duration <= 12):
            raise ValueError("duration")
        if self.kind == "CHORD" and (type(self.code) is not int or not 0 <= self.code < 144):
            raise ValueError("harmony")
        if self.kind == "WAIT" and self.target not in TIME:
            raise ValueError("time family")
        if self.kind in ("PEDAL", "EXPR") and (type(self.value) is not int or not 0 <= self.value <= 127):
            raise ValueError("cc")
        if self.kind == "TEMPO" and (self.value is None or not 30 <= self.value <= 290):
            raise ValueError("tempo")

    def document(self, plan: Plan):
        o = {k: v for k, v in asdict(self).items() if v is not None}
        if self.kind == "NOTE":
            o.update(role=self.action if self.action != "upper" else "shell", label=pitch_name(self.pitch))
        if self.kind == "CHORD":
            o.update(
                root=(self.code // 12 + plan.shift) % 12,
                quality=QUAL[self.code % 12],
                label=harmony_name(self.code, plan),
            )
        return o
