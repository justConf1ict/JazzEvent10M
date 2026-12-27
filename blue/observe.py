"""Encode facts about the observed prefix, quarter-note clock and playing directions.

No sampled future, pitch scores or event logits are available to this module.
"""

from __future__ import annotations

from math import cos, floor, pi, sin

import numpy as np

from .format import ACT, CID, ROLES, SCALARS, START, STATE, TIME, C, Event, Plan


def unit(v):
    return max(0.0, min(1.0, v))


class State:
    def __init__(self, p: Plan, capacity: int):
        self.p = p
        self.t = 0.0
        self.harmony = None
        self.onset = {}
        self.last = {}
        self.previous = None
        self.line = []
        self.tone = None
        self.notes = []
        self.out = []
        self.arrival = None
        self.swing = None
        self.memory = np.zeros((capacity, 13), np.float32)

    def age(self, k):
        return self.t - self.last[k].beat if k in self.last else 1e3

    def put(self, e: Event):
        if e.i != len(self.out) or e.beat != self.t:
            raise ValueError("prefix discontinuity")
        self.out.append(e)
        self.last[e.action] = e
        self.previous = e
        if e.kind == "WAIT":
            self.t += e.duration
            self.onset.clear()
            self.notes.clear()
            self.arrival = e.target
            self.swing = e.swing
        else:
            self.onset[e.action] = e
        if e.kind == "NOTE":
            self.notes.append(e)
            if e.action == "line":
                self.line.append(e)
            self.tone = e
        if e.kind == "CHORD":
            self.harmony = e.code

    def observe(self):
        p, t, m = self.p, self.t, self.p.meter
        down = abs(t - round(t)) < 1e-6
        fraction = 0.0 if down else t % 1
        q = round(t) if down else floor(t)
        bar, beat = divmod(q, m)
        onbar = beat == 0 and down
        local = bar % p.phrase
        z = t / m
        phr = (local + (beat + fraction) / m) / p.phrase
        progress = z / p.span
        recent = self.previous
        lines = self.line
        tonic = (
            self.harmony is not None
            and self.harmony // 12 == 0
            and self.harmony % 12 in ((2, 3, 4) if p.minor else (0, 1, 11))
        )
        h = self.harmony if self.harmony is not None else 144
        root, quality = divmod(h, 12)
        linep = lines[-1].pitch - p.shift if lines else 70
        trend = 0 if len(lines) < 2 else lines[-1].pitch - lines[-2].pitch
        gap = self.age("line")
        bass = self.age("bass")
        shell = min(self.age("shell"), self.age("upper"))
        change = self.age("CHORD")
        held = self.last.get("PEDAL")
        foot = bool(held and held.value >= 64)
        old = self.age("PEDAL")
        new_time = self.age("TEMPO")
        exp = self.age("EXPR")
        ending = z >= p.span - 1
        closing = tonic and ending and self.last["CHORD"].beat >= m * (p.span - 1)
        phase = 2 * pi * phr
        # Continuous phrase and form clocks give the network a target scale, not a scheduled end.
        flags = {
            "bias": 1,
            "empty": self.harmony is None,
            "intro": unit(1 - z / 2),
            "tonic": tonic,
            "dom": root == 7 and quality in (5, 6, 7, 10),
            "minor": quality in (2, 3, 4, 8),
            "keyminor": p.minor,
            "pedon": foot,
            "inbeat": down,
            "down": onbar,
            "back": down and beat % 2 == 1,
            "halfbar": down and beat == m // 2,
            "late": fraction >= 0.72,
            "early": 0 < fraction < 0.41,
            "pickup": beat == m - 1 and not down,
            "off": not down,
            "trip": self.arrival in ("triplet1", "triplet2"),
            "pickupbar": beat == m - 1,
            "fraction": fraction,
            "toend": (m - beat - fraction) / m,
            "phrasestart": local == 0,
            "phraselast": local == p.phrase - 1,
            "baropen": beat == 0,
            "cadence": local == p.phrase - 1 and beat >= m // 2,
            "response": (bar // p.phrase) % 2,
            "climb": sin(pi * min(progress, 1)),
            "push": sin(phase - 0.45),
            "return": unit((z - p.span + 2 * p.phrase) / p.phrase),
            "settle": unit((z - p.span + 3) / 2),
            "coda": closing,
            "tired": z >= p.span + 1.5,
            "breathe": phr**7,
            "unresolved": ending and not closing,
            "phase": phr,
            "drive": p.activity,
            "decay": unit(progress * 1.8 - 0.8),
            "space": p.space,
            "swing": (p.swing - 0.55) * 5,
            "speed": (p.bpm - 120) / 120,
            "heat": p.heat,
            "edge": p.color,
            "lean": p.behind,
            "touch": p.touch,
            "pedstyle": p.pedal,
            "motion": p.bass,
            "variation": sin(2 * pi * progress),
            "trend": max(-1, min(1, trend / 5)),
            "hasline": bool(lines),
            "leap": abs(trend) >= 5,
            "rising": trend > 0,
            "falling": trend < 0,
            "gapline": gap >= 0.95,
            "gapbass": bass >= 1,
            "gapshell": shell >= 0.95,
            "gapharm": change >= m / 2,
            "gaptempo": new_time >= 0.85,
            "gapexpr": exp >= 1.45,
            "gappedal": old >= 0.8,
            "new": not self.notes,
            "first": t == 0,
            "newbass": bass == 0,
            "fresh": change == 0,
            "old": change >= m - 0.01,
            "stale": change >= m * 1.5 - 0.02,
            "release": foot and old >= 1.25,
            "foot": foot and old >= 0.45,
            "short": gap < 0.38,
            "over": len(self.notes) >= 4,
            "run": sum(1 for n in lines[-5:] if t - n.beat <= 2.01) >= 4,
            "stack": min(1, len(self.notes) / 4),
            "tempoage": unit(new_time / 2),
            "exprage": unit(exp / 3),
            "pedage": unit(old / 2),
            "shellage": unit(shell / 2.25),
            "lately": gap < 0.9,
            "cadnear": z >= p.span - 2,
            "hasshell": shell == 0,
            "zero": not self.out,
            "glide": cos(phase + 0.23),
            "high": linep >= 77,
            "low": linep <= 64,
            "chordage": unit(change / m),
            "linegap": unit(gap / 2.5),
            "held": self.tone is not None and self.tone.beat + self.tone.duration > t,
            "oldped": foot and old >= 2.5,
            "rise": sin(pi * phr),
            "slope": cos(pi * phr),
            "cycle": cos(2 * pi * (beat + fraction) / m),
            "lilt": sin(2 * pi * (beat + fraction) / m),
            "across": local == p.phrase - 2,
            "phrase_end": local == p.phrase - 1 and beat == m - 1,
            "moving": 0.0 < fraction < 0.49,
            "closure": closing and change >= 1.25,
            "slash": self.arrival == "triplet1",
            "loud": (self.tone.velocity - 62) / 60 if self.tone else 0,
            "clock": min(progress, 1.5),
            "tempo_last": ((self.last["TEMPO"].value / p.bpm) - 1) * 5 if "TEMPO" in self.last else 0,
            "velocity_last": (recent.velocity - 60) / 55 if recent and recent.kind == "NOTE" else 0,
            "gap_last": unit(self.age("WAIT") / 2),
            "lastregister": (linep - 70) / 15,
            "pitchmove": min(1, abs(trend) / 9),
            "waitsize": min(self.last["WAIT"].duration, 2) / 2 if self.arrival else 0,
        }
        vec = np.zeros(C, np.float32)
        vec[: len(SCALARS)] = [flags[k] for k in SCALARS]
        for k in self.onset:
            vec[CID["done0"] + STATE.index(k)] = 1
        # A WAIT clears the current stack. done9 marks re-entry after a held breath.
        vec[CID["done9"]] = int(self.arrival is not None and self.last["WAIT"].duration > 1.01)

        def place(name, j):
            vec[CID[name + "0"] + j] = 1

        if not recent:
            place("last", 10)  # BOS occupies the terminal action slot.
        if recent:
            place("last", ACT.index(recent.action))
            if recent.kind == "NOTE":
                place("pc", (recent.pitch - p.shift) % 12)
                place("role", ROLES.index(recent.action))
            if recent.kind == "WAIT":
                place("wait", TIME.index(recent.target))
        if lines:
            place("lead", linep % 12)
        if root < 12:
            place("root", root)
        prevcode = ACT.index(recent.action) if recent else 11
        # No prediction follows EOS. Its input slot denotes a longer WAIT.
        if recent and recent.kind == "WAIT" and recent.duration > 1.01:
            prevcode = 10
        tokens = [START["harmony"] + h + 145 * int(p.minor), START["previous"] + prevcode]
        for role in ROLES:
            e = self.last.get(role)
            code = e.pitch - p.shift - 21 if e else 88
            tokens.append(START[role] + code)
        tokens.append(START["interval"] + (max(-12, min(12, trend)) + 12 if len(lines) > 1 else 25))
        tokens.append(START["meter"] + (m - 3) + 3 * int(p.minor))
        return np.asarray(tokens, dtype=np.int64), vec, self.relative(root, quality)

    def relative(self, root, quality):
        p, t = self.p, self.t
        n = len(self.out)
        prev = self.previous
        stamp = prev.beat if prev else -2000
        role = prev.action if prev else "BOS"
        m = p.meter
        phrase = m * p.phrase
        self.memory[n] = [
            stamp,
            prev is not None,
            role in ROLES,
            role == "line",
            role == "WAIT",
            root,
            quality,
            stamp % m,
            stamp % phrase,
            stamp < phrase,
            role in ("bass", "shell", "upper"),
            role == "CHORD",
            role == "TEMPO",
        ]
        mem = self.memory[: n + 1]
        d = np.maximum(0, t - mem[:, 0])
        dif = (t - mem[:, 0] + 0.5 * m) % m - 0.5 * m
        phase = (t - mem[:, 0] + 0.5 * phrase) % phrase - 0.5 * phrase
        pos = np.exp(-22 * phase**2)
        pulse = np.exp(-18 * dif**2)
        near = d < 0.019
        delta = abs(mem[:, 5] - root)
        return np.stack(
            [
                np.minimum(d * 0.25, 12),
                np.log1p(d),
                mem[:, 1],
                mem[:, 2],
                mem[:, 3],
                mem[:, 4],
                near,
                pulse,
                np.cos(2 * pi * d),
                mem[:, 5] == root,
                mem[:, 6] == quality,
                np.exp(-13 * (d - 1) ** 2),
                np.exp(-12 * (d - phrase) ** 2),
                mem[:, 9],
                np.exp(-d * 1.4),
                d >= phrase - 0.18,
                np.cos(pi * d),
                np.exp(-6 * (d - m) ** 2),
                np.exp(-7 * (d - 2 * phrase) ** 2),
                (delta == 5) | (delta == 7),
                pos,
                np.exp(-0.5 * dif**2),
                mem[:, 10],
                mem[:, 11],
                mem[:, 12],
            ],
            axis=1,
        ).astype(np.float32, copy=False)
