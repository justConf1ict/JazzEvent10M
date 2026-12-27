"""One new melodic voice over a frozen first-pass score. Times are quarter notes."""

from __future__ import annotations

import itertools
import math
from bisect import bisect_right
from functools import lru_cache

import numpy as np
import torch

from .counterpoint_heads import MOTION, ROLES, Refrain
from .format import ROOTS, Event, Plan

KEYS = torch.arange(21, 109, dtype=torch.float32)


def draw(scores, rng, temp):
    z = np.asarray(scores, dtype=np.float64) / temp
    a = np.exp(z - z.max())
    a /= a.sum()
    n = int(np.searchsorted(np.cumsum(a), rng.random(), side="right"))
    return min(n, len(a) - 1)


class Song:
    def __init__(self, doc, head: Refrain, region=None):
        if doc["weights"] != head.core_id:
            raise ValueError("The score and performance head belong to different core snapshots")
        self.doc = doc
        self.p = p = Plan(**doc["plan"])
        self.meter = p.meter
        self.end = doc["eos_beat"]
        self.head = head
        self.region = region
        self.weight_id = region.fingerprint(head) if region is not None else head.fingerprint()
        self.tonic = ROOTS[p.tonic]
        self.members = torch.tensor([0, 2, 3, 5, 7, 8, 10] if p.minor else [0, 2, 4, 5, 7, 9, 11])
        self.home = torch.isin((KEYS - self.tonic) % 12, self.members).float()
        self.lanes = {}
        self.times = {}
        for role in ("CHORD", "EXPR", "TEMPO", "line", "shell", "bass", "upper", "color", "PEDAL"):
            self.lanes[role] = [e for e in doc["events"] if e["action"] == role]
            self.times[role] = [e["beat"] for e in self.lanes[role]]
        self.swing = np.median(
            [e["swing"] for e in doc["events"] if e.get("swing") is not None] or [p.swing]
        )
        self.profile = self.random(103)
        self.center = round(self.profile.uniform(71.1, 75.8))
        self.height = self.profile.uniform(4.5, 7.5)
        self.direction = 1 if self.profile.random() < 0.68 else -1
        self.emphasis = int(self.profile.integers(1, 4))
        self.grace = float(self.profile.uniform(-0.09, 0.09))
        self.style = int(self.profile.integers(0, 4))
        self.decisions = []
        self.attractors = []
        self.notes = []
        self.theme = []
        self.hooks = []
        self.grid = {}
        self.form = []
        self.key_commands = []

    def random(self, *coords):
        return np.random.Generator(np.random.PCG64([self.p.seed, 24137, *coords]))

    def prior(self, role, t):
        bank = self.lanes[role]
        if not bank:
            return None
        return bank[max(0, bisect_right(self.times[role], t + 1e-7) - 1)]

    def chord(self, t):
        c = self.prior("CHORD", t)
        return c["root"], c["code"] % 12

    def source(self, t):
        ref = self.prior("line", t)
        return ref["pitch"] if ref else self.center

    def section(self, start, end, label, ratio="", mode="answer"):
        if end > start + 1e-4:
            self.form.append(dict(beat=float(start), end=float(end), label=label, ratio=ratio, mode=mode))

    def register_return(self, earliest, latest):
        # Test every feasible entry against the *existing* chords. Notes themselves are queried
        # from previous states by the attention head at decoding time.
        candidates = []
        w = self.head.recall
        for bar in range(earliest, latest + 1):
            for shift in range(-7, 8):
                t0 = bar * self.meter
                same = self.chord(t0)[0] == (self.chord(0)[0] + shift) % 12
                rootfit = 0.0
                pitches = []
                for item in self.theme:
                    t = t0 + item["beat"]
                    key = item["pitch"] + shift
                    root, q = self.chord(t)
                    rootfit += float(self.head.stable[q, (key - root) % 12]) * (
                        0.86 + 0.26 * item["length"]
                    )
                    pitches.append(key)
                fits = sum((n - self.tonic) % 12 in self.members.tolist() for n in pitches)
                gap = abs(bar - earliest - 1)
                outside = sum(max(0, 65 - n, n - 86) for n in pitches)
                feat = torch.tensor(
                    [rootfit, float(same), float(-abs(shift)), float(fits), float(-outside), -0.4 * gap]
                )
                score = float(feat @ w)
                candidates.append((score, bar, shift))
        if not candidates:
            return earliest, 0
        best = max(candidates)
        self.key_commands.append(
            {
                "options": len(candidates),
                "bar": best[1],
                "transpose": best[2],
                "agreement": round(best[0], 5),
            }
        )
        return best[1], best[2]

    def motion(
        self, t, role, span, accent, peak, fall, pulse, inner, density, cadence, breath, slope, lock=False
    ):
        ref = self.prior("EXPR", t)
        v = ref["value"] if ref else 87
        j = ROLES.index(role)
        feats = torch.tensor(
            [float(t % 1 > 0.2), min(span, 1.6), peak, fall, pulse, density, inner, cadence, breath, slope]
        )
        if len(feats) != len(MOTION):
            raise ValueError("performance features")
        p = self.p
        # Local first-pass automation drives phrase-level energy. Lead uses a separate dynamic register.
        base = (
            (49, 41, 39, 35, 69)[j] + (v - 84) * (0.43 if role == "line" else 0.33) + 24 * (p.touch - 0.50)
        )
        row = self.head.expression[j]
        if self.region is not None:
            row = self.region.project(row, t, role)
        vel = base + accent + float(feats @ row)
        bias = (-6, -1, 8, 14, 10 + 28 * p.behind)[j]
        ms = bias + float(feats @ self.head.offset[j])
        ms += math.sin(3.1 * t + 0.6 * j) * 2.6 + math.sin(0.83 * t + 0.31 * j) * 2.6
        if lock:
            ms *= 0.34
        ticks = round(ms * min(165, p.bpm) * 960 / 60000)
        return max(21, min(113, round(vel))), max(-120, min(148, ticks))

    def add_note(self, t, role, k, velocity, offset, duration):
        note = Event(
            0,
            "NOTE",
            float(t),
            role,
            pitch=int(k),
            velocity=int(velocity),
            offset=int(offset),
            duration=float(min(11, max(0.082, duration))),
        )
        self.notes.append(note)
        return note


@lru_cache(maxsize=64)
def patterns(m, n):
    return tuple(itertools.combinations(range(m * 2), n))


def cellule(song, index, n, answer=False, invert=False):
    """Distribution over increasing positions within a bar. No bar sequence is stored."""
    m = song.meter
    rows = patterns(m, n)
    p = song.p
    rng = song.random(32, index)
    prior = song.hooks[0] if song.hooks else ()
    options = []
    for row in rows:
        gaps = np.diff(row + (2 * m,))
        short = sum(x == 1 for x in gaps[:-1])
        is_pickup = row[0] % 2
        arc = abs((row[-1] - row[0]) - (2 * m - 2))
        length = int(gaps[-1])
        anticipation = (song.style in (0, 3)) != invert
        same = sum(int(x == y) for x, y in zip(row, prior)) / max(len(row), 1)
        spaces = sum(x >= 3 for x in gaps)
        options.append(
            [
                (spaces + p.space * length) * 0.46,
                float(is_pickup == anticipation),
                float(answer and row[0] in (0, 2)) * 0.52,
                float(length in ((3, 4, 5) if answer else (2, 3))),
                same * (0.61 if index % 2 else 0.93),
                float(answer and row[-1] % 2 == 0) * 0.48,
                max(0, row[0] - 2),
                float(short == 1),
                -abs(short - 1.1) * 0.47,
                sum(x % 2 for x in row) / n,
                float(row[0] == 1 and not answer) * 0.74,
                float(len(gaps) > 1 and gaps[0] == 1 and song.style in (0, 2)) * 0.82,
                float(3 in row),
                float(length >= 2 and row[-1] % 2 == 1) * 0.7,
                -0.34 * arc,
                float(index > 0 and tuple(row) != tuple(prior)) * 0.6,
            ]
        )
    scores = torch.tensor(options, dtype=torch.float32) @ song.head.rhythm
    choice = draw(scores.numpy(), rng, 0.76 + 0.18 * p.heat)
    result = rows[choice]
    song.hooks.append(result)
    return result


def timing(song, i, row, feel, stretch=0.0):
    tau = 0.5 + (song.swing - 0.5) * feel + stretch
    return [i * song.meter + v // 2 + (max(0.47, min(0.695, float(tau))) if v % 2 else 0.0) for v in row]


def resolve(song, t, goal, last):
    root, q = song.chord(t)
    x = KEYS
    guide = song.head.stable[q, (x.long() - root) % 12]
    value = guide * 4.9 - (x - goal).abs() * 0.30 - (x - last).abs() * 0.28 + song.home * 0.74
    return int(x[int(torch.argmax(value))])


def pitch(song, t, idx, count, mode, prev, prev2, phase, level, delta, shift, velocity, seed):
    """Score the 88 physical keys. Recollection is a soft logit contribution, never an assigned note."""
    m = song.head
    root, q = song.chord(t)
    k = KEYS
    a = (k.long() - root) % 12
    weak = t % 1 > 0.28 and delta < 0.73
    stable = m.stable[q, a]
    allowed = m.passing[q, a]
    p = song.p
    opening = mode == "call"
    end = mode == "coda"
    reply = mode == "answer"
    burst = mode == "cross"
    echo = mode == "echo"
    recap = mode == "return"
    apply = recap or echo or reply or burst
    attack = idx == 0
    arc = song.head.contour[{"call": 0, "answer": 1, "echo": 0, "cross": 2, "coda": 3, "return": 0}[mode]]
    moving = 0 if idx == 0 else int(np.sign(prev - prev2))
    direction = -song.direction if reply or end else song.direction
    if burst and int(t / song.meter) % 2:
        direction *= -1
    lift = song.height * (1.15 if burst else 0.84 if end else 1.0)
    posture = song.center + (3 if burst else -1.9 if reply else -2.6 if end else 0)
    if opening or echo or recap:
        posture += -direction * 1.25
    walk = phase * 2 - 1
    force = (
        direction
        * lift
        * (
            float(arc[0]) * (-walk) * -0.48
            + float(arc[1]) * math.sin(math.pi * phase * 1.4)
            + float(arc[2]) * math.cos(math.pi * (idx - song.emphasis) * 0.8)
        )
    )
    target = posture + force + 1.8 * math.sin(t / 5.1 + song.grace)
    if attack:
        target = posture - direction * lift * 0.32 + 0.22 * (song.source(t) - song.center)
    elif idx == song.emphasis and not (end or reply):
        target = prev + direction * (4.4 + 0.34 * song.style)
    else:
        sign = -direction if phase > 0.52 else direction
        if abs(prev - prev2) >= 4:
            sign = -moving
        next_step = prev + sign * (1.75 + float(arc[3]) * level)
        target = target * 0.43 + next_step * 0.57
        if abs(prev - prev2) >= 4:
            target += moving * abs(float(arc[4]))
    if end:
        target -= phase * 2.1
    aim, energy, span, weights = m.attention(
        idx, song.theme if apply else [], k, shift, 0 if recap else 1 if echo else 2, phase, level
    )
    distance = (k - prev).abs()
    strong = 0.52 if weak else 1.08
    rootlt = (k - song.tonic) % 12
    homecad = (
        (rootlt == 0).float()
        + 0.72 * (rootlt == (3 if p.minor else 4)).float()
        + 0.38 * (rootlt == 7).float()
    )
    first = attack and opening
    z = torch.zeros_like(k)
    src = torch.exp(-0.5 * ((k - song.source(t)) / 3.6) ** 2)
    near_end = idx == count - 1
    goal = t + delta - 1e-6
    next_root, next_q = song.chord(goal)
    safe = m.stable[next_q, (k.long() - next_root) % 12]
    close = (distance <= 3).float() * (distance > 0).float()
    features = torch.stack(
        (
            -(k - target).abs().clamp_max(14) * (0.50 if not first else 0.33),
            -(((k - posture) / 7) ** 2),
            -distance * (0.3 if attack else 0.6),
            -torch.relu(distance - (7 if attack else 6)) * 0.85,
            stable * strong,
            allowed * (1.21 if weak else 0.65),
            song.home,
            safe * (0.9 if delta > 1.24 else 0.29 if near_end else 0.07),
            homecad if end and near_end else z,
            src,
            (k == prev).float() * (4.8 if prev == prev2 and idx >= 2 else 0.72 if near_end else 1),
            (k == prev2).float() * float(idx >= 2 and prev != prev2) * 0.58,
            homecad * 0.72 if first else z,
            aim * (0.86 if idx < 3 else 0.3) if reply or burst else z,
            aim if recap else z,
            close if near_end and not attack else z,
            aim if echo and idx < 4 else z,
            (k == resolve(song, t, posture - 2.5, prev)).float() if end and near_end else z,
        ),
        1,
    )
    logits = m(features)
    # Preserve the palette. A remembered note against a genuinely foreign chord may resolve differently.
    choice = draw(
        logits.numpy(),
        song.random(98, seed, idx),
        0.42 if recap else 0.57 if near_end else 0.68 + 0.10 * p.heat,
    )
    selected = int(k[choice])
    song.decisions.append(
        dict(
            t=round(t, 7),
            mode=mode,
            slot=idx,
            pitch=selected,
            target=round(target, 3),
            shift=shift,
            root=root,
            quality=q,
            query=weights,
            chosen=round(float(logits[choice]), 4),
            memory=round(float(features[choice, 14] * m.pitch[14]), 4),
            attack=velocity,
        )
    )
    return selected, energy, span


def cell(song, times, end, mode, seed, shift=0, breathe=False):
    if not times:
        return
    times = [t for t in times if t < song.end - 0.06]
    if not times:
        return
    count = len(times)
    prev = song.notes[-1].pitch if song.notes else song.center
    prev2 = song.notes[-2].pitch if len(song.notes) > 1 else prev
    history = []
    for idx, t in enumerate(times):
        phase = idx / max(1, count - 1)
        gap = times[idx + 1] - t if idx + 1 < count else end - t
        long = gap > 0.89
        is_end = idx == count - 1
        cross = mode == "cross"
        rest = mode in ("answer", "echo") and is_end
        level = math.sin(phase * math.pi)
        accent = (3 if idx == 0 else 0) + (5 if idx == song.emphasis else 0)
        accent += 3.4 * level - 4 * phase + (2 if t % 1 > 0.38 else 0)
        if cross:
            # Answer on the second measure, and alternate 3+2 with 2+3 inside five equal pulses.
            answering = bool(seed % 2)
            stress = (2 if answering else 3) if count == 5 else (count - 1 if answering else 0)
            accent += (4 if idx == 0 else -4) + (6 if idx == stress else 0)
            accent += -3.5 if answering else 1.0
        if mode == "return":
            accent += 2
        if mode == "coda":
            accent -= 7 * phase
        pitch0, ea, es = pitch(
            song, t, idx, count, mode, prev, prev2, phase, level, gap, shift, accent, seed
        )
        prev2, prev = prev, pitch0
        gate = 0.89 if long else 0.83
        if cross:
            gate = 0.62 if idx % 2 else 0.79
        elif rest:
            gate = 0.53
        elif idx == song.emphasis:
            gate = 0.93
        elif idx == 0 and not long:
            gate = 0.69
        if mode == "coda" and is_end:
            gate = 1.02
        if mode != "coda":
            gate *= float(song.head.pocket[4])
        duration = min(gap * 0.98, gap * gate + es * 0.25)
        if is_end and breathe:
            duration = min(duration, max(0.12, gap - 0.52))
        if is_end and not mode == "coda":
            duration = min(duration, 2.25 if not cross else 1.42)
        v, o = song.motion(
            t,
            "line",
            gap,
            accent + ea,
            level,
            phase,
            int(idx == 0),
            0,
            int(gap < 0.6),
            float(is_end),
            int(rest),
            np.sign(pitch0 - prev2),
            lock=cross,
        )
        song.add_note(t, "line", pitch0, v, o, duration)
        history.append(dict(beat=t, phase=phase, level=level, pitch=pitch0, accent=accent, length=duration))
    if mode == "call":
        song.theme = history


def pair_times(song, b, answer, feel):
    # Two cells with a shared pulse. Leave room for an answer at the end of even phrases.
    n = 3 if song.style != 3 or song.meter == 3 else 4
    first = cellule(song, b, n, answer)
    second = cellule(song, b + 1, 6 - n, True, True)
    return timing(song, b, first, feel) + timing(song, b + 1, second, feel)


def plan_lead(song, amount=1.0):
    """Phrase-level meter decisions. All segment lengths derive from the first-pass EOS."""
    p = song.p
    m = p.meter
    bars = int(song.end // m)
    feel = float(song.head.pocket[0])
    cell(song, pair_times(song, 0, False, feel), 2 * m, "call", 0)
    if len(song.theme) != 6:
        raise ValueError("Take too short for a two-bar theme")
    song.section(0, 2 * m, "主题", "", "call")
    first = max(2, math.ceil(2 * song.end / (3 * m)))
    last = max(first, bars - 3)
    if bars < 8:
        first = last = max(2, bars - 3)
    rb, shift = song.register_return(first, last)
    if rb + 2 > bars:
        rb = max(2, bars - 2)
    bridge = max(4, round((rb * 0.43) / 2) * 2)
    b = 2
    while b < rb:
        bars_left = rb - b
        span = min(2, bars_left)
        start = b * m
        at = (b + span) * m
        has_cross = bool(bridge <= b < rb - 1 and span == 2)
        late = bool((b - bridge) // 2 % 2)
        logits = song.head.pulse @ torch.tensor(
            [1.0, float(has_cross), float(late and has_cross), float(amount * has_cross), float(m == 3)]
        )
        mode = int(logits.argmax())
        if mode != 0:
            count = {3: (4, 5), 4: (3, 5), 5: (3, 4)}[m][mode - 1]
            for j in range(b, b + span):
                song.grid[j] = count
                times = [(j + i / count) * m for i in range(count)]
                offset = (song.chord(j * m)[0] - song.chord(0)[0] + 6) % 12 - 6
                cell(song, times, (j + 1) * m, "cross", j, offset, breathe=(j + 1 == rb))
            song.section(start, at, "交错 " + str(count) + " 对 " + str(m), f"{count}:{m}", "cross")
        else:
            reply = b % 4 == 2 or has_cross
            if span == 2:
                ts = pair_times(song, b, True, feel)
                # Answer the opening with space. Regroup longer runs instead of filling every eighth.
                if reply and (b == 2 or p.space > 0.52):
                    ts = ts[:-1] if song.p.activity > 0.52 else ts[1:-1]
                if not reply and b == 4:
                    ts = [start + x["beat"] for x in song.theme[:4]] + ts[4:]
                    ts = sorted(set(ts))
            else:
                ts = timing(song, b, cellule(song, b, 3, True), feel)
            offset = (song.chord(start)[0] - song.chord(0)[0] + 6) % 12 - 6
            breathe = b + span == rb or (b + span == bridge and rb > bridge)
            if breathe and len(ts) > 2 and at - ts[-1] < 0.78:
                ts = ts[:-1]
            cell(song, ts, at, "answer" if reply else "echo", b, offset, breathe=breathe)
            song.section(start, at, "回应" if reply else "主题变奏", "", "answer" if reply else "echo")
        b += span
    if (rb + 2) * m <= song.end:
        # Replay phase queries on the prior six keys with a measured lift on off-beats.
        reprise = [rb * m + x["beat"] + (0.025 if x["beat"] % 1 > 0.3 else 0) for x in song.theme]
        cell(song, reprise, (rb + 2) * m, "return", rb, shift)
        song.section(rb * m, (rb + 2) * m, "主题再现", "", "return")
    b = rb + 2
    if b * m < song.end - 0.0001:
        while (b + 2) * m < song.end - 0.1:
            t = timing(song, b, cellule(song, b, 3, True), feel)
            t += timing(song, b + 1, cellule(song, b + 1, 2, True), feel)
            cell(song, t, (b + 2) * m, "answer", b, 0)
            song.section(b * m, (b + 2) * m, "尾句", "", "answer")
            b += 2
        last = song.times["CHORD"][-1]
        ii = max(b * m, min(max(b * m, song.end - 1.86), last))
        slots = [b * m, b * m + 0.5 + (song.swing - 0.5) * feel, b * m + 1.35, b * m + 2.0, b * m + 3.55]
        tail = [float(t) for t in slots if t < ii - 0.47] + [float(ii)]
        cell(song, tail, song.end, "coda", b)
        song.section(b * m, song.end, "收束", "", "coda")
    if not song.form or abs(song.form[-1]["end"] - song.end) > 1e-5:
        raise ValueError("Incomplete form")
