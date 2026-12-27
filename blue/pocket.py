"""Voicing and hand coordination for a second pass. Never replace the backbone's harmony or tempo."""

from __future__ import annotations

import itertools
import math
from dataclasses import replace

import numpy as np
import torch

from .edit import events_from
from .format import PPQ, Event
from .midi import encode, sequence, verify
from .theme import Song, plan_lead
from .vocabulary import PALETTE


def near(pc, center, low, high):
    variants = [v for v in range(low, high + 1) if v % 12 == pc % 12]
    return min(variants, key=lambda x: abs(x - center))


def sustained_melody(melody, t):
    return [
        e.pitch for e in melody if e.beat - 0.23 < t < e.beat + e.duration + 0.03 or (t < e.beat < t + 0.43)
    ]


def bass_line(song):
    p = song.p
    m = p.meter
    events = []
    for bar in range(math.ceil(song.end / m)):
        start = bar * m
        active = bar in song.grid
        beats = range(m) if active else [0]
        if not active:
            space = song.random(401, bar).random()
            if start + m < song.end and space < 0.26 + p.bass * 0.84:
                beats = [0, 2 if m == 4 else 3 if m == 5 else 1]
        for j in beats:
            if start + j < song.end - 0.14:
                events.append((start + j, j, active))
    # The cross-rhythm bass is an unbroken n-pulse ostinato. Outside it follow passing changes as well.
    for t in song.times["CHORD"]:
        if (
            int(t // m) not in song.grid
            and t < song.end - 0.3
            and not any(abs(u - t) < 0.58 for u, _, _ in events)
        ):
            events.append((t, 0, False))
    events.sort()
    last = 40
    result = []
    contour = float(song.head.pocket[1])
    for i, (t, j, cross) in enumerate(events):
        next_t = events[i + 1][0] if i + 1 < len(events) else song.end
        gap = next_t - t
        root, q = song.chord(t + 0.03)
        alt = 7 if 7 in PALETTE[q][2] else 6 if 6 in PALETTE[q][2] else 8
        low = near(root, 38 + 0.17 * (last - 40), 31, 45)
        ref = song.prior("bass", t)
        if not j or song.chord(t - 0.18) != song.chord(t + 0.03):
            key = low
        elif cross:
            if j == 1 or j == 3 and m > 4:
                key = low + alt
            elif j == m - 1:
                to_root = song.chord(t + 1.04)[0]
                options = [
                    near(to_root - 1, 42, 33, 50),
                    near(to_root + 1, 42, 33, 50),
                    near(root + alt, 43, 35, 50),
                ]
                key = min(options, key=lambda x: abs(last - x) + 0.7 * abs(x - 42) + 4 * (x == last))
            else:
                key = near(root, low + 11, 35, 52)
        elif ref and ref["beat"] >= t - 0.27 and ref["pitch"] != last:
            key = near(ref["pitch"], 42, 33, 49)
        else:
            key = near(root + alt, 42, 33, 48)
        last = key
        strong = int(j == 0)
        accent = 8 if strong else -3 if j % 2 else 1
        vel, delay = song.motion(
            t,
            "bass",
            gap,
            accent + 2 * int(cross),
            0,
            0,
            strong,
            0,
            int(cross),
            int(i == len(events) - 1),
            0,
            -1,
            lock=cross,
        )
        if cross:
            length = gap * (contour if strong else 0.49 if j % 2 else 0.63)
        else:
            length = min(gap * 0.83, 2.42 if strong else 1.32)
            if i == len(events) - 1:
                length = gap * 0.96
        result.append(song.add_note(t, "bass", key, vel, delay, length))
    return result


def comp_times(song):
    m = song.meter
    rhythm = []
    markings = []
    gain = float(song.head.pocket[3])
    for b in range(math.ceil(song.end / m)):
        start = b * m
        if b in song.grid:
            # 3+3+2 eighths in a four-beat measure. This is a grouping, independent of the other two clocks.
            grouping = {3: (3, 3), 4: (3, 3, 2), 5: (3, 2, 2, 3)}[m]
            times = [start + x * 0.5 for x in itertools.accumulate((0, *grouping[:-1]))]
            for k, t in enumerate(times):
                rhythm.append((float(t), k == 0, True, k))
            markings.append(dict(bar=b, groups=grouping, beats=times))
            continue
        changes = [t for t in song.times["CHORD"] if start - 0.00001 <= t < start + m - 0.0001]
        if not changes:
            changes = [start + min(1.0, m * 0.2)]
        for k, t in enumerate(changes):
            # Light afterbeat instead of always striking along with the bass.
            if (
                b != 0
                and k == 0
                and b % 4 in (1, 3)
                and t == start
                and t + m < song.end
                and len(changes) == 1
            ):
                t += float(song.swing) * 0.86
            if t < song.end - 0.21:
                rhythm.append((t, True, False, 0))
        if len(changes) == 1 and start + m < song.end - 0.2:
            rng = song.random(512, b)
            if rng.random() < 0.47 * gain + 0.24 * song.p.activity:
                t = start + (m - 2) + float(song.swing)
                if t - changes[0] > 0.73:
                    rhythm.append((t, False, False, 1))
    song.groups = markings
    return sorted(rhythm)


def inner_voices(song, lead, low):
    prev = (54, 60)
    rhythm = comp_times(song)
    breadth = float(song.head.pocket[2])
    for i, (t, strong, cross, ordinal) in enumerate(rhythm):
        root, q = song.chord(t + 0.045)
        guide, colors, _ = PALETTE[q]
        active = sustained_melody(lead, t)
        lo = [x.pitch for x in low if x.beat - 0.09 <= t < x.beat + x.duration + 0.04]
        hi_limit = min([68, *[a - 2 for a in active]])
        low_limit = max([46, *[x + 2 for x in lo]])
        # Check both inversions, keep guide tones under the tune. Actual bass comes from a separate path.
        candidates = []
        prior = song.prior("shell", t)
        center = 53 if not prior else 53 * 0.76 + 0.24 * prior["pitch"]
        for k in range(low_limit, min(hi_limit, 62) + 1):
            if (k - root) % 12 not in guide:
                continue
            for n in range(k + 3, min(k + 11, hi_limit) + 1):
                if (n - root) % 12 not in guide or (n - k) % 12 == 0:
                    continue
                cost = (
                    abs(k - center) + 0.65 * abs(n - 60) + 0.54 * abs(k - prev[0]) + 0.5 * abs(n - prev[1])
                )
                candidates.append((cost, k, n))
        if candidates:
            _, a, z = min(candidates)
            prev = (a, z)
            keys = [a, z]
        else:
            choices = [k for k in range(low_limit, min(64, hi_limit) + 1) if (k - root) % 12 in guide]
            if not choices:
                choices = [
                    k for k in range(47, min(64, hi_limit) + 1) if (k - root) % 12 in guide and k not in lo
                ]
            if not choices:
                continue
            keys = [min(choices, key=lambda k: abs(k - 56))]
        if cross and ordinal > 0:
            # Alternating single guide notes make the syncopation audible through the other parts.
            keys = [keys[ordinal % len(keys)]]
        elif len(keys) == 2 and strong and (i % 3 == 0 or q in (6, 7, 10, 11) or i == len(rhythm) - 1):
            extras = [
                x
                for x in range(keys[-1] + 3, min(keys[0] + 14, hi_limit, 68) + 1)
                if (x - root) % 12 in colors
            ]
            if extras:
                keys.append(min(extras, key=lambda k: (colors.index((k - root) % 12), abs(k - 63))))
        gap = (rhythm[i + 1][0] if i + 1 < len(rhythm) else song.end) - t
        if gap <= 0.08:
            continue
        for j, k in enumerate(keys):
            role = ("shell", "upper", "color")[j]
            if cross and not strong:
                accent = 7 - ordinal * 1.3
            elif cross:
                accent = -3
            else:
                accent = 2 if strong else -1
            # Keep space under the head and avoid doubled top notes.
            if not cross and len(active) > 0:
                accent -= 1.5
            velocity, off = song.motion(
                t,
                role,
                gap,
                accent,
                0,
                0,
                int(strong),
                1,
                int(cross),
                int(i == len(rhythm) - 1),
                0,
                0,
                lock=cross,
            )
            gate = (0.42 if not strong else 0.64) * breadth if cross else 1.44 * breadth if strong else 0.38
            dur = min(gate, gap * 0.82)
            if not cross and i == len(rhythm) - 1:
                dur = gap * 0.98
            song.add_note(t, role, k, velocity, off, dur)


def pedals(song):
    # Keep source depth and timing in lyrical passages. Release early to articulate independent pulses.
    pool = []
    m = song.meter
    dry = float(song.head.pocket[5])
    for e in song.lanes["PEDAL"]:
        t = e["beat"]
        if int(t // m) in song.grid or any(t < b * m <= t + 0.47 for b in song.grid):
            continue
        value = int(e["value"])
        pool.append((float(t), value))
        if value >= 64:
            cap = t + min(1.76, 0.86 + song.p.pedal * 0.97)
            if cap < song.end and cap < next((x for x in song.times["PEDAL"] if x > t), song.end):
                pool.append((cap, 0))
    for b in song.grid:
        t = b * m
        if b - 1 not in song.grid:
            pool.append((float(t - 0.47), 0))
        pool.extend(
            ((float(t), 0), (float(t + 0.035), round(78 + song.p.pedal * 34)), (float(t + 0.12 + dry), 0))
        )
    pool.append((song.end, 0))
    last = None
    out = []
    for t, v in sorted(pool):
        if v != last:
            out.append(Event(0, "PEDAL", t, "PEDAL", value=v))
            last = v
    return out


def serial(song):
    # Keep all chart and conductor events untouched. Only the piano part changes.
    base = [e for e in events_from(song.doc) if e.kind in ("CHORD", "TEMPO", "EXPR")]
    rank = {"CHORD": 0, "TEMPO": 1, "EXPR": 2, "PEDAL": 3, "NOTE": 4, "EOS": 5}
    score = base + pedals(song) + song.notes + [Event(0, "EOS", song.end, "EOS")]
    score.sort(key=lambda e: (e.beat, rank[e.kind]))
    events = []
    t = 0.0
    for e in score:
        if e.beat > t + 1e-9:
            events.append(Event(len(events), "WAIT", t, "WAIT", duration=float(e.beat - t), target="free"))
            t = e.beat
        # 5/3 and 1+2/3 can differ by one float ULP. Coalesce WAITs without replacing
        # an exact source conductor timestamp with an adjacent voice's representation.
        if e.kind in ("CHORD", "TEMPO", "EXPR"):
            events.append(replace(e, i=len(events)))
        else:
            events.append(replace(e, i=len(events), beat=t))
    doc = sequence(song.p, events, song.doc["title"], song.weight_id)
    for kind in ("CHORD", "TEMPO", "EXPR"):

        def projection(d):
            return [(e["tick"], e.get("code"), e.get("value")) for e in d["events"] if e["kind"] == kind]

        if projection(doc) != projection(song.doc):
            raise ValueError(kind + " changed")
    verify(encode(doc), doc)
    return doc


def audit_grid(song, doc):
    measures = []
    for b, k in song.grid.items():
        m = song.meter
        start = b * m
        end = start + m
        row = dict(bar=b + 1, ratio=f"{k}:{m}")
        for r, count in (("line", k), ("bass", m)):
            part = [e for e in doc["events"] if e["action"] == r and start - 1e-7 <= e["beat"] < end - 1e-7]
            if len(part) != count:
                raise ValueError("Wrong layer count")
            expected = np.arange(count) * m / count
            error = np.array([e["tick"] / PPQ - start for e in part]) - expected
            if max(abs(error)) > 0.065:
                raise ValueError("Pulse placement")
            row[r] = [int(e["tick"]) for e in part]
            row[r + "_max_tick_error"] = round(float(max(abs(error)) * PPQ), 2)
        support = [
            e for e in doc["events"] if e["action"] == "shell" and start - 1e-7 <= e["beat"] < end - 1e-7
        ]
        row["comp"] = [e["tick"] for e in support]
        measures.append(row)
    return measures


@torch.inference_mode()
def perform(doc, model, amount=1.0, *, region=None):
    if not 0 <= amount <= 1:
        raise ValueError("rhythmic intensity")
    song = Song(doc, model, region)
    plan_lead(song, amount)
    lead = list(song.notes)
    low = bass_line(song)
    inner_voices(song, lead, low)
    out = serial(song)
    audit = {
        "source": doc["weights"],
        "weights": song.weight_id,
        "count_head": model.count(),
        "form": song.form,
        "number_of_bars_with_counterpulse": len(song.grid),
        "grid": audit_grid(song, out),
        "groups": song.groups,
        "phrase": song.theme,
        "return": song.key_commands,
        "choices": song.decisions,
        "preserved": ["CHORD", "TEMPO", "EXPR"],
    }
    return out, audit
