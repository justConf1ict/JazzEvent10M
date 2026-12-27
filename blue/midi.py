"""Event and physical key clocks. A common 960-PPQ piano channel retains the full tempo map."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

import mido

from .format import PPQ, Event, Plan


def digest(data: bytes):
    return hashlib.sha256(data).hexdigest()


def sequence(plan: Plan, events: list[Event], label="Blue", fingerprint=""):
    if not events or events[-1].kind != "EOS" or any(e.kind == "EOS" for e in events[:-1]):
        raise ValueError("One real EOS required")
    group = defaultdict(list)
    out = []
    clock = 0.0
    for j, e in enumerate(events):
        if e.i != j or abs(e.beat - clock) > 1e-7:
            raise ValueError("Invalid WAIT timeline")
        a = e.document(plan)
        a["tick"] = max(0, round(e.beat * PPQ) + (e.offset or 0))
        if e.kind == "NOTE":
            group[e.pitch].append(a)
            a["end"] = a["tick"] + max(1, round(e.duration * PPQ))
        if e.kind == "WAIT":
            clock += e.duration
        out.append(a)
    # The same physical key cannot remain down through its next strike.
    corrections = 0
    for notes in group.values():
        notes.sort(key=lambda a: a["tick"])
        for a, b in zip(notes, notes[1:]):
            if b["tick"] == a["tick"]:
                raise ValueError("Two strikes at the identical key tick")
            if a["end"] >= b["tick"]:
                a["end"] = max(a["tick"] + 1, b["tick"] - 1)
                corrections += 1
    last = max(t.get("end", t["tick"]) for t in out)
    tempos = [(a["tick"], mido.bpm2tempo(a["value"])) for a in out if a["kind"] == "TEMPO"]
    if not tempos or tempos[0][0] != 0:
        raise ValueError("Model did not supply initial tempo")
    ticks = [0]
    usec = [500000]
    totals = [0]
    for t, val in tempos:
        totals.append(totals[-1] + (t - ticks[-1]) * usec[-1])
        ticks.append(t)
        usec.append(val)

    def seconds(t):
        j = bisect_right(ticks, t) - 1
        return round((totals[j] + (t - ticks[j]) * usec[j]) / (PPQ * 1_000_000), 9)

    for a in out:
        a["time"] = seconds(a["tick"])
        if "end" in a:
            a["off"] = seconds(a["end"])
    return {
        "title": label,
        "weights": fingerprint,
        "plan": plan.document(),
        "meter": plan.meter,
        "ppq": PPQ,
        "seconds": seconds(last),
        "end_tick": last,
        "eos_beat": clock,
        "key_release_adjustments": corrections,
        "events": out,
    }


def track(rows, last):
    result = mido.MidiTrack()
    cursor = 0
    for at, priority, e in sorted(rows, key=lambda z: z[:2]):
        if at < cursor:
            raise ValueError("negative time")
        result.append(e.copy(time=at - cursor))
        cursor = at
    if cursor > last:
        raise ValueError("tail")
    result.append(mido.MetaMessage("end_of_track", time=last - cursor))
    return result


def encode(document):
    meta = [
        (0, 0, mido.MetaMessage("track_name", name=document["title"])),
        (0, 1, mido.MetaMessage("time_signature", numerator=document["meter"], denominator=4)),
    ]
    keys = [
        (0, 0, mido.MetaMessage("track_name", name="Solo Piano")),
        (0, 1, mido.Message("program_change", program=0)),
    ]
    pedal = 0
    for e in document["events"]:
        t = e["tick"]
        name = e["kind"]
        if name == "NOTE":
            keys.append((t, 6, mido.Message("note_on", note=e["pitch"], velocity=e["velocity"])))
            keys.append((e["end"], 3, mido.Message("note_off", note=e["pitch"], velocity=0)))
        elif name == "TEMPO":
            meta.append((t, 2, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(e["value"]))))
        elif name == "CHORD":
            meta.append((t, 3, mido.MetaMessage("marker", text=e["label"])))
        elif name in ("PEDAL", "EXPR"):
            if name == "PEDAL":
                pedal = e["value"]
            keys.append(
                (
                    t,
                    2,
                    mido.Message("control_change", control=64 if name == "PEDAL" else 11, value=e["value"]),
                )
            )
    last = document["end_tick"]
    if pedal:
        keys.append((last, 8, mido.Message("control_change", control=64, value=0)))
    midi = mido.MidiFile(type=1, ticks_per_beat=PPQ)
    midi.tracks.extend((track(meta, last), track(keys, last)))
    b = BytesIO()
    midi.save(file=b)
    return b.getvalue()


def verify(data: bytes, document=None):
    midi = mido.MidiFile(file=BytesIO(data))
    if midi.type != 1 or midi.ticks_per_beat != PPQ or len(midi.tracks) != 2:
        raise ValueError("Bad format")
    tick = 0
    active = {}
    pedal = 0
    duration = 0
    tempo = 500000
    notes = []
    cc = []
    tempo_map = []
    harm = []
    for msg in mido.merge_tracks(midi.tracks):
        tick += msg.time
        duration += msg.time * tempo
        if getattr(msg, "channel", 0) != 0:
            raise ValueError("Not a single piano channel")
        if msg.type == "set_tempo":
            tempo = msg.tempo
            tempo_map.append((tick, tempo))
            if not 29.99 <= mido.tempo2bpm(tempo) <= 290.01:
                raise ValueError("Tempo range")
        if msg.type == "marker":
            harm.append((tick, msg.text))
        if msg.type == "control_change":
            cc.append((tick, msg.control, msg.value))
            if msg.control == 64:
                pedal = msg.value
        if msg.type == "note_on" and msg.velocity:
            if not 21 <= msg.note <= 108 or msg.note in active:
                raise ValueError("Piano key")
            active[msg.note] = tick, msg.velocity
        elif msg.type in ("note_on", "note_off"):
            if msg.note not in active:
                raise ValueError("Orphan release")
            a, v = active.pop(msg.note)
            if a >= tick:
                raise ValueError("Nonpositive duration")
            notes.append((a, tick, msg.note, v))
    if not notes or active or pedal or not tempo_map or tempo_map[0][0]:
        raise ValueError("Unclosed take")
    seconds = duration / (PPQ * 1_000_000)
    if document:
        es = document["events"]
        expected = [(e["tick"], e["end"], e["pitch"], e["velocity"]) for e in es if e["kind"] == "NOTE"]
        targets = [
            (e["tick"], 64 if e["kind"] == "PEDAL" else 11, e["value"])
            for e in es
            if e["kind"] in ("EXPR", "PEDAL")
        ]
        if next((v for _, c, v in targets[::-1] if c == 64), 0):
            targets.append((document["end_tick"], 64, 0))
        if Counter(notes) != Counter(expected) or targets != cc:
            raise ValueError("Key/controller mismatch")
        if [(e["tick"], mido.bpm2tempo(e["value"])) for e in es if e["kind"] == "TEMPO"] != tempo_map:
            raise ValueError("Tempo mismatch")
        if [(e["tick"], e["label"]) for e in es if e["kind"] == "CHORD"] != harm:
            raise ValueError("Harmony mismatch")
        if tick != document["end_tick"] or abs(document["seconds"] - seconds) > 1e-8:
            raise ValueError("Clock mismatch")
    return dict(
        sha256=digest(data),
        seconds=round(seconds, 8),
        notes=len(notes),
        tempos=len(tempo_map),
        chords=len(harm),
        pedal_events=sum(c == 64 for _, c, _ in cc),
        expressions=sum(c == 11 for _, c, _ in cc),
        end=tick,
    )


def write(doc, base: Path):
    data = encode(doc)
    stats = verify(data, doc)
    payload = (json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False) + "\n").encode("utf8")
    base.parent.mkdir(parents=True, exist_ok=True)
    files = {base.with_suffix(".mid"): data, base.with_suffix(".json"): payload}
    for path, b in files.items():
        if path.exists() and path.read_bytes() != b:
            raise FileExistsError(path)
    for path, b in files.items():
        if not path.exists():
            path.write_bytes(b)
    verify(base.with_suffix(".mid").read_bytes(), json.loads(base.with_suffix(".json").read_bytes()))
    return stats
