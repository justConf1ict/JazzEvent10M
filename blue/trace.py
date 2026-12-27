"""Local, read-only walkthrough of actual first-pass output and seeded draws."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from blue.format import ACT, NOTES, QUAL, ROLES, TIME, Plan, pitch_name
from blue.observe import State

from .sampling import inspect
from .tables import ACTIONS

TEMPLATE = Path(__file__).with_name("inspect.html")


def read(path):
    return json.loads(path.read_bytes())


def pack(directory):
    raw = read(directory / "Piano.raw.json")
    p = Plan(**raw["plan"])
    matrix = np.load(directory / "Transformer.npy", allow_pickle=False)
    meta = read(directory / "Sequence.json")
    if (
        meta["plan"] != raw["plan"]
        or meta["shape"] != list(matrix.shape)
        or meta["weights"]["core"] != raw["weights"]
    ):
        raise ValueError("Trace does not match performance")
    readings = []
    for obs in inspect(raw, matrix):
        e = raw["events"][obs["i"]]
        readings.append(
            [
                obs[k]
                for k in (
                    "beat",
                    "action",
                    "draw",
                    "detail_stream",
                    "detail_draw",
                    "detail_index",
                    "detail_prob",
                    "value",
                )
            ]
            + [e.get("target"), e.get("velocity"), e.get("offset"), e.get("duration")]
        )
    return dict(
        plan=raw["plan"],
        steps=readings,
        rev=meta["revision"],
        manual=bool(meta.get("manual")),
        shift=p.shift,
        weights=raw["weights"],
        shape=meta["shape"],
        matrix=base64.b64encode(matrix.astype("<f4", copy=False).tobytes()).decode(),
        ids=State(p, 4096).observe()[0].tolist(),
    )


def build(dirs, out, listen=False):
    data = dict(
        cases=[pack(f) for f in dirs],
        actions=list(ACT),
        labels=ACTIONS,
        roles=ROLES,
        qual=QUAL,
        time=TIME,
        keys=[pitch_name(n) for n in range(21, 109)],
        roots=NOTES,
    )
    if len(dirs) == 2:
        left, right = data["cases"]
        data["branch"] = next(
            i
            for i, (a, b) in enumerate(zip(left["steps"], right["steps"]))
            if (a[1], a[5], a[7]) != (b[1], b[5], b[7])
        )
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    template = TEMPLATE.read_text(encoding="utf-8")
    anchor = '<a href="Listen.html">回到试听页</a>' if listen else ""
    out.write_text(
        template.replace("@@LINK@@", anchor).replace("@@DATA@@", text), encoding="utf-8", newline="\n"
    )
