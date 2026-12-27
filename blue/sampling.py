"""Forensic replay of the unchanged event sampler using the actual logged network rows."""

from __future__ import annotations

import csv

import numpy as np

from blue.format import ACT, ROLES, Plan
from blue.generate import decode
from blue.observe import State

STREAMS = ("event", "wait", "chord", *ROLES)


class Tape:
    def __init__(self, seed, index):
        self.rng = np.random.Generator(np.random.PCG64([seed, index]))
        self.last = None

    def random(self):
        self.last = float(self.rng.random())
        return self.last


def inspect(doc, rows):
    p = Plan(**doc["plan"])
    streams = {n: Tape(p.seed, i) for i, n in enumerate(STREAMS)}
    state = State(p, 4096)
    if rows.shape != (len(doc["events"]), 624) or rows.dtype != np.float32:
        raise ValueError("Invalid recording")
    for expected, y in zip(doc["events"], rows, strict=True):
        e, selection = decode(state, y, streams)
        if not all(expected[k] == v for k, v in e.document(p).items()):
            raise ValueError(f"Sampling mismatch at {e.i}")
        w = np.exp((y[:11].astype("float64") - max(y[:11])) / p.heat)
        prob = w / w.sum()
        lo_i = ACT.index(e.action)
        lo = float(prob[:lo_i].sum())
        hi = float(prob[: lo_i + 1].sum())
        u = streams["event"].last
        if not lo - 1e-14 <= u < hi + 1e-14:
            raise ValueError(f"Interval mismatch at {e.i}")
        stream = e.action.lower() if "choice" in selection else None
        yield dict(
            i=e.i,
            beat=e.beat,
            action=e.action,
            draw=u,
            lo=lo,
            hi=hi,
            prob=selection["type_p"],
            detail_stream=stream,
            detail_draw=streams[stream].last if stream else None,
            detail_index=selection.get("choice"),
            detail_prob=selection.get("p"),
            value=expected.get("label", expected.get("value", expected.get("duration", ""))),
            probabilities=prob.tolist(),
        )
        state.put(e)


def export(folder, doc, rows):
    with (folder / "03-Sampling.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "索引",
                "位置 拍",
                "动作",
                "动作随机数",
                "区间下界",
                "区间上界",
                "动作概率",
                "细分流",
                "细分随机数",
                "细分索引",
                "细分概率",
                "结果",
                *("P " + n for n in ACT),
            ]
        )
        for r in inspect(doc, rows):
            writer.writerow(
                [
                    r[k]
                    for k in (
                        "i",
                        "beat",
                        "action",
                        "draw",
                        "lo",
                        "hi",
                        "prob",
                        "detail_stream",
                        "detail_draw",
                        "detail_index",
                        "detail_prob",
                        "value",
                    )
                ]
                + r["probabilities"]
            )
