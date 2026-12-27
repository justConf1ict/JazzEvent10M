"""Autoregressive decoder. Every event including WAIT and EOS is a network choice."""

from __future__ import annotations

import math
from collections import Counter
from time import perf_counter

import numpy as np
import torch

from .format import ACT, PPQ, ROLES, TIME, Event, Plan
from .network import Blue
from .observe import State


def clip(x, lo, hi):
    return max(lo, min(hi, float(x)))


def select(scores, temp, rng):
    if not np.isfinite(scores).any():
        raise ValueError("No legal symbol")
    w = np.exp((scores.astype(np.float64) - max(scores)) / temp)
    n = float(w.sum())
    k = int(np.searchsorted(np.cumsum(w), float(rng.random()) * n, side="right"))
    k = min(k, len(scores) - 1)
    return k, float(w[k] / n)


def delays(t, values):
    beat = math.floor(t + 1e-7)
    swing = clip(values[23], 0.40, 0.78)
    free = clip(values[24], 0.075, 2.75)
    candidates = (
        np.array(
            [
                beat + 1,
                beat + swing,
                beat + 1 / 3,
                beat + 2 / 3,
                beat + 0.25,
                beat + 0.75,
                beat + 2,
                beat + 3,
                t + free,
            ]
        )
        - t
    )
    return candidates, swing


def decode(state, values, streams):
    if not np.isfinite(values).all():
        raise ArithmeticError("Invalid output")
    plan, t, n = state.p, state.t, len(state.out)
    kind, prob = select(values[:11], plan.heat, streams["event"])
    name = ACT[kind]
    trace = {"type_p": prob}
    args = {}
    if name == "WAIT":
        times, swing = delays(t, values)
        # An absolute within-beat destination already passed is not a future time.
        logits = np.where(times >= 1 / PPQ, values[11:20], -np.inf)
        k, p = select(logits, plan.heat, streams["wait"])
        args = dict(duration=float(times[k]), target=TIME[k], swing=swing if k == 1 else None)
        trace.update(choice=k, p=p)
    elif name == "CHORD":
        code, p = select(values[40:184], plan.heat, streams["chord"])
        args = dict(code=code)
        trace.update(choice=code, p=p)
    elif name in ROLES:
        j = ROLES.index(name)
        z = 184 + 88 * j
        pitch_scores = values[z : z + 88].copy()
        if plan.shift > 0:
            pitch_scores[-plan.shift :] = -np.inf
        if plan.shift < 0:
            pitch_scores[: -plan.shift] = -np.inf
        for key in state.notes:
            pitch_scores[key.pitch - plan.shift - 21] = -np.inf
        code, p = select(pitch_scores, plan.heat, streams[name])
        args = dict(
            pitch=code + plan.shift + 21,
            velocity=round(clip(values[25 + j], 1, 127)),
            duration=clip(values[30 + j], 0.085, 9.0),
            offset=round(clip(values[35 + j], -200, 200)),
            swing=state.swing,
        )
        trace.update(choice=code, p=p)
    elif name == "TEMPO":
        args = dict(value=round(clip(plan.bpm * (1 + float(values[20]) / 100), 30, 290), 3))
    elif name == "PEDAL":
        args = dict(value=round(clip(values[22], 0, 127)))
    elif name == "EXPR":
        args = dict(value=round(clip(values[21], 1, 127)))
    event = Event(n, "NOTE" if name in ROLES else name, t, name, **args)
    return event, trace


@torch.inference_mode()
def generate(model: Blue, plan: Plan, *, limit=4096, record=False, tap=None):
    chosen = {
        name: np.random.Generator(np.random.PCG64([plan.seed, j]))
        for j, name in enumerate(("event", "wait", "chord", *ROLES))
    }
    clock = perf_counter()
    state = State(plan, limit)
    prefix = model.cache(limit)
    trace = []
    for n in range(limit):
        inputs = [torch.as_tensor(x, device=model.device) for x in state.observe()]
        values = model(*inputs, prefix, tap).cpu().numpy()
        e, selection = decode(state, values, chosen)
        if record:
            trace.append(dict(i=n, **selection, logits=values.copy()))
        state.put(e)
        if e.action == "EOS":
            break
    else:
        raise RuntimeError(
            f"No EOS in {limit} events, last beat {state.t:g}, counts {Counter(e.kind for e in state.out)}"
        )
    if state.harmony is None or not state.line:
        raise RuntimeError("Missing harmonic or melodic response")
    return state.out, trace, perf_counter() - clock
