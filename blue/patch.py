"""Reapply a user-written JSON edit on a private copy. No change to versioned banks or the network."""

from __future__ import annotations

import math
from copy import deepcopy

import torch

from . import counterpoint_heads as hd
from . import studio
from .format import QUAL, START
from .revise import Region

POCKET = ("swing", "walking", "hold", "reply", "legato", "release")
PULSE = ("plain", "first", "second")
WHEN = ("bias", "middle", "alternate", "intensity", "triple")
CONTOUR = ("call", "answer", "cross", "coda")
SHAPE = ("slope", "arch", "peak", "step", "contrary")
AXES = {
    "pitch": (hd.PITCH,),
    "rhythm": (hd.RHYTHM,),
    "pulse": (PULSE, WHEN),
    "pocket": (POCKET,),
    "expression": (hd.ROLES, hd.MOTION),
    "offset": (hd.ROLES, hd.MOTION),
    "contour": (CONTOUR, SHAPE),
    "memory_width": (("reprise", "echo", "reply"),),
    "memory_value": (("pitch", "accent", "duration"),),
    "recall": (("agreement", "root", "distance", "key", "register", "time"),),
    "stable": (QUAL, tuple(map(str, range(12)))),
    "passing": (QUAL, tuple(map(str, range(12)))),
}


def number(v):
    if type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 80:
        raise ValueError("Nonfinite or excessive edit")
    return float(v)


@torch.no_grad()
def set_head(head, name, val):
    field, *idx = name.split(".")
    axes = AXES[field]
    coords = tuple(a.index(k) for a, k in zip(axes, idx, strict=True))
    bank = getattr(head, field)
    item = bank[coords]
    old = float(item)
    item.fill_(number(val))
    if old == float(item):
        raise ValueError(f"Inert request {name}")
    return dict(op="set", name=name, tensor=field, coordinates=coords, before=old, after=float(item))


@torch.no_grad()
def change_core(m, cmd):
    op, *args, delta = cmd
    delta = number(delta)
    if not delta:
        raise ValueError("Zero change")
    if op == "gate":
        studio.gate(m, *args, delta)
    elif op == "shift":
        studio.shift(m, *args, delta)
    elif op == "query":
        studio.query_link(m, *args, delta)
    elif op == "relation":
        studio.relation(m, *args, delta)
    elif op == "transition":
        mode, root, quality, to_root, to_quality = args
        if not (root in range(12) and to_root in range(12)):
            raise ValueError("Root outside octave")
        row = START["harmony"] + 145 * ("major", "minor").index(mode) + 12 * root + QUAL.index(quality)
        axis = "ch_" + str(to_root * 12 + QUAL.index(to_quality))
        studio.revise(m.embedding.weight[row], studio.coordinate(axis) * delta)
    elif op == "quality":
        (q,) = args
        m.readout.bias[40 + QUAL.index(q) : 184 : 12].add_(delta)
    else:
        raise ValueError(op)
    return dict(op=op, scope=args, delta=delta)


def diff(old, new, family):
    changed = []
    for name, before in old.state_dict().items():
        after = new.state_dict()[name]
        if not torch.isfinite(after).all():
            raise ValueError("Non-finite weights")
        coords = torch.nonzero(before != after, as_tuple=False)
        if not len(coords):
            continue
        ix = tuple(coords.T)
        changed.append(
            dict(
                bank=family,
                parameter=name,
                shape=list(after.shape),
                changed=len(coords),
                indices=coords.tolist(),
                before=before[ix].tolist(),
                after=after[ix].tolist(),
            )
        )
    return changed


FIELDS = {"name", "reason", "opening", "before_line", "core", "head", "local", "region"}


@torch.no_grad()
def apply(base, p, edit):
    if not isinstance(edit, dict) or set(edit) - FIELDS:
        raise ValueError("Unknown edit fields")
    edited = deepcopy(base)
    commands = []
    row = START["harmony"] + 144 + 145 * int(p.minor)
    for root, q, amount in edit.get("opening", []):
        if type(root) is not int or not 0 <= root < 12 or q not in QUAL:
            raise ValueError("Expected relative root and known chord quality")
        value = number(amount)
        axis = studio.coordinate("ch_" + str(12 * root + QUAL.index(q)))
        studio.revise(edited.core.embedding.weight[row], axis * value)
        commands.append(dict(op="opening", row=row, root=root, quality=q, delta=value))
    row = START["line"] + 88
    for axis, amount in edit.get("before_line", {}).items():
        if not axis.startswith("line_"):
            raise ValueError("Not a line coordinate")
        value = number(amount)
        studio.revise(edited.core.embedding.weight[row], studio.coordinate(axis) * value)
        commands.append(dict(op="before_line", row=row, axis=axis, delta=value))
    for cmd in edit.get("core", []):
        commands.append(change_core(edited.core, cmd))
    for key, value in edit.get("head", {}).items():
        commands.append(set_head(edited.head, key, value))
    region = edited.window
    if "region" in edit or "local" in edit:
        if not edit.get("local") or "region" not in edit:
            raise ValueError("Please supply both region and local")
        info = edit["region"]
        if set(info) != {"start", "end", "role", "curve"}:
            raise ValueError("Unexpected region fields")
        if any(type(info[x]) not in (int, float) or not 0 <= info[x] <= 4096 for x in ("start", "end")):
            raise ValueError("Expected finite quarter-note offsets")
        region = Region(**info, bank=deepcopy(edited.head))
        for key, value in edit["local"].items():
            if not key.startswith("expression." + region.role + "."):
                raise ValueError("Only the selected velocity row can change")
            commands.append({**set_head(region.bank, key, value), "scope": "region"})
        edited.window = region
    edited.bind()
    changes = diff(base.core, edited.core, "core") + diff(base.head, edited.head, "head")
    if region is not None:
        changes += diff(base.window.bank if base.window else base.head, region.bank, "window_copy")
    if not commands or not changes or base.ids() == edited.ids():
        raise ValueError("No effective parameter edit")
    region_spec = {k: getattr(region, k) for k in ("start", "end", "role", "curve")} if region else None
    record = dict(
        proposal=edit,
        before=base.ids(),
        after=edited.ids(),
        region=region_spec,
        instructions=commands,
        changed=sum(x["changed"] for x in changes),
        tensors=changes,
    )
    return edited, record
