"""Load and verify the one self-contained R11 checkpoint."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import torch

from . import counterpoint_heads as hd
from .network import ROOT, Blue
from .revise import Region

RELEASE = json.loads((ROOT / "release.json").read_bytes())
CHECKPOINT = ROOT / "JazzEvent10M-R11.pt"


def tensor_id(module):
    h = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        h.update(name.encode())
        h.update(tensor.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _read(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != RELEASE["sha256"]:
            raise ValueError("Checkpoint hash mismatch. Use the R11 file supplied with this checkout.")
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if set(data) != {"core", "head", "region"}:
        raise ValueError("Expected one core and its two performance parameter groups")
    return data


def _assign(module, state, field, label):
    for name, expected in module.state_dict().items():
        v = state.get(name)
        if (
            not isinstance(v, torch.Tensor)
            or v.dtype != torch.float32
            or expected.shape != v.shape
            or not torch.isfinite(v).all()
        ):
            raise ValueError(f"Invalid tensor {field}.{name}")
    module.load_state_dict(state, strict=True, assign=True)
    if module.count() != RELEASE["counts"][field] or tensor_id(module) != RELEASE["ids"][label]:
        raise ValueError(f"Invalid parameter group {field}")
    return module.requires_grad_(False).eval()


def _core(data):
    with torch.device("meta"):
        core = Blue()
    return _assign(core, data["core"], "core", "core")


def load_core(path=CHECKPOINT):
    """Only instantiate the Transformer. Do not construct or run the performance model."""
    return _core(_read(path))


@dataclass
class Bank:
    core: Blue
    head: hd.Refrain
    window: Region | None = None

    def bind(self):
        """Keep the two performance groups bound to the current core after a manual edit."""
        key = self.core.fingerprint()
        self.head.core_id = key
        if self.window:
            self.window.bank.core_id = key

    def ids(self):
        key = self.core.fingerprint()
        if self.head.core_id != key or (self.window and self.window.bank.core_id != key):
            raise ValueError("Mismatched core and performance IDs")
        return dict(
            core=key,
            head_tensor=tensor_id(self.head),
            joint=self.head.fingerprint(),
            window_tensor=tensor_id(self.window.bank) if self.window else None,
            performance=self.window.fingerprint(self.head) if self.window else self.head.fingerprint(),
        )


def load_bank(path=CHECKPOINT):
    data = _read(path)
    core = _core(data)
    key = core.fingerprint()
    head = _assign(hd.Refrain(key), data["head"], "head", "head_tensor")
    local = _assign(hd.Refrain(key), data["region"], "region", "window_tensor")
    bank = Bank(core, head, Region(**RELEASE["region"], bank=local))
    if bank.ids() != RELEASE["ids"]:
        raise ValueError("The performance region or checkpoint has changed")
    return bank


def verify_all():
    bank = load_bank()
    print(CHECKPOINT.name, RELEASE["sha256"])
    print(
        "Transformer",
        bank.core.count(),
        "Performance",
        bank.head.count(),
        "Region",
        bank.window.bank.count(),
    )
