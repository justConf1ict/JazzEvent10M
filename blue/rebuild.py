"""Recreate the model tensors in memory without reading any checkpoint or musical example."""

from __future__ import annotations

import json
import os

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import torch

from . import author, studio
from .archive import RELEASE, Bank
from .counterpoint_heads import CORE_ID, Refrain, crossing
from .format import Plan
from .network import ROOT
from .patch import apply


@torch.no_grad()
def rebuild():
    torch.set_num_threads(1)
    core = author.compile_model()
    for stage in studio.REVISIONS:
        stage(core)
    if core.fingerprint() != CORE_ID:
        raise ValueError(f"Base ID {core.fingerprint()} differs. Check NumPy, SciPy and BLAS versions.")
    head = Refrain().eval()
    crossing(head)
    bank = Bank(core, head)
    plan = Plan(**RELEASE["plan"])
    recipe = json.loads((ROOT / "blue" / "recipe.json").read_bytes())
    for number, step in enumerate(recipe, 1):
        bank, log = apply(bank, plan, step)
        print(f"Step {number:02d}  {log['changed']:>5} changed entries  {step['name']}")
    if bank.ids() != RELEASE["ids"]:
        raise ValueError("Rebuilt tensor or region fingerprints differ from the checkpoint")
    print("Model reconstructed from numerical rules. Core, head, region and joint fingerprints match.")
    return bank


if __name__ == "__main__":
    rebuild()
