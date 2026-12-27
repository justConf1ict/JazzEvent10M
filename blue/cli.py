"""Generate solo piano MIDI from the included local weights. No DAW or network required."""

from __future__ import annotations

import argparse
import json
import secrets
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from . import midi
from .archive import RELEASE, load_bank, load_core, verify_all
from .format import ROOTS, Plan
from .generate import generate
from .tables import ROWS, write_csv

CONTROLS = ("bpm", "swing", "activity", "color", "space", "bass", "touch", "pedal", "behind", "heat")


def put(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(obj, stream, ensure_ascii=False, allow_nan=False, indent=1)
        stream.write("\n")


def choose(args):
    seed = secrets.randbits(30) if args.seed is None else args.seed
    params = dict(RELEASE["plan"], seed=seed)
    for key in (*CONTROLS, "tonic", "span", "phrase"):
        if (value := getattr(args, key)) is not None:
            params[key] = value
    return Plan(**params)


def score_to_files(folder, stem, doc):
    packet = midi.encode(doc)
    stats = midi.verify(packet, doc)
    with (folder / (stem + ".mid")).open("xb") as stream:
        stream.write(packet)
    put(folder / ("Piano.raw.json" if stem == "Raw" else stem + ".json"), doc)
    return stats


def export(folder, plan, *, raw_only=False, trace=True, edits=None):
    """The raw-only path never constructs or calls the performance model."""
    if raw_only and edits is not None:
        raise ValueError("Choose either --raw-only or --edits")
    if raw_only:
        core = load_core()
        ids = {"core": core.fingerprint()}
    else:
        from .pocket import perform

        bank = load_bank()
        if edits is not None:
            from .patch import apply

            request = json.loads(Path(edits).read_bytes())
            if not isinstance(request, dict):
                raise ValueError("Expected an edit object")
            bank, log = apply(bank, plan, request)
            put(folder / "ManualPatch.json", log)
        core = bank.core
        ids = bank.ids()

    events, steps, _ = generate(core, plan, record=trace)
    raw = midi.sequence(plan, events, str(plan.seed), ids["core"])
    stats = {"Raw": score_to_files(folder, "Raw", raw)}
    if not raw_only:
        piano, audit = perform(raw, bank.head, region=bank.window)
        if piano["weights"] != ids["performance"] or audit["source"] != raw["weights"]:
            raise ValueError("Performance provenance mismatch")
        stats["Piano"] = score_to_files(folder, "Piano", piano)
        put(folder / "Piano.audit.json", audit)
    metadata = dict(
        snapshot="Ferry",
        revision=11,
        plan=plan.document(),
        weights=ids,
        manual=edits is not None,
        shape=[len(raw["events"]), 624],
        axes=ROWS,
        dtype="float32",
        trace=trace,
        versions=stats,
        order="Row i corresponds to Piano.raw.json event i before the optional performance pass.",
    )
    put(folder / "Sequence.json", metadata)
    if trace:
        from .sampling import export as export_sampling
        from .trace import build

        rows = np.stack([s["logits"] for s in steps])
        np.save(folder / "Transformer.npy", rows, allow_pickle=False)
        write_csv(folder / "01-Transformer.csv", raw)
        if not raw_only:
            write_csv(folder / "02-Piano.csv", piano, audit["form"])
        export_sampling(folder, raw, rows)
        build([folder], folder / "Sequence.html")
    return metadata


def create(destination, plan, **options):
    """Commit one complete take without replacing an existing take."""
    path = Path(destination).absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Pick a new output directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".piano-", dir=path.parent) as tmp:
        stage = Path(tmp) / "take"
        stage.mkdir()
        result = export(stage, plan, **options)
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        stage.rename(path)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="Check the R11 file and all of its tensor IDs, then exit"
    )
    parser.add_argument("--seed", type=int, help="0 through 2**48-1. A new seed is chosen if omitted")
    parser.add_argument("--out", type=Path, help="New directory, defaults to takes/<timestamp>-R11-<seed>")
    parser.add_argument("--bars", type=int, dest="span", help="Target length, 5 to 72 bars")
    parser.add_argument("--tonic", choices=tuple(ROOTS))
    parser.add_argument("--phrase", type=int, help="Phrase length in bars, 2 to 8")
    for key in CONTROLS:
        parser.add_argument("--" + key, type=float)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--raw-only", action="store_true", help="Use just one core and skip the second pass")
    mode.add_argument("--edits", type=Path, help="Apply a local JSON parameter recipe to an in-memory copy")
    parser.add_argument(
        "--no-trace", action="store_true", help="Skip the HTML, NPY and CSV inspection files"
    )
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    try:
        if args.verify:
            verify_all()
            return
        plan = choose(args)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        directory = args.out or Path("takes") / f"{stamp}-R11-{plan.seed}"
        print(f"R11  seed={plan.seed}  {plan.tonic}  {plan.meter}/4  {plan.bpm:g} BPM", flush=True)
        result = create(directory, plan, raw_only=args.raw_only, trace=not args.no_trace, edits=args.edits)
    except ModuleNotFoundError as error:
        if error.name == "scipy":
            parser.error("Install requirements-author.txt for manual editing.")
        raise
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.error(str(error))
    for stem, stats in result["versions"].items():
        print(f"{stem}.mid  {stats['notes']} notes  {stats['seconds']:.2f}s  {stats['sha256']}")
    print(directory.resolve())
