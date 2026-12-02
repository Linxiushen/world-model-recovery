"""Re-run the frozen v2 panel in a new directory without altering its evidence.

This delivery wrapper imports the separately hashed amendment runner unchanged.
The byte-identical amendment copy redirects that runner's outputs; its source,
model, task and budget checks continue to use the original project root.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "results/v2/protocol-amendment-v2/run_evaluable_panel.py"
AMENDMENT = RUNNER.with_name("amendment.json")


def load_runner():
    amendment = json.loads(AMENDMENT.read_text())
    if hashlib.sha256(RUNNER.read_bytes()).hexdigest() != amendment["runner_sha256"]:
        raise ValueError("original amendment runner changed")
    spec = importlib.util.spec_from_file_location("frozen_v2_amendment", RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.verify_amendment(AMENDMENT, root=ROOT)
    return module


def prepare_output(out):
    out = Path(out).resolve()
    # Outputs must never enter the public evidence or frozen source inventory.
    forbidden = [ROOT / name for name in ("results", "models", "scripts", "wm_recovery", "integrations")]
    if out == ROOT or any(out == p or p in out.parents for p in forbidden):
        raise ValueError("use a fresh output directory such as artifacts/reproduction/v2")
    out.mkdir(parents=True, exist_ok=False)
    copied = out / "amendment.json"
    shutil.copyfile(AMENDMENT, copied)
    if copied.read_bytes() != AMENDMENT.read_bytes():
        raise ValueError("amendment copy is not byte-identical")
    return copied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new directory; existing output is always preserved")
    parser.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    parser.add_argument("--mode", default="all", choices=["all", "forecasts", "control"])
    parser.add_argument("--verify-only", action="store_true", help="verify frozen inputs without loading models or writing files")
    args = parser.parse_args()
    if not args.verify_only and args.out is None:
        parser.error("--out is required unless --verify-only")
    runner = load_runner()
    if args.verify_only:
        print(json.dumps({"verified": True, "assigned": 30, "evaluable": 29, "generation_failed": [20021]}))
        return
    copied = prepare_output(args.out)
    receipt = {
        "schema": "v2_frozen_panel_reproduction_v1", "complete": False,
        "mode": args.mode, "device": args.device,
        "original_runner_sha256": hashlib.sha256(RUNNER.read_bytes()).hexdigest(),
        "amendment_sha256": hashlib.sha256(copied.read_bytes()).hexdigest(),
        "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "interpretation": "Replication of an already observed panel; not a new independent test.",
    }
    path = copied.with_name("reproduction.json")
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    if args.mode in {"all", "forecasts"}:
        runner.run_forecasts(copied, device=args.device, root=ROOT)
    if args.mode in {"all", "control"}:
        runner.run_control(copied, device=args.device, root=ROOT)
    runner.verify_amendment(copied, root=ROOT)
    receipt["complete"] = True
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"complete": True, "output": str(copied.parent), "mode": args.mode}))


if __name__ == "__main__":
    main()
