"""Run exactly the five user-approved correction conditions, once each."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "rng_isolated_v1"
REFERENCES = [
    ("20261214T140335_mobilenet_baseline", "rngfix_baseline"),
    ("20261214T154048_mobilenet_epochs60", "rngfix_epochs60"),
    ("20261214T140421_custom_baseline", "rngfix_baseline"),
    ("20261214T142226_custom_lr0003", "rngfix_lr0003"),
    ("20261214T154103_custom_bnm001", "rngfix_bnm001"),
]


def main():
    folder = ROOT / "artifacts/rng_correction_v1"
    check = json.loads((folder / "rng_check.json").read_text(encoding="utf-8"))
    if not check["passed"]:
        raise RuntimeError("Short RNG check must pass before formal runs")
    path = folder / "batch.json"
    if path.exists():
        raise RuntimeError("Correction batch already exists; do not duplicate the five approved runs")
    batch = {"protocol": PROTOCOL, "status": "running", "started_at": datetime.now().astimezone().isoformat(),
             "approval": "User explicitly approved five error-correction reruns beyond prior caps; preserve all five legacy runs; no test evaluation",
             "authorized_reruns": 5, "legacy_completed_runs_preserved": 5, "test_authorized": False, "runs": []}
    def persist():
        path.write_text(json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8")
    persist()
    for original_name, label in REFERENCES:
        original = ROOT / "runs" / original_name
        cfg = json.loads((original / "config.json").read_text(encoding="utf-8"))
        relative = original.relative_to(ROOT).as_posix()
        # Refuse an existing corrected trial for this legacy condition.
        for existing in (ROOT / "runs").glob("*/config.json"):
            record = json.loads(existing.read_text(encoding="utf-8"))
            if record.get("rng_protocol") == PROTOCOL and record.get("rerun_of") == relative:
                raise RuntimeError(f"Already attempted correction for {relative}; no automatic repeat")
        command = [sys.executable, "-u", "-X", "utf8", "-m", "src.experiment", "train", "--model", cfg["model"],
                   "--label", label, "--lr", str(cfg["lr"]), "--weight-decay", str(cfg["weight_decay"]),
                   "--dropout", str(cfg["dropout"]), "--max-epochs", str(cfg["max_epochs"]),
                   "--bn-momentum", str(cfg.get("bn_momentum", .1)), "--rerun-of", relative,
                   "--decision", "User approved one fresh RNG-correction rerun of this exact legacy condition, preserving hyperparameters and selection; no test evaluation"]
        entry = {"original": relative, "label": label, "status": "running"}
        batch["runs"].append(entry)
        persist()
        print(f"CORRECTION {len(batch['runs'])}/5: {original_name}", flush=True)
        result = subprocess.run(command, cwd=ROOT)
        matches = []
        for config in (ROOT / "runs").glob("*/config.json"):
            record = json.loads(config.read_text(encoding="utf-8"))
            if record.get("rng_protocol") == PROTOCOL and record.get("rerun_of") == relative:
                matches.append(config.parent)
        entry["returncode"] = result.returncode
        entry["corrected"] = matches[0].relative_to(ROOT).as_posix() if len(matches) == 1 else None
        entry["status"] = "completed" if result.returncode == 0 and len(matches) == 1 else "failed"
        persist()
        if entry["status"] != "completed":
            batch["status"] = "failed"
            persist()
            raise RuntimeError("Correction failed; preserve logs and do not add replacement runs without reviewing scope")
    batch.update(status="completed", completed_at=datetime.now().astimezone().isoformat())
    persist()
    print("All five approved correction runs completed. Test evaluation was not run.", flush=True)


if __name__ == "__main__":
    main()
