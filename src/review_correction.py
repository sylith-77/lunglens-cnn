"""Validation-only review of the five corrected runs; legacy results stay separate."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from src.core import ROOT, RNG_PROTOCOL, read_json, save_json, metrics


def main():
    folder = ROOT / "artifacts/rng_correction_v1"
    if (folder / "review.json").exists():
        raise RuntimeError("Corrected review already exists; preserve it")
    batch = read_json(folder / "batch.json")
    assert batch["status"] == "completed" and len(batch["runs"]) == 5
    short_check = read_json(folder / "rng_check.json")
    assert short_check["passed"]
    records, histories, traces, rows, legacy_rows = {}, {}, {}, [], []
    for entry in batch["runs"]:
        run, old = ROOT / entry["corrected"], ROOT / entry["original"]
        cfg, summary = read_json(run / "config.json"), read_json(run / "summary.json")
        recorded_sources = read_json(run / "environment.json")["source_sha256"]
        for source in ("src/core.py", "src/experiment.py"):
            assert recorded_sources[source.replace("/", "\\")] == short_check["source_sha256"][source]
        assert cfg["rng_protocol"] == RNG_PROTOCOL and cfg["rerun_of"] == entry["original"]
        assert read_json(run / "status.json")["status"] == "completed"
        assert read_json(run / "reload_check.json")["passed"]
        old_cfg = read_json(old / "config.json")
        if cfg["model"] == "custom":
            old_cfg.setdefault("bn_momentum", .1)
        ignored = {"label", "decision", "rng_protocol", "rerun_of", "rng_roles"}
        assert {k:v for k,v in cfg.items() if k not in ignored} == {k:v for k,v in old_cfg.items() if k not in ignored}
        predictions = pd.read_csv(run / "validation_predictions.csv")
        assert predictions.id.tolist() == [f"val_{i:05d}" for i in range(524)]
        recomputed = metrics(predictions.label, predictions.score_pneumonia)
        for name, value in recomputed.items():
            assert np.allclose(value, summary["validation"][name]), (run.name, name)
        trace = read_json(run / "rng_trace.json")["epochs"]
        assert len(trace) == summary["epochs_completed"]
        assert all(t["before_validation"] == t["after_validation"] == t["after_checkpoint_check"] for t in trace)
        key = cfg["model"] + "/" + cfg["label"]
        records[key] = {"run": entry["corrected"], "original": entry["original"], "config": cfg, **summary}
        histories[key], traces[key] = pd.read_csv(run / "history.csv"), trace
        def row_for(path, config, result, protocol):
            return {"protocol": protocol, "run": path.relative_to(ROOT).as_posix(), "model": config["model"],
                    "condition": config["label"], "lr": config["lr"], "max_epochs": config["max_epochs"],
                    "bn_momentum": config.get("bn_momentum", .1) if config["model"] == "custom" else None,
                    "selected_epoch": result["best_epoch"], "epochs_completed": result["epochs_completed"],
                    **{k:v for k,v in result["validation"].items() if k != "confusion_matrix"},
                    "train_validation_checkpoint_seconds": result["training_validation_checkpoint_seconds"],
                    "observed_run_seconds_excluding_curves": result["first_run_wall_seconds"],
                    "model_bytes": result["model_bytes"], "peak_rss_bytes": result["peak_rss_bytes"]}
        rows.append(row_for(run, cfg, summary, RNG_PROTOCOL))
        legacy_rows.append(row_for(old, old_cfg, read_json(old / "summary.json"), "legacy_shared_rng"))
    pd.DataFrame(rows).to_csv(folder / "corrected_validation.csv", index=False)
    pd.DataFrame(legacy_rows).to_csv(folder / "legacy_reference_only.csv", index=False)
    paired = []
    for corrected, legacy in zip(rows, legacy_rows):
        paired.append({"corrected_run": corrected["run"], "legacy_run": legacy["run"],
                       "balanced_accuracy_change_pp": (corrected["balanced_accuracy"] - legacy["balanced_accuracy"]) * 100,
                       "accuracy_change_pp": (corrected["accuracy"] - legacy["accuracy"]) * 100,
                       "pneumonia_recall_change_pp": (corrected["pneumonia_recall"] - legacy["pneumonia_recall"]) * 100,
                       "note": "Protocol changed; this is a historical reference, not a single-hyperparameter comparison"})
    pd.DataFrame(paired).to_csv(folder / "legacy_vs_corrected_reference.csv", index=False)
    pairs = [
        ("mobilenet/rngfix_baseline", "mobilenet/rngfix_epochs60"),
        ("custom/rngfix_baseline", "custom/rngfix_lr0003"),
        ("custom/rngfix_baseline", "custom/rngfix_bnm001"),
    ]
    controls = []
    for a,b in pairs:
        common = min(len(traces[a]), len(traces[b]))
        matching_order = all(traces[a][i]["train_order_sha256"] == traces[b][i]["train_order_sha256"] for i in range(common))
        matching_rng = all(traces[a][i]["train_start"] == traces[b][i]["train_start"] and
                           traces[a][i]["before_validation"] == traces[b][i]["before_validation"] for i in range(common))
        assert matching_order and matching_rng, (a,b)
        comparison = {"a": a, "b": b, "common_epochs": common, "same_training_order": matching_order,
                      "same_training_rng_start_and_end": matching_rng}
        if "lr0003" not in b:
            cols = ["train_loss", "train_accuracy", "train_balanced_accuracy"]
            comparison["maximum_training_metric_difference"] = {c: float(np.max(np.abs(histories[a][c].to_numpy()[:common] - histories[b][c].to_numpy()[:common]))) for c in cols}
        if a.startswith("mobilenet"):
            cols = [c for c in histories[a] if c != "epoch_seconds"]
            comparison["all_common_epoch_metrics_identical"] = all(np.array_equal(histories[a][c].to_numpy()[:common], histories[b][c].to_numpy()[:common]) for c in cols)
            assert comparison["all_common_epoch_metrics_identical"]
        controls.append(comparison)
    candidates = {"protocol": RNG_PROTOCOL, "test_evaluated": False, "status": "validation_candidates_awaiting_user_test_confirmation", "models": {}}
    for kind in ("mobilenet", "custom"):
        eligible = [r for r in records.values() if r["config"]["model"] == kind]
        def key(r):
            v = r["validation"]
            return v["balanced_accuracy"], v["pneumonia_recall"], -v["loss"]
        best = max(eligible, key=key)
        candidates["models"][kind] = {"run": best["run"], "epoch": best["best_epoch"], "config": best["config"],
                                           "validation": best["validation"], "training_seconds": best["training_validation_checkpoint_seconds"],
                                           "all_corrected_experiment_seconds": sum(r["training_validation_checkpoint_seconds"] for r in eligible)}
    save_json(folder / "candidates.json", candidates)
    panels = [("train_loss", "Training loss", 1), ("val_loss", "Validation loss", 1),
              ("val_balanced_accuracy", "Validation balanced accuracy (%)", 100), ("val_pneumonia_recall", "Validation pneumonia recall (%)", 100)]
    for kind in ("mobilenet", "custom"):
        fig, axes = plt.subplots(2,2,figsize=(11,7.5))
        keys = [k for k in records if k.startswith(kind + "/")]
        for ax, (column, title, scale) in zip(axes.ravel(), panels):
            for k,color in zip(keys,["#005094", "#D97706", "#16827A"]):
                cfg, df = records[k]["config"], histories[k]
                label = f"max epochs={cfg['max_epochs']}" if kind == "mobilenet" else f"lr={cfg['lr']:g}, BN={cfg['bn_momentum']:g}"
                ax.plot(df.epoch,df[column]*scale,color=color,marker="." if kind == "custom" else None,label=label)
                epoch = records[k]["best_epoch"]
                ax.scatter([epoch],[float(df.loc[df.epoch==epoch,column].iloc[0])*scale],color=color,marker="*",s=130,zorder=4)
            ax.set(title=title,xlabel="Epoch")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=8))
            ax.grid(alpha=.2)
            ax.legend(fontsize=9)
        fig.suptitle(("MobileNet classifier" if kind == "mobilenet" else "Custom CNN") + ": corrected RNG protocol only",fontsize=15)
        fig.text(.5,.015,"Stars: selected checkpoints. Validation balanced accuracy, then pneumonia recall, then lower loss. No smoothing.",ha="center",fontsize=9)
        fig.tight_layout(rect=[0,.04,1,.96])
        fig.savefig(folder / f"{kind}_curves.png",dpi=170)
        plt.close(fig)
    report = {"protocol": RNG_PROTOCOL, "corrected_runs": records, "rng_controls": controls,
              "observations_preserved_training_rng_in_all_epochs": True, "legacy_preserved": True,
              "approved_exception_runs_completed":5,"test_evaluated":False,
              "timing_note":"Training times include validation, checkpoint save and per-epoch RNG trace writes; original first-feature extraction remains separate and was not repeated.",
              "timing": {"sum_training_validation_checkpoint_seconds": sum(r["training_validation_checkpoint_seconds"] for r in records.values()),
                         "sum_observed_run_seconds_excluding_curves": sum(r["first_run_wall_seconds"] for r in records.values()),
                         "batch_wall_seconds": (datetime.fromisoformat(batch["completed_at"]) - datetime.fromisoformat(batch["started_at"])).total_seconds()},
              "candidates":candidates}
    save_json(folder / "review.json",report)
    print(pd.DataFrame(rows)[["model","condition","selected_epoch","epochs_completed","accuracy","balanced_accuracy","pneumonia_recall","normal_recall","loss","train_validation_checkpoint_seconds"]].to_string(index=False))
    print("CANDIDATES",json.dumps({k:{"run":v["run"],"epoch":v["epoch"],"validation":v["validation"]} for k,v in candidates["models"].items()},ensure_ascii=False))
    print("RNG_CONTROLS",json.dumps(controls,ensure_ascii=False))


if __name__ == "__main__":
    main()
