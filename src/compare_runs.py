"""Compare two completed validation runs without training or touching test data."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from src.core import ROOT, read_json, save_json, metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--changed-condition", choices=["lr", "max_epochs", "bn_momentum"], default="lr")
    args = p.parse_args()
    paths = {"baseline": ROOT / args.baseline, "candidate": ROOT / args.candidate}
    out = ROOT / args.output
    if (out / "comparison.json").exists():
        raise RuntimeError("Comparison already exists; choose a new output to preserve results")
    configs = {k: read_json(v / "config.json") for k,v in paths.items()}
    for cfg in configs.values():
        if cfg["model"] == "custom":
            cfg.setdefault("bn_momentum", 0.1)
    changes = {k: {"baseline": configs["baseline"].get(k), "candidate": configs["candidate"].get(k)}
               for k in configs["baseline"] if k not in ("label", "decision") and configs["baseline"].get(k) != configs["candidate"].get(k)}
    assert set(changes) == {args.changed_condition}, changes
    assert configs["baseline"]["seed"] == configs["candidate"]["seed"] == 42
    report = {"split": "validation", "n": 524, "changes": changes, "test_used": False, "runs": {}}
    histories, predictions = {}, {}
    for kind, path in paths.items():
        assert read_json(path / "status.json")["status"] == "completed"
        summary = read_json(path / "summary.json")
        pred = pd.read_csv(path / "validation_predictions.csv")
        recalculated = metrics(pred.label, pred.score_pneumonia)
        for name, value in recalculated.items():
            assert np.allclose(value, summary["validation"][name]), (kind, name)
        assert read_json(path / "reload_check.json")["passed"]
        predictions[kind] = pred
        histories[kind] = pd.read_csv(path / "history.csv")
        report["runs"][kind] = {"path": path.relative_to(ROOT).as_posix(), "config": configs[kind], **summary}
    assert predictions["baseline"].id.equals(predictions["candidate"].id)
    assert predictions["baseline"].label.equals(predictions["candidate"].label)
    def selection_key(kind):
        m = report["runs"][kind]["validation"]
        return m["balanced_accuracy"], m["pneumonia_recall"], -m["loss"]
    winner = max(paths, key=selection_key)
    report["preferred_by_approved_selection_rule"] = winner
    report["metric_changes_candidate_minus_baseline"] = {k: report["runs"]["candidate"]["validation"][k] - report["runs"]["baseline"]["validation"][k]
                                                        for k in ("accuracy", "balanced_accuracy", "pneumonia_recall", "normal_recall", "pneumonia_f1", "loss")}
    a, b = predictions["baseline"], predictions["candidate"]
    correct_a, correct_b = a.prediction == a.label, b.prediction == b.label
    report["paired_validation_results"] = {"both_correct": int((correct_a & correct_b).sum()), "baseline_only_correct": int((correct_a & ~correct_b).sum()),
                                           "candidate_only_correct": int((~correct_a & correct_b).sum()), "both_wrong": int((~correct_a & ~correct_b).sum())}
    out.mkdir(parents=True, exist_ok=True)
    combined = pd.DataFrame({"id": a.id, "label": a.label, "baseline_prediction": a.prediction,
                             "baseline_score_pneumonia": a.score_pneumonia, "candidate_prediction": b.prediction,
                             "candidate_score_pneumonia": b.score_pneumonia})
    combined.to_csv(out / "validation_predictions.csv", index=False)
    table = []
    for kind, run in report["runs"].items():
        table.append({"run": kind, "learning_rate": configs[kind]["lr"], "max_epochs": configs[kind]["max_epochs"],
                      "bn_momentum": configs[kind].get("bn_momentum"), "selected_epoch": run["best_epoch"],
                      "completed_epochs": run["epochs_completed"], **{k:v for k,v in run["validation"].items() if k != "confusion_matrix"},
                      "training_validation_checkpoint_seconds": run["training_validation_checkpoint_seconds"]})
    pd.DataFrame(table).to_csv(out / "comparison.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    panels = [("train_loss", "Training loss", 1), ("val_loss", "Validation loss", 1),
              ("val_balanced_accuracy", "Validation balanced accuracy (%)", 100), ("val_pneumonia_recall", "Validation pneumonia recall (%)", 100)]
    for ax, (column, title, scale) in zip(axes.ravel(), panels):
        for kind, color in [("baseline", "#005094"), ("candidate", "#D97706")]:
            df = histories[kind]
            label = f"{args.changed_condition}={configs[kind][args.changed_condition]:g}"
            ax.plot(df.epoch, df[column] * scale, color=color, marker=".", label=label)
            epoch = report["runs"][kind]["best_epoch"]
            value = df.loc[df.epoch == epoch, column].iloc[0] * scale
            ax.scatter([epoch], [value], color=color, marker="*", s=160, zorder=4)
        ax.set(title=title, xlabel="Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        ax.grid(alpha=.2)
        ax.legend()
    model_name = "MobileNet classifier" if configs["baseline"]["model"] == "mobilenet" else "Custom CNN"
    fig.suptitle(f"{model_name}: baseline vs {args.changed_condition} change", fontsize=16)
    fig.text(.5, .015, "Stars mark checkpoints selected by validation balanced accuracy, then pneumonia recall, then lower loss. No smoothing.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, .04, 1, .96])
    fig.savefig(out / "curves_comparison.png", dpi=170)
    plt.close(fig)
    save_json(out / "comparison.json", report)
    print(pd.DataFrame(table).to_string(index=False))
    print("Preferred by approved selection:", winner)
    print("Candidate minus baseline:", report["metric_changes_candidate_minus_baseline"])


if __name__ == "__main__":
    main()
