"""Explicit validation freeze, then final test, then four-case Grad-CAM."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.core import ROOT, Images, load_model, loader, preprocess, metrics, gradcam, save_json, read_json, setup, sha256, environment


def overlay(image, heat):
    gray = np.repeat(image[..., None], 3, axis=2).astype(float)
    color = matplotlib.colormaps["jet"](heat)[..., :3] * 255
    alpha = (heat * .55)[..., None]
    return np.clip(gray * (1-alpha) + color * alpha, 0, 255).astype(np.uint8)


def freeze(decision):
    path = ROOT / "artifacts/selection.json"
    if path.exists():
        raise RuntimeError("Selection already frozen; final test must not drive retuning")
    selection = {"decision": decision, "threshold": .5, "test_used_for_selection": False, "models": {}}
    for kind in ("mobilenet", "custom"):
        candidates = []
        for run in (ROOT / "runs").glob(f"*_{kind}_*"):
            if (run / "summary.json").exists() and read_json(run / "status.json")["status"] == "completed":
                s = read_json(run / "summary.json")
                vm = s["validation"]
                candidates.append(((vm["balanced_accuracy"], vm["pneumonia_recall"], -vm["loss"]), run, s))
        if not candidates or len(candidates) > 3:
            raise RuntimeError(f"Expected 1..3 completed approved experiments for {kind}")
        _, best, summary = max(candidates, key=lambda t: t[0])
        selection["models"][kind] = {"run": best.relative_to(ROOT).as_posix(), "checkpoint_sha256": sha256(best / "best.pt"),
                                       "validation": summary["validation"], "best_epoch": summary["best_epoch"],
                                       "all_experiments": [r.relative_to(ROOT).as_posix() for _, r, _ in candidates],
                                       "cumulative_training_seconds": sum(s["training_validation_checkpoint_seconds"] for _, _, s in candidates)}
    save_json(path, selection)
    print(json.dumps(selection, indent=2), flush=True)


def confusion_plot(cm, title, path):
    fig, ax = plt.subplots(figsize=(4.2, 3.7))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center", fontsize=20,
                    color="white" if cm[i][j] > np.max(cm)/2 else "black")
    ax.set(xticks=[0,1], yticks=[0,1], xticklabels=["Normal", "Pneumonia"], yticklabels=["Normal", "Pneumonia"], xlabel="Predicted", ylabel="Actual", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def evaluate():
    out = ROOT / "artifacts/comparison"
    if (out / "metrics.json").exists():
        raise RuntimeError("Final test results already exist; preserve this evaluation")
    out.mkdir(parents=True, exist_ok=True)
    selected = read_json(ROOT / "artifacts/selection.json")
    data = Images("test")
    rows = pd.DataFrame({"id": [f"test_{i:05d}" for i in range(len(data))], "label": data.labels})
    report = {"threshold": .5, "confusion_axes": "rows=actual, columns=predicted; order normal,pneumonia", "models": {}}
    for kind, selection in selected["models"].items():
        run = ROOT / selection["run"]
        assert sha256(run / "best.pt") == selection["checkpoint_sha256"]
        model, cfg, _ = load_model(run)
        scores = []
        start = time.perf_counter()
        for x, _, _ in loader(data, 16):
            with torch.no_grad():
                scores.extend(model(x).softmax(1)[:, 1].tolist())
        evaluation_seconds = time.perf_counter() - start
        rows[f"{kind}_score_pneumonia"] = scores
        rows[f"{kind}_prediction"] = (np.array(scores) >= .5).astype(int)
        rows[f"{kind}_run"] = selection["run"]
        latency = []
        for i in range(34):
            start = time.perf_counter()
            with torch.no_grad():
                model(preprocess(data.images[i]))
            if i >= 2:
                latency.append(time.perf_counter()-start)
        result = metrics(data.labels, scores)
        result["test_evaluation_seconds_batch16"] = evaluation_seconds
        result["inference"] = {"scope": "raw uint8 image already in memory -> preprocessing -> full model -> logits; excludes disk I/O, Grad-CAM and UI",
                               "batch": 1, "warmup_images": 2, "measured_ids": [f"test_{i:05d}" for i in range(2,34)],
                               "seconds": latency, "median_ms": float(np.median(latency)*1000), "mean_ms": float(np.mean(latency)*1000)}
        summary = read_json(run / "summary.json")
        result["selected_training_seconds"] = summary["training_validation_checkpoint_seconds"]
        result["cumulative_training_seconds"] = selection["cumulative_training_seconds"]
        result["model_bytes"] = (run / "best.pt").stat().st_size
        result["run"] = selection["run"]
        result["checkpoint_sha256"] = selection["checkpoint_sha256"]
        if kind == "mobilenet":
            cache = [read_json(ROOT / f"artifacts/features/{s}.json") for s in ("train", "val")]
            result["initial_features_seconds"] = sum(m["extract_with_preprocess_seconds"] for m in cache)
            result["initial_cache_write_seconds"] = sum(m["write_seconds"] for m in cache)
            result["first_fit_total_seconds"] = result["initial_features_seconds"] + result["initial_cache_write_seconds"] + result["selected_training_seconds"]
            result["all_experiments_with_initial_cache_seconds"] = result["initial_features_seconds"] + result["initial_cache_write_seconds"] + result["cumulative_training_seconds"]
        else:
            result["first_fit_total_seconds"] = result["selected_training_seconds"]
        report["models"][kind] = result
        confusion_plot(result["confusion_matrix"], "MobileNetV3-Small" if kind == "mobilenet" else "Custom CNN", out / f"{kind}_confusion.png")
    rows.to_csv(out / "test_predictions.csv", index=False)
    save_json(out / "metrics.json", report)
    flat = [{"model": k, **{name:r[name] for name in ["accuracy","pneumonia_recall","balanced_accuracy","pneumonia_precision","pneumonia_f1","selected_training_seconds","cumulative_training_seconds","first_fit_total_seconds","model_bytes"]}, "inference_median_ms":r["inference"]["median_ms"]} for k,r in report["models"].items()]
    pd.DataFrame(flat).to_csv(out / "comparison.csv", index=False)
    # Evaluation check: persisted prediction rows are the source of all displayed metrics.
    persisted = pd.read_csv(out / "test_predictions.csv")
    for kind, r in report["models"].items():
        check = metrics(persisted.label, persisted[f"{kind}_score_pneumonia"])
        for k,v in check.items():
            assert np.allclose(v, r[k]), (kind,k)
    save_json(out / "minimal_checks.json", {"data_split": "artifacts/data_info.json; original split and official index retained",
                                               "metrics_from_saved_predictions": True,
                                               "saved_model_checks": [f"{v['run']}/reload_check.json" for v in selected["models"].values()]})
    print(json.dumps(report, indent=2), flush=True)


def cams():
    out = ROOT / "artifacts/gradcam"
    if (out / "cases.json").exists():
        raise RuntimeError("Grad-CAM results already exist; preserve them")
    df = pd.read_csv(ROOT / "artifacts/comparison/test_predictions.csv")
    a = df.mobilenet_prediction == df.label
    b = df.custom_prediction == df.label
    groups = [("one_correct", df[a != b]), ("both_correct", df[a & b]), ("both_wrong", df[~a & ~b])]
    candidates = next(((name, rows.sort_values("id").head(4)) for name, rows in groups if len(rows) >= 4), None)
    counts = {name: len(rows) for name,rows in groups}
    if candidates is None:
        save_json(ROOT / "artifacts/gradcam_insufficient.json", counts)
        raise RuntimeError(f"No single group has four cases; ask user: {counts}")
    name, chosen = candidates
    out.mkdir(parents=True, exist_ok=True)
    selected = read_json(ROOT / "artifacts/selection.json")
    models = {k: load_model(ROOT / v["run"])[0] for k,v in selected["models"].items()}
    data = Images("test")
    cases = []
    for _, row in chosen.iterrows():
        index = int(row.id.split("_")[-1])
        image = data.images[index]
        case_dir = out / row.id
        case_dir.mkdir(exist_ok=False)
        Image.fromarray(image).save(case_dir / "original.png")
        case = {"id": row.id, "label": int(row.label), "group": name, "target_class": 1, "models": {}}
        for kind, model in models.items():
            start = time.perf_counter()
            heat, meta = gradcam(model, image, 1)
            meta["gradcam_seconds"] = time.perf_counter() - start
            meta["layer"] = "features[-1]" if kind == "mobilenet" else "blocks[-1][-1]"
            meta["prediction"] = int(row[f"{kind}_prediction"])
            meta["run"] = selected["models"][kind]["run"]
            meta["checkpoint_sha256"] = selected["models"][kind]["checkpoint_sha256"]
            assert np.isclose(meta["score_pneumonia"], row[f"{kind}_score_pneumonia"], atol=1e-5)
            np.save(case_dir / f"{kind}_heat.npy", heat)
            Image.fromarray(overlay(image, heat)).save(case_dir / f"{kind}_overlay.png")
            case["models"][kind] = meta
        save_json(case_dir / "case.json", case)
        cases.append(case)
    result = {"group_counts": counts, "selected_group": name, "selection_rule": "first priority group with >=4; ascending official test ID; first four; chosen before viewing heatmaps",
              "interpretation": "Locations contributing to pneumonia logit, including when model predicts normal. Individually normalized heatmaps are not an absolute cross-model scale or lesion ground truth.", "cases": cases}
    save_json(out / "cases.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["freeze", "test", "gradcam"])
    p.add_argument("--decision")
    args = p.parse_args()
    setup()
    if args.stage == "freeze":
        if not args.decision:
            p.error("freeze requires the user's tuning/finalization decision")
        freeze(args.decision)
    elif args.stage == "test":
        evaluate()
    else:
        cams()


if __name__ == "__main__":
    main()
