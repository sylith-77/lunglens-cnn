from __future__ import annotations

import argparse
import gc
import json
import threading
import time
import traceback
import sys
import hashlib
from contextlib import nullcontext
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.core import (ROOT, PREPROCESS, WEIGHT_ID, SELECTION, Images, MobileNet, CustomCNN,
                      loader, metrics, save_json, read_json, setup, fresh_run, status, load_model, sha256,
                      preprocess, independent_generator, preserve_rng, rng_fingerprint, RNG_PROTOCOL)


class MemorySampler:
    def __enter__(self):
        self.peak = 0
        self.minimum_available = psutil.virtual_memory().available
        self.stop = threading.Event()
        def sample():
            while not self.stop.is_set():
                self.peak = max(self.peak, psutil.Process().memory_info().rss)
                self.minimum_available = min(self.minimum_available, psutil.virtual_memory().available)
                self.stop.wait(0.05)
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def measured_section(model, data, training=False, batches=10, warmup=2):
    model.train(training)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.001, weight_decay=0.0001) if training else None
    durations, count = [], 0
    section_start = time.perf_counter()
    timed_out = False
    with MemorySampler() as memory:
        for i, (x, y, _) in enumerate(loader(data, 16)):
            if i >= batches + warmup:
                break
            if time.perf_counter() - section_start >= 300:
                timed_out = True
                break
            start = time.perf_counter()
            if training:
                opt.zero_grad(set_to_none=True)
                nn.functional.cross_entropy(model(x), y).backward()
                opt.step()
            else:
                with torch.no_grad():
                    model.extract(x) if isinstance(model, MobileNet) else model(x)
            if i >= warmup:
                durations.append(time.perf_counter() - start)
                count += len(y)
    return {"completed_measured_batches": len(durations), "warmup_batches": warmup,
            "measured_images": count, "batch_seconds": durations,
            "seconds_per_image": sum(durations) / count if count else None,
            "batch_seconds_min": min(durations) if durations else None, "batch_seconds_max": max(durations) if durations else None,
            "section_wall_seconds": time.perf_counter() - section_start, "timeout_seconds": 300,
            "status": "timeout" if timed_out else "completed", "peak_rss_bytes": memory.peak,
            "minimum_available_memory_bytes": memory.minimum_available}


def pilot(run):
    save_json(run / "config.json", {"purpose": "measurement_only", "batch": 16, "threads": 4, "workers": 0,
                                    "dtype": "float32", "warmup": 2, "max_measured_batches": 10,
                                    "preprocess": PREPROCESS, "formal_training_reuses_pilot_weights": False})
    # Measurement subsets are not a reduced formal experiment.
    train, val = Images("train", 192), Images("val", 96)
    report = {}
    mobile = MobileNet(True)
    report["mobilenet_features"] = measured_section(mobile, train)
    report["mobilenet_validation_features"] = measured_section(mobile, val, batches=4)
    print("MobileNet pilot", json.dumps(report["mobilenet_features"]), flush=True)
    del mobile
    gc.collect()
    torch.manual_seed(42)
    custom = CustomCNN()
    report["custom_training"] = measured_section(custom, train, training=True)
    report["custom_validation"] = measured_section(custom, val, batches=4)
    for name, total in [("mobilenet_features", 5232), ("custom_training", 4708), ("custom_validation", 524)]:
        result = report[name]
        if result["measured_images"]:
            result["extrapolated_seconds_range"] = [result["batch_seconds_min"] / 16 * total,
                                                      result["batch_seconds_max"] / 16 * total * 1.3]
    if "extrapolated_seconds_range" in report["custom_training"]:
        report["custom_epoch_estimated_seconds_range"] = [sum(report[k]["extrapolated_seconds_range"][i] for k in ("custom_training", "custom_validation")) for i in (0, 1)]
    report["estimation_notes"] = "Range from observed batch min/max (upper x1.3); excludes full-run data/collation/cache I/O, checkpoint and graph writing overhead. Short sample is not a completion guarantee."
    save_json(run / "measurements.json", report)
    print(json.dumps(report, indent=2), flush=True)


def feature_cache(split, model, owner_run):
    path = ROOT / "artifacts/features" / f"{split}.npz"
    metadata_path = path.with_suffix(".json")
    signature = {"preprocess": PREPROCESS, "weights": WEIGHT_ID, "location": "features -> AdaptiveAvgPool2d(1) -> flatten, 576",
                 "split": split, "data_md5": "d6a3c71de1b945ea11211b03746c1fe1"}
    if path.exists():
        meta = read_json(metadata_path)
        if meta["signature"] != signature:
            raise RuntimeError("Existing cache conditions differ; select a new cache before reuse")
        return path, meta
    start = time.perf_counter()
    data = Images(split)
    features, labels, ids = [], [], []
    model.eval()
    for i, (x, y, batch_ids) in enumerate(loader(data, 16, generator=independent_generator())):
        with preserve_rng(), torch.no_grad():
            features.append(model.extract(x).numpy())
        labels.append(y.numpy())
        ids.extend(batch_ids)
        if i % 50 == 0:
            print(f"Feature cache {split}: {min((i+1)*16,len(data))}/{len(data)}", flush=True)
    compute_seconds = time.perf_counter() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    save_start = time.perf_counter()
    np.savez(path, features=np.concatenate(features), labels=np.concatenate(labels), ids=np.array(ids))
    meta = {"signature": signature, "owner_run": str(owner_run.relative_to(ROOT)), "n": len(data),
            "extract_with_preprocess_seconds": compute_seconds, "write_seconds": time.perf_counter() - save_start,
            "bytes": path.stat().st_size, "sha256": sha256(path)}
    save_json(metadata_path, meta)
    return path, meta


def probe_scores(model, x, features=False):
    assert not model.training, "Probe must use the selected model in evaluation mode"
    with preserve_rng(), torch.no_grad():
        return (model.head(x) if features else model(x)).softmax(1)[:, 1].detach().cpu()


def iterate(model, batches, criterion, optimizer=None, features=False, order_hasher=None):
    model.train(optimizer is not None)
    total_loss, scores, labels = 0.0, [], []
    with (nullcontext() if optimizer is not None else preserve_rng()), torch.set_grad_enabled(optimizer is not None):
        for batch in batches:
            x, y = batch[:2]
            if order_hasher is not None:
                ids = [f"train_{int(i):05d}" for i in batch[2]] if torch.is_tensor(batch[2]) else batch[2]
                order_hasher.update(("\n".join(ids) + "\n").encode("utf-8"))
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
            logits = model.head(x) if features else model(x)
            loss = criterion(logits, y)
            if optimizer:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.detach()) * len(y)
            scores.extend(logits.detach().softmax(1)[:, 1].tolist())
            labels.extend(y.tolist())
    result = metrics(labels, scores)
    result["loss"] = total_loss / len(labels)
    return result, np.array(scores), np.array(labels)


def curves(run):
    df = pd.read_csv(run / "history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, name in zip(axes, ["loss", "accuracy"]):
        ax.plot(df.epoch, df[f"train_{name}"], label="Train")
        ax.plot(df.epoch, df[f"val_{name}"], label="Validation")
        ax.set(xlabel="Epoch", ylabel=name.title())
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=10))
        ax.grid(alpha=0.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(run / "curves.png", dpi=160)
    plt.close(fig)


def train(run, args):
    kind = args.model
    cfg = {"model": kind, "seed": 42, "lr": args.lr, "weight_decay": args.weight_decay, "dropout": args.dropout,
           "class_weights": args.class_weights, "max_epochs": args.max_epochs if args.max_epochs is not None else (30 if kind == "mobilenet" else 12),
           "patience": 5 if kind == "mobilenet" else 3, "batch": 256 if kind == "mobilenet" else 16,
           "loss": "CrossEntropyLoss", "optimizer": "Adam", "threshold": 0.5, "preprocess": PREPROCESS,
           "selection": SELECTION, "early_stopping": "validation loss", "pretrained": kind == "mobilenet",
           "training_scope": "head only; features and BatchNorm frozen" if kind == "mobilenet" else "all parameters from scratch",
           "label": args.label, "decision": args.decision}
    if kind == "custom":
        cfg["bn_momentum"] = args.bn_momentum
    if not args.rerun_of:
        raise RuntimeError("Corrected formal runs require an explicitly approved --rerun-of reference")
    original = read_json(ROOT / args.rerun_of / "config.json")
    original.setdefault("bn_momentum", .1) if kind == "custom" else None
    ignored = {"label", "decision", "rng_protocol", "rerun_of", "rng_roles"}
    original_conditions = {k:v for k,v in original.items() if k not in ignored}
    new_conditions = {k:v for k,v in cfg.items() if k not in ignored}
    if original_conditions != new_conditions:
        raise RuntimeError(f"Approved conditions differ: {original_conditions} != {new_conditions}")
    cfg.update(rng_protocol=RNG_PROTOCOL, rerun_of=args.rerun_of,
               rng_roles={"model_initialization_and_training_dropout": 42, "independent_train_loader": 42,
                          "independent_validation_loader": 42, "independent_feature_loader": 42})
    save_json(run / "config.json", cfg)
    all_start = time.perf_counter()
    model = MobileNet(True) if kind == "mobilenet" else CustomCNN(args.dropout, args.bn_momentum)
    cache_records = []
    train_generator, val_generator = independent_generator(), independent_generator()
    if kind == "mobilenet":
        batches = {}
        for split in ("train", "val"):
            path, metadata = feature_cache(split, model, run)
            cache_records.append(metadata)
            with np.load(path) as z:
                ds = TensorDataset(torch.from_numpy(z["features"]), torch.from_numpy(z["labels"]), torch.arange(len(z["labels"])))
            batches[split] = DataLoader(ds, batch_size=256, shuffle=split == "train", num_workers=0,
                                        generator=train_generator if split == "train" else val_generator)
        val_ids = np.load(ROOT / "artifacts/features/val.npz")["ids"]
        fixed_probe = batches["val"].dataset.tensors[0][:2]
    else:
        batches = {s: loader(Images(s), 16, s == "train", train_generator if s == "train" else val_generator) for s in ("train", "val")}
        val_ids = np.array([f"val_{i:05d}" for i in range(524)])
        fixed_probe = preprocess(batches["val"].dataset.images[:2])
    save_json(run / "cache_links.json", cache_records)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(args.class_weights) if args.class_weights else None)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    history, best_key, min_loss, stale = [], None, float("inf"), 0
    rng_trace = []
    train_start = time.perf_counter()
    with MemorySampler() as memory:
        for epoch in range(1, cfg["max_epochs"] + 1):
            start = time.perf_counter()
            trace = {"epoch": epoch, "train_start": rng_fingerprint(train_generator)}
            order_hasher = hashlib.sha256()
            tm, _, _ = iterate(model, batches["train"], criterion, optimizer, kind == "mobilenet", order_hasher)
            trace.update(train_order_sha256=order_hasher.hexdigest(), before_validation=rng_fingerprint(train_generator))
            vm, _, _ = iterate(model, batches["val"], criterion, features=kind == "mobilenet")
            trace["after_validation"] = rng_fingerprint(train_generator)
            assert trace["before_validation"] == trace["after_validation"], "Validation changed training RNG"
            row = {"epoch": epoch, "epoch_seconds": time.perf_counter() - start,
                   **{f"train_{k}": v for k, v in tm.items() if k != "confusion_matrix"},
                   **{f"val_{k}": v for k, v in vm.items() if k != "confusion_matrix"}}
            history.append(row)
            pd.DataFrame(history).to_csv(run / "history.csv", index=False)
            key = (vm["balanced_accuracy"], vm["pneumonia_recall"], -vm["loss"])
            if best_key is None or key > best_key:
                best_key = key
                scores_for_probe = probe_scores(model, fixed_probe, kind == "mobilenet")
                torch.save({"state_dict": model.state_dict(), "epoch": epoch, "validation": vm,
                            "probe_scores": scores_for_probe.tolist(), "rng_protocol": RNG_PROTOCOL}, run / "best.pt")
                trace["checkpoint_updated"] = True
            else:
                trace["checkpoint_updated"] = False
            trace["after_checkpoint_check"] = rng_fingerprint(train_generator)
            assert trace["after_validation"] == trace["after_checkpoint_check"], "Checkpoint check changed training RNG"
            rng_trace.append(trace)
            save_json(run / "rng_trace.json", {"protocol": RNG_PROTOCOL, "epochs": rng_trace})
            stale = 0 if vm["loss"] < min_loss else stale + 1
            min_loss = min(min_loss, vm["loss"])
            print(f"{run.name} epoch={epoch} seconds={row['epoch_seconds']:.2f} train_loss={tm['loss']:.4f} val_loss={vm['loss']:.4f} val_bal_acc={vm['balanced_accuracy']:.4f} val_recall={vm['pneumonia_recall']:.4f}", flush=True)
            if stale >= cfg["patience"]:
                break
    training_seconds = time.perf_counter() - train_start
    before_reload = rng_fingerprint(train_generator)
    model, _, checkpoint = load_model(run)
    with torch.no_grad():
        if kind == "mobilenet":
            raw_probe = preprocess(Images("val", 2).images)
            reloaded_scores = model(raw_probe).softmax(1)[:, 1].numpy()
        else:
            reloaded_scores = model(fixed_probe).softmax(1)[:, 1].numpy()
    assert before_reload == rng_fingerprint(train_generator), "Reload check changed training RNG"
    reference_scores = np.array(checkpoint["probe_scores"])
    assert np.allclose(reference_scores, reloaded_scores, atol=1e-6, rtol=1e-5)
    assert np.array_equal(reference_scores >= .5, reloaded_scores >= .5)
    save_json(run / "reload_check.json", {"ids": val_ids[:2].tolist(), "before_save": reference_scores.tolist(),
                                          "after_reload": reloaded_scores.tolist(), "passed": True, "atol": 1e-6, "rtol": 1e-5,
                                          "training_rng_preserved": True,
                                          "input": "same validation images (MobileNet cached reference vs reloaded full image model)"})
    vm, scores, labels = iterate(model, batches["val"], criterion, features=kind == "mobilenet")
    pd.DataFrame({"id": val_ids, "label": labels, "score_pneumonia": scores, "prediction": (scores >= .5).astype(int)}).to_csv(run / "validation_predictions.csv", index=False)
    summary = {"best_epoch": checkpoint["epoch"], "epochs_completed": len(history), "validation": vm,
               "training_validation_checkpoint_seconds": training_seconds, "first_run_wall_seconds": time.perf_counter() - all_start,
               "peak_rss_bytes": memory.peak, "minimum_available_memory_bytes": memory.minimum_available,
               "model_bytes": (run / "best.pt").stat().st_size, "total_parameters": sum(p.numel() for p in model.parameters()),
               "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    save_json(run / "summary.json", summary)
    curves(run)
    save_json(run / "reasoning.json", {"observation": vm, "hypothesis": "Approved unweighted baseline" if args.label == "baseline" else args.decision,
                                        "change": cfg, "result": summary, "judgment": "Await validation-based tuning decision; test not evaluated"})
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "train"])
    parser.add_argument("--model", choices=["mobilenet", "custom"])
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--weight-decay", type=float, default=.0001)
    parser.add_argument("--dropout", type=float, default=.2)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--bn-momentum", type=float, default=.1)
    parser.add_argument("--rerun-of", help="Existing run approved for one error-correction rerun")
    parser.add_argument("--class-weights", type=float, nargs=2)
    parser.add_argument("--decision", default="User approved baseline in execution request")
    args = parser.parse_args()
    if args.stage == "train" and not args.model:
        parser.error("train requires --model")
    setup()
    run = fresh_run("pilot_224" if args.stage == "pilot" else f"{args.model}_{args.label}")
    class Tee:
        def __init__(self, stream, path):
            self.stream = stream
            self.log = open(path, "a", encoding="utf-8", buffering=1)
        def write(self, value):
            self.stream.write(value)
            self.log.write(value)
        def flush(self):
            self.stream.flush()
            self.log.flush()
    sys.stdout = Tee(sys.stdout, run / "execution.log")
    print(f"RUN={run}", flush=True)
    try:
        pilot(run) if args.stage == "pilot" else train(run, args)
        status(run, "completed")
    except BaseException as e:
        (run / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        status(run, "interrupted" if isinstance(e, KeyboardInterrupt) else "failed", error=repr(e))
        raise


if __name__ == "__main__":
    main()
