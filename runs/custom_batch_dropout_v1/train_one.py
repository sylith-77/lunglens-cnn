"""One independent process per approved condition. Never overwrite a run."""
import hashlib
import sys
import time
from pathlib import Path

import pandas as pd
import torch

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder.parents[1]))
from src.core import (CustomCNN, Images, PREPROCESS, RNG_PROTOCOL, SELECTION,
                      independent_generator, loader, preprocess, read_json,
                      rng_fingerprint, save_json, setup, sha256)
from src.experiment import MemorySampler, iterate, probe_scores

conditions = {"1": (32, .2), "2": (64, .2), "3": (16, .1), "4": (16, .3),
              "5": (16, .4), "6": (16, .5)}
case = sys.argv[1]
batch, dropout = conditions[case]
base = folder.parent / "20261214T162125_custom_rngfix_baseline"
cfg = read_json(base / "config.json")
assert (cfg["model"], cfg["batch"], cfg["dropout"], cfg["optimizer"], cfg["seed"],
        cfg["lr"], cfg["weight_decay"], cfg["bn_momentum"], cfg["max_epochs"],
        cfg["patience"], cfg["class_weights"]) == ("custom", 16, .2, "Adam", 42, .001, .0001, .1, 12, 3, None)
assert (cfg["preprocess"], cfg["rng_protocol"], cfg["selection"]) == (PREPROCESS, RNG_PROTOCOL, SELECTION)
cfg.pop("rerun_of")
cfg.update(label=f"custom_batch{batch}_dropout{dropout}", baseline=base.name,
           decision="Additional validation only", validation_batch=cfg["batch"],
           batch=batch, dropout=dropout, runner_sha256=sha256(__file__), torch_version=str(torch.__version__))
setup(cfg["seed"])
model = CustomCNN(dropout, cfg["bn_momentum"])
tg, vg = independent_generator(), independent_generator()
ref = read_json(base / "rng_trace.json")["epochs"]
assert rng_fingerprint(tg) == ref[0]["train_start"]
train = loader(Images("train"), batch, True, tg)
val = loader(Images("val"), cfg["validation_batch"], False, vg)
assert (len(train.dataset), len(val.dataset)) == (4708, 524)
probe = preprocess(val.dataset.images[:2])
criterion = torch.nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
run = folder / ("experiment_" + case)
run.mkdir(exist_ok=False)
save_json(run / "config.json", dict(cfg, updates_per_epoch=len(train)))
print(run, flush=True)
history, traces, best, low, stale = [], [], None, float("inf"), 0
start = time.perf_counter()
with MemorySampler():
    for epoch in range(1, cfg["max_epochs"] + 1):
        t = time.perf_counter()
        trace = dict(epoch=epoch, train_start=rng_fingerprint(tg))
        order = hashlib.sha256()
        tm, _, _ = iterate(model, train, criterion, opt, order_hasher=order)
        trace.update(train_order_sha256=order.hexdigest(), before_validation=rng_fingerprint(tg))
        if epoch <= len(ref):
            assert order.hexdigest() == ref[epoch-1]["train_order_sha256"]
        vm, _, _ = iterate(model, val, criterion)
        trace["after_validation"] = rng_fingerprint(tg)
        assert trace["before_validation"] == trace["after_validation"]
        row = dict(epoch=epoch, epoch_seconds=time.perf_counter()-t)
        for name, metrics in (("train", tm), ("val", vm)):
            row.update({f"{name}_{k}": v for k, v in metrics.items() if k != "confusion_matrix"})
        history.append(row)
        pd.DataFrame(history).to_csv(run / "history.csv", index=False)
        key = (vm["balanced_accuracy"], vm["pneumonia_recall"], -vm["loss"])
        trace["checkpoint_updated"] = best is None or key > best
        if trace["checkpoint_updated"]:
            best, selected, result = key, epoch, vm
            torch.save(dict(state_dict=model.state_dict(), epoch=epoch, validation=vm,
                            probe_scores=probe_scores(model, probe).tolist(), rng_protocol=RNG_PROTOCOL),
                       run / "best.pt")
        trace["after_checkpoint_check"] = rng_fingerprint(tg)
        assert trace["after_validation"] == trace["after_checkpoint_check"]
        traces.append(trace)
        save_json(run / "rng_trace.json", dict(protocol=RNG_PROTOCOL, epochs=traces))
        stale = 0 if vm["loss"] < low else stale + 1
        low = min(low, vm["loss"])
        print(f"{case} epoch={epoch} seconds={row['epoch_seconds']:.2f} train_loss={tm['loss']:.4f} val_loss={vm['loss']:.4f} BA={vm['balanced_accuracy']:.5f} recall={vm['pneumonia_recall']:.5f} best={selected} stale={stale}", flush=True)
        if stale >= cfg["patience"]:
            break
elapsed = time.perf_counter() - start
save_json(run / "summary.json", dict(best_epoch=selected, epochs_completed=epoch,
          validation=result, training_validation_checkpoint_seconds=elapsed))
print(f"completed {case} in {elapsed:.3f}s", flush=True)
