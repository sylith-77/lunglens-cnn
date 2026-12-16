"""Approved small observation-only RNG check: no optimizer steps, no test data."""
from __future__ import annotations

import io
import json
import time

import numpy as np
import torch
from torch import nn

from src.core import (ROOT, Images, loader, preprocess, load_model, independent_generator,
                      rng_fingerprint, preserve_rng, setup, save_json, sha256, RNG_PROTOCOL)
from src.experiment import iterate, probe_scores, feature_cache


def main():
    setup()
    out = ROOT / "artifacts/rng_correction_v1/rng_check.json"
    if out.exists():
        raise RuntimeError("RNG check record already exists; preserve the approved check")
    start = time.perf_counter()
    train_generator, val_generator = independent_generator(), independent_generator()
    checks = []
    def observe(name, operation):
        before = rng_fingerprint(train_generator)
        result = operation()
        after = rng_fingerprint(train_generator)
        entry = {"operation": name, "before": before, "after": after, "preserved": before == after}
        checks.append(entry)
        assert entry["preserved"], name
        return result
    try:
        mobile = observe("reload_saved_mobile", lambda: load_model(ROOT / "runs/20261214T140335_mobilenet_baseline"))[0]
        custom = observe("reload_saved_custom", lambda: load_model(ROOT / "runs/20261214T140421_custom_baseline"))[0]
        data = Images("val", 2)
        fixed_images = preprocess(data.images)
        criterion = nn.CrossEntropyLoss()
        for name, model in [("mobilenet", mobile), ("custom", custom)]:
            batches = loader(data, batch=2, generator=val_generator)
            observe(f"{name}_regular_validation", lambda: iterate(model, batches, criterion))
            observe(f"{name}_fixed_image_probe", lambda: probe_scores(model, fixed_images))
            def serialize_probe():
                scores = probe_scores(model, fixed_images)
                buffer = io.BytesIO()
                torch.save({"state_dict": model.state_dict(), "probe_scores": scores.tolist()}, buffer)
            observe(f"{name}_checkpoint_probe_and_serialization", serialize_probe)
        for split in ("train", "val"):
            observe(f"{split}_feature_cache_hit", lambda: feature_cache(split, mobile, ROOT))
        def mini_feature_extraction():
            batches = loader(data, batch=2, generator=independent_generator())
            with preserve_rng(), torch.no_grad():
                for x, _, _ in batches:
                    mobile.extract(x)
        observe("feature_extraction_two_validation_images", mini_feature_extraction)
        with np.load(ROOT / "artifacts/features/val.npz") as cache:
            fixed_features = torch.from_numpy(cache["features"][:2])
        observe("mobile_cached_feature_probe", lambda: probe_scores(mobile, fixed_features, features=True))
        report = {"protocol": RNG_PROTOCOL, "passed": True, "optimizer_steps": 0, "images": "val_00000,val_00001",
                  "test_used": False, "seconds": time.perf_counter() - start, "checks": checks,
                  "source_sha256": {name: sha256(ROOT / name) for name in ("src/core.py", "src/experiment.py", "src/check_rng.py")}}
        save_json(out, report)
        print(json.dumps({"passed": True, "checks": len(checks), "optimizer_steps": 0, "seconds": report["seconds"]}), flush=True)
    except BaseException as exc:
        save_json(out, {"protocol": RNG_PROTOCOL, "passed": False, "optimizer_steps": 0, "test_used": False,
                        "checks": checks, "error": repr(exc)})
        raise


if __name__ == "__main__":
    main()
