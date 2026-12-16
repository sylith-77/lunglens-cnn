"""Download the official 224 file outside Git; inspect labels and official splits."""
import hashlib
import time
import urllib.request

import numpy as np
import torch

from src.core import RAW, DATA_FILE, ROOT, PREPROCESS, MobileNet, save_json, setup, environment

URL = "https://zenodo.org/records/10519652/files/pneumoniamnist_224.npz?download=1"
MD5 = "d6a3c71de1b945ea11211b03746c1fe1"


def main():
    setup()
    RAW.mkdir(parents=True, exist_ok=True)
    if not DATA_FILE.exists():
        temp = DATA_FILE.with_suffix(".npz.tmp")
        print(f"Downloading official 224 dataset to {DATA_FILE}", flush=True)
        start = time.perf_counter()
        with urllib.request.urlopen(URL, timeout=120) as response, open(temp, "wb") as f:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                f.write(chunk)
        if hashlib.md5(temp.read_bytes()).hexdigest() != MD5:
            raise RuntimeError("Official download checksum mismatch; original partial file retained")
        temp.rename(DATA_FILE)
        print(f"Download completed in {time.perf_counter()-start:.1f}s", flush=True)
    report = {"source": URL, "official_metadata": "https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py",
              "generation": "https://github.com/MedMNIST/MedMNIST/blob/main/on_medmnist_plus.md", "official_md5": MD5,
              "raw_file": str(DATA_FILE), "raw_bytes": DATA_FILE.stat().st_size,
              "labels": {"0": "normal", "1": "pneumonia"}, "preprocess": PREPROCESS,
              "provided_preprocessing": "Official source grayscale center crop, then resize to 224; some small source images upsampled.",
              "clinical_use": False, "license": "CC BY 4.0", "splits": {}}
    with np.load(DATA_FILE) as z:
        for split, n in [("train", 4708), ("val", 524), ("test", 624)]:
            x, y = z[f"{split}_images"], z[f"{split}_labels"].reshape(-1)
            assert x.shape == (n, 224, 224), (split, x.shape)
            assert set(np.unique(y)) == {0, 1}
            report["splits"][split] = {"images_shape": list(x.shape), "dtype": str(x.dtype),
                                        "normal": int((y == 0).sum()), "pneumonia": int((y == 1).sum()),
                                        "id_rule": f"{split}_{{official_index:05d}}"}
    save_json(ROOT / "artifacts/data_info.json", report)
    save_json(ROOT / "artifacts/environment.json", environment())
    print(report["splits"], flush=True)
    print("Preparing official pretrained weights (not training)", flush=True)
    model = MobileNet(True)
    print({"total_parameters": sum(p.numel() for p in model.parameters()), "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}, flush=True)


if __name__ == "__main__":
    main()
