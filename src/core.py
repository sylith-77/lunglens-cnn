from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("LUNGLENS_DATA", str(ROOT.parent / "LungLens-data")))
DATA_FILE = RAW / "pneumoniamnist_224.npz"
PREPROCESS = {"size": 224, "grayscale_to_rgb": "repeat", "scale": "uint8/255",
              "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
              "extra_crop": False, "augmentation": False}
WEIGHT_ID = "MobileNet_V3_Small_Weights.IMAGENET1K_V1"
SELECTION = ["validation_balanced_accuracy", "validation_pneumonia_recall", "negative_validation_loss"]
RNG_PROTOCOL = "rng_isolated_v1"


def setup(seed=42):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.hub.set_dir(str(RAW / "torch"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def independent_generator(seed=42):
    """One independent CPU generator per role; seed is not a tuning variable."""
    return torch.Generator(device="cpu").manual_seed(seed)


@contextmanager
def preserve_rng():
    """Observation and reload work must not change training randomness."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def rng_fingerprint(train_generator):
    def digest(state):
        return hashlib.sha256(state.numpy().tobytes()).hexdigest()
    return {"torch_cpu": digest(torch.get_rng_state()), "train_generator": digest(train_generator.get_state())}


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def environment():
    names = ["torch", "torchvision", "medmnist", "numpy", "pandas", "scikit-learn", "matplotlib", "streamlit", "Pillow", "psutil"]
    try:
        revision = subprocess.check_output(["git", "-c", f"safe.directory={ROOT.as_posix()}", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except subprocess.CalledProcessError:
        revision = None
    return {"recorded_at": datetime.now().astimezone().isoformat(), "platform": platform.platform(),
            "python": platform.python_version(), "cpu": "Intel Core i7-4770, 4 cores / 8 logical processors",
            "ram_bytes": psutil.virtual_memory().total, "device": "cpu", "dtype": "float32",
            "torch_threads": torch.get_num_threads(), "loader_workers": 0,
            "packages": {n: importlib.metadata.version(n) for n in names}, "git_revision": revision,
            "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sorted((ROOT / "src").glob("*.py"))}}


def fresh_run(label):
    run = ROOT / "runs" / (datetime.now().strftime("%Y%m%dT%H%M%S") + "_" + label)
    run.mkdir(parents=True, exist_ok=False)
    save_json(run / "environment.json", environment())
    save_json(run / "status.json", {"status": "running", "started_at": datetime.now().astimezone().isoformat()})
    return run


def status(run, state, **kwargs):
    old = read_json(run / "status.json")
    save_json(run / "status.json", {**old, "status": state, "updated_at": datetime.now().astimezone().isoformat(), **kwargs})


class Images(Dataset):
    def __init__(self, split, limit=None):
        with np.load(DATA_FILE) as z:
            self.images = z[f"{split}_images"][:limit]
            self.labels = z[f"{split}_labels"][:limit].reshape(-1).astype(np.int64)
        self.split = split

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.images[i], int(self.labels[i]), f"{self.split}_{i:05d}"


def preprocess(images):
    a = np.asarray(images)
    if a.ndim == 2:
        a = a[None, ...]
    if a.ndim == 4:
        a = a[..., 0]
    x = torch.from_numpy(np.ascontiguousarray(a)).float().unsqueeze(1).repeat(1, 3, 1, 1) / 255.0
    return (x - torch.tensor(PREPROCESS["mean"]).view(1, 3, 1, 1)) / torch.tensor(PREPROCESS["std"]).view(1, 3, 1, 1)


def collate(batch):
    images, labels, ids = zip(*batch)
    return preprocess(np.stack(images)), torch.tensor(labels, dtype=torch.long), list(ids)


def loader(dataset, batch=16, shuffle=False, generator=None):
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=0, collate_fn=collate, generator=generator)


class MobileNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        base = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(576, 2)
        self.features.requires_grad_(False)
        self.features.eval()

    def train(self, mode=True):
        super().train(mode)
        self.features.eval()
        return self

    def extract(self, x):
        return self.pool(self.features(x)).flatten(1)

    def forward(self, x):
        return self.head(self.extract(x))

    @property
    def cam_layer(self):
        return self.features[-1]


class CustomCNN(nn.Module):
    def __init__(self, dropout=0.2, bn_momentum=0.1):
        super().__init__()
        channels = [3, 16, 32, 64, 96]
        self.blocks = nn.Sequential(*[nn.Sequential(nn.Conv2d(a, b, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(b, momentum=bn_momentum), nn.ReLU()) for a, b in zip(channels[:-1], channels[1:])])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(96, 2)

    def forward(self, x):
        return self.head(self.dropout(self.pool(self.blocks(x)).flatten(1)))

    @property
    def cam_layer(self):
        return self.blocks[-1][-1]


def metrics(y, scores):
    y = np.asarray(y, dtype=int)
    pred = (np.asarray(scores) >= 0.5).astype(int)
    cm = np.zeros((2, 2), dtype=int)
    np.add.at(cm, (y, pred), 1)
    tn, fp, fn, tp = cm.ravel().tolist()
    recall = tp / (tp + fn) if tp + fn else 0.0
    normal_recall = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    return {"accuracy": float((pred == y).mean()), "balanced_accuracy": (recall + normal_recall) / 2,
            "pneumonia_recall": recall, "normal_recall": normal_recall, "pneumonia_precision": precision,
            "pneumonia_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "confusion_matrix": cm.tolist(), "n": len(y)}


def load_model(run):
    run = Path(run)
    cfg = read_json(run / "config.json")
    with preserve_rng():
        model = MobileNet(False) if cfg["model"] == "mobilenet" else CustomCNN(cfg.get("dropout", 0.2), cfg.get("bn_momentum", 0.1))
        checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
    return model, cfg, checkpoint


def gradcam(model, image, target=1):
    model.eval()
    activation = []
    def capture(_, __, out):
        activation.append(out)
        out.retain_grad()
    handle = model.cam_layer.register_forward_hook(capture)
    try:
        with torch.enable_grad():
            x = preprocess(image).requires_grad_(True)
            model.zero_grad(set_to_none=True)
            logits = model(x)
            logits[0, target].backward()
            a = activation[0]
            raw = torch.relu((a.grad.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
            raw = torch.nn.functional.interpolate(raw, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
            maximum = float(raw.max().detach())
            heat = (raw / maximum if maximum > 0 else raw).detach().numpy()
            return heat, {"target_class": target, "target_score": "pre-softmax pneumonia logit", "feature_shape": list(a.shape[1:]),
                          "score_pneumonia": float(logits.softmax(1)[0, 1].detach()), "raw_cam_max": maximum}
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
