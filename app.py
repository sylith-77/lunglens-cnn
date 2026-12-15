"""LungLens 발표 화면. 선택한 입력만 계산하고 기존 공식 결과는 따로 표시한다."""
import base64
import io
import threading
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
import streamlit as st
import torch

from src.core import DATA_FILE, gradcam, load_model, read_json

ROOT = Path(__file__).resolve().parent
UI = ROOT / "web"
REPORT = read_json(UI / "results.json")
DEFAULT = {"id": "test_00332", "condition": "original"}
CONDITIONS = ("original", "A", "B", "C", "D")

st.set_page_config(page_title="LungLens", page_icon="🫁", layout="wide", initial_sidebar_state="collapsed")
st.html("""<style>
[data-testid="stHeader"],[data-testid="stToolbar"],#MainMenu,footer,[data-testid="stDecoration"]{display:none!important}
[data-testid="stMainBlockContainer"]{max-width:none!important;padding:0!important}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"]{gap:0!important}
[data-testid="stAppViewContainer"],.stApp{background:#F8FAFC!important}
</style>""")


# 노트북 24장의 독립변형. 원본 픽셀에서 매번 시작하며 정규화는 gradcam 내부에서 적용한다.
def 독립변형(원영상, 조건):
    x = 원영상.astype(np.float64)
    if 조건 in ('A', 'B'):
        변경 = x + (17.85 if 조건 == 'A' else -17.85)
    elif 조건 in ('C', 'D'):
        평균 = x.mean()
        변경 = 평균 + (x - 평균) * (1.25 if 조건 == 'C' else 0.8)
    else:
        raise ValueError('승인된 네 변형만 허용합니다.')
    return np.clip(변경, 0.0, 255.0)


# src/finalize.py와 동일한 폐렴 히트맵 중첩. 학습·평가 코드는 배포하지 않는다.
def overlay(image, heat):
    gray = np.repeat(image[..., None], 3, axis=2).astype(float)
    color = matplotlib.colormaps["jet"](heat)[..., :3] * 255
    alpha = (heat * .55)[..., None]
    return np.clip(gray * (1-alpha) + color * alpha, 0, 255).astype(np.uint8)


@st.cache_resource(show_spinner=False)
def resources():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    dataset = UI / "test_224.npz"
    with np.load(dataset if dataset.is_file() else DATA_FILE, allow_pickle=False) as archive:
        images = archive["test_images"]
        labels = archive["test_labels"].reshape(-1)
    models = {}
    for item in REPORT["models"]:
        model, _, checkpoint = load_model(ROOT / item["run"])
        if checkpoint["epoch"] != item["epoch"]:
            raise ValueError("배포 가중치의 선택 epoch가 기존 후보와 다릅니다.")
        models[item["key"]] = model.eval()
    # 여러 방문자가 동시에 접속해도 공유 모델의 후크와 역전파가 서로 겹치지 않게 한다.
    return images, labels, models, threading.Lock()


def png(image):
    stream = io.BytesIO()
    Image.fromarray(np.rint(image).astype(np.uint8)).save(stream, format="PNG", compress_level=2)
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


@st.cache_data(max_entries=64, show_spinner=False)
def result_for(index, condition, signature):
    images, labels, models, lock = resources()
    image = images[index] if condition == "original" else 독립변형(images[index], condition)
    row = {"condition": condition, "truth": int(labels[index]), "input": png(image)}
    for name, model in models.items():
        # 한 번의 순전파로 얻은 확률과 같은 로짓의 기울기를 사용한다.
        with lock:
            heat, meta = gradcam(model, image, target=1)
        prob = meta["score_pneumonia"]
        row[name] = {"image": png(overlay(image, heat)), "prediction": int(prob >= .5), "prob": prob}
    return row


def read_selection():
    # 사용자 입력은 ID 목록과 네 조건 안에서만 해석한다.
    state = st.session_state.get("lens", {})
    selected = state.get("selection", DEFAULT) if hasattr(state, "get") else getattr(state, "selection", DEFAULT)
    if not isinstance(selected, dict) or selected.get("condition") not in CONDITIONS:
        return DEFAULT
    if selected.get("id") not in ids:
        return DEFAULT
    return selected


ids = [f"test_{i:05d}" for i in range(REPORT["n"])]
selection = read_selection()
index = int(selection["id"].split("_")[1])
signature = tuple((m["run"], m["epoch"], (ROOT / m["run"] / "best.pt").stat().st_mtime_ns) for m in REPORT["models"])
screen = st.components.v2.component(
    "lunglens_view", html='<div id="lens"></div>',
    css=(UI / "screen.css").read_text(encoding="utf-8"),
    js=(UI / "screen.js").read_text(encoding="utf-8"),
)
rows = [result_for(index, "original", signature)]
if selection["condition"] != "original":
    rows.append(result_for(index, selection["condition"], signature))
screen(key="lens", data={"ids": ids, "selected": selection, "rows": rows, "models": REPORT["models"]},
       default={"selection": DEFAULT}, on_selection_change=lambda: None)
