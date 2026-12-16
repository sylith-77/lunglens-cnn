"""저장된 기록으로 설명용 노트북을 만들고 분석 셀의 출력만 저장합니다."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / ".venv/notebook_tools"
sys.path.insert(0, str(TOOLS))
import nbformat

cells = []


def md(text):
    cells.append(nbformat.v4.new_markdown_cell(dedent(text).strip()))


def code(purpose, text, interpretation=None):
    md("**코드의 목적:** " + purpose)
    cells.append(nbformat.v4.new_code_cell(dedent(text).strip()))
    if interpretation:
        md(interpretation)


md("""
# LungLens — 모델 설계·학습·개선·검증 과정

**저장된 실험 기록으로 설명하는 포트폴리오용 작업 노트**  
작성 범위: 검증 데이터로 모델별 후보를 선정한 단계까지 · 기준 산출물 커밋: `25f283c`

핵심 질문은 **사전학습된 MobileNet 특징을 활용하는 분류기와 처음부터 학습하는 작은 CNN이 같은 폐렴 분류 데이터에서 어떤 성능과 학습 비용을 보이는가**이다.
커스텀 CNN이 사전학습 모델을 이기는 것을 완료 조건으로 삼지 않았다. 문제를 관찰하고, 가설을 정해 한 조건을 바꾸고, 실제 결과를 근거로 판단하는 과정을 남겼다.

이 노트북의 실행 셀은 JSON·CSV·소스 텍스트를 읽고 표와 그래프를 만든다. 모델을 생성하거나 학습 모듈을 실행하지 않는다.
이미지 예시는 학습 데이터에서만 가져온다. 시험 데이터는 기존에 확정한 분할 수량만 설명하고 배열·이미지·예측은 읽지 않는다.
코드 발췌는 **화면에 출력하는 문자열**이며 학습 코드로 실행되지 않는다.

## 목차

1. [프로젝트 목적과 문제 정의](#s1)
2. [데이터셋 확인 및 탐색](#s2)
3. [평가 기준 설정](#s3)
4. [커스텀 CNN 설계 및 구현](#s4)
5. [MobileNet 설계 및 구현](#s5)
6. [모델별 성능 개선 실험](#s6)
7. [난수 처리 문제 발견 및 수정](#s7)
8. [수정 후 재실험 결과 비교](#s8)
9. [모델별 최종 검증 후보 선정](#s9)

**범위의 끝:** 두 후보 사이의 최종 시험 비교와 최종 모델 선정은 아직 하지 않았다. 이후 시험 평가·Grad-CAM·시연 결과를 이 노트북에 만들어 넣지 않는다.
""")

code("기록을 읽고 시각화할 분석 도구와 한글 글꼴을 설정한다. 학습용 모듈이나 PyTorch는 가져오지 않는다.", r'''
from pathlib import Path
import ast
import json
import zipfile
import platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import FancyBboxPatch
from IPython.display import display, Markdown, HTML, Code

%matplotlib inline

# 노트북을 저장소 루트 또는 notebooks 폴더에서 실행할 수 있게 한다.
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "artifacts/rng_correction_v1/review.json").is_file())

# 기록을 읽는 함수이며 원본 파일을 쓰거나 변경하지 않는다.
def 기록(relative_path):
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))

# Windows의 한글 글꼴을 등록하여 보고서용 그림의 글자 깨짐을 막는다.
font_path = Path("C:/Windows/Fonts/malgun.ttf")
if font_path.is_file():
    font_manager.fontManager.addfont(str(font_path))
    한글글꼴 = font_manager.FontProperties(fname=str(font_path)).get_name()
else:
    한글글꼴 = next((f.name for f in font_manager.fontManager.ttflist
                     if f.name in ["NanumGothic", "Noto Sans CJK KR", "AppleGothic"]), "DejaVu Sans")
plt.rcParams.update({"font.family": 한글글꼴, "axes.unicode_minus": False,
                     "font.size": 11, "axes.titlesize": 14, "axes.labelsize": 11,
                     "figure.dpi": 130, "savefig.dpi": 180})

# 같은 조건은 수정 전·후와 관계없이 같은 색을 사용한다.
색 = {"M30": "#60758D", "M60": "#126D9D", "C기준": "#2A7255",
      "CLR": "#D48325", "CBN": "#8756A2"}
이름 = {"M30": "MobileNet 최대 30", "M60": "MobileNet 최대 60",
       "C기준": "커스텀 기준", "CLR": "커스텀 LR 0.0003", "CBN": "커스텀 BN 0.01"}

def 표(frame, 제목=None):
    """읽기 쉬운 표를 출력하고 열 이름과 단위를 그대로 유지한다."""
    if 제목:
        display(Markdown("**" + 제목 + "**"))
    html = frame.to_html(index=False, border=0, classes="lunglens-table", escape=True)
    display(HTML("<style>.lunglens-table{border-collapse:collapse;font-size:14px;}"
                 ".lunglens-table th{background:#eaf1f5;padding:9px;text-align:left;}"
                 ".lunglens-table td{padding:8px;border-bottom:1px solid #dce4ea;}"
                 ".lunglens-table tr:nth-child(even){background:#f8fafb;}</style>" + html))

def 그림(fig, 해석):
    """그림과 그 아래의 해석을 함께 저장된 출력으로 남긴다."""
    fig.tight_layout()
    display(fig)
    plt.close(fig)
    display(Markdown("**해석:** " + 해석))

def 소스(relative_path, 이름값):
    """실제 소스의 정의를 문자열로 출력한다. 정의 자체를 실행하지 않는다."""
    tree = ast.parse((ROOT / relative_path).read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == 이름값)
    # 원래 계산 문장은 유지하고 영문 문서 문자열과 주석만 발췌에서 뺀다.
    for item in ast.walk(node):
        if isinstance(item, (ast.ClassDef, ast.FunctionDef)) and item.body:
            if isinstance(item.body[0], ast.Expr) and isinstance(item.body[0].value, ast.Constant) and isinstance(item.body[0].value.value, str):
                item.body = item.body[1:]
    display(Code("# 원본: " + relative_path + " / " + 이름값 + "\n" + ast.unparse(node), language="python"))

print("실행 범위: 저장된 기록 조회·표·그래프 생성")
print("학습 모듈 가져오기: 없음 / 모델 생성·학습·추론: 없음")
print("분석 셀 Python:", platform.python_version(), "/ 한글 글꼴:", 한글글꼴)
''', "분석 셀의 Python은 노트북 출력 생성 환경이다. 아래의 학습 환경은 별도로 저장된 `environment.json`에서 설명하며, 노트북 실행시간을 학습시간으로 보고하지 않는다.")

code("이미 확인된 수정 전·후 실행 기록을 연결한다. 수치는 요약 파일과 epoch 로그에서 읽으며 예측을 다시 계산하지 않는다.", r'''
수정검토 = 기록("artifacts/rng_correction_v1/review.json")
수정배치 = 기록("artifacts/rng_correction_v1/batch.json")
데이터정보 = 기록("artifacts/data_info.json")
실행 = {}

def 조건키(config):
    if config["model"] == "mobilenet":
        return "M60" if config["max_epochs"] == 60 else "M30"
    if config["lr"] == 0.0003:
        return "CLR"
    return "CBN" if config.get("bn_momentum", 0.1) == 0.01 else "C기준"

for 연결 in 수정배치["runs"]:
    for 세대, 경로 in [("수정 전", 연결["original"]), ("수정 후", 연결["corrected"])]:
        cfg = 기록(경로 + "/config.json")
        key = 조건키(cfg)
        실행[(세대, key)] = {
            "경로": 경로, "설정": cfg,
            "요약": 기록(경로 + "/summary.json"),
            "곡선": pd.read_csv(ROOT / 경로 / "history.csv"),
            "환경": 기록(경로 + "/environment.json"),
            "재로딩": 기록(경로 + "/reload_check.json")}

def 결과표(세대, keys=None):
    rows = []
    for key in (keys or list(이름)):
        r = 실행[(세대, key)]
        s, m = r["요약"], r["요약"]["validation"]
        rows.append({"조건": 이름[key], "선택 epoch": s["best_epoch"], "실행 epoch": s["epochs_completed"],
                     "균형 정확도(%)": f"{m['balanced_accuracy']*100:.2f}",
                     "정확도(%)": f"{m['accuracy']*100:.2f}",
                     "폐렴 재현율(%)": f"{m['pneumonia_recall']*100:.2f}",
                     "정상 재현율(%)": f"{m['normal_recall']*100:.2f}",
                     "검증 손실": f"{m['loss']:.4f}",
                     "학습·검증·저장(초)": f"{s['training_validation_checkpoint_seconds']:.1f}"})
    return pd.DataFrame(rows)

출처표 = pd.DataFrame([
    ["요구사항·합의·변경", "PLAN.md", "실험 이유와 승인 범위"],
    ["데이터 준비", "src/prepare.py · artifacts/data_info.json", "공식 224·분할·라벨"],
    ["모델·입력 처리", "src/core.py", "두 모델과 공통 전처리"],
    ["학습·선택", "src/experiment.py", "손실·옵티마이저·조기 종료·선택"],
    ["수정 전 5회", "수정배치의 original 경로", "당시 관측과 비교 한계"],
    ["RNG 수정", "src/check_rng.py · src/rerun_correction.py", "확인·재실험 경계"],
    ["수정 후 5회", "수정배치의 corrected 경로", "현재 후보 선택의 근거"],
    ["결과 보존", "로컬 커밋 25f283c", "수정 후 결과·곡선·후보 보존"]
], columns=["자료", "원본 위치", "이 노트북에서 사용하는 내용"])
표(출처표, "이미 확인한 원본과 설명의 연결")
''', "이후 표와 그림의 지표는 이미 검증된 JSON·CSV를 읽어 표현한다. 시험 예측이나 재학습을 호출하지 않으며, 원본 재조사·추가 검증 작업도 만들지 않는다.")

md("""
<a id="s1"></a>
## 1. 프로젝트 목적과 문제 정의

입력은 흉부 X-ray, 출력은 **정상(0) 또는 폐렴(1)**이다. 폐렴을 양성 클래스로 둔다.
비교 대상은 ① 처음부터 학습한 작은 CNN과 ② ImageNet 사전학습 특징을 고정하고 새 분류기만 학습한 MobileNetV3-Small이다.

현재 Windows PC의 CPU에서 직접 실행한다는 조건 때문에, 커스텀 모델은 초반부터 공간 크기를 줄이고 큰 완전연결층을 피하는 구조로 설계했다.
MobileNet은 고정된 특징을 한 번 추출해 캐시로 재사용하여 반복 실험 비용을 줄였다.
이 선택의 이유는 기존 계획과 승인 기록에 있으며, 다른 구조를 실제 비교해 최적이라고 입증한 것은 아니다.

**해석의 경계:** 두 모델은 사전학습 여부·구조·학습 범위가 함께 다르다. 성능 차이를 CNN 구조 하나의 효과로 단정하지 않는다.
최종 시험 비교와 Grad-CAM은 원래 프로젝트의 후속 질문이지만, 현재 작성 범위에는 포함되지 않는다.
""")
code("실제 학습 환경과 224 실행 확인 기록을 요약해 설계의 실행 조건을 설명한다.", r'''
환경 = 실행[("수정 후", "C기준")]["환경"]
표(pd.DataFrame([
    ["실행 장치", 환경["cpu"] + " / CPU float32"],
    ["메모리", f"{환경['ram_bytes']/1024**3:.2f} GiB"],
    ["스레드 / DataLoader worker", f"{환경['torch_threads']} / {환경['loader_workers']}"],
    ["학습 Python", 환경["python"]],
    ["PyTorch / torchvision", 환경["packages"]["torch"] + " / " + 환경["packages"]["torchvision"]],
    ["MedMNIST", 환경["packages"]["medmnist"]]
], columns=["항목", "저장된 실행 정보"]), "학습 환경")

측정 = 기록("runs/20261214T134635_pilot_224/measurements.json")
rows = []
for key, label in [("mobilenet_features", "MobileNet 특징 추출"), ("custom_training", "커스텀 순전파·역전파·갱신")]:
    x = 측정[key]
    rows.append({"측정 구간": label, "측정 이미지(장)": x["measured_images"],
                 "처리시간(ms/장)": round(x["seconds_per_image"]*1000, 2),
                 "구간 최대 RSS(GB)": round(x["peak_rss_bytes"]/1e9, 2)})
표(pd.DataFrame(rows), "학습 전 224 측정용 실행의 기록")
display(Markdown("**해석:** 두 모델이 224 입력·배치 16으로 실행되는 것을 확인한 후 정식 학습으로 넘어갔다. 측정용 가중치를 정식 학습에 이어 쓰지 않았다. 짧은 측정값은 전체 실험시간 보장값으로 사용하지 않았다."))
''')

md("""
<a id="s2"></a>
## 2. 데이터셋 확인 및 탐색

**PneumoniaMNIST 공식 224×224 버전**을 사용했다. 출처는 [MedMNIST](https://medmnist.com/), 공식 파일은 [Zenodo의 pneumoniaMNIST 224 파일](https://zenodo.org/records/10519652/files/pneumoniamnist_224.npz?download=1)이다.
공식 학습·검증·시험 분할을 유지했으며 새로 무작위 분할하지 않았다. 분할과 인덱스가 사진 ID에 연결된다.

제공자는 흑백 원본을 중앙 자르기 후 목표 크기로 만들었다. 공식 224 버전은 28×28 파일을 단순히 확대한 대체물이 아니다.
다만 일부 작은 원본에는 공식 생성 과정에서도 확대가 적용된다. [공식 생성 설명](https://github.com/MedMNIST/MedMNIST/blob/main/on_medmnist_plus.md)

기존 확인은 크기·자료형·라벨·분할별 수량·클래스 수량에 초점을 두었다. 대규모 중복 검사나 병변 위치 검증을 수행했다고 서술하지 않는다.
아래 수량은 **저장된 데이터 확인 기록**을 사용한다. 시험 데이터는 기존 확정 분할인 624장이라는 정보만 설명한다.
""")
code("저장된 학습·검증 클래스 수량과 불균형을 표와 막대그래프로 표현한다.", r'''
rows = []
for split, label in [("train", "학습"), ("val", "검증")]:
    x = 데이터정보["splits"][split]
    n = x["images_shape"][0]
    rows.append({"분할": label, "전체(장)": n, "정상(장)": x["normal"], "폐렴(장)": x["pneumonia"],
                 "폐렴 비율(%)": round(x["pneumonia"]/n*100, 2), "입력 크기": "224×224 흑백", "자료형": x["dtype"]})
수량표 = pd.DataFrame(rows)
표(수량표, "기존 확인 기록에 저장된 학습·검증 구성")
print("시험 분할:", 데이터정보["splits"]["test"]["images_shape"][0], "장 — 기존 분할 정보만 표시")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, split, title in zip(axes, ["train", "val"], ["학습 분할", "검증 분할"]):
    x = 데이터정보["splits"][split]
    values = [x["normal"], x["pneumonia"]]
    bars = ax.bar(["정상", "폐렴"], values, color=["#8594A2", "#C47C40"])
    ax.bar_label(bars, labels=[f"{v:,}장\n{v/sum(values)*100:.1f}%" for v in values], padding=4)
    ax.set(title=title, ylabel="이미지 수(장)", ylim=(0, max(values)*1.23))
    ax.grid(axis="y", alpha=.18)
그림(fig, "학습·검증 모두 폐렴이 약 74%다. 정확도만 보면 다수 클래스의 영향을 크게 받을 수 있어 정상과 폐렴을 같은 비중으로 보는 균형 정확도를 선택 기준으로 사용했다. 불균형이 있지만 기준 손실에는 클래스 가중치를 넣지 않았고, 이후 가중 손실 실험도 실행하지 않았다.")
''')
code("학습 데이터에서 클래스별 앞의 세 사진만 읽어 예시로 표시한다. 시험 배열은 읽을 수 없도록 허용 목록을 제한한다.", r'''
# 저장소 밖 원본 경로를 사용하고, 이사한 경우 인접 데이터 폴더를 찾는다.
원본경로 = Path(데이터정보["raw_file"])
if not 원본경로.is_file():
    원본경로 = ROOT.parent / "LungLens-data/pneumoniamnist_224.npz"

def 학습배열(member):
    """학습 이미지·라벨만 읽는 시각화용 함수다."""
    if member not in {"train_images.npy", "train_labels.npy"}:
        raise ValueError("이 노트북은 학습 이미지·라벨만 읽습니다.")
    with zipfile.ZipFile(원본경로) as archive:
        with archive.open(member) as stream:
            return np.load(stream, allow_pickle=False)

학습라벨 = 학습배열("train_labels.npy").reshape(-1)
학습사진 = 학습배열("train_images.npy")
예시인덱스 = {cls: np.flatnonzero(학습라벨 == cls)[:3] for cls in [0, 1]}
fig, axes = plt.subplots(2, 3, figsize=(9, 6.2))
for row, cls in enumerate([0, 1]):
    for col, index in enumerate(예시인덱스[cls]):
        axes[row, col].imshow(학습사진[index], cmap="gray", vmin=0, vmax=255)
        axes[row, col].set_title(f"{'정상' if cls==0 else '폐렴'} · train_{index:05d}", fontsize=11)
        axes[row, col].axis("off")
그림(fig, "학습 분할에서 각 클래스의 앞 세 장을 고른 설명용 예시다. 통계적 대표성이나 병변의 전형성으로 선별한 사례는 아니다. 기존에 수행하지 않은 의료 영상 판독이나 병변 위치 분석을 추가하지 않는다.")
''')
code("실제 전처리 소스를 표시하고 학습 예시 두 장의 배열 변환만 설명한다. 모델에는 입력하지 않는다.", r'''
소스("src/core.py", "preprocess")
pp = 데이터정보["preprocess"]
배치원본 = 학습사진[[예시인덱스[0][0], 예시인덱스[1][0]]]
# 프로젝트와 같은 연산을 NumPy로 설명한다. 학습이나 추론을 위한 입력이 아니다.
세채널 = np.repeat(배치원본[:, None, :, :], 3, axis=1).astype(np.float32) / 255.0
평균 = np.array(pp["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
표준편차 = np.array(pp["std"], dtype=np.float32).reshape(1, 3, 1, 1)
정규화예시 = (세채널 - 평균) / 표준편차
표(pd.DataFrame([
    ["공식 제공", "흑백·중앙 자르기·224 크기", "데이터 생성 단계"],
    ["프로젝트 적용", "동일 흑백 영상의 3채널 복제", "MobileNet과 커스텀에 같은 입력"],
    ["프로젝트 적용", "픽셀 /255, ImageNet 평균·표준편차", "배치마다 적용"],
    ["적용하지 않음", "추가 자르기·무작위 증강", "기준과 모든 후속 조건에서 없음"]
], columns=["구분", "처리", "설명"]), "제공된 전처리와 직접 적용한 처리")
표(pd.DataFrame({"채널": ["채널 1", "채널 2", "채널 3"], "정규화 평균": pp["mean"],
                  "정규화 표준편차": pp["std"],
                  "예시 배치 최솟값": 정규화예시.min(axis=(0,2,3)).round(3),
                  "예시 배치 최댓값": 정규화예시.max(axis=(0,2,3)).round(3)}))
print("설명용 배열 모양:", 배치원본.shape, "→", 정규화예시.shape)
''', "같은 흑백 영상의 채널을 복제했지만 채널별 정규화 상수가 달라 정규화된 값은 채널마다 다르다. 전체 학습 영상을 미리 3채널 float 배열로 늘려 보관하지 않았고, 실제 학습 코드는 배치 단위로 변환했다. torchvision 기본의 256 크기 변경·224 중앙 자르기를 추가 적용한 파이프라인과는 구분한다.")

md(r"""
<a id="s3"></a>
## 3. 평가 기준 설정

폐렴을 양성으로 두면 혼동행렬은 **행=실제, 열=예측**, 순서=정상·폐렴이다.

\[
\mathrm{정확도}=\frac{TP+TN}{N},\quad
\mathrm{폐렴\ 재현율}=\frac{TP}{TP+FN},\quad
\mathrm{정상\ 재현율}=\frac{TN}{TN+FP}
\]
\[
\mathrm{균형\ 정확도}=\frac{\mathrm{정상\ 재현율}+\mathrm{폐렴\ 재현율}}{2}
\]

| 지표 | 의미 | 이 프로젝트에서의 역할 |
|---|---|---|
| 정확도 | 전체 중 맞힌 비율 | 전체 분류 결과를 설명 |
| 균형 정확도 | 두 클래스 재현율의 평균 | 클래스 불균형을 고려한 후보 선택의 1순위 |
| 폐렴 재현율 | 실제 폐렴을 폐렴으로 찾은 비율 | 놓친 폐렴을 설명하고 선택 동률을 해소 |
| 검증 손실 | 정답 클래스에 대한 점수의 오류를 반영한 CrossEntropy 평균 | 조기 종료와 선택 동률 해소 |

**가중치 선택:** ① 높은 검증 균형 정확도 → ② 높은 폐렴 재현율 → ③ 낮은 검증 손실.
초기 계획의 F1 우선안은 실행 승인 단계에서 이 기준으로 변경됐다. F1은 저장된 보조 결과이며 선택 기준으로 사용하지 않았다.
**조기 종료:** 검증 손실이 개선되지 않은 횟수를 센다. MobileNet patience 5, 커스텀 patience 3이다. 후보 선정과 조기 종료는 서로 다른 규칙이다.

학습 분할은 가중치 갱신, 검증 분할은 설정·가중치 선택에 사용한다. 시험 분할은 설정을 확정한 뒤 별도 승인을 받아 일반화 성능을 비교할 자료이며 지금 사용하지 않는다.
모든 조건에서 폐렴 softmax 점수 0.5 이상을 폐렴으로 판정했다. 점수가 보정된 임상 확률이라고 주장하지 않는다.
""")
code("실제 평가 계산 소스와 공통 학습 설정을 설명한다. 기존 예측을 새로 평가하지 않는다.", r'''
소스("src/core.py", "metrics")
rows = []
for key in ["M30", "C기준"]:
    cfg = 실행[("수정 후", key)]["설정"]
    rows.append({"모델": 이름[key], "손실": cfg["loss"], "옵티마이저": cfg["optimizer"],
                 "학습률": cfg["lr"], "가중치 감쇠": cfg["weight_decay"], "배치": cfg["batch"],
                 "최대 epoch": cfg["max_epochs"], "손실 patience": cfg["patience"], "seed": cfg["seed"]})
표(pd.DataFrame(rows), "기준 조건의 실제 설정")
''', "두 모델 모두 가중치 없는 CrossEntropyLoss와 Adam을 썼다. MobileNet은 고정 특징을 학습하므로 배치 256, 커스텀은 원본 영상을 처리하므로 배치 16이다. 같은 해상도와 검증 사진을 사용하지만 학습 범위와 배치가 다르므로 시간 차이를 구조 하나의 효과로 해석하지 않는다.")

md("""
<a id="s4"></a>
## 4. 커스텀 CNN 설계 및 구현

공간 크기를 초반부터 줄이는 네 블록을 직접 구성했다. 각 블록은 `Conv → BatchNorm → ReLU`다.
stride 2는 연산·활성값 메모리 비용을 줄이며, 전역 평균 풀링은 큰 완전연결층을 피한다.
마지막에 14×14 공간 정보가 남도록 했으나, 현재 노트북에서 Grad-CAM을 계산하지는 않는다.
이 구조가 다른 커스텀 구조보다 우월하다는 비교 실험은 하지 않았다.
""")
code("실제 공통 학습·검증 함수의 계산 순서를 보여준다. 소스를 문자열로 출력할 뿐 이 함수를 호출하지 않는다.", r'''
소스("src/experiment.py", "iterate")
''', "optimizer가 있을 때만 기울기를 지우고, logit으로 CrossEntropy 손실을 계산한 뒤 역전파와 가중치 갱신을 한다. 검증에서는 평가 모드와 기울기 계산 중단을 적용하고 RNG 상태도 보존한다. softmax 점수는 지표·로그를 위한 값이며 손실함수에는 logit을 입력한다. 학습 중 집계한 결과와 epoch 종료 후 검증 결과를 구분해 읽어야 한다.")
code("실제 구현을 보여주고 채널·공간 크기·계층 역할을 정리한다.", r'''
소스("src/core.py", "CustomCNN")
표(pd.DataFrame([
    ["입력", "3×224×224", "같은 흑백 영상의 3채널 복제"],
    ["Conv3×3·BN·ReLU 1", "16×112×112", "기초 영상 특징과 초기 축소"],
    ["Conv3×3·BN·ReLU 2", "32×56×56", "채널 증가와 공간 축소"],
    ["Conv3×3·BN·ReLU 3", "64×28×28", "더 넓은 범위의 특징 결합"],
    ["Conv3×3·BN·ReLU 4", "96×14×14", "공간 특징을 남기는 마지막 블록"],
    ["전역 평균 풀링", "96", "채널별 공간 평균"],
    ["Dropout 0.2", "96", "학습 시 일부 활성값을 제외"],
    ["Linear(96, 2)", "정상·폐렴 logit 2개", "두 클래스 점수 출력"]
], columns=["계층", "출력 크기", "역할"]), "실제 커스텀 구조")
print("저장된 총·학습 파라미터 수:", 실행[("수정 후", "C기준")]["요약"]["total_parameters"])

fig, ax = plt.subplots(figsize=(12, 2.8))
ax.set(xlim=(0, 12), ylim=(0, 2.5))
ax.axis("off")
labels = ["입력\n3×224×224", "블록 1\n16×112×112", "블록 2\n32×56×56", "블록 3\n64×28×28", "블록 4\n96×14×14", "평균 풀링\nDropout·분류"]
for i, text in enumerate(labels):
    x = i*2 + .05
    ax.add_patch(FancyBboxPatch((x,.65),1.65,1.1,boxstyle="round,pad=.08",facecolor="#e7f1eb",edgecolor=색["C기준"]))
    ax.text(x+.825,1.2,text,ha="center",va="center",fontsize=10)
    if i<5:
        ax.annotate("",xy=(x+1.95,1.2),xytext=(x+1.73,1.2),arrowprops={"arrowstyle":"->","color":"#50616b"})
ax.set_title("커스텀 CNN의 실제 데이터 흐름")
그림(fig, "모든 합성곱은 3×3, padding 1, stride 2, bias=False이다. BatchNorm의 학습 가능한 계수까지 전체 모델을 처음부터 학습했다.")
''')
code("수정 전 최초 커스텀 기준 실행의 학습·검증 곡선을 읽어 당시 문제 발견의 근거를 보여준다.", r'''
def 기준곡선(세대, key):
    run = 실행[(세대, key)]
    h, s = run["곡선"], run["요약"]
    fig, axes = plt.subplots(1,2,figsize=(11,3.6))
    for ax, metric, title in zip(axes, ["loss","accuracy"], ["손실", "정확도(%)"]):
        scale = 100 if metric=="accuracy" else 1
        ax.plot(h.epoch,h["train_"+metric]*scale,label="학습",color=색[key])
        ax.plot(h.epoch,h["val_"+metric]*scale,label="검증",color=색[key],linestyle="--")
        ax.axvline(s["best_epoch"],color="#59636a",linestyle=":",label=f"선택 {s['best_epoch']} epoch")
        ax.set(title=세대+" · "+이름[key]+" · "+title,xlabel="epoch",ylabel=title)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=9))
        ax.grid(alpha=.18)
        ax.legend()
    return fig

그림(기준곡선("수정 전", "C기준"), "학습 손실은 감소했지만 검증 손실과 클래스별 지표가 epoch 사이에서 변동했다. 당시에는 학습률을 낮추면 갱신이 작아져 변동이 줄 수 있다는 가설을 세웠다. 이후 RNG 문제가 발견돼 이 결과를 최종 후보 선정에서 제외하고 참고 기록으로 보존했다.")
표(결과표("수정 전", ["C기준"]), "수정 전 최초 기준 실행의 관측값")
''')

md("""
<a id="s5"></a>
## 5. MobileNet 설계 및 구현

정확한 모델은 **torchvision MobileNetV3-Small**, 가중치는 **`IMAGENET1K_V1`**이다.
ImageNet에서 얻은 특징을 활용하고 현재 CPU에서 반복 학습 비용을 줄이기 위해 선택했다. 다른 사전학습 모델과의 실측 경쟁에서 이 모델을 골랐다는 기록은 없다.

특징 추출부 전체와 그 BatchNorm 통계를 고정하고, 전역 평균 풀링 뒤의 **새 Linear(576, 2)**만 학습했다.
원래 ImageNet 분류기는 사용하지 않는다. 전체 모델 또는 일부 합성곱을 갱신하는 미세조정은 수행하지 않았다.
공통 설정 파일에 `dropout=0.2`가 있어도 실제 MobileNet 분류기는 선형층 하나이며 Dropout 계층은 없다. 실제 구조를 설정 키만으로 추정하지 않아야 한다.
""")
code("실제 MobileNet 구현과 고정·학습 범위를 보여준다.", r'''
소스("src/core.py", "MobileNet")
s = 실행[("수정 후", "M60")]["요약"]
표(pd.DataFrame([
    ["사전학습 특징 추출부", "MobileNetV3-Small features", "고정, 평가 모드"],
    ["전역 평균 풀링", "공간 특징을 576차원으로", "학습 파라미터 없음"],
    ["새 분류기", "Linear(576, 2)", "새 초기화, 이 계층만 학습"]
], columns=["구성", "동작", "학습 여부"]))
표(pd.DataFrame([["전체 파라미터", s["total_parameters"]], ["학습 파라미터", s["trainable_parameters"]]], columns=["구분", "개수"]))

fig, ax = plt.subplots(figsize=(11,2.8))
ax.set(xlim=(0,11),ylim=(0,2.5)); ax.axis("off")
items=[(.1,2.0,"입력\n3×224×224","#f0f3f6"),(2.8,2.5,"사전학습 features\n고정·BN 평가 모드","#e8eef4"),(6,1.7,"전역 평균\n576차원","#e8eef4"),(8.5,2.1,"새 Linear\n576 → 2 학습","#d9ecf7")]
for x,w,t,fill in items:
    ax.add_patch(FancyBboxPatch((x,.65),w,1.1,boxstyle="round,pad=.08",facecolor=fill,edgecolor=색["M60"]))
    ax.text(x+w/2,1.2,t,ha="center",va="center",fontsize=11)
for left,right in [(2.2,2.7),(5.4,5.9),(7.8,8.4)]:
    ax.annotate("",xy=(right,1.2),xytext=(left,1.2),arrowprops={"arrowstyle":"->"})
ax.set_title("고정 특징 추출과 분류기 학습의 구분")
그림(fig, "features.requires_grad_(False)와 features.eval()을 함께 적용했다. 학습 모드로 전환할 때도 특징 추출부를 다시 평가 모드로 두므로 BatchNorm 통계가 갱신되지 않는다.")
''')
code("실제 특징 캐시 함수와 저장된 생성 조건을 설명한다. 이 함수는 출력만 하며 호출하지 않는다.", r'''
소스("src/experiment.py", "feature_cache")
캐시 = [기록("artifacts/features/"+split+".json") for split in ["train","val"]]
표(pd.DataFrame([{"분할": "학습" if x["signature"]["split"]=="train" else "검증", "사진(장)": x["n"],
                  "특징 차원": 576, "파일 크기(MiB)": round(x["bytes"]/1024**2,2),
                  "최초 추출·입력 처리(초)": round(x["extract_with_preprocess_seconds"],3),
                  "캐시 기록(초)": round(x["write_seconds"],3)} for x in 캐시]), "저장된 특징 캐시")
display(Markdown("**해석:** 각 사진의 ID·라벨·분할과 576차원 특징을 연결했다. 메타정보의 전처리·가중치·추출 위치가 같을 때 재사용한다. 캐시는 수정 전 최초 실행에서 생성됐지만 고정 특징과 전처리는 바뀌지 않아 수정 후에도 재사용했다. 이 노트북은 캐시를 다시 추출하거나 저장하지 않는다."))
''')
code("수정 전 MobileNet 기준 곡선에서 epoch 상한 확대를 제안한 근거를 보여준다.", r'''
그림(기준곡선("수정 전", "M30"), "30 epoch까지 검증 손실이 계속 감소했고 당시 최고 균형 정확도도 마지막 epoch에서 나왔다. 이 관찰로 최대 epoch만 60으로 늘려 추가 학습 여지를 확인하기로 했다. 무작정 더 오래 학습하는 규칙이 아니라 기존 곡선에 근거한 승인된 추가 1회였다.")
''')

# 이후 절은 같은 노트북에 이어 붙인다.
md("""
<a id="s6"></a>
## 6. 모델별 성능 개선 실험

기준 실험에서 문제를 관찰한 뒤 한 조건을 바꾸는 방식으로 진행했다. 아래 이유는 기존 계획·승인·판단 기록에 근거한다.
사전에 모든 조합을 실행한 탐색이나 실제 기록이 없는 설계 경쟁을 만들어 넣지 않는다.

| 조건 | 문제 발견·가설 | 바꾼 조건 | 유지한 주요 조건 |
|---|---|---|---|
| 커스텀 기준 | 현재 CPU에서 처음부터 학습할 출발점 필요 | 승인된 작은 CNN으로 기준 수립 | 224, Adam, LR .001, BN .1, Dropout .2 |
| 커스텀 LR | 검증 손실 변동을 작은 갱신으로 줄일 수 있을까 | LR .001 → .0003 | 기준 구조·BN .1·최대 12·patience 3·seed42 |
| 커스텀 BN | 낮은 LR에서도 변동이 남아 누적 통계 갱신을 바꾸면 어떨까 | BN momentum .1 → .01 | **원래 LR .001**·구조·최대 12·patience 3·seed42 |
| MobileNet 30 | 고정 특징의 분류기 학습 출발점 필요 | 새 Linear 분류기의 기준 수립 | 특징·BN 고정, 배치256, LR .001 |
| MobileNet 60 | 30 epoch까지 검증 손실 감소, 마지막 가중치 선택 | 최대 epoch 30 → 60 | 특징·캐시·분류기·LR·patience 5·seed42 |

BN momentum은 Adam의 모멘텀이 아니라 **BatchNorm의 누적 평균·분산 갱신 비율**이다. 값을 낮추면 최근 배치의 반영 비율이 작아진다.
검증 변동의 원인을 BN이라고 확정한 뒤 바꾼 것이 아니라, 승인된 추가 1회로 확인할 가설이었다.
""")
code("수정 전 다섯 실험의 당시 관측값을 보존 자료로 출력한다.", r'''
표(결과표("수정 전"), "수정 전 5회 — 최종 후보 선정에는 사용하지 않는 참고 기록")
display(Markdown("**당시 판단:** MobileNet 최대 60은 기준보다 검증 균형 정확도가 높았다. 커스텀의 낮은 LR과 낮은 BN momentum은 기준보다 낮았다. 그러나 이후 확인 작업의 RNG 소비가 드러나, 이 차이 전체를 각 변경 조건 하나의 효과로 해석하는 데 한계가 생겼다. 과거 수치를 수정하거나 삭제하지 않고 같은 조건을 수정 코드로 다시 실행했다."))
''')
code("수정 전 비교에서 관찰한 곡선을 한 화면에 정리한다. 모델별로 같은 조건 색을 유지한다.", r'''
fig, axes = plt.subplots(2,2,figsize=(12,7.2))
for row, keys, model in [(0,["M30","M60"],"MobileNet"),(1,["C기준","CLR","CBN"],"커스텀 CNN")]:
    for col, metric, title in [(0,"val_loss","검증 손실"),(1,"val_balanced_accuracy","검증 균형 정확도(%)")]:
        ax = axes[row,col]
        for key in keys:
            run = 실행[("수정 전",key)]; h=run["곡선"]; scale=100 if col==1 else 1
            ax.plot(h.epoch,h[metric]*scale,label=이름[key],color=색[key])
            e=run["요약"]["best_epoch"]
            ax.scatter(e,float(h.loc[h.epoch==e,metric].iloc[0])*scale,color=색[key],marker="*",s=110,zorder=4)
        ax.set(title="수정 전 · "+model+" · "+title,xlabel="epoch",ylabel=title)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=8)); ax.grid(alpha=.18); ax.legend(fontsize=9)
그림(fig, "별표는 각 실행에서 합의한 기준으로 선택한 epoch다. 커스텀은 낮은 LR에서도 큰 검증 변동이 남았다. 저장 전 확인 횟수가 실험마다 달라지는 구현 한계를 고려하여 이 그림을 수정 후 결과와 섞어 후보를 고르지 않는다.")
''')

md("""
<a id="s7"></a>
## 7. 난수 처리 문제 발견 및 수정

### 문제의 경로

수정 전에는 학습과 검증·확인 작업이 PyTorch CPU 전역 난수 상태를 공유했다.
일반 검증에서 DataLoader 반복자를 만들 때도 seed를 만들며 난수를 소비했고, 최고 가중치 갱신 시 `next(iter(batches['val']))`로 확인 사진을 가져오면서 **추가 소비**가 발생했다.
`shuffle=False`, worker 0, `torch.no_grad()`는 이 문제를 막는 조건이 아니었다.

확인 작업 자체가 가중치를 학습한 것은 아니다. 확인 이후의 난수 위치가 바뀌어 다음 학습 epoch의 셔플 seed와 커스텀 Dropout에 연결될 수 있었다.
수정 전 커스텀 기준과 두 변경 실험은 4 epoch 종료 시 확인 횟수가 처음 달라져, 5 epoch부터 서로 다른 난수 소비 경로를 가졌다.

**범위의 구분:** 일반 검증·저장 전 확인은 모든 정식 실행에 있었으므로 BN 조건만의 문제가 아니다.
반면 학습이 끝난 뒤의 재로딩 확인은 난수를 소비하더라도 이미 끝난 학습 경로를 바꾸지는 않는다.
당시 배치 순서와 Dropout 마스크는 저장하지 않았으므로 정확한 배열이나 성능 차이의 원인별 크기를 사후 복원할 수 없다.

### 실제 수정

- 학습 셔플·검증·특징 추출에 독립적인 Generator를 사용했다. 각 seed는 42이고 객체와 상태를 분리했다.
- 저장 전 확인에는 고정된 검증 사진 텐서를 사용했다.
- 검증·확인·모델 재로딩은 CPU RNG 상태를 보존하도록 했다. Python·NumPy 상태도 보존하는 문맥을 사용했다.
- 캐시 재사용 시 전역 난수를 두 번 소비하던 이전 보정을 제거했다.
- 학습 순서 해시와 검증·확인 전후의 학습 RNG 지문을 epoch별로 기록했다.

검증 손실·균형 정확도 등의 기존 수치가 허위가 된 문제는 아니다. **변경 조건의 효과를 비교할 때 난수 경로를 분리하지 못한 문제**다.
수정된 기준 실행과 비교해야 하므로 기존 다섯 조건을 각 1회씩 다시 실행했다. 사용자가 이 오류 수정 5회에 한해 횟수 상한의 예외를 승인했다.
기존 5회를 삭제하거나 횟수를 초기화하지 않았다.
""")
code("수정된 난수 분리 코드와 이미 완료한 짧은 RNG 확인 기록을 보여준다. 확인 코드를 재실행하지 않는다.", r'''
소스("src/core.py", "independent_generator")
소스("src/core.py", "preserve_rng")
짧은확인 = 기록("artifacts/rng_correction_v1/rng_check.json")
작업이름 = {
    "reload_saved_mobile":"저장 MobileNet 재로딩", "reload_saved_custom":"저장 커스텀 재로딩",
    "mobilenet_regular_validation":"MobileNet 일반 검증", "custom_regular_validation":"커스텀 일반 검증",
    "mobilenet_fixed_image_probe":"MobileNet 고정 사진 확인", "custom_fixed_image_probe":"커스텀 고정 사진 확인",
    "mobilenet_checkpoint_probe_and_serialization":"MobileNet 확인·저장", "custom_checkpoint_probe_and_serialization":"커스텀 확인·저장",
    "train_feature_cache_hit":"학습 특징 캐시 읽기", "val_feature_cache_hit":"검증 특징 캐시 읽기",
    "feature_extraction_two_validation_images":"검증 사진 2장 특징 처리", "mobile_cached_feature_probe":"캐시 특징 확인"}
표(pd.DataFrame([{"기존 확인 작업":작업이름.get(x["operation"],x["operation"]),
                  "학습 RNG 상태": "보존됨" if x["preserved"] else "보존되지 않음"} for x in 짧은확인["checks"]]), "승인 후 이미 수행한 짧은 RNG 상태 확인")
print("사용 사진:", 짧은확인["images"], "/ optimizer 갱신:", 짧은확인["optimizer_steps"], "회")
print("저장된 확인 결과:", "통과" if 짧은확인["passed"] else "실패")
''', "이 표는 기존 `rng_check.json`의 결과를 표시한다. 노트북에서는 검증·특징 추출·모델 재로딩을 다시 호출하지 않는다. 짧은 확인은 정식 실험 1회로 세지 않은 비학습 확인이며, 실제 학습 중 상태 보존 기록은 다음 표에서 별도로 설명한다.")
code("수정 후 실행에서 이미 확보한 공통 epoch의 통제 기록을 요약한다.", r'''
통제행 = []
for x in 수정검토["rng_controls"]:
    조건A = "MobileNet 기준" if x["a"].startswith("mobilenet") else "커스텀 기준"
    조건B = "최대 60" if "epochs60" in x["b"] else ("학습률 0.0003" if "lr0003" in x["b"] else "BN momentum 0.01")
    통제행.append({"비교":조건A+" ↔ "+조건B, "공통 epoch":x["common_epochs"],
                   "학습 사진 순서":"동일" if x["same_training_order"] else "차이",
                   "학습 RNG 시작·종료":"동일" if x["same_training_rng_start_and_end"] else "차이",
                   "학습 지표 차이":("저장된 학습 손실·정확도·균형 정확도 차이 0" if "maximum_training_metric_difference" in x else "학습률 변경으로 별도 해석")})
표(pd.DataFrame(통제행), "이미 기록된 수정 후 통제 결과")
print("모든 epoch의 검증·저장 확인 전후 학습 RNG 보존:", "보존됨" if 수정검토["observations_preserved_training_rng_in_all_epochs"] else "기록 확인 필요")
print("기존 5회:", "보존됨" if 수정검토["legacy_preserved"] else "기록 확인 필요", "/ 승인된 오류 수정 실행:", 수정검토["approved_exception_runs_completed"], "회")
''', "MobileNet 두 조건은 첫 30 epoch의 모든 학습·검증 지표가 같았다. 커스텀의 세 조건은 공통 epoch에서 같은 학습 순서와 난수 상태를 사용했다. 특히 기준과 BN 조건은 공통 7 epoch의 학습 지표도 같아, 이전의 확인 횟수에 따른 학습 경로 차이를 분리했다. 이 통제는 한 seed에서의 비교 조건을 설명하며 여러 seed의 일반적 우열을 입증하지는 않는다.")

md("""
<a id="s8"></a>
## 8. 수정 후 재실험 결과 비교

여기부터의 후보 비교는 **`rng_isolated_v1`의 다섯 실행끼리만** 한다.
같은 공식 검증 524장을 사용했고, 모델·하이퍼파라미터·조기 종료·가중치 선택 기준은 각 기존 조건과 같았다.
달라진 것은 승인된 난수 처리 절차다. 수정 전과 후의 수치 차이를 하이퍼파라미터 하나의 효과로 해석하지 않는다.
""")
code("이미 확정된 수정 후 수치를 요약 파일에서 읽어 표로 출력한다.", r'''
표(결과표("수정 후"), "수정 후 다섯 조건의 선택 가중치 검증 결과")
display(Markdown("**해석:** 이 표는 선택된 가중치의 결과다. 마지막 epoch의 결과나 검증 손실이 가장 낮았던 epoch와 다를 수 있다. 전체 수치는 저장된 원본을 그대로 읽어 표시하고 소수 둘째 자리로 반올림했다. 사용자에게 보고한 95.37%, 96.36%, 93.32%, 93.05%, 93.29%와 같은 기록이다."))
''')
code("조건별 학습·검증 손실, 정확도, 균형 정확도를 같은 조건 색으로 그린다. 별표는 선택 가중치다.", r'''
def 조건곡선(세대, keys, 제목):
    fig, axes = plt.subplots(2,2,figsize=(12,7.4))
    항목 = [("train_loss","학습 손실",1),("val_loss","검증 손실",1),
            ("val_accuracy","검증 정확도(%)",100),("val_balanced_accuracy","검증 균형 정확도(%)",100)]
    for ax, (metric,title,scale) in zip(axes.ravel(),항목):
        for key in keys:
            r=실행[(세대,key)]; h=r["곡선"]; e=r["요약"]["best_epoch"]
            ax.plot(h.epoch,h[metric]*scale,color=색[key],label=이름[key],marker="." if len(h)<20 else None)
            ax.scatter(e,float(h.loc[h.epoch==e,metric].iloc[0])*scale,color=색[key],marker="*",s=140,zorder=4)
        # 커스텀은 큰 초기 손실과 이후 변화를 함께 볼 수 있게 로그 축을 명시한다.
        if metric=="val_loss" and keys[0].startswith("C"):
            ax.set_yscale("log"); title="검증 손실(로그 축)"
        ax.set(title=title,xlabel="epoch",ylabel=title)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=9)); ax.grid(alpha=.18); ax.legend(fontsize=9)
    fig.suptitle(제목,fontsize=17,y=1.015)
    return fig

모바일30=실행[("수정 후","M30")]["요약"]["validation"]
모바일60=실행[("수정 후","M60")]["요약"]["validation"]
차이=(모바일60["balanced_accuracy"]-모바일30["balanced_accuracy"])*100
그림(조건곡선("수정 후",["M30","M60"],"수정 후 MobileNet — 최대 epoch 조건 비교"),
     f"첫 30 epoch는 겹친다. 이후 학습으로 선택 가중치의 균형 정확도가 {차이:.2f}%p 높아졌다. 최대 60 조건의 선택 epoch는 55이며, 단순히 마지막 가중치를 고른 것이 아니다.")
''')
code("커스텀 세 조건의 수정 후 곡선을 비교하고 결과를 해석한다.", r'''
기준=실행[("수정 후","C기준")]["요약"]["validation"]
lr=실행[("수정 후","CLR")]["요약"]["validation"]
bn=실행[("수정 후","CBN")]["요약"]["validation"]
그림(조건곡선("수정 후",["C기준","CLR","CBN"],"수정 후 커스텀 CNN — 같은 학습 난수 경로에서 조건 비교"),
     f"낮은 LR의 균형 정확도는 기준보다 {(lr['balanced_accuracy']-기준['balanced_accuracy'])*100:.2f}%p, 낮은 BN momentum은 {(bn['balanced_accuracy']-기준['balanced_accuracy'])*100:.2f}%p다. 초기 큰 손실을 삭제하지 않고 로그 축으로 표시했다. BN 조건의 변동이 남았으므로 과거 변동 전부를 확인 작업의 난수 소비 탓으로 설명하지 않는다. BN과 기준의 차이는 근소하여 일반적 우열로 단정하지 않는다.")
''')
code("학습 정확도와 검증 정확도의 관계도 별도로 표시한다. 과적합을 자동 확정하는 검사는 아니다.", r'''
fig, axes = plt.subplots(1,2,figsize=(12,3.8))
for ax, keys, title in zip(axes,[["M30","M60"],["C기준","CLR","CBN"]],["MobileNet","커스텀 CNN"]):
    for key in keys:
        h=실행[("수정 후",key)]["곡선"]
        ax.plot(h.epoch,h.train_accuracy*100,color=색[key],label=이름[key]+" 학습")
        ax.plot(h.epoch,h.val_accuracy*100,color=색[key],linestyle="--",label=이름[key]+" 검증")
    ax.set(title=title+" · 정확도",xlabel="epoch",ylabel="정확도(%)"); ax.grid(alpha=.18)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=8)); ax.legend(fontsize=8)
그림(fig, "학습 지표는 학습 모드에서 가중치가 바뀌는 동안 집계했고, 검증 지표는 epoch 종료 후 평가 모드에서 계산했다. 커스텀의 학습 모드에는 Dropout과 배치 통계 사용도 있으므로 두 곡선의 차이만으로 과적합 원인을 확정하지 않는다.")
''')
code("폐렴과 정상 재현율을 함께 표시해 특정 클래스에 치우치는 양상을 설명한다.", r'''
fig, axes = plt.subplots(2,1,figsize=(11,8))
for ax, keys, title in zip(axes,[["M30","M60"],["C기준","CLR","CBN"]],["MobileNet","커스텀 CNN"]):
    for key in keys:
        h=실행[("수정 후",key)]["곡선"]
        ax.plot(h.epoch,h.val_pneumonia_recall*100,color=색[key],label=이름[key]+" 폐렴")
        ax.plot(h.epoch,h.val_normal_recall*100,color=색[key],linestyle="--",label=이름[key]+" 정상")
    ax.set(title=title+" · 검증 클래스별 재현율",xlabel="epoch",ylabel="재현율(%)",ylim=(0,102))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=9)); ax.grid(alpha=.18); ax.legend(fontsize=8,ncol=2)
그림(fig, "높은 폐렴 재현율 하나만으로 두 클래스 모두를 잘 분류한다고 볼 수 없다. 정상 재현율이 함께 낮아지는 epoch가 있어 균형 정확도와 혼동행렬을 같이 읽어야 한다. 이 곡선은 저장된 검증 기록이며 시험 결과가 아니다.")
''')
code("선택 가중치의 지표를 0~100% 축에서 비교한다.", r'''
fig, axes = plt.subplots(1,2,figsize=(12,4.3))
for ax,keys,title in zip(axes,[["M30","M60"],["C기준","CLR","CBN"]],["MobileNet","커스텀 CNN"]):
    positions=np.arange(len(keys)); width=.25
    for offset,(metric,label) in enumerate([("accuracy","정확도"),("balanced_accuracy","균형 정확도"),("pneumonia_recall","폐렴 재현율")]):
        values=[실행[("수정 후",k)]["요약"]["validation"][metric]*100 for k in keys]
        bars=ax.bar(positions+(offset-1)*width,values,width,label=label,color=[색[k] for k in keys],alpha=[.45,.72,1.0][offset],hatch=["//","..",""][offset])
        ax.bar_label(bars,labels=[f"{v:.2f}" for v in values],padding=3,fontsize=8,rotation=90)
    ax.set_xticks(positions,[이름[k] for k in keys],rotation=12)
    ax.set(title=title+" · 선택 가중치",ylabel="비율(%)",ylim=(0,113)); ax.grid(axis="y",alpha=.18); ax.legend(fontsize=9)
그림(fig, "막대의 높이는 0을 기준으로 비교하고 실제 수치는 위에 적었다. 같은 모델 안의 조건 비교이며, 서로 다른 모델의 차이를 구조만의 효과로 해석하지 않는다.")
''')
code("기존에 기록된 학습 비용을 표시하고 최초 특징 추출 비용을 별도로 설명한다.", r'''
fig, axes = plt.subplots(1,2,figsize=(11,3.8))
for ax,keys,title in zip(axes,[["M30","M60"],["C기준","CLR","CBN"]],["MobileNet · 캐시 이후","커스텀 CNN"]):
    values=[실행[("수정 후",k)]["요약"]["training_validation_checkpoint_seconds"] for k in keys]
    bars=ax.bar([이름[k] for k in keys],values,color=[색[k] for k in keys])
    ax.bar_label(bars,labels=[f"{v:.1f}초" for v in values],padding=4)
    ax.set(title=title,ylabel="학습·검증·저장 시간(초)",ylim=(0,max(values)*1.2)); ax.tick_params(axis="x",rotation=12); ax.grid(axis="y",alpha=.18)
그림(fig, "두 패널의 시간 축 범위가 다르므로 숫자를 기준으로 읽는다. 학습·검증·가중치 저장과 epoch별 RNG 기록을 포함한다. 실제 실행 epoch 수가 다르므로 총시간 차이를 계층 연산 속도 차이만으로 해석하지 않는다.")

최초추출=sum(x["extract_with_preprocess_seconds"] for x in 캐시)
최초기록=sum(x["write_seconds"] for x in 캐시)
표(pd.DataFrame([
    ["최초 학습·검증 특징 추출",최초추출,"수정 전 첫 실행에서 1회, 이번 재실험에서 반복하지 않음"],
    ["최초 캐시 파일 기록",최초기록,"최초 추출과 분리한 기록 비용"],
    ["수정 후 5회 학습·검증·저장 합계",수정검토["timing"]["sum_training_validation_checkpoint_seconds"],"RNG 기록 포함"],
    ["수정 후 5회 일괄 경과시간",수정검토["timing"]["batch_wall_seconds"],"프로세스 준비 등의 부대 비용 포함"]
],columns=["비용 구분","저장된 시간(초)","범위"]), "최초 비용과 재사용 비용의 구분")
display(Markdown(f"**해석:** 최초 특징 추출은 {최초추출:.1f}초다. 이 비용을 제외한 분류기 학습시간을 MobileNet의 전체 최초 비용처럼 보고하지 않는다. `first_run_wall_seconds`도 코드 내부 측정 구간으로, 곡선 작성까지 포함한 셸 전체 실행시간과 같은 이름으로 해석하지 않는다."))
''')
code("조기 종료 시점과 가중치 선택 시점을 구분한다.", r'''
rows=[]
for key in 이름:
    r=실행[("수정 후",key)]; h=r["곡선"]; s=r["요약"]
    minimum=h.loc[h.val_loss.idxmin()]
    rows.append({"조건":이름[key],"손실 최저 epoch":int(minimum.epoch),"선택 epoch":s["best_epoch"],
                 "실행 epoch":s["epochs_completed"],"상한":r["설정"]["max_epochs"],
                 "종료 구분":"최대 epoch 도달" if s["epochs_completed"]==r["설정"]["max_epochs"] else "손실 미개선 조기 종료"})
표(pd.DataFrame(rows), "종료와 선택의 실제 차이")
''', "커스텀 기준은 7 epoch, BN 조건은 11 epoch에서 손실 미개선 기준으로 종료됐다. 두 조건 모두 선택 가중치는 6 epoch이다. 검증 손실 최저 epoch와 선택 epoch가 다른 것은 합의한 선택 규칙의 결과이며, 기록 오류로 취급하지 않는다.")

md("""
<a id="s9"></a>
## 9. 모델별 최종 검증 후보 선정

여기서 말하는 최종 후보는 **모델별 검증 후보**다. MobileNet과 커스텀 CNN 중 프로젝트의 최종 모델 하나를 고른 것이 아니다.
가중치 선택은 균형 정확도, 폐렴 재현율, 낮은 검증 손실 순서다. 후보 선정에는 수정 후 다섯 조건만 사용한다.
""")
code("MobileNet의 선택 우선순위를 epoch 기록에서 정렬해 보여준다.", r'''
h=실행[("수정 후","M60")]["곡선"]
상위=h.sort_values(["val_balanced_accuracy","val_pneumonia_recall","val_loss"],ascending=[False,False,True]).head(5)
표(상위[["epoch","val_balanced_accuracy","val_pneumonia_recall","val_loss"]].rename(columns={
    "epoch":"epoch","val_balanced_accuracy":"균형 정확도(비율)","val_pneumonia_recall":"폐렴 재현율(비율)","val_loss":"검증 손실"}),"MobileNet 최대 60 조건의 선택 순서 상위 기록")
display(Markdown("**판단:** 균형 정확도와 폐렴 재현율이 같은 후보에서는 검증 손실을 비교한다. 저장된 순위에서 55 epoch가 선택된다. 더 높은 폐렴 재현율을 보인 다른 epoch가 있어도 우선순위 1인 균형 정확도가 낮으면 먼저 선택하지 않는다."))
''')
code("커스텀 세 조건의 우선순위와 후보 파일 정보를 기존 기록에서 출력한다.", r'''
순위=[]
for key in ["C기준","CLR","CBN"]:
    r=실행[("수정 후",key)]; m=r["요약"]["validation"]
    순위.append({"조건":이름[key],"선택 epoch":r["요약"]["best_epoch"],"균형 정확도(비율)":m["balanced_accuracy"],
                 "폐렴 재현율(비율)":m["pneumonia_recall"],"검증 손실":m["loss"]})
표(pd.DataFrame(순위).sort_values(["균형 정확도(비율)","폐렴 재현율(비율)","검증 손실"],ascending=[False,False,True]),"커스텀 조건별 후보 순서")
후보기록=기록("artifacts/rng_correction_v1/candidates.json")
후보행=[]
for kind,title in [("mobilenet","MobileNet"),("custom","커스텀 CNN")]:
    x=후보기록["models"][kind]
    요약=기록(x["run"]+"/summary.json")
    후보행.append({"모델":title,"선택 epoch":x["epoch"],"가중치 위치":x["run"]+"/best.pt",
                   "저장 파일(MiB)":round(요약["model_bytes"]/1024**2,3)})
표(pd.DataFrame(후보행),"모델을 읽거나 추론하지 않고 표시한 저장 가중치 정보")
display(Markdown("**판단:** 커스텀 기준의 균형 정확도가 세 조건 중 가장 높다. BN 조건과의 차이는 약 0.03%p로 매우 작지만 합의한 수치 우선순위에서는 기준이 먼저다. 이 작은 차이를 통계적으로 유의한 우월성이라고 주장하지 않는다. 후보는 MobileNet 최대 60의 55 epoch, 커스텀 기준의 6 epoch다."))
''')
code("후보의 저장된 검증 혼동행렬을 보여주어 오류의 의미를 설명한다. 새 예측은 만들지 않는다.", r'''
fig,axes=plt.subplots(1,2,figsize=(9,3.8))
행렬상한=max(np.max(실행[("수정 후",k)]["요약"]["validation"]["confusion_matrix"]) for k in ["M60","C기준"])
for ax,key in zip(axes,["M60","C기준"]):
    m=실행[("수정 후",key)]["요약"]["validation"]
    cm=np.array(m["confusion_matrix"])
    ax.imshow(cm,cmap="Blues",vmin=0,vmax=행렬상한)
    for i in range(2):
        for j in range(2):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=19,color="white" if cm[i,j]>행렬상한/2 else "black")
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["정상","폐렴"],yticklabels=["정상","폐렴"],
           xlabel="예측 클래스",ylabel="실제 클래스",title=이름[key]+" · 검증 524장")
모바일놓침=실행[("수정 후","M60")]["요약"]["validation"]["confusion_matrix"][1][0]
커스텀놓침=실행[("수정 후","C기준")]["요약"]["validation"]["confusion_matrix"][1][0]
그림(fig, f"행은 실제, 열은 예측이며 두 행렬은 같은 색 범위를 사용했다. 실제 폐렴을 정상으로 놓친 수는 MobileNet 후보 {모바일놓침}장, 커스텀 후보 {커스텀놓침}장이다. 이는 검증 결과이며 시험 성능이나 임상 성능으로 일반화하지 않는다.")
''')

md("""
### 기록을 읽을 때 구분한 사항

- 초기 계획의 F1 우선 선택은 이후 승인에서 균형 정확도 우선으로 변경됐다. 이 노트북은 최종 합의를 사용한다.
- MobileNet 설정 파일의 공통 `dropout` 키는 실제 분류기 계층을 뜻하지 않는다. 구현에는 새 선형층 하나만 있다.
- `first_run_wall_seconds`는 곡선 작성 전까지의 코드 내부 측정 구간이다. 최초 특징 추출·캐시 재사용·프로세스 전체 시간의 범위를 구분했다.
- RNG 영향은 BN 실행에만 한정되지 않았다. 수정 전 다섯 실행의 일반 검증·저장 전 확인이 같은 문제 구조를 사용했다.
- 원래 수치와 수정 후 수치가 다른 것은 기록을 덮어쓴 결과가 아니다. 두 세대를 별도 경로로 보존했고, 후보는 수정 후 결과끼리만 선정했다.

### 현재 기록으로 작성하지 않은 내용

- **최종 시험 성능·최종 모델 하나의 선정:** 아직 승인·실행하지 않았다.
- **새 실험, 반복 seed, 통계적 유의성 검정:** 실행 기록이 없으며 이 노트북에서 추가하지 않았다.
- **수정 전 실제 배치 순서·Dropout 마스크 복원:** 해당 원자료가 저장되지 않아 복원 결과를 만들지 않았다.
- **병변 정답·의학적 타당성·외부 기관 일반화:** 확인한 근거가 없다.
- **시험 추론시간·Grad-CAM·Streamlit 시연 성과:** 현재 범위 밖이며 수치나 화면을 생성하지 않았다.
- **다른 커스텀 구조·다른 사전학습 모델과의 비교:** 실행하지 않았다.

### 보고서·발표에 활용할 수 있는 설명

이 프로젝트에서 확인한 것은 단순한 모델 순위만이 아니다. 불균형 데이터에서 선택 지표를 정한 이유, 고정 특징 캐시의 비용 구분,
가설에 근거한 조건 변경, 관찰 작업이 학습에 영향을 준 구현 문제와 수정, 수정 후 결과만으로 후보를 선정한 과정을 설명할 수 있다.
커스텀의 두 개선안이 기준을 넘지 못한 사실도 실제 시도와 한계를 설명하는 결과로 남긴다.

**다음 단계는 별도 승인 대상이다.** 두 후보의 최종 시험 평가 방법과 진행 범위를 정한 뒤 사용자 확인을 받아야 한다.
보고서나 PPT는 이번 작업에서 수정하지 않았다.

원본 안내: [PLAN](../PLAN.md) · [모델·전처리](../src/core.py) · [학습 코드](../src/experiment.py) ·
[수정 후 전체 기록](../artifacts/rng_correction_v1/review.json) · [후보 기록](../artifacts/rng_correction_v1/candidates.json)
""")


def main():
    """분석 전용 노트북을 실행하고 출력이 포함된 파일을 새로 저장한다."""
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager

    output = ROOT / "notebooks/LungLens_모델설계_학습_검증기록.ipynb"
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3 · LungLens 기록 분석", "language": "python"},
        "language_info": {"name": "python", "version": "3.12"},
        "lunglens": {"scope": "기존 기록의 설명·표·시각화", "source_commit": "25f283c",
                     "training_executed": False, "test_data_opened": False, "test_evaluation_executed": False,
                     "legacy_runs_preserved": 5, "corrected_runs_described": 5}})
    output.parent.mkdir(parents=True, exist_ok=True)

    # 커널은 이 작업용 보조 폴더에만 설정하고 시스템 커널을 설치하지 않는다.
    kernel_root = ROOT / ".venv/notebook_kernels"
    spec_folder = kernel_root / "python3"
    spec_folder.mkdir(parents=True, exist_ok=True)
    python = ROOT / ".venv/Scripts/python.exe"
    spec = {"argv": [str(python), "-B", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Python 3 · LungLens 기록 분석", "language": "python",
            "env": {"PYTHONPATH": str(TOOLS), "PYDEVD_DISABLE_FILE_VALIDATION": "1"}}
    (spec_folder / "kernel.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    manager = KernelManager(kernel_name="python3", kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root)]))
    client = NotebookClient(notebook, km=manager, timeout=180, allow_errors=False,
                            resources={"metadata": {"path": str(ROOT)}}, record_timing=True)
    try:
        client.execute()
    finally:
        nbformat.write(notebook, output)
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    print("완성 파일:", output)
    print("전체 셀:", len(notebook.cells), "/ 실행 코드 셀:", sum(c.cell_type=="code" for c in notebook.cells))
    print("기존 실험 재실행·시험 평가 없음. 저장된 출력은 기록 조회와 시각화 결과입니다.")


if __name__ == "__main__":
    main()
