"""기존 셀과 출력을 보존하고 승인된 후속 장만 실행하여 붙인다."""
from pathlib import Path
from textwrap import dedent
import json
import sys
import copy

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / '.venv/notebook_tools'
sys.path.insert(0, str(TOOLS))
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

PATH = ROOT / 'notebooks/LungLens_모델설계_학습_검증기록.ipynb'
original = nbformat.read(PATH, as_version=4)
cells = []

def md(value):
    cells.append(nbformat.v4.new_markdown_cell(dedent(value).strip()))

def code(purpose, value, meaning=None):
    md('**코드의 목적:** ' + purpose)
    cells.append(nbformat.v4.new_code_cell(dedent(value).strip()))
    if meaning:
        md(meaning)

md('''
---
<a id="s10"></a>
## 10. 후속 작성 범위와 모델 규모

**1~9장의 설명·코드·출력은 그대로 보존했다.** 앞부분의 작성 범위 안내는 최초 작성 시점을 설명한다.
이하에서는 추가 승인된 **모델 규모 및 검증 이미지 CPU 추론 측정**만 실제 수행한다.
시험 평가·개별 시험 오분류 분석은 함수 정의만 준비하며, 이 노트북 전체를 실행해도 호출하지 않는다.
학습, 새로운 튜닝, 시험 데이터 열람, 최종 종합 비교·모델 하나의 선정은 수행하지 않는다.

### 추가 목차

10. [모델 규모와 기존 비용 정보의 누락 보완](#s10)
11. [검증 524장으로 측정한 CPU 추론 속도](#s11)
12. [최종 시험 평가 코드 준비 — 호출하지 않음](#s12)
13. [개별 오분류 분석 코드 준비 — 호출하지 않음](#s13)

### 기존 비교 항목을 이어서 읽는 위치

| 비교 항목 | 기존 설명·결과 | 이번 작업 |
|---|---|---|
| 정확도 | 3·8·9장 검증 결과 | 시험 비교 함수만 준비 |
| 균형 정확도 | 3·8·9장 검증 결과와 후보 선택 | 시험 비교 함수만 준비 |
| 폐렴 재현율 | 3·8·9장 검증 결과 | 시험 비교 함수만 준비 |
| 혼동행렬·오류 건수 | 9장 후보 검증 혼동행렬 | 시험 TP·TN·FP·FN 및 개별 오류 분석 함수만 준비 |
| 학습 과정·학습 비용 | 4~8장 설계·곡선·조건별 비용 | 기존 기록으로 모델별 누적 비용의 빠진 부분만 보완 |
| 추론 시간 | 이번에 새로 승인된 측정 | 11장 순수 추론·전체 처리 실측 |
| 모델 규모·가중치 크기 | 4·5·9장 파라미터·저장 파일 정보 | 동결 수와 전체 추론용 가중치 MB 보완 |

폐렴 정밀도·F1은 기존 보조 지표 지위를 유지한다. 시험 코드에도 원본 지표 계산 함수를 재사용해 보존하되,
후보 선택 순서와 판정 임계값은 바꾸지 않는다. 이번 표는 완료 여부를 연결하는 안내이며 최종 종합 비교표가 아니다.

### 비교 대상과 크기의 정의

- MobileNet: 최대 60 조건에서 선택된 **55 epoch**. 특징 추출기·풀링·분류기를 모두 포함한다.
- 커스텀 CNN: 기준 조건에서 선택된 **6 epoch**.
- 전체·학습 대상 파라미터 수는 기존 `summary.json` 값을 재사용한다. 동결 수는 두 값의 차이다.
- **추론용 가중치 MB**는 현재 전체 모델의 `state_dict`를 메모리에서 직렬화한 바이트 수다.
  학습된 계수뿐 아니라 BatchNorm의 이동 통계 등 추론에 필요한 버퍼도 포함한다. 분류기 파일만 재지 않는다.
- MB는 **1,000,000바이트**, 기존 장의 MiB는 1,048,576바이트다. `best.pt`는 설정 등도 담는 체크포인트이므로 별도 열로 구분한다.
  파일 크기는 실행 시 작업 메모리 사용량을 뜻하지 않는다.
''')

code('기존 후보와 파라미터 기록을 연결하고, 이번 측정에만 필요한 전체 모델을 CPU로 읽는다. 원본 구현은 변경하지 않는다.', r'''
import sys
import io
import os
import time
import tempfile
from datetime import datetime
from PIL import Image
import torch
import psutil

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.core import load_model, preprocess, DATA_FILE, metrics as 원본지표

# core.setup()을 호출하지 않는다. 학습 때의 4/1 설정을 강제로 적용하지 않고
# 새 커널에서 PyTorch가 선택한 CPU 기본 스레드 값을 그대로 사용한다.
CPU_기본스레드 = (torch.get_num_threads(), torch.get_num_interop_threads())
후속후보 = 기록('artifacts/rng_correction_v1/candidates.json')['models']
후속모델명 = {'mobilenet': 'MobileNet', 'custom': '커스텀 CNN'}
후속모델 = {}
후속규모 = []
for kind in ['mobilenet', 'custom']:
    candidate = 후속후보[kind]
    model, config, checkpoint = load_model(ROOT / candidate['run'])
    model = model.cpu().float().eval()
    후속모델[kind] = model
    summary = 기록(candidate['run'] + '/summary.json')
    # 디스크에 새 가중치 파일을 만들지 않고 전체 추론 상태의 저장 크기만 잰다.
    with io.BytesIO() as buffer:
        torch.save(model.state_dict(), buffer)
        inference_bytes = buffer.getbuffer().nbytes
    후속규모.append({
        '모델': 후속모델명[kind], '선택 epoch': candidate['epoch'],
        '전체 파라미터(개)': summary['total_parameters'],
        '학습 대상(개)': summary['trainable_parameters'],
        '동결(개)': summary['total_parameters'] - summary['trainable_parameters'],
        '전체 추론용 가중치(MB)': inference_bytes / 1_000_000,
        '기존 best.pt(MB)': (ROOT / candidate['run'] / 'best.pt').stat().st_size / 1_000_000
    })
표(pd.DataFrame(후속규모), '선정된 두 후보의 규모 — 기존 파라미터 기록 + 전체 추론 상태의 실제 저장 크기')
모바일규모, 커스텀규모 = 후속규모
display(Markdown(
    f"**해석:** MobileNet은 전체 {모바일규모['전체 파라미터(개)']:,}개 중 "
    f"{모바일규모['학습 대상(개)']:,}개만 학습했지만, 이미지 추론에서는 동결된 특징 추출기까지 모두 필요하다. "
    f"커스텀 CNN은 {커스텀규모['전체 파라미터(개)']:,}개 전체를 학습한다. "
    f"전체 추론용 가중치는 각각 {모바일규모['전체 추론용 가중치(MB)']:.3f} MB와 "
    f"{커스텀규모['전체 추론용 가중치(MB)']:.3f} MB이다. 동결은 학습 갱신을 막는 설정이며, "
    "이미지 추론 때 특징 추출 연산이나 가중치를 생략한다는 뜻이 아니다. 파라미터 수만으로 추론 속도를 예측하지 않는다."
))
''')

code('8장의 조건별 비용을 반복하지 않고, 누락된 모델별 수정 후 누적 비용과 캐시가 없을 때의 최초 비용 구분만 보완한다.', r'''
후속캐시비용 = [기록('artifacts/features/' + split + '.json') for split in ['train', 'val']]
후속특징준비 = sum(x['extract_with_preprocess_seconds'] + x['write_seconds'] for x in 후속캐시비용)
비용보완 = []
for kind in ['mobilenet', 'custom']:
    x = 후속후보[kind]
    비용보완.append({
        '모델': 후속모델명[kind],
        '수정 후 해당 모델 모든 조건 누적(초)': x['all_corrected_experiment_seconds'],
        '캐시 없는 최초 선택 조건 비용 합산(초)': x['training_seconds'] + (후속특징준비 if kind == 'mobilenet' else 0),
        '합산 방법': '과거 특징 추출·캐시 기록 + 수정 후 선택 조건' if kind == 'mobilenet' else '수정 후 선택 기준 조건'
    })
표(pd.DataFrame(비용보완), '기존 기록으로만 보완한 비용 — 새로운 학습·특징 추출 없음')
display(Markdown(
    '**해석:** 누적 열은 수정 후 MobileNet 두 조건, 커스텀 세 조건의 학습·검증·저장 구간 합계다. '
    'epoch별 RNG 기록 비용을 포함하며 프로세스 전체 경과시간과 다르다. '
    '최초 선택 조건 열의 MobileNet 값은 다른 시점에 기록된 특징 준비와 수정 후 선택 조건 비용의 산술 합이다. '
    '동일 프로세스에서 새로 실측한 총시간이 아니다. 기존 특징 추출 약 35.4초와 캐시 기록 비용을 다시 발생시키지 않았다. '
    '수정 전 다섯 실행은 8장의 별도 참조 기록으로 남기며 이 누적 열에 섞지 않는다.'
))
''')

md('''
<a id="s11"></a>
## 11. CPU 추론 속도 실제 측정

### 목적과 합의한 조건

캐시된 특징 위의 작은 선형층 학습이 빨랐다는 사실과, 새 이미지 한 장을 처리하는 속도는 서로 다른 질문이다.
이번에는 **특징 캐시 없이 전체 모델**을 실행하여 사용자가 이미지 한 장을 넣는 상황의 처리 비용을 확인한다.

동일 PC CPU 기본 스레드 설정을 유지한다. 두 모델 모두 batch 1, FP32, `eval()` 및 `torch.inference_mode()`를 사용한다.
검증 524장에 기존 평가 전처리를 적용하며 증강은 없다. 각 모델을 30회 준비 실행한 뒤,
동일한 검증 524장을 3회씩 처리한다. 측정 표본은 모델당 **1,572회**이고 준비 실행은 통계에서 뺀다.
각 이미지에서 먼저 실행할 모델을 번갈아 배치하여 매 회차 각 모델이 262장씩 먼저 처리하도록 한다.

원본 데이터는 **NPZ 안의 배열**이다. 사용자 승인에 따라 **검증 이미지만 원래 uint8 픽셀을 유지하는 무손실 PNG**로
임시 폴더에 저장한다. PNG 변환·모델 로딩은 측정에서 제외한다. 시험 배열·라벨은 읽지 않는다.
측정 후 임시 PNG는 자동 정리한다. PNG는 모델 입력 데이터의 저장 표현을 바꾸는 준비이며 입력 값·전처리를 바꾸지 않는다.

### 같은 실행에서 잰 두 시간

1. **순수 추론:** 전처리 완료 텐서에서 `model(x)`의 출력 텐서까지. MobileNet의 합성곱 특징 추출·풀링·분류기를 포함한다.
2. **전체 처리:** PNG 파일 열기 → 디코딩 → 기존 전처리 → 동일한 한 번의 모델 순전파 → softmax → 0.5 임계값 판정 → 예측 사전 반환까지.

두 구간을 따로 실행하지 않는다. 전체 처리 안에서 모델 호출 전후를 추가로 재므로 동일 순전파의 시간이 두 통계에 반영된다.
전체 처리에는 내부 시계 호출의 작은 비용도 포함된다. 파일 경로 생성·반복 제어·표 작성은 측정 밖이다.
파일을 반복해서 읽으며 운영체제 파일 캐시는 비우지 않는다. 따라서 **캐시를 강제로 비운 디스크 최초 읽기 시간**이 아니다.
모델 로딩·PNG 준비·Grad-CAM·학습·특징 캐시 읽기는 포함하지 않는다.

평균은 전체 시간 합/1,572, P50은 중앙값, P95는 95백분위수다. 백분위수는 NumPy의 선형 보간으로 계산한다.
P95는 이 실행에서 상대적으로 느린 응답의 수준을 보여주며 모든 상황의 최대 지연을 보장하지 않는다.
반복 표본은 같은 524장의 반복 측정이며 1,572개의 독립된 이미지가 아니다.
''')

code('PNG 읽기부터 예측 반환까지의 함수와, 그 안의 모델 호출만 재는 타이머를 정의한다. 정의만으로 추론을 실행하지 않는다.', r'''
def PNG_한장처리(model, path):
    """한 번의 순전파에서 두 시간 구간을 얻는다. 호출부에서 inference_mode를 유지한다."""
    전체시작 = time.perf_counter_ns()
    # PNG는 측정 준비 단계에서 원본 흑백 uint8로 저장했다.
    with Image.open(path) as image:
        pixels = np.array(image, dtype=np.uint8)
    x = preprocess(pixels)  # 원본 src/core.py: 3채널 복제, /255, ImageNet 정규화
    순수시작 = time.perf_counter_ns()
    logits = model(x)       # 특징 캐시나 extract 결과 재사용 없이 전체 모델을 호출
    순수종료 = time.perf_counter_ns()
    probability = float(logits.softmax(1)[0, 1])
    prediction = {'예측': int(probability >= 0.5), '폐렴 확률': probability}
    # 예측 사전이 반환되는 시점은 호출부의 종료 시계로 잰다.
    return prediction, 순수종료 - 순수시작, 전체시작


def CPU_승인측정():
    """승인된 검증 이미지 측정만 수행한다. 시험 데이터 및 학습 함수는 사용하지 않는다."""
    준비시작 = time.perf_counter()
    # NPZ 목록을 순회하지 않고 허용된 검증 이미지 멤버 하나만 연다. 라벨도 필요 없다.
    with zipfile.ZipFile(DATA_FILE) as archive:
        with archive.open('val_images.npy') as member:
            images = np.lib.format.read_array(member, allow_pickle=False)
    if images.shape != (524, 224, 224) or images.dtype != np.uint8:
        raise ValueError('합의한 검증 이미지 형식과 다릅니다. 자동 변환하여 진행하지 않습니다.')
    environment = {
        '측정시각': datetime.now().astimezone().isoformat(),
        '운영체제': platform.platform(), 'Python': platform.python_version(),
        'PyTorch': torch.__version__, 'CPU': 'Intel Core i7-4770',
        '물리 코어': psutil.cpu_count(logical=False), '논리 프로세서': psutil.cpu_count(),
        'RAM(GB)': psutil.virtual_memory().total / 1e9,
        'CPU intra-op 기본 스레드': CPU_기본스레드[0],
        'CPU inter-op 기본 스레드': CPU_기본스레드[1],
        'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS', '미설정'),
        'MKL_NUM_THREADS': os.environ.get('MKL_NUM_THREADS', '미설정'),
        '장치/정밀도': 'CPU / FP32', '배치 크기': 1,
        '이미지/반복/모델당 표본': '검증 524장 / 3회 / 1,572회',
        '준비 실행': '모델별 30회, 통계 제외',
        '실행 순서': '이미지마다 선행 모델 교대, 회차별 선행 262장씩',
        '입력': '임시 무손실 흑백 PNG, 원본은 NPZ',
        '전처리': 'src/core.py preprocess 그대로, 증강 없음',
        '모드': 'eval + inference_mode', '특징 캐시': '미사용',
        '파일 캐시': 'OS 기본 동작 유지, 강제 비우기 없음',
        '측정 제외': '모델 로딩, NPZ 읽기·PNG 변환, 준비 실행'
    }
    samples = []
    # 임시 폴더는 이번 측정의 입력 준비용이다. 원본 NPZ나 실험 결과는 변경하지 않는다.
    with tempfile.TemporaryDirectory(prefix='lunglens_val_png_', dir=ROOT / '.venv') as folder:
        paths = [Path(folder) / f'val_{i:05d}.png' for i in range(len(images))]
        for pixels, path in zip(images, paths):
            Image.fromarray(pixels).save(path, format='PNG')
        preparation_seconds = time.perf_counter() - 준비시작
        with torch.inference_mode():
            for i in range(30):
                order = ['mobilenet', 'custom'] if i % 2 == 0 else ['custom', 'mobilenet']
                for kind in order:
                    PNG_한장처리(후속모델[kind], paths[i])
            print('모델별 준비 실행 30회 완료. 검증 524장 × 3회 측정을 시작합니다.', flush=True)
            for repeat in range(3):
                for i, path in enumerate(paths):
                    order = ['mobilenet', 'custom'] if (repeat * len(paths) + i) % 2 == 0 else ['custom', 'mobilenet']
                    for position, kind in enumerate(order):
                        _, pure_ns, begin_ns = PNG_한장처리(후속모델[kind], path)
                        total_ns = time.perf_counter_ns() - begin_ns
                        # 예측값은 평가·집계하지 않고, 검증 ID와 시간 원자료만 보존한다.
                        samples.append({'모델': kind, '회차': repeat + 1, '검증 ID': f'val_{i:05d}',
                                        '실행 순번': position + 1, '순수 추론(ms)': pure_ns / 1e6,
                                        '전체 처리(ms)': total_ns / 1e6})
                print(f'{repeat + 1}/3회차 완료: 모델별 {(repeat + 1) * len(paths):,}회', flush=True)
    return {'환경': environment, '모델 규모': 후속규모, '시간 원자료': samples,
            'PNG 준비(측정 제외, 초)': preparation_seconds,
            '후보': {k: {'run': v['run'], 'epoch': v['epoch']} for k, v in 후속후보.items()}}
''')

code('최초 승인된 1회만 실측한다. 완성본을 다시 전체 실행할 때는 노트북 메타데이터에 저장한 원자료를 읽어 불필요한 재측정을 피한다.', r'''
노트북경로 = ROOT / 'notebooks/LungLens_모델설계_학습_검증기록.ipynb'
저장측정 = json.loads(노트북경로.read_text(encoding='utf-8'))['metadata'].get('lunglens_cpu_measurement_v1')
if 저장측정 is None:
    CPU_기록 = CPU_승인측정()
else:
    CPU_기록 = 저장측정
    print('저장된 실제 측정 원자료를 재사용합니다. CPU 측정을 다시 실행하지 않습니다.')

표(pd.DataFrame([{'측정 조건': k, '실제 값': str(v)} for k, v in CPU_기록['환경'].items()]), '실제 CPU 측정 환경')
print('NPZ 검증 이미지 읽기·PNG 준비 비용(추론 통계 제외):', round(CPU_기록['PNG 준비(측정 제외, 초)'], 3), '초')
print('임시 PNG 정리 완료. 시험 데이터 열람·검증 정확도 재평가·학습: 수행하지 않음.')
''')

code('모델당 1,572개의 실제 시간으로 평균·P50·P95를 계산하고 같은 축의 그래프로 비교한다.', r'''
CPU_원자료 = pd.DataFrame(CPU_기록['시간 원자료'])
CPU_요약행 = []
for kind in ['mobilenet', 'custom']:
    part = CPU_원자료[CPU_원자료['모델'] == kind]
    for interval in ['순수 추론(ms)', '전체 처리(ms)']:
        values = part[interval].to_numpy()
        CPU_요약행.append({'모델': 후속모델명[kind], '구간': interval.replace('(ms)', ''), '표본(회)': len(values),
                           '평균(ms)': values.mean(), 'P50(ms)': np.percentile(values, 50, method='linear'),
                           'P95(ms)': np.percentile(values, 95, method='linear')})
CPU_요약 = pd.DataFrame(CPU_요약행)
표(CPU_요약.round(3), '동일 순전파에서 함께 측정한 지연시간 — 모델별 524장 × 3회')
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
for ax, interval in zip(axes, ['순수 추론', '전체 처리']):
    sub = CPU_요약[CPU_요약['구간'] == interval]
    x = np.arange(3)
    for offset, (kind, key) in zip([-.19, .19], [('mobilenet', 'M60'), ('custom', 'C기준')]):
        row = sub[sub['모델'] == 후속모델명[kind]].iloc[0]
        values = row[['평균(ms)', 'P50(ms)', 'P95(ms)']].to_numpy(dtype=float)
        bars = ax.bar(x + offset, values, width=.36, label=후속모델명[kind], color=색[key])
        ax.bar_label(bars, fmt='%.2f', padding=3, fontsize=10)
    ax.set(title=interval + ' · 검증 524장 × 3회', xticks=x, xticklabels=['평균', 'P50', 'P95'],
           ylabel='이미지 한 장의 지연시간(ms)')
    ax.set_ylim(0, CPU_요약[['평균(ms)', 'P50(ms)', 'P95(ms)']].to_numpy().max() * 1.24)
    ax.grid(axis='y', alpha=.18)
    ax.legend()
그림(fig, '두 패널은 같은 세로축이며 값이 작을수록 빠르다. 전체 처리는 순수 추론 외에 PNG 읽기·디코딩·전처리·확률 및 판정 반환을 포함한다. '
     '학습용 특징 캐시의 속도가 아니라 이미지 한 장 전체 모델의 실제 응답시간이다.')
해석행 = []
for kind in ['mobilenet', 'custom']:
    sub = CPU_요약[CPU_요약['모델'] == 후속모델명[kind]].set_index('구간')
    pure, total = sub.loc['순수 추론'], sub.loc['전체 처리']
    해석행.append(f"{후속모델명[kind]}: 순수 평균 {pure['평균(ms)']:.3f} ms, 전체 평균 {total['평균(ms)']:.3f} ms, "
                  f"전체 P95 {total['P95(ms)']:.3f} ms. 같은 표본의 평균 차이 {total['평균(ms)'] - pure['평균(ms)']:.3f} ms는 "
                  '파일 처리·전처리·최종 판정 및 계측 비용의 합이다.')
display(Markdown('**실측 결과의 의미:**  \n' + '  \n'.join(해석행) + '\n\n'
    '작은 전체 가중치는 저장·배포 용량을 줄이는 데 유리하지만 속도는 연산 구조와 CPU 실행 구현에도 좌우된다. '
    '모델별 파라미터 수나 학습 대상 수만으로 시간 차이를 설명하지 않는다. '
    '동일 이미지와 동일 CPU에서 얻은 이 측정값은 현재 조건의 응답 비용을 뜻하며, 서버 처리량·다른 PC·시험 성능을 뜻하지 않는다. '
    'P50과 평균의 차이, P95의 상승은 이 측정 중의 지연 변동을 보여준다. '
    '비동시 실행의 임의 앱 부하나 OS 스케줄링을 통제한 전용 실험실 조건은 아니다. '
    '두 후보의 성능·비용을 통합해 하나를 선정하는 판단은 여기서 하지 않는다.'))
''')

md('''
<a id="s12"></a>
## 12. 최종 시험 평가 코드 준비 — 실행하지 않음

다음 셀은 **함수 정의만 실행**한다. 함수 호출문이 없으므로 전체 실행으로 시험 데이터를 읽거나 추론하지 않는다.
추후 사용자와 시험 비교 계획을 합의한 뒤에만 명시적 승인 문구를 인자로 전달하여 호출할 수 있다.
현재는 아래 코드의 시험 결과 출력도, CSV도 생성하지 않는다.

### 준비한 계산과 해석 기준

정상=0, 폐렴=1이고 폐렴 확률 0.5 이상을 폐렴으로 판정한다. 행=실제, 열=예측인 혼동행렬은
`[[TN, FP], [FN, TP]]`다. **FN은 폐렴 미검출**, **FP는 정상 오분류** 건수다.
정확도는 `(TP+TN)/N`, 폐렴 재현율은 `TP/(TP+FN)`, 균형 정확도는
`(TP/(TP+FN)+TN/(TN+FP))/2`이며, 3장의 정의와 원본 `src/core.py:metrics`를 그대로 사용한다.
보조 정밀도·F1도 해당 함수의 기존 계산을 유지한다. 검증↔시험 차이는 `%p`로 표시하며
시험 결과로 가중치·임계값을 다시 선택하거나 튜닝하는 코드는 없다.

동일 시험 이미지를 한 번 읽고, 각 모델에 각 이미지당 정확히 한 번 순전파한다.
두 모델의 결과를 이미지 식별자 기준 같은 행에 모아 한 개 CSV에 저장한다.
가중치는 10장에서 정한 두 후보를 사용하며, 시험 데이터는 이 함수 몸체 안에서만 읽는다.
''')

code('승인 후 사용할 시험 평가 함수를 정의한다. 함수의 정의는 시험 데이터를 열거나 모델을 실행하지 않는다.', r'''
시험평가_현재커널완료 = False

def 최종시험_승인후_1회(승인문구, CSV경로):
    """추후 별도 승인 후에만 수동 호출한다. 현재 작업에서는 호출하지 않는다."""
    global 시험평가_현재커널완료
    if 승인문구 != '별도 합의한 최종 시험 평가를 승인합니다':
        raise PermissionError('최종 시험 평가에 대한 별도 사용자 승인이 필요합니다.')
    if 시험평가_현재커널완료:
        raise RuntimeError('현재 커널에서 이미 평가했습니다. 중복 시험 추론을 막습니다.')
    destination = Path(CSV경로)
    if not destination.is_absolute():
        destination = ROOT / destination
    if destination.exists():
        raise FileExistsError('기존 CSV를 덮어쓰거나 시험 평가를 반복하지 않습니다.')

    # 이 줄 이하의 데이터 읽기·추론은 함수가 명시적으로 호출되어야만 실행된다.
    with zipfile.ZipFile(DATA_FILE) as archive:
        with archive.open('test_images.npy') as member:
            images = np.lib.format.read_array(member, allow_pickle=False)
        with archive.open('test_labels.npy') as member:
            labels = np.lib.format.read_array(member, allow_pickle=False).reshape(-1)
    selected_models = {k: load_model(ROOT / v['run'])[0].cpu().float().eval()
                       for k, v in 후속후보.items()}
    rows = []
    with torch.inference_mode():
        for i, (image, label) in enumerate(zip(images, labels)):
            x = preprocess(image)
            row = {'이미지 식별자': f'test_{i:05d}', '실제 정답': int(label)}
            for kind, prefix in [('custom', '커스텀 CNN'), ('mobilenet', 'MobileNet')]:
                # 전체 모델을 한 번만 호출하며 특징 캐시·Grad-CAM·재학습은 없다.
                probability = float(selected_models[kind](x).softmax(1)[0, 1])
                row[prefix + ' 예측'] = int(probability >= .5)
                row[prefix + ' 폐렴 확률'] = probability
            rows.append(row)
    frame = pd.DataFrame(rows, columns=['이미지 식별자', '실제 정답', '커스텀 CNN 예측',
                                      '커스텀 CNN 폐렴 확률', 'MobileNet 예측', 'MobileNet 폐렴 확률'])
    # CSV에는 요청한 식별자·정답·두 예측·두 확률의 여섯 열만 저장한다.
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False, encoding='utf-8-sig', mode='x')
    시험평가_현재커널완료 = True
    results, comparison_rows = {}, []
    for kind, prefix in [('custom', '커스텀 CNN'), ('mobilenet', 'MobileNet')]:
        m = 원본지표(frame['실제 정답'], frame[prefix + ' 폐렴 확률'])
        results[kind] = m
        tn, fp, fn, tp = np.asarray(m['confusion_matrix']).ravel()
        validation = 후속후보[kind]['validation']
        for key, title in [('accuracy', '정확도'), ('balanced_accuracy', '균형 정확도'),
                           ('pneumonia_recall', '폐렴 재현율'),
                           ('pneumonia_precision', '폐렴 정밀도(보조)'), ('pneumonia_f1', '폐렴 F1(보조)')]:
            comparison_rows.append({'모델': prefix, '지표': title, '검증(%)': validation[key] * 100,
                                    '시험(%)': m[key] * 100, '시험−검증(%p)': (m[key] - validation[key]) * 100})
        표(pd.DataFrame([{'모델': prefix, 'TN': int(tn), 'FP·정상 오분류': int(fp),
                          'FN·폐렴 미검출': int(fn), 'TP': int(tp)}]), '시험 오류 건수')
    표(pd.DataFrame(comparison_rows), '검증과 시험의 결과 비교 — 가중치 재선정에 사용하지 않음')
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    vmax = max(np.max(m['confusion_matrix']) for m in results.values())
    for ax, kind in zip(axes, ['custom', 'mobilenet']):
        cm = np.asarray(results[kind]['confusion_matrix'])
        ax.imshow(cm, vmin=0, vmax=vmax, cmap='Blues')
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=17,
                        color='white' if cm[i, j] > vmax / 2 else 'black')
        ax.set(title=후속모델명[kind] + ' · 시험', xticks=[0, 1], yticks=[0, 1],
               xticklabels=['정상', '폐렴'], yticklabels=['정상', '폐렴'], xlabel='예측', ylabel='실제')
    그림(fig, '행은 실제, 열은 예측이다. FN은 폐렴을 놓친 수, FP는 정상을 폐렴으로 분류한 수다. '
         '검증과 시험의 차이는 데이터 구성 차이도 반영하므로 시험 결과를 보고 튜닝하지 않는다.')
    # 추가 파일을 만들지 않는다. 이미 읽은 이미지는 다음 분석 함수에서 재추론 없이 사용한다.
    return frame, results, images

print('시험 평가 함수 정의만 완료. 함수 호출·시험 데이터 읽기·시험 추론·CSV 저장: 없음.')
''')

md('''
<a id="s13"></a>
## 13. 개별 이미지 오분류 분석 코드 준비 — 실행하지 않음

예측 CSV의 정답 일치 여부로만 A~D를 만든다. 추가 모델 실행은 필요 없다.
**A: 둘 다 정답 / B: 커스텀만 정답 / C: MobileNet만 정답 / D: 둘 다 오답**이다.
전체 네 그룹의 건수와 전체 대비 비율을 표시하고, B·C·D는 실제 정상/폐렴으로 나눠
전체 대비 비율과 해당 그룹 안에서의 비율을 함께 표시한다. 존재하지 않는 세부 그룹은 0건으로 표시한다.

각 세부 그룹에서 **seed 42의 지역 NumPy 난수 생성기**로 최대 3장을 비복원 선택한다.
표본이 없으면 그림을 만들지 않고 0건임을 표시한다. 원본 배열의 인덱스로 이미지 식별자를 연결하고,
실제 정답·두 예측·두 폐렴 확률을 이미지에 표시한다. 대표 이미지는 선택 절차가 고정된 예시이며
오류 전체나 병변 위치를 대표한다는 뜻은 아니다. Grad-CAM이나 병변 분석은 추가하지 않는다.
''')

code('승인 후 저장된 예측 결과로 그룹을 집계하고 예시를 고르는 함수를 정의한다. 현재는 결과·그림을 생성하지 않는다.', r'''
def 오분류_그룹표(frame):
    """예측을 다시 만들지 않고 요청한 CSV 여섯 열만 사용한다."""
    result = frame.copy()
    custom_correct = result['커스텀 CNN 예측'].eq(result['실제 정답'])
    mobile_correct = result['MobileNet 예측'].eq(result['실제 정답'])
    result['분석 그룹'] = np.select(
        [custom_correct & mobile_correct, custom_correct & ~mobile_correct,
         ~custom_correct & mobile_correct], ['A', 'B', 'C'], default='D')
    descriptions = {'A': '두 모델 모두 정답', 'B': '커스텀 CNN만 정답',
                    'C': 'MobileNet만 정답', 'D': '두 모델 모두 오답'}
    n = len(result)
    counts = result['분석 그룹'].value_counts().reindex(list('ABCD'), fill_value=0)
    overall = pd.DataFrame([{'그룹': g, '의미': descriptions[g], '건수(장)': int(counts[g]),
                            '전체 대비(%)': counts[g] / n * 100 if n else 0} for g in 'ABCD'])
    detail = []
    for g in 'BCD':
        for label, title in [(0, '정상'), (1, '폐렴')]:
            count = int(((result['분석 그룹'] == g) & (result['실제 정답'] == label)).sum())
            detail.append({'그룹': g, '실제 클래스': title, '건수(장)': count,
                           '전체 대비(%)': count / n * 100 if n else 0,
                           '해당 그룹 내(%)': count / counts[g] * 100 if counts[g] else 0})
    표(overall, 'A~D 그룹 분포')
    표(pd.DataFrame(detail), 'B·C·D의 실제 클래스별 분포')
    display(Markdown('**해석 기준:** B와 C는 두 모델의 정답 여부가 갈리는 이미지이며 D는 함께 실패한 이미지다. '
                     '그룹의 건수·비율과 실제 클래스를 함께 읽는다. 고른 이미지 몇 장만으로 전체 성능이나 원인을 단정하지 않는다.'))
    return result


def 오분류_대표선정(grouped, seed=42):
    """B·C·D × 실제 클래스 여섯 세부 그룹에서 최대 세 장씩 고른다."""
    rng = np.random.default_rng(seed)  # 전역 학습 RNG를 소비하지 않는 지역 생성기
    chosen = []
    for group in 'BCD':
        for label in [0, 1]:
            part = grouped[(grouped['분석 그룹'] == group) & (grouped['실제 정답'] == label)]
            part = part.sort_values('이미지 식별자').reset_index(drop=True)
            indices = rng.choice(len(part), size=min(3, len(part)), replace=False)
            chosen.append(part.iloc[np.sort(indices)])
    return pd.concat(chosen, ignore_index=True)


def 오분류_대표시각화(chosen, test_images):
    """승인된 평가 때 이미 읽은 이미지와 저장 예측만 사용한다. 추가 추론은 없다."""
    classes = {0: '정상', 1: '폐렴'}
    for group in 'BCD':
        for label in [0, 1]:
            part = chosen[(chosen['분석 그룹'] == group) & (chosen['실제 정답'] == label)]
            if part.empty:
                display(Markdown(f'**{group} / 실제 {classes[label]}:** 해당 이미지 0장.'))
                continue
            fig, axes = plt.subplots(1, len(part), figsize=(4.2 * len(part), 4.6), squeeze=False)
            for ax, (_, row) in zip(axes[0], part.iterrows()):
                identifier = row['이미지 식별자']
                index = int(identifier.split('_')[1])
                ax.imshow(test_images[index], cmap='gray', vmin=0, vmax=255)
                ax.set_title(
                    f"{identifier} · 실제 {classes[int(row['실제 정답'])]}\n"
                    f"커스텀: {classes[int(row['커스텀 CNN 예측'])]} · 폐렴 {row['커스텀 CNN 폐렴 확률']:.2%}\n"
                    f"MobileNet: {classes[int(row['MobileNet 예측'])]} · 폐렴 {row['MobileNet 폐렴 확률']:.2%}", fontsize=11)
                ax.axis('off')
            fig.suptitle(f'{group} 그룹 / 실제 {classes[label]} / seed 42 / 최대 3장', fontsize=14)
            그림(fig, '고정된 절차로 고른 예시다. 표기 확률은 기존 예측 결과이며 임상적 신뢰도나 병변 정답을 뜻하지 않는다.')

print('그룹 집계·고정 seed 대표 선정·시각화 함수 정의만 완료. 시험 분석 및 이미지 출력: 없음.')
''')

md('''
### 향후 별도 승인 후의 수동 호출 순서 — 현재 실행하지 않는 예시

아래는 Markdown에 적은 사용 예시이며 실행 셀이 아니다. 현재 작업에서는 CSV·시험 결과·대표 시험 이미지가 없다.
승인 문구와 저장 위치는 향후 비교 계획을 합의한 뒤 지정한다.

```python
# 별도 사용자 승인을 받은 이후에만 사람이 직접 호출한다.
# 예측표, 시험지표, 시험이미지 = 최종시험_승인후_1회(승인문구, CSV경로)
# 그룹표 = 오분류_그룹표(예측표)
# 대표표 = 오분류_대표선정(그룹표, seed=42)
# 오분류_대표시각화(대표표, 시험이미지)
```

**이번 후속 작업의 종료 지점:** 전체 추론용 모델 규모와 검증 이미지 CPU 시간을 실제 출력으로 남겼다.
원시 시간 표본·측정 환경·선택 가중치 경로는 이 노트북의 `metadata.lunglens_cpu_measurement_v1`에 함께 저장한다.
완성본 전체 실행은 해당 실측 원자료를 재사용한다. 최초 작성 시 실측 함수가 호출됐고,
완성본에는 그 결과를 저장했으므로 값의 출처가 임의 상수가 아니다.
1~9장, 기존 실험 및 가중치, 모델·학습 코드, 보고서·PPT는 변경하지 않았다.
시험 평가는 함수 준비 단계로 남기며 최종 종합 비교·모델 선정은 별도 논의한다.
''')

def main():
    # 기존 75셀은 실행하거나 수정하지 않는다. 초기 표시 도구 셀만 임시 커널에서
    # 재사용하여 뒤에 붙일 셀을 독립 실행한다. 이 셀의 새 출력은 원본에 반영하지 않는다.
    initial = copy.deepcopy(next(c for c in original.cells if c.cell_type == 'code'))
    transfer = nbformat.v4.new_code_cell("print(json.dumps(CPU_기록, ensure_ascii=False))")
    work = nbformat.v4.new_notebook(cells=[initial] + cells + [transfer])
    manager = KernelManager(kernel_name='python3', kernel_spec_manager=KernelSpecManager(
        kernel_dirs=[str(ROOT / '.venv/notebook_kernels')]))
    client = NotebookClient(work, km=manager, timeout=900, allow_errors=False,
                            resources={'metadata': {'path': str(ROOT)}}, record_timing=True)
    try:
        client.execute()
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    raw = ''.join(o.get('text', '') for o in work.cells[-1].outputs if o.output_type == 'stream')
    record = json.loads(raw)
    # 새로 추가한 셀과 측정 메타데이터만 원본 노트북 뒤에 반영한다.
    original.cells.extend(work.cells[1:-1])
    original.metadata['lunglens_cpu_measurement_v1'] = record
    original.metadata['lunglens']['scope_extension'] = '검증 CPU 실측·전체 추론 규모·시험 분석 함수 준비(미호출)'
    nbformat.write(original, PATH)
    print('완성:', PATH)
    print('추가 셀:', len(cells), '/ 기존 셀 보존:', len(original.cells) - len(cells))
    print('실제 스레드:', record['환경']['CPU intra-op 기본 스레드'], record['환경']['CPU inter-op 기본 스레드'])
    print('모델 규모:', json.dumps(record['모델 규모'], ensure_ascii=False))
    import statistics
    for kind in ['mobilenet', 'custom']:
        rows = [r for r in record['시간 원자료'] if r['모델'] == kind]
        print(kind, '측정 횟수', len(rows))
        for key in ['순수 추론(ms)', '전체 처리(ms)']:
            import numpy as np
            a = [r[key] for r in rows]
            print(key, '평균/P50/P95', statistics.mean(a), np.percentile(a, 50), np.percentile(a, 95))

if __name__ == '__main__':
    main()
