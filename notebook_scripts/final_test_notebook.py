"""기존 함수로 승인된 시험 평가를 수행하고 노트북의 새 결과 셀만 실행한다."""
from pathlib import Path
from textwrap import dedent
import sys
import copy
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.venv/notebook_tools'))
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

PATH = ROOT / 'notebooks/LungLens_모델설계_학습_검증기록.ipynb'
original = nbformat.read(PATH, as_version=4)
cells = []

def md(text):
    cells.append(nbformat.v4.new_markdown_cell(dedent(text).strip()))

def code(purpose, text):
    md('**코드의 목적:** ' + purpose)
    cells.append(nbformat.v4.new_code_cell(dedent(text).strip()))

md('''
---
<a id="s14"></a>
## 14. 승인된 최종 시험 평가와 분류 성능

**진행 결정:** 사용자가 공식 시험 624장에서 두 후보를 각각 한 번 평가하도록 승인했다.
이하가 앞서 12·13장에서 준비한 함수의 실제 실행 결과다. 앞부분의 ‘아직 미실행’ 안내와 출력은
각 장이 처음 작성됐을 당시의 상태를 보존한 기록이며, 현재 상태는 이 장 이후를 따른다.

가중치는 **MobileNet 최대 60 조건의 55 epoch**, **커스텀 기준 조건의 6 epoch**로 고정한다.
입력 전처리·0.5 분류 기준·FP32·평가 모드는 기존 구현을 유지했다. 시험 결과로 임계값·가중치를 바꾸지 않는다.
확인 목적은 새로운 데이터에서의 분류·오류 양상을 보고, 이미 확보한 학습·추론 비용과 함께 사용 환경별 적합성을 설명하는 것이다.
종합점수·가중치·최종 모델 하나의 선정은 하지 않는다.

### 이어지는 목차

14. [시험 성능·검증 대비 변화·혼동행렬](#s14)
15. [저장된 예측에 근거한 개별 오분류 분석](#s15)
16. [기존 결과를 인용한 7가지 항목 종합 비교](#s16)
17. [사용 환경별 적합성과 한계](#s17)

평가 지표의 정의는 3·12장을 그대로 따른다. 아래 실행 셀은 12장의 평가 함수를 호출하고,
추후 전체 실행 시에는 이미 저장된 CSV를 읽는다. 별도의 실행 관리 도구는 추가하지 않았다.
''')

code('준비된 평가 함수를 최초 승인 실행에 사용한다. CSV가 생긴 뒤의 분석·전체 재실행은 저장 예측을 재사용하여 중복 시험 추론을 피한다.', r'''
from IPython.utils.capture import capture_output

시험CSV경로 = ROOT / 'artifacts/final_test/predictions.csv'
if not 시험CSV경로.exists():
    # 평가 함수는 그대로 사용한다. 함수 안의 중간 표·그림은 아래의 공통 결과 셀에서
    # 한 번 정리해 보여주므로 여기서는 화면 출력을 받기만 한다.
    with capture_output():
        예측표, 시험지표, 시험이미지 = 최종시험_승인후_1회(
            '별도 합의한 최종 시험 평가를 승인합니다', 시험CSV경로)
    print('승인된 시험 평가 완료: 각 모델 624장 × 1회. 기존 전처리·가중치·임계값 유지.')
else:
    # 저장 예측이 있으면 모델을 호출하지 않는다. 이후 분석의 기준은 이 CSV다.
    시험이미지 = None
    print('저장된 시험 예측 CSV 재사용. 시험 추론을 추가로 실행하지 않습니다.')

예측표 = pd.read_csv(시험CSV경로)
시험지표 = {kind: 원본지표(예측표['실제 정답'], 예측표[prefix + ' 폐렴 확률'])
             for kind, prefix in [('custom', '커스텀 CNN'), ('mobilenet', 'MobileNet')]}
print('예측 CSV:', 시험CSV경로)
print('이미지별 행 수:', len(예측표), '/ 저장 열:', ', '.join(예측표.columns))
표(pd.DataFrame([{'모델': 후속모델명[kind], '선택 epoch': 후속후보[kind]['epoch'],
                  '고정 가중치': 후속후보[kind]['run'] + '/best.pt'} for kind in ['custom', 'mobilenet']]),
   '이번 시험 평가에 사용한 기존 가중치')
표(예측표.head(3), '저장된 이미지별 예측 CSV의 첫 세 행 — 전체 예측은 CSV에 보존')
''')

code('저장된 확률로 기존 지표를 계산하고 검증↔시험 및 두 모델의 시험 차이를 %p로 표시한다. 새 추론이나 튜닝은 없다.', r'''
시험비교행 = []
시험핵심키 = [('accuracy', '정확도'), ('balanced_accuracy', '균형 정확도'), ('pneumonia_recall', '폐렴 재현율')]
for kind in ['custom', 'mobilenet']:
    for key, title in 시험핵심키:
        validation = 후속후보[kind]['validation'][key]
        test = 시험지표[kind][key]
        시험비교행.append({'모델': 후속모델명[kind], '지표': title, '검증(%)': validation * 100,
                           '시험(%)': test * 100, '시험−검증(%p)': (test - validation) * 100})
시험비교표 = pd.DataFrame(시험비교행)
표(시험비교표.round(3), '고정된 후보의 검증·시험 결과 — 차이 단위는 %p')
시험차이 = pd.DataFrame([{'지표': title,
                         'MobileNet−커스텀 시험 차이(%p)':
                         (시험지표['mobilenet'][key] - 시험지표['custom'][key]) * 100}
                        for key, title in 시험핵심키])
표(시험차이.round(3), '두 모델의 시험 성능 차이 — 양수는 MobileNet 수치가 높음')
fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True)
for ax, (key, title) in zip(axes, 시험핵심키):
    x = np.arange(2)
    for offset, (kind, color_key) in zip([-.19, .19], [('custom', 'C기준'), ('mobilenet', 'M60')]):
        values = [후속후보[kind]['validation'][key] * 100, 시험지표[kind][key] * 100]
        bars = ax.bar(x + offset, values, width=.36, color=색[color_key], label=후속모델명[kind])
        ax.bar_label(bars, fmt='%.2f', padding=3, fontsize=10)
    ax.set(title=title, xticks=x, xticklabels=['검증 524장', '시험 624장'], ylabel='성능(%)', ylim=(0, 110))
    ax.grid(axis='y', alpha=.18)
    ax.legend(loc='lower left')
그림(fig, '검증은 가중치를 선택한 데이터이고 시험은 선택 후 처음 비교한 데이터다. '
     '차이는 일반화의 관찰 결과이며, 분할의 클래스 구성과 이미지 특성이 달라질 수 있다. '
     '원인 분리나 통계적 유의성은 이 비교만으로 확인하지 않았다.')
해석문장 = []
for kind in ['custom', 'mobilenet']:
    changes = [(시험지표[kind][k] - 후속후보[kind]['validation'][k]) * 100 for k, _ in 시험핵심키]
    해석문장.append(f"{후속모델명[kind]}의 검증 대비 시험 변화는 정확도 {changes[0]:+.2f}%p, "
                   f"균형 정확도 {changes[1]:+.2f}%p, 폐렴 재현율 {changes[2]:+.2f}%p다.")
display(Markdown('**핵심 해석:** ' + ' '.join(해석문장) +
    ' 시험값은 실제 시험 라벨 비율을 반영한 정확도와 클래스별 오류를 함께 읽어야 한다. '
    '검증 수치가 시험에서 그대로 유지된다고 가정하지 않으며 이 결과를 이용해 재학습·임계값 조정을 하지 않는다.'))
''')

code('시험 혼동행렬을 같은 색 범위로 좌우에 배치하고, FP·FN의 증감이 함께 나타났는지 저장된 예측에서 비교한다.', r'''
시험오류행 = []
for kind in ['custom', 'mobilenet']:
    tn, fp, fn, tp = np.asarray(시험지표[kind]['confusion_matrix']).ravel().astype(int)
    시험오류행.append({'모델': 후속모델명[kind], 'TN': tn, 'FP·정상→폐렴(장)': fp,
                      'FN·폐렴→정상(장)': fn, 'TP': tp, '전체 오류(장)': fp + fn})
시험오류표 = pd.DataFrame(시험오류행)
표(시험오류표, '시험 혼동행렬과 오류 건수')
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
vmax = max(np.max(m['confusion_matrix']) for m in 시험지표.values())
for ax, kind in zip(axes, ['custom', 'mobilenet']):
    cm = np.asarray(시험지표[kind]['confusion_matrix'])
    ax.imshow(cm, cmap='Blues', vmin=0, vmax=vmax)
    for i, labels in enumerate([['TN', 'FP'], ['FN', 'TP']]):
        for j, tag in enumerate(labels):
            ax.text(j, i, f'{tag}\n{cm[i, j]}장', ha='center', va='center', fontsize=17,
                    color='white' if cm[i, j] > vmax / 2 else 'black')
    ax.set(title=후속모델명[kind] + ' · 공식 시험 624장', xticks=[0, 1], yticks=[0, 1],
           xticklabels=['정상', '폐렴'], yticklabels=['정상', '폐렴'], xlabel='예측 클래스', ylabel='실제 클래스')
그림(fig, '행은 실제, 열은 예측이다. FN은 폐렴 미검출, FP는 정상 오분류다. '
     '두 그림은 같은 색 범위와 같은 클래스 순서로 표시했다.')
custom_error, mobile_error = 시험오류행
오류차이행 = []
for key in ['FP·정상→폐렴(장)', 'FN·폐렴→정상(장)', '전체 오류(장)']:
    오류차이행.append({'오류 유형': key, 'MobileNet−커스텀(장)': int(mobile_error[key] - custom_error[key])})
표(pd.DataFrame(오류차이행), '오류 건수 차이 — 음수는 MobileNet에서 감소')
''')

md('''
<a id="s15"></a>
## 15. 저장된 예측에 근거한 개별 오분류 분석

13장의 그룹 집계·대표 선정·시각화 함수를 그대로 호출한다. 모든 그룹은 저장된 CSV의 정답과 예측으로 결정하며
추가 추론은 하지 않는다. 전체 비율의 분모는 시험 624장이다. B·C·D는 실제 클래스별로 나누고,
13장에서 정한 **seed 42**로 각 세부 그룹에서 최대 3장을 고른다.

| 세부 그룹 | 실제 | 커스텀 CNN | MobileNet |
|---|---|---|---|
| B-1 | 정상 | 정상 | 폐렴 |
| B-2 | 폐렴 | 폐렴 | 정상 |
| C-1 | 정상 | 폐렴 | 정상 |
| C-2 | 폐렴 | 정상 | 폐렴 |
| D-1 | 정상 | 폐렴 | 폐렴 |
| D-2 | 폐렴 | 정상 | 정상 |
''')

code('기존 그룹 함수로 A~D 및 실제 클래스별 분포를 출력하고, 기존 지역 난수 생성기로 대표 사례를 고른다.', r'''
그룹표 = 오분류_그룹표(예측표)
대표표 = 오분류_대표선정(그룹표, seed=42)
세부그룹행 = []
for group in 'BCD':
    for label in [0, 1]:
        part = 그룹표[(그룹표['분석 그룹'] == group) & (그룹표['실제 정답'] == label)]
        세부그룹행.append({'세부 그룹': f'{group}-{label + 1}', '실제': ['정상', '폐렴'][label],
                           '건수(장)': len(part), '전체 대비(%)': len(part) / len(그룹표) * 100})
표(pd.DataFrame(세부그룹행).round(3), '요청한 B-1~D-2의 세부 그룹 대응과 실제 건수')
표(대표표[['분석 그룹', '이미지 식별자', '실제 정답', '커스텀 CNN 예측', '커스텀 CNN 폐렴 확률',
           'MobileNet 예측', 'MobileNet 폐렴 확률']], '고정 seed 42로 선택된 대표 이미지와 저장 예측')
if 시험이미지 is None:
    # 전체 재실행 때도 저장된 확률·예측을 사용한다. 그림에 필요한 시험 픽셀만 읽는다.
    with zipfile.ZipFile(DATA_FILE) as archive:
        with archive.open('test_images.npy') as member:
            시험이미지 = np.lib.format.read_array(member, allow_pickle=False)
오분류_대표시각화(대표표, 시험이미지)
''')

def main():
    # 기존 기록 조회·모델 학습·CPU 측정을 다시 실행하지 않는다.
    display_setup = copy.deepcopy(next(c for c in original.cells if c.cell_type == 'code'))
    imports = nbformat.v4.new_code_cell('''
import sys
import torch
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.core import load_model, preprocess, DATA_FILE, metrics as 원본지표
후속후보 = 기록('artifacts/rng_correction_v1/candidates.json')['models']
후속모델명 = {'mobilenet': 'MobileNet', 'custom': '커스텀 CNN'}
'''.strip())
    prepared = [copy.deepcopy(next(c for c in original.cells if c.cell_type == 'code' and c.source.startswith(prefix)))
                for prefix in ['시험평가_현재커널완료', 'def 오분류_그룹표']]
    prefix = [display_setup, imports] + prepared
    work = nbformat.v4.new_notebook(cells=prefix + cells)
    manager = KernelManager(kernel_name='python3', kernel_spec_manager=KernelSpecManager(
        kernel_dirs=[str(ROOT / '.venv/notebook_kernels')]))
    client = NotebookClient(work, km=manager, timeout=600, allow_errors=False,
                            resources={'metadata': {'path': str(ROOT)}}, record_timing=True)
    try:
        client.execute()
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
        # 실행 중 실패해도 저장된 CSV는 그대로 남긴다. 이후에는 CSV만 재사용한다.
        if (ROOT / 'artifacts/final_test/predictions.csv').is_file():
            original.cells.extend(work.cells[len(prefix):])
            original.metadata['lunglens']['test_data_opened'] = True
            original.metadata['lunglens']['test_evaluation_executed'] = True
            original.metadata['lunglens']['final_selection'] = '사용 환경별 적합성 비교, 단일 모델 선정 없음'
            nbformat.write(original, PATH)
    print('시험 결과와 그룹·대표 이미지 출력 저장:', PATH)
    print('기존 셀 보존:', len(original.cells) - len(cells), '/ 이번 추가:', len(cells))

if __name__ == '__main__':
    main()
