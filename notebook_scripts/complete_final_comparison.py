"""시험 예측 CSV를 재사용하여 해석과 종합 비교만 노트북에 추가한다."""
from pathlib import Path
from textwrap import dedent
import sys
import copy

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

# 기존 대표 선정·추론 계산은 그대로 둔다. 보고서용 제목 사이의 공간만 보완한다.
group_cell = next(c for c in original.cells if c.cell_type == 'code' and c.source.startswith('def 오분류_그룹표'))
group_cell.source = group_cell.source.replace('figsize=(4.2 * len(part), 4.6)', 'figsize=(4.2 * len(part), 5.2)')
group_cell.source = group_cell.source.replace(
    "fig.suptitle(f'{group} 그룹 / 실제 {classes[label]} / seed 42 / 최대 3장', fontsize=14)",
    "# 전체 제목을 위로 띄워 이미지별 세 줄의 예측 설명과 겹치지 않게 한다.\n"
    "            fig.suptitle(f'{group} 그룹 / 실제 {classes[label]} / seed 42 / 최대 3장', fontsize=14, y=1.12)")

code('저장된 예측에서 오류 교환 관계와 대표 사례의 차이를 설명한다. 이미지의 의학적 원인이나 학습 원인은 추정하지 않는다.', r'''
기존그룹건수 = 그룹표['분석 그룹'].value_counts().reindex(list('ABCD'), fill_value=0)
세부건수 = {(g, label): int(((그룹표['분석 그룹'] == g) & (그룹표['실제 정답'] == label)).sum())
            for g in 'BCD' for label in [0, 1]}
custom_m, mobile_m = 시험지표['custom'], 시험지표['mobilenet']
custom_cm = np.asarray(custom_m['confusion_matrix'])
mobile_cm = np.asarray(mobile_m['confusion_matrix'])
display(Markdown(
    f"**오류 교환 관계:** MobileNet은 커스텀 CNN보다 폐렴 미검출이 "
    f"{int(custom_cm[1,0] - mobile_cm[1,0])}장 적지만 정상 오분류는 {int(mobile_cm[0,1] - custom_cm[0,1])}장 많다. "
    f"C-2의 {세부건수[('C',1)]}장에서는 MobileNet만 폐렴을 맞혔고 B-2의 {세부건수[('B',1)]}장에서는 커스텀만 맞혔다. "
    f"정상에서는 B-1 {세부건수[('B',0)]}장과 C-1 {세부건수[('C',0)]}장의 차이가 반대 방향으로 작용했다. "
    '따라서 폐렴 미검출 감소와 정상 오분류 증가는 이번 두 고정 모델 비교에서 함께 나타났다. '
    '임계값을 바꿔 얻은 곡선이나 일반적인 법칙으로 해석하지 않는다.\n\n'
    f"**공통 실패:** D 그룹 {int(기존그룹건수['D'])}장 중 정상은 {세부건수[('D',0)]}장, 폐렴은 {세부건수[('D',1)]}장이다. "
    f"C 그룹 {int(기존그룹건수['C'])}장이 B 그룹 {int(기존그룹건수['B'])}장보다 많아 "
    f"MobileNet이 총 {int(기존그룹건수['C'] - 기존그룹건수['B'])}장을 더 맞혔다. "
    '하지만 더 높은 전체 성능이 모든 이미지에서 더 좋은 예측을 뜻하지는 않는다.'
))

# 대표 선정 결과에 실제 포함된 사례의 저장 확률을 인용한다. 새 모델 호출은 없다.
def 사례설명(group, label, position=0):
    # 대표 선정 표의 해당 세부 그룹에서 직접 읽어 식별자를 수작업으로 옮기지 않는다.
    part = 대표표[(대표표['분석 그룹'] == group) & (대표표['실제 정답'] == label)]
    row = part.iloc[position]
    identifier = row['이미지 식별자']
    classes = ['정상', '폐렴']
    return (f"`{identifier}`(정답 {classes[int(row['실제 정답'])]}): "
            f"커스텀 {classes[int(row['커스텀 CNN 예측'])]} / 폐렴 {row['커스텀 CNN 폐렴 확률']:.2%}, "
            f"MobileNet {classes[int(row['MobileNet 예측'])]} / 폐렴 {row['MobileNet 폐렴 확률']:.2%}")
display(Markdown(
    '**대표 이미지에서 확인한 차이**\n\n'
    '- B-1의 ' + 사례설명('B', 0) + '. MobileNet은 높은 폐렴 확률을 냈지만 저장된 정답과 달랐다.\n'
    '- B-2의 ' + 사례설명('B', 1) + '. MobileNet이 놓친 폐렴을 커스텀은 맞힌 실제 반례다.\n'
    '- C-1의 ' + 사례설명('C', 0) + '. 커스텀에서도 높은 확률의 정상 오분류가 나타났다.\n'
    '- C-2의 ' + 사례설명('C', 1) + '. 커스텀의 낮은 폐렴 점수와 MobileNet의 폐렴 판정이 갈렸다.\n'
    '- D-1의 ' + 사례설명('D', 0, 1) + '. 두 모델 모두 높은 폐렴 확률로 정상 이미지를 오분류했다.\n'
    '- D-2의 ' + 사례설명('D', 1, 2) + '. 두 모델 모두 낮은 폐렴 확률을 내며 폐렴을 놓쳤다.\n\n'
    '이 사례들은 오류가 모두 0.5 경계 부근에서만 발생하는 것은 아님을 보여준다. '
    'softmax 확률의 크기를 보정된 정답 가능성이나 임상적 확신으로 해석하지 않는다. '
    '그림에서 보이는 밝기·촬영 구도 차이만으로 어떤 특징 때문에 틀렸는지 판단할 근거는 없다. '
    '병변 주석·전문가 판독·원인별 통제 실험을 수행하지 않았으므로 오분류의 의학적·인과적 설명은 붙이지 않는다.'
))
''')

md('''
<a id="s16"></a>
## 16. 일곱 가지 항목의 종합 비교

이번 시험 결과와 4~11장의 기존 기록을 같은 표에서 읽는다. **학습곡선·학습·특징 추출·CPU 속도 측정은 반복하지 않았다.**
곡선의 상세 근거는 [8장](#s8), 후보 선택은 [9장](#s9), 규모·비용 보완은 [10장](#s10), CPU 실측 조건은 [11장](#s11)에 있다.
다음 표는 서로 단위가 다른 관찰을 나란히 둔 것이며, 점수로 합치거나 최종 모델 순위를 매기지 않는다.
''')

code('기존 후보·비용 기록과 노트북에 저장된 CPU 실측 원자료를 인용하여 일곱 항목만 종합한다.', r'''
현재노트북기록 = json.loads((ROOT / 'notebooks/LungLens_모델설계_학습_검증기록.ipynb').read_text(encoding='utf-8'))
종합CPU = 현재노트북기록['metadata']['lunglens_cpu_measurement_v1']
규모인용 = {row['모델']: row for row in 종합CPU['모델 규모']}
시간인용 = pd.DataFrame(종합CPU['시간 원자료'])
종합요약 = {k: 기록(v['run'] + '/summary.json') for k, v in 후속후보.items()}
특징인용 = [기록('artifacts/features/' + split + '.json') for split in ['train', 'val']]
특징추출초 = sum(r['extract_with_preprocess_seconds'] for r in 특징인용)
캐시기록초 = sum(r['write_seconds'] for r in 특징인용)

def 성능인용(kind):
    m = 시험지표[kind]
    return f"시험 정확도 {m['accuracy']:.2%} / 균형 정확도 {m['balanced_accuracy']:.2%} / 폐렴 재현율 {m['pneumonia_recall']:.2%}"

def 오류인용(kind):
    tn, fp, fn, tp = np.asarray(시험지표[kind]['confusion_matrix']).ravel()
    return f'TN {tn} / FP {fp} / FN {fn} / TP {tp}장; 전체 오류 {fp + fn}장'

def 규모문장(kind):
    r = 규모인용[후속모델명[kind]]
    return (f"전체 {r['전체 파라미터(개)']:,} / 학습 {r['학습 대상(개)']:,} / 동결 {r['동결(개)']:,}개; "
            f"전체 추론용 가중치 {r['전체 추론용 가중치(MB)']:.3f} MB")

def 속도인용(kind):
    r = 시간인용[시간인용['모델'] == kind]
    return (f"순수 추론 평균 {r['순수 추론(ms)'].mean():.3f} ms; PNG 전체 처리 평균 "
            f"{r['전체 처리(ms)'].mean():.3f} ms / P95 {np.percentile(r['전체 처리(ms)'],95):.3f} ms")

종합행 = [
    {'항목': '① 분류 성능', '커스텀 CNN': 성능인용('custom'), 'MobileNetV3-Small': 성능인용('mobilenet')},
    {'항목': '② 혼동행렬·오류 유형', '커스텀 CNN': 오류인용('custom'), 'MobileNetV3-Small': 오류인용('mobilenet')},
    {'항목': '③ 학습 과정·곡선',
     '커스텀 CNN': f"전체 처음부터 학습. 기준 {종합요약['custom']['epochs_completed']} epoch 실행 / {후속후보['custom']['epoch']} 선택. 검증 손실 변동 관찰; LR·BN 변경이 기준 균형 정확도를 넘지 못함. 4·6·8장 참조",
     'MobileNetV3-Small': f"ImageNet 특징 고정·선형층만 학습. 최대30→60 연장으로 검증 개선. {종합요약['mobilenet']['epochs_completed']} epoch 실행 / {후속후보['mobilenet']['epoch']} 선택. 5·6·8장 참조"},
    {'항목': '④ 학습·특징 추출 비용',
     '커스텀 CNN': f"선택 조건 학습·검증·저장 {후속후보['custom']['training_seconds']:.3f}초; 수정 후 세 조건 누적 {후속후보['custom']['all_corrected_experiment_seconds']:.3f}초",
     'MobileNetV3-Small': f"최초 특징 추출 {특징추출초:.3f}초 + 캐시 기록 {캐시기록초:.3f}초(각 1회); 캐시 재사용 선택 조건 {후속후보['mobilenet']['training_seconds']:.3f}초; 수정 후 두 조건 누적 {후속후보['mobilenet']['all_corrected_experiment_seconds']:.3f}초"},
    {'항목': '⑤ 규모·파라미터', '커스텀 CNN': 규모문장('custom'), 'MobileNetV3-Small': 규모문장('mobilenet')},
    {'항목': '⑥ CPU 추론 속도', '커스텀 CNN': 속도인용('custom'), 'MobileNetV3-Small': 속도인용('mobilenet')},
    {'항목': '⑦ 개별 오분류 특성',
     '커스텀 CNN': f"단독 정답 B {int(기존그룹건수['B'])}장 = 정상 {세부건수[('B',0)]} / 폐렴 {세부건수[('B',1)]}장. 공통 오류 D {int(기존그룹건수['D'])}장",
     'MobileNetV3-Small': f"단독 정답 C {int(기존그룹건수['C'])}장 = 정상 {세부건수[('C',0)]} / 폐렴 {세부건수[('C',1)]}장. 공통 오류 D {int(기존그룹건수['D'])}장"}
]
표(pd.DataFrame(종합행), '고정된 두 후보의 일곱 가지 비교 — 모든 값은 기존 기록 또는 저장 시험 예측에서 인용')
display(Markdown(
    '**비용을 읽는 방법:** 학습 비용은 반복 갱신·검증·저장 비용이고, 추론 비용은 학습이 끝난 전체 모델로 새 이미지 한 장을 처리하는 비용이다. '
    'MobileNet은 고정된 학습·검증 특징을 캐시하므로 재학습 때 특징 계산을 반복하지 않는다. '
    '하지만 새 이미지의 추론에서는 특징 추출기를 실행해야 한다. 11장의 속도는 그 전체 연산을 포함한다. '
    '캐시 없는 최초 선택 조건 비용은 10장의 산술 합산 안내를 따르며, 캐시 재사용 8초대 값을 최초 총비용으로 바꾸어 부르지 않는다. '
    '표의 학습 비용에는 RNG 기록이 포함된다. 누적 비용은 수정 후 다섯 조건만의 합이며 수정 전 다섯 조건을 삭제하거나 합쳐 숨기지 않는다. '
    'CPU 시간은 기존 검증 524장 × 3회 실측이고 이번 시험 624장의 새 속도 측정이 아니다.'
))
''')

md('''
<a id="s17"></a>
## 17. 사용 환경별 적합성과 한계

새로운 종합점수나 임의 가중치 없이 성능·학습·추론·저장 공간을 각각 읽는다.
두 모델은 구조뿐 아니라 **사전학습 유무·학습 대상 범위·특징 재사용 방식**도 다르다.
따라서 관찰한 차이를 특정 구조만의 효과로 단정하지 않는다.
''')

code('실제 시험 결과와 이미 측정한 비용을 근거로 사용 환경별 결론과 개선 필요성을 출력한다.', r'''
c, m = 시험지표['custom'], 시험지표['mobilenet']
class_counts = 예측표['실제 정답'].value_counts()
display(Markdown(f"""
### 분류 성능과 폐렴 미검출을 우선하는 경우

이번 공식 시험에서는 MobileNet이 정확도 **{m['accuracy']:.2%}**, 균형 정확도 **{m['balanced_accuracy']:.2%}**,
폐렴 재현율 **{m['pneumonia_recall']:.2%}**로 세 핵심 지표 모두 높았다.
커스텀 CNN은 각각 **{c['accuracy']:.2%}**, **{c['balanced_accuracy']:.2%}**, **{c['pneumonia_recall']:.2%}**였다.
폐렴 미검출은 MobileNet **{mobile_cm[1,0]}장**, 커스텀 **{custom_cm[1,0]}장**이다.
이 관찰 범위에서 세 분류 지표와 폐렴 미검출 감소를 우선하면 MobileNet이 유리하다.
다만 정상 오분류는 MobileNet **{mobile_cm[0,1]}장**, 커스텀 **{custom_cm[0,1]}장**으로 MobileNet이 더 많다.
정상 오분류 비용까지 고려하는 환경에서는 이 상충 관계를 함께 검토해야 한다.
이는 실제 임상 사용 적합성을 입증하는 결론이 아니다.

### 로컬 학습 시간이 제한된 경우

MobileNet은 사전학습 특징 추출부를 고정하고 **1,154개** 분류기 파라미터만 학습해,
캐시가 준비된 선택 조건의 학습·검증·저장이 **{후속후보['mobilenet']['training_seconds']:.3f}초**였다.
특징 추출 **{특징추출초:.3f}초**와 캐시 기록 **{캐시기록초:.3f}초**의 최초 비용을 별도로 부담하더라도,
이 기록에서 커스텀 기준의 **{후속후보['custom']['training_seconds']:.3f}초**보다 로컬 학습 시간이 적었다.
따라서 이와 같이 사전학습 가중치를 쓸 수 있고 특징 계산 조건이 고정된 환경에서는 MobileNet의 학습 방식이 유리했다.
다만 이는 ImageNet 사전학습 자체의 비용을 포함한 비교가 아니며, 총 메모리 우열을 의미하지 않는다.
특징 캐시 저장 공간도 필요하다. 커스텀은 사전학습 없이 전체를 직접 학습했다는 점이 장점이지만
이번에는 더 긴 학습 시간에도 세 시험 지표가 낮았다.

### 저장 공간과 CPU 이미지 응답 시간이 중요한 경우

커스텀의 전체 추론용 가중치는 **{규모인용['커스텀 CNN']['전체 추론용 가중치(MB)']:.3f} MB**,
MobileNet은 특징 추출기까지 포함해 **{규모인용['MobileNet']['전체 추론용 가중치(MB)']:.3f} MB**였다.
11장에서 측정한 PNG 전체 처리 평균은 커스텀 **{시간인용.loc[시간인용['모델']=='custom','전체 처리(ms)'].mean():.3f} ms**,
MobileNet **{시간인용.loc[시간인용['모델']=='mobilenet','전체 처리(ms)'].mean():.3f} ms**였다.
따라서 이 PC의 batch 1·FP32 조건에서는 저장 용량과 응답 시간을 우선할 때 커스텀이 유리했다.
대신 더 많은 폐렴 미검출과 낮은 시험 분류 지표를 함께 받아들여야 한다.
MobileNet의 장점인 빠른 캐시 분류기 학습이 새 이미지의 빠른 전체 추론을 뜻하지는 않았다.

### 두 모델의 공통 한계

시험은 정상 **{int(class_counts[0])}장**, 폐렴 **{int(class_counts[1])}장**의 한 공식 분할이다.
두 모델 모두 검증보다 시험 균형 정확도가 낮아졌으며,
정상 오분류와 공통 오분류 **{int(기존그룹건수['D'])}장**이 남았다.
반복 seed·외부 기관·다른 연령대·다른 촬영 환경에 대한 실험은 수행하지 않았다.
고정 seed 단일 실행의 관찰을 일반적인 모델 우열이나 통계적 유의성으로 확대하지 않는다.
모델의 softmax 확률은 별도로 보정하거나 검증하지 않았고 높은 점수의 오답도 존재했다.
원본 이미지와 이진 정답만으로 병변 위치·의학적 오류 원인을 확인할 수 없다.

### 이번 결과가 보여준 개선 필요성

폐렴 미검출뿐 아니라 정상 오분류 감소와 검증↔시험 성능 차이를 함께 다룰 필요가 있다.
공통 실패와 서로 다른 실패를 구분해 후속 검토 대상을 정할 근거는 확보했지만,
어떤 전처리·구조·학습 조건이 이 오류를 줄일지는 이번 비교만으로 알 수 없다.
추가 데이터·전문가 검토·독립된 일반화 확인의 필요성은 남아 있다. 실제 추가 작업은 수행하지 않았다.
시험 결과에 맞춰 임계값을 조절하거나 학습 조건을 바꾸지 않았으며,
향후 변경이 필요하면 별도 계획과 승인 뒤 적절한 학습·검증 절차에서 결정해야 한다.

**결론:** 이번 데이터와 PC에서는 분류 지표·폐렴 미검출·로컬 학습 시간은 MobileNet이,
작은 전체 모델과 CPU 단일 이미지 응답 시간은 커스텀이 유리했다.
정상 오분류의 증감과 이미지별 반례를 함께 제시하고, 사용 환경에 따른 적합성을 비교하는 것으로 마무리한다.
최종 모델 하나는 선정하지 않았다.
"""))
''')

md('''
### 완료 범위와 산출물

- 기존 1~13장과 학습·검증·CPU 실측 출력을 유지했다. 대표 이미지 함수는 제목 공간만 보완했다.
- 12장의 준비된 평가 함수로 두 후보를 공식 시험에서 각각 한 번 실행했다.
- 이미지별 정답·두 예측·두 확률은 [예측 CSV](../artifacts/final_test/predictions.csv)에 저장했다.
- 이후 표·오류 분석·결론은 해당 CSV와 기존 기록을 재사용했다. 그룹·확률·원인에 대한 새로운 모델 추론은 없다.
- A~D 집계, 여섯 세부 그룹, seed 42 대표 이미지 17장을 출력했다. B-2는 전체 2장이므로 2장 모두 출력했다.
- 기존 7개 비교 항목을 종합하고 환경별 적합성과 한계를 설명했다.
- 학습·튜닝·CPU 재측정·Grad-CAM·Streamlit·PPT·별도 보고서·GitHub 업로드는 진행하지 않았다.

`candidates.json`의 시험 대기 상태는 시험 전 후보 선정 당시의 원본 기록으로 보존했다.
현재 시험 완료 상태와 실제 결과는 이 노트북의 14~17장 및 예측 CSV에 남겼다.
''')

def main():
    setup = copy.deepcopy(next(c for c in original.cells if c.cell_type == 'code'))
    imports = nbformat.v4.new_code_cell('''
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.core import DATA_FILE, metrics as 원본지표
from IPython.utils.capture import capture_output
후속후보 = 기록('artifacts/rng_correction_v1/candidates.json')['models']
후속모델명 = {'mobilenet': 'MobileNet', 'custom': '커스텀 CNN'}
예측표 = pd.read_csv(ROOT / 'artifacts/final_test/predictions.csv')
시험지표 = {k: 원본지표(예측표['실제 정답'], 예측표[p + ' 폐렴 확률'])
            for k, p in [('custom','커스텀 CNN'),('mobilenet','MobileNet')]}
'''.strip())
    state = nbformat.v4.new_code_cell('''
with capture_output():
    그룹표 = 오분류_그룹표(예측표)
대표표 = 오분류_대표선정(그룹표, seed=42)
with zipfile.ZipFile(DATA_FILE) as archive:
    with archive.open('test_images.npy') as member:
        시험이미지 = np.lib.format.read_array(member, allow_pickle=False)
'''.strip())
    rerender = nbformat.v4.new_code_cell('오분류_대표시각화(대표표, 시험이미지)')
    prefix = [setup, imports, copy.deepcopy(group_cell), state, rerender]
    work = nbformat.v4.new_notebook(cells=prefix + cells)
    manager = KernelManager(kernel_name='python3', kernel_spec_manager=KernelSpecManager(
        kernel_dirs=[str(ROOT / '.venv/notebook_kernels')]))
    client = NotebookClient(work, km=manager, timeout=180, allow_errors=False,
                            resources={'metadata': {'path': str(ROOT)}}, record_timing=True)
    try:
        client.execute()
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    # 15장의 기존 표는 유지하고, 같은 대표 사례의 겹치지 않는 이미지 출력으로만 교체한다.
    image_cell = next(c for c in original.cells if c.cell_type == 'code' and c.source.startswith('그룹표 = 오분류_그룹표'))
    start = next(i for i, output in enumerate(image_cell.outputs) if 'image/png' in output.get('data', {}))
    image_cell.outputs = image_cell.outputs[:start] + work.cells[4].outputs
    original.cells.extend(work.cells[len(prefix):])
    original.metadata['lunglens']['scope_extension'] = '최종 시험 1회·저장 예측 분석·7항목 종합 비교·환경별 적합성'
    nbformat.write(original, PATH)
    print('종합 비교·결론 저장 완료:', PATH)
    print('전체 셀:', len(original.cells), '/ 추가 해석·종합 셀:', len(cells))

if __name__ == '__main__':
    main()
