from ll_control_base import *
assert key not in book.metadata
md(r'''
---
<a id="s24"></a>
## 24. 같은 이미지에서 밝기와 대비를 바꾸면 판정이 달라질까?

[22장](#s22)에서 두 모델의 공통 오답 38장 중 35장이 정상이었다. 이 35장은 두 모델이 모두 맞힌 정상 158장보다 평균적으로 더 밝고 대비가 낮았다. 그러나 밝기 구간의 비중을 맞춘 뒤에도 정상 재현율 격차의 대부분이 남았다. 서로 다른 이미지 집단을 비교한 결과만으로는 같은 사진을 바꿨을 때 모델이 어떻게 반응할지 알 수 없었다.

이번에는 **공식 시험 정상 234장의 각 원본을 그 이미지 자체의 비교 기준**으로 둔다. 정답을 알고 사후에 설계한 민감도 실험이므로 [14장](#s14)의 공식 시험 지표는 그대로 유지한다.

- **가설 ①** 밝기를 높이면 정상 이미지를 폐렴으로 판정하는 사례가 늘어난다.
- **가설 ②** 대비를 낮추면 정상 이미지를 폐렴으로 판정하는 사례가 늘어난다.

각 가설의 반대 방향도 관찰한다. 원래 오답이던 이미지가 정상으로 돌아오는지, 동시에 다른 정상 이미지가 새로 오답이 되는지 구분한다. 평균 예측 확률은 점수가 움직인 방향을, 오분류 수는 0.5 경계를 넘어 실제로 바뀐 판정을 보여준다.

### 변경 폭을 정한 과정

1차 분석에서 보고한 소수 둘째 자리 수치를 사용했다. 0~255 흑백 영상에서 밝기는 한 장의 전체 픽셀 평균이고, 대비는 같은 픽셀의 모집단 표준편차(ddof=0)다.

| 집단 | 평균 밝기 | 평균 대비 |
|---|---:|---:|
| 두 모델 모두 정답인 정상 158장 | 138.15 | 49.99 |
| 두 모델 모두 오답인 정상 35장 | 155.97 | 40.12 |

**밝기**  두 평균의 차이는 155.97 − 138.15 = 17.82다. 이를 전체 픽셀 범위로 나누면 17.82 ÷ 255 × 100 ≈ 6.99%다. 7%로 정해 각 픽셀에 **255 × 0.07 = 17.85**를 더하거나 뺀다. 원래 밝기에 7%를 곱하는 방식과 구분한다.

**대비**  공통 정답에서 공통 오답으로의 비율은 40.12 ÷ 49.99 ≈ 0.8026, 반대 방향은 49.99 ÷ 40.12 ≈ 1.246이다. 이를 0.8배와 1.25배로 정했다. 0.8 × 1.25 = 1이므로 20% 감소를 되돌리는 비율은 25% 증가다. 두 계수는 각각 원본에 한 번만 쓴다.

### 네 가지 독립 변형

원본 픽셀을 x, **그 원본 한 장의 평균**을 μ로 쓴다. 대비를 바꿀 때는 평균과의 거리를 늘리거나 줄인다.

| 조건 | 범위 제한 전 계산 | 의도한 변화 |
|---|---|---|
| A · 밝기 +7% | x + 17.85 | 모든 픽셀을 같은 양만큼 밝게 |
| B · 밝기 −7% | x − 17.85 | 모든 픽셀을 같은 양만큼 어둡게 |
| C · 대비 +25% | μ + (x − μ) × 1.25 | 평균에서 더 멀게 |
| D · 대비 −20% | μ + (x − μ) × 0.8 | 평균에 더 가깝게 |

범위 제한 전에는 밝기 이동이 표준편차를 유지하고, 대비 배율은 평균을 유지한다. 0 미만을 0으로, 255 초과를 255로 제한하면 이 성질이 달라질 수 있다. 실수형으로 계산해 소수점 변화량을 보존하고 정수 반올림은 하지 않는다.
''')
code('시험 CSV에서 정상 이미지의 ID와 원본 판정을 읽고 ID의 숫자 부분을 원본 배열 위치에 연결한다. 기존 평가 모듈은 가중치 로딩과 전처리에만 사용한다.',r'''
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.core import DATA_FILE, preprocess, load_model
import torch

통제경로 = ROOT / 'notebooks/LungLens_모델설계_학습_검증기록.ipynb'
통제후보 = 기록('artifacts/rng_correction_v1/candidates.json')['models']
통제모델명 = {'custom':'커스텀 CNN', 'mobilenet':'MobileNet'}
통제조건 = {'원본':'원본', 'A':'밝기 +7%', 'B':'밝기 −7%', 'C':'대비 +25%', 'D':'대비 −20%'}
통제원본 = pd.read_csv(ROOT / 'artifacts/final_test/predictions.csv', float_precision='round_trip')
통제원본 = 통제원본.loc[통제원본['실제 정답'].eq(0)].set_index('이미지 식별자')
# CSV 행 순서가 바뀌어도 각 ID가 가리키는 사진을 사용한다.
위치 = 통제원본.index.str.removeprefix('test_').astype(int).to_numpy()
if len(위치) != 234 or not 통제원본.index.is_unique:
    raise ValueError('정상 234장의 고유 ID가 필요합니다.')
with np.load(DATA_FILE, allow_pickle=False) as 자료:
    통제영상 = 자료['test_images'][위치]
# 계산 결과는 새 배열이다. 원본 uint8 영상에 값을 직접 더하거나 빼지 않는다.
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

print('공식 원본 예측 출처  artifacts/final_test/predictions.csv')
for 종류, 이름표 in 통제모델명.items():
    print(이름표, 통제후보[종류]['epoch'], 'epoch  ', 통제후보[종류]['run'] + '/best.pt')
''')
md('''
<a id="s25"></a>
## 25. 정상 234장의 변형 이미지 추론

각 사진에서 A~D를 독립 생성한다. 두 모델은 같은 변형 텐서를 사용한다. 원본은 CSV에서만 읽고, 과거에 학습한 CNN 기준 6 epoch와 MobileNet 최대 60 조건의 55 epoch 가중치를 사용한다. 기존 12장의 방식대로 한 장씩 CPU FP32, 평가 모드, 기울기 계산 없이 전체 모델을 호출한다. 정규화 전 변형 외에 입력 방식은 동일하다.

변형 936장 × 두 모델 = **1,872회**다. 결과에는 원본 ID, 조건, 제한 후 밝기·대비, 두 확률과 판정을 남긴다. 개별 결과는 이 파일의 메타데이터에 포함되어 있어 완성본에서 아래 셀을 다시 실행해도 저장값을 읽는다.
''')
code('변형 영상에만 모델을 적용한다. 원본 예측과 변형 예측은 이미지 식별자로 짝지으며 원본 CSV에는 기록하지 않는다.',r'''
def 통제추론():
    # load_model은 후보의 best.pt 전체를 복원한다. MobileNet 특징 캐시를 사용하지 않는다.
    모델들 = {k:load_model(ROOT / 통제후보[k]['run'])[0].cpu().float().eval() for k in 통제모델명}
    행들 = []
    with torch.inference_mode():
        for 식별자, 영상 in zip(통제원본.index, 통제영상):
            for 조건 in ('A','B','C','D'):
                새영상 = 독립변형(영상, 조건)
                # 범위 제한을 마친 다음 기존 평가 전처리로 3채널 복제, /255, ImageNet 정규화를 한다.
                입력 = preprocess(새영상)
                행 = {'ID':식별자, '조건':조건, '밝기':float(새영상.mean()), '대비':float(새영상.std(ddof=0))}
                for 종류, 모델 in 모델들.items():
                    확률 = float(모델(입력).softmax(1)[0,1])
                    행[종류] = 확률
                    행[종류+'_판정'] = int(확률 >= 0.5)
                행들.append(행)
    return 행들

통제저장 = json.loads(통제경로.read_text(encoding='utf-8'))['metadata'].get('lunglens_control_v1')
if 통제저장 is None:
    통제저장 = 통제추론()
통제자료 = pd.DataFrame(통제저장)
print(f'변형 {len(통제자료):,}장  |  두 모델 예측 {len(통제자료)*2:,}건  |  원본 추가 추론 0회')
''')
result=execute(end="print(json.dumps(통제저장,ensure_ascii=False))")
book.metadata[key]=result
save()
import pandas as pd
f=pd.read_csv(root/'artifacts/final_test/predictions.csv').query('실제_정답==0') if False else pd.read_csv(root/'artifacts/final_test/predictions.csv')
f=f[f['실제 정답']==0].set_index('이미지 식별자')
d=f[(f['커스텀 CNN 예측']==1)&(f['MobileNet 예측']==1)].index
t=pd.DataFrame(result)
for k,p in [('custom','커스텀 CNN'),('mobilenet','MobileNet')]:
    b=f[p+' 예측']
    print(k,'원본',f[p+' 폐렴 확률'].mean(),b.sum(),f.loc[d,p+' 폐렴 확률'].mean())
    for g,q in t.groupby('조건'):
        q=q.set_index('ID').loc[f.index]
        z=q[k+'_판정']
        print(g,q[k].mean(),(q[k]-f[p+' 폐렴 확률']).mean(),z.sum(),((b==0)&(z==1)).sum(),((b==1)&(z==0)).sum(), '픽셀',q['밝기'].mean(),q['대비'].mean())
        if g in 'BC': print('D-1',q.loc[d,k].mean(),(z.loc[d]==0).sum(),((q.loc[d,'custom_판정']==0)&(q.loc[d,'mobilenet_판정']==0)).sum())

