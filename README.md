<p align="center">
  <a href="docs/images/readme-banner.png"><img src="docs/images/readme-banner.png" width="100%" alt="LungLens · 흉부 X선에서 두 CNN의 폐렴 분류와 Grad-CAM 비교"></a>
</p>

<p align="center">같은 흉부 X선에 대해 <b>두 모델이 어떤 판정을 내리고 어디에 주목했는지</b> 비교하는 실험용 앱입니다.<br>한 장의 명암 대비를 바꿔 판정 변화를 보고, 전체 시험 결과와 CPU 비용을 함께 확인합니다.</p>

<p align="center">
  <a href="https://lunglens-cnn.streamlit.app/"><img src="https://img.shields.io/badge/%EC%84%9C%EB%B9%84%EC%8A%A4%20%EC%97%B4%EA%B8%B0-0969DA?style=for-the-badge" height="31" alt="서비스 열기"></a>
  <a href="web/results.json"><img src="https://img.shields.io/badge/%EC%8B%9C%ED%97%98%20%EA%B2%B0%EA%B3%BC-0A7768?style=for-the-badge" height="31" alt="시험 결과"></a>
  <a href="src/core.py"><img src="https://img.shields.io/badge/%EC%86%8C%EC%8A%A4%20%EC%BD%94%EB%93%9C-475569?style=for-the-badge" height="31" alt="소스 코드"></a>
  <a href="runs/"><img src="https://img.shields.io/badge/%EC%8B%A4%ED%97%98%20%EA%B8%B0%EB%A1%9D-475569?style=for-the-badge" height="31" alt="실험 기록"></a>
</p>

<h2 align="center">핵심 성과</h2>

<p align="center">
  <a href="docs/images/readme-results.png"><img src="docs/images/readme-results.png" width="100%" alt="공식 시험 624장. MobileNet 정확도 90.06%, 폐렴 재현율 98.72%. 미검출 28장 대 5장. 커스텀 CNN의 CPU 순수 추론은 약 5.7배 빠름"></a>
</p>

<details>
<summary><b>공식 시험 성능과 CPU 처리 시간의 측정 조건</b></summary>

**MobileNet은 폐렴을 23장 덜 놓쳤고, 정상 사진은 3장 더 많이 폐렴으로 분류했습니다.**

| 비교 항목 | 커스텀 CNN | MobileNetV3-Small |
|---|---:|---:|
| 정확도 | 86.86% | **90.06%** |
| 균형 정확도 | 84.87% | **87.18%** |
| 폐렴 재현율 | 92.82% | **98.72%** |
| 폐렴을 정상으로 판정한 사진 | 28 / 390장 | **5 / 390장** |
| 정상을 폐렴으로 판정한 사진 | **54 / 234장** | 57 / 234장 |

### CPU 처리 시간과 학습 비용

| 비교 항목 | 커스텀 CNN | MobileNetV3-Small |
|---|---:|---:|
| 한 장당 평균 순수 추론 | **2.326 ms** | 13.261 ms |
| 한 장당 평균 전체 처리 | **5.696 ms** | 16.408 ms |
| 전체 추론용 가중치 | **0.327 MB** | 3.842 MB |
| 선택한 조건의 학습·검증·저장 | 237.265초 | **8.337초** (특징 캐시 재사용) |

> 개발 PC의 CPU에서 검증 사진 524장을 세 번씩 처리했습니다. 순수 추론은 모델 실행 시간이고, 전체 처리는 PNG 읽기부터 예측 반환까지 걸린 시간입니다.
>
> MobileNet은 처음에 특징 추출 35.378초와 캐시 기록 0.035초를 합쳐 **35.413초**가 별도로 들었습니다. 같은 입력과 고정된 특징 추출기를 사용해 캐시를 재사용할 수 있을 때의 학습·검증·저장 시간이 8.337초입니다. 두 모델 모두 추론할 때는 학습용 캐시가 필요 없습니다.

</details>

<h2 align="center">문제 정의와 주요 기능</h2>

<p align="center">
  <a href="docs/images/readme-features.png"><img src="docs/images/readme-features.png" width="100%" alt="두 CNN의 분류 확률, 원본 대비 밝기·명암 조건의 변화, Grad-CAM 영역을 나란히 비교"></a>
</p>

<details>
<summary><b>직접 설계한 모델과 사전학습 모델을 비교한 이유</b></summary>

LungLens는 PneumoniaMNIST 흉부 X선으로 정상과 폐렴을 분류하고, 두 모델의 예측을 한 화면에서 비교하는 앱입니다. CPU에서 빠르게 실행할 수 있도록 작은 CNN을 직접 설계하고, 사전학습한 특징을 활용하는 MobileNetV3-Small과 비교했습니다. **어떤 사진을 놓치는지, 입력이 달라져도 판정이 유지되는지, 한 장을 처리하는 데 얼마나 걸리는지**를 모델 선택의 기준으로 삼았습니다.

**커스텀 CNN**은 합성곱, 배치 정규화, ReLU를 묶은 블록 네 개로 구성했습니다. 각 블록에서 가로와 세로를 절반으로 줄여 연산량을 낮추고, 마지막 14×14 특징 맵에는 전역 평균 풀링을 적용해 분류기에 필요한 파라미터를 줄였습니다.

**MobileNetV3-Small**은 ImageNet으로 사전학습한 특징 추출기와 배치 정규화 통계를 고정했습니다. 기존 분류기를 교체하고 576차원 특징을 정상과 폐렴 두 점수로 바꾸는 선형층만 학습했습니다. 이렇게 하면 같은 사진에서 추출한 특징을 다음 학습에도 쓸 수 있습니다.

| 비교 항목 | 커스텀 CNN | MobileNetV3-Small |
|---|---|---|
| 학습 범위 | 직접 설계한 모델 전체 | 특징 추출기 고정, 새 분류기만 학습 |
| 학습 대상 / 전체 파라미터 | **79,378** / 79,378개 | **1,154** / 928,162개 |
| 선택한 가중치 | 기준 조건의 **6번째 epoch** (7번째에 조기 종료) | 최대 60 epoch 조건의 **55번째 epoch** |

</details>

<h2 align="center">같은 정상 사진을 두 모델이 모두 틀렸습니다</h2>

<p align="center">
  <a href="assets/readme/lens_original.png"><img src="assets/readme/lens_original.png" width="800" alt="LungLens 이미지 분석 화면. 정상 사진 test_00332를 두 모델이 모두 폐렴으로 분류한 결과와 Grad-CAM"></a>
</p>

위 사진의 정답은 정상입니다. 커스텀 CNN과 MobileNet은 폐렴 확률을 각각 **55.23%**, <strong>52.14%</strong>로 계산했습니다. 명암 대비를 25% 높이면 두 모델의 판정이 함께 바뀔까요?

<table>
  <thead>
    <tr><th width="50%" align="center">밝기·명암 대비 변경 전후</th><th width="50%" align="center">모델 성능과 CPU 처리 시간</th></tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><a href="assets/readme/lens_duo.png"><img src="assets/readme/lens_duo.png" width="100%" alt="test_00332 원본과 명암 대비를 25% 높인 영상의 예측 및 Grad-CAM 비교"></a></td>
      <td align="center"><a href="assets/readme/lens_stats.png"><img src="assets/readme/lens_stats.png" width="100%" alt="두 모델의 공식 시험 성능, 혼동행렬, 모델 크기와 CPU 처리 시간"></a></td>
    </tr>
  </tbody>
</table>

<details>
<summary><b>이미지 분석, 혼동행렬과 CPU 시간 읽기</b></summary>

**이미지 분석**에서 시험 사진을 고르고 밝기나 명암 대비를 바꾸면 원본과 변형 결과가 위아래로 표시됩니다. 같은 열에서 각 모델의 폐렴 예측 확률과 Grad-CAM이 어떻게 달라지는지 볼 수 있습니다.

**모델 성능 비교**에서는 공식 시험 결과와 혼동행렬을 확인하고, 개발 PC에서 따로 측정한 CPU 처리 시간과 가중치 용량을 비교할 수 있습니다.

</details>

<h2 align="center">기술 스택과 시스템 구조</h2>

<p align="center">
  <a href="docs/images/readme-stack.png"><img src="docs/images/readme-stack.png" width="100%" alt="PneumoniaMNIST 224픽셀 흑백 입력을 세 채널로 변환해 PyTorch의 두 모델로 분류하고 Streamlit에서 Grad-CAM 비교"></a>
</p>

<details>
<summary><b>영상 전처리와 두 CNN의 구조</b></summary>

224 × 224 흑백 X선을 세 채널로 복제하고 픽셀값을 255로 나눈 뒤 채널별로 정규화했습니다. 두 모델의 공통 입력과 Grad-CAM 계산은 [src/core.py](src/core.py)에서 확인할 수 있습니다.

<p align="center">
  <strong>커스텀 CNN · 네 블록의 데이터 흐름</strong><br>
  <a href="assets/readme/custom-cnn.png"><img src="assets/readme/custom-cnn.png" width="800" alt="224×224 입력부터 네 합성곱 블록과 전역 평균 풀링을 거쳐 분류하는 구조"></a>
</p>

<p align="center">
  <strong>MobileNetV3-Small · 고정한 층과 학습한 층</strong><br>
  <a href="assets/readme/mobilenet-v3-small.png"><img src="assets/readme/mobilenet-v3-small.png" width="800" alt="고정한 특징 추출기와 전역 평균 풀링 뒤에 연결한 576 → 2 선형층"></a>
</p>

두 모델 모두 교차 엔트로피 손실과 Adam을 사용했습니다. 서비스에서는 [저장 가중치](runs/)를 읽어 선택한 영상만 추론하고, 전체 시험 성능은 [저장 결과](web/results.json)를 표시합니다. [Streamlit 앱](app.py)에서 두 요청의 Grad-CAM 계산이 겹치지 않도록 공유 모델 접근에 잠금을 적용했습니다.

</details>

<h2 align="center">실험과 기술 선택</h2>

<p align="center">
  <a href="docs/images/readme-decisions.png"><img src="docs/images/readme-decisions.png" width="100%" alt="학습 순서를 고정해 조건을 비교하고 MobileNet 학습 연장, 커스텀 CNN Dropout 0.2 유지. 사용 환경별로 성능과 추론 비용 비교"></a>
</p>

<details>
<summary><b>난수가 학습 순서를 바꾼 원인과 학습률·학습량 비교</b></summary>

커스텀 CNN은 학습 손실이 줄어도 검증 손실이 크게 흔들렸습니다. 학습률을 낮춰도 변동이 남아 배치 정규화(BN)의 누적 통계 갱신 비율도 따로 바꿔 봤습니다. 반면 MobileNet은 30번째 epoch까지 검증 손실이 계속 줄어 학습을 더 이어갈 여지가 있었습니다.

조건별 결과를 비교하다가 **가중치 저장 전 확인 작업이 다음 학습에 쓰일 난수 상태를 바꾼다**는 점을 발견했습니다. 검증 기록을 경신할 때마다 확인용 사진을 꺼내려고 검증용 `DataLoader`의 반복자를 새로 만들었고, 이때 학습과 공유하던 난수를 소비했습니다. 같은 시드로 시작해도 확인 횟수가 달라지면 이후의 학습 순서와 Dropout까지 달라질 수 있었습니다.

학습 셔플·검증·특징 추출에 독립된 난수 생성기를 두고, 저장 전 확인에는 고정된 검증 사진을 사용했습니다. 검증과 저장 확인 전후의 난수 상태와 학습 순서를 기록하며 다섯 조건을 다시 학습했습니다. 수정 후 커스텀 CNN 세 조건의 공통 구간에서 학습 순서가 같았고, MobileNet 두 조건은 **첫 30 epoch의 모든 학습·검증 지표가 일치**했습니다.

검증 사진 524장에서 정상과 폐렴의 재현율을 같은 비중으로 반영하는 **균형 정확도**를 먼저 비교했습니다. 동점이면 폐렴 재현율이 높고, 그다음에는 검증 손실이 낮은 가중치를 선택했습니다.

| 한 번에 하나씩 바꾼 조건 | 검증 균형 정확도 | 최종 판단 |
|---|---:|---|
| 커스텀 CNN · 학습률 0.001 → 0.0003 | **93.32%** → 93.05% | 학습률 0.001 유지 |
| 커스텀 CNN · 학습률 0.001에서 BN momentum 0.1 → 0.01 | **93.32%** → 93.29% | 차이가 0.03%p로 작아 기준 조건 유지 |
| MobileNet · 최대 30 → 60 epoch | 95.37% → **96.36%** | 학습을 연장하고 55번째 epoch의 가중치 선택 |

</details>

<details>
<summary><b>배치 크기와 Dropout을 조정한 후 기존 설정을 유지한 이유</b></summary>

학습 배치 16, Dropout 0.2를 기준으로 한 번에 한 조건만 바꿨습니다. 검증 배치는 16으로 고정했습니다.

| 변경 항목 | 비교한 값 | 검증 균형 정확도 (같은 순서) |
|---|---|---|
| 학습 배치 크기 | **16** → 32 → 64 | **93.32%** → 91.40% → 89.39% |
| Dropout | 0.1 → 0.2 → **0.3** → 0.4 → 0.5 | 93.14% → 93.32% → **93.71%** → 92.61% → 92.09% |

배치를 키우면 초기 변동 폭은 줄었지만 검증 균형 정확도도 낮아졌습니다. 배치 16에서 Dropout을 0.2에서 0.3으로 높였을 때 검증 균형 정확도가 **0.39%p** 올라 0.3을 후속 평가 대상으로 골랐습니다.

**후속 탐색 평가**에서 0.3은 기존 0.2보다 폐렴을 9장 덜 놓쳤지만(28장 → 19장), 정상 오분류가 13장 늘었습니다(54장 → 67장). 전체 오분류가 4장 늘고 시험 균형 정확도도 84.87%에서 83.25%로 낮아져 **기존 Dropout 0.2를 유지했습니다.** 아래 공식 시험 결과는 기존 두 모델의 기록입니다.

</details>

<h2 align="center">학습곡선과 오분류 분석</h2>

<table>
<tr><th width="50%">커스텀 CNN · 학습률과 BN momentum</th><th width="50%">MobileNet · 최대 학습 횟수</th></tr>
<tr><td><a href="assets/readme/training-custom.png"><img src="assets/readme/training-custom.png" width="100%" alt="난수 처리 수정 후 커스텀 CNN 세 조건의 학습 손실, 검증 손실, 정확도 및 균형 정확도"></a></td><td><a href="assets/readme/training-mobilenet.png"><img src="assets/readme/training-mobilenet.png" width="100%" alt="수정 후 최대 30 epoch와 60 epoch 학습·검증 곡선과 선택한 가중치 위치"></a></td></tr>
</table>

검증에서 시험으로 넘어갈 때 두 모델 모두 정상 사진을 폐렴으로 분류하는 비율이 높아졌습니다. 함께 틀린 38장 중 **35장이 정상 사진**이어서 밝기와 명암 대비를 한 번에 하나씩 바꿔 봤습니다.

<details>
<summary><b>정상 사진 234장의 밝기·명암 대비 실험과 해석 조건</b></summary>

검증에서 공식 시험으로 넘어가자 균형 정확도가 커스텀 CNN은 **93.32% → 84.87%**, MobileNet은 <strong>96.36% → 87.18%</strong>로 떨어졌습니다.

| 모델 | 검증 정상 재현율 | 시험 정상 재현율 | 하락 폭 |
|---|---:|---:|---:|
| 커스텀 CNN | 93.33% | 76.92% | 16.41%p |
| MobileNetV3-Small | 95.56% | 75.64% | 19.92%p |

하락 폭은 표에 표시된 반올림 수치 간 차이입니다.

두 모델 모두 시험 데이터에서 정상 재현율이 크게 하락했습니다. 또한 두 모델이 함께 틀린 38장 중 35장이 정상 이미지였습니다. 이에 정상 사진을 폐렴으로 잘못 분류하는 원인을 중심으로 분석했습니다.

밝기는 정규화 이전 흑백 이미지의 픽셀 평균으로, 명암 대비는 이미지별 픽셀값의 모집단 표준편차로 측정했습니다. 픽셀값의 범위는 0~255입니다.

두 모델이 모두 맞힌 정상 사진 158장과 비교해 보니, 함께 틀린 35장은 평균 밝기가 더 높고(138.15 → 155.97) 명암 대비가 더 낮았습니다(49.99 → 40.12). 서로 다른 사진을 비교한 결과만으로는 어느 특성이 판정에 영향을 주었는지 구분하기 어려웠습니다.

**같은 정상 사진을 더 밝게 하거나 명암 대비를 낮추면, 두 모델 모두 폐렴으로 잘못 분류하는 횟수가 늘어날까요?**

### 정상 사진 234장에서 한 번에 한 조건씩 변경

원래 틀린 사진만 살펴보면 새로 생기는 오류를 놓칠 수 있어 시험 세트의 정상 사진 234장을 모두 포함했습니다. 두 집단에서 관찰한 차이를 바탕으로 변형 폭을 정했습니다.

- **밝기**는 두 집단의 평균 차이가 전체 픽셀 범위의 약 7%여서 각 원본의 픽셀값에 17.85를 더하거나 뺐습니다.
- **명암 대비**는 공통 오답 집단이 공통 정답 집단의 약 0.8배였습니다. 사진 한 장의 평균 밝기를 기준으로 각 픽셀과 평균의 차이를 0.8배 또는 그 역수인 1.25배로 조절했습니다.

| 입력 조건 | 커스텀 CNN 오분류 | MobileNet 오분류 |
|---|---:|---:|
| 원본 | 54장 | 57장 |
| 밝기 +7% | 64장 | 52장 |
| 밝기 −7% | 64장 | 63장 |
| **명암 대비 +25%** | **26장** | **48장** |
| 명암 대비 −20% | 92장 | 83장 |

**밝기 가설은 두 모델에 공통으로 적용되지 않았습니다.** 밝기를 높이자 커스텀 CNN은 10장을 더 틀렸고 MobileNet은 5장을 덜 틀렸습니다. 밝기를 낮췄을 때는 두 모델 모두 오분류가 늘었습니다.

**명암 대비 가설은 두 모델에서 같은 방향으로 나타났습니다.** 대비를 낮추자 오분류가 늘고, 높이자 줄었습니다. 대비를 25% 높였을 때 커스텀 CNN은 기존 오답 28장을 바로잡았고 새 오답은 없었습니다. MobileNet은 10장을 바로잡았지만 1장을 새로 틀렸습니다. 네 조건 모두에서 판정이 바뀐 사진 수와 평균 폐렴 확률의 변화 폭은 커스텀 CNN이 더 컸습니다.

> 정답을 확인한 뒤 **정상 사진만 대상으로 진행한 사후 실험**입니다. 이 결과만으로 명암 대비가 검증과 시험의 성능 차이를 일으켰다거나, 대비를 높이면 폐렴을 포함한 전체 분류 성능이 좋아진다고 결론 내릴 수 없습니다. 이미지 변형 과정에서 픽셀값을 0~255 범위로 제한했으므로 밝기와 명암 대비가 완전히 독립적으로 변경되지는 않았습니다.

</details>

<h2 align="center">명암 대비를 높인 뒤의 Grad-CAM</h2>

두 모델이 함께 틀린 정상 사진 35장의 명암 대비를 25% 높이자 17장에서 적어도 한 모델이 정상으로 판정을 바꿨습니다. 두 모델이 모두 정답을 맞힌 사진은 2장이었습니다. 아래 두 사례에서 위쪽은 원본, 아래쪽은 대비를 높인 결과입니다.

<table>
  <thead>
    <tr><th width="50%" align="center">test_00332 · 두 모델 모두 정상으로 변경</th><th width="50%" align="center">test_00195 · 두 모델 모두 폐렴 판정 유지</th></tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><a href="assets/readme/gradcam-test_00332.png"><img src="assets/readme/gradcam-test_00332.png" width="100%" alt="test_00332의 원본과 명암 대비 +25% 조건에서 두 모델이 폐렴 점수에 기여한 영역을 표시한 Grad-CAM"></a></td>
      <td align="center"><a href="assets/readme/gradcam-test_00195.png"><img src="assets/readme/gradcam-test_00195.png" width="100%" alt="test_00195의 원본과 명암 대비 +25% 조건에서 두 모델의 폐렴 점수에 대한 Grad-CAM"></a></td>
    </tr>
  </tbody>
</table>

| 정상 사진 · 원본 → 명암 대비 +25% | 커스텀 CNN 폐렴 확률 | MobileNet 폐렴 확률 |
|---|---:|---:|
| `test_00332` · 두 모델 모두 정답으로 회복 | 55.23% → **32.98%** | 52.14% → **25.39%** |
| `test_00195` · 두 모델 모두 오답 유지 | 70.55% → **51.93%** | 65.42% → **55.37%** |

첫 사진에서 커스텀 CNN은 중앙 아래의 세로 띠를, MobileNet은 왼쪽 중하단과 오른쪽 아래 모서리를 강조했습니다. 대비를 높인 뒤에도 이 위치들은 여전히 두드러졌지만 두 모델의 폐렴 확률은 모두 **판정 기준인 50% 아래**로 내려갔습니다.

두 번째 사진에서는 커스텀 CNN의 상단 가장자리와 MobileNet의 왼쪽 위에서 색이 옅어졌습니다. 두 모델 모두 폐렴 확률은 낮아졌지만 여전히 50%를 넘었습니다. 강조 영역의 변화만으로는 판정이 바뀔지 알기 어려웠습니다.

> Grad-CAM은 모델의 폐렴 점수에 기여한 영역을 시각화합니다. 강조된 위치를 실제 병변이나 의학적 오분류 원인으로 단정할 수 없습니다.

<h2 align="center">최종 판단과 한계</h2>

**폐렴을 놓치는 경우를 줄이려면 MobileNetV3-Small**을 먼저 검토합니다. 커스텀 CNN보다 폐렴을 23장 덜 놓쳤고, 정상 사진은 3장 더 잘못 분류했습니다. **저장 공간과 CPU 시간이 제한되면 커스텀 CNN**이 유리합니다. 가중치가 약 91.5% 작고 개발 PC에서 한 장당 전체 처리 시간은 5.696ms였습니다.

PneumoniaMNIST에서 비교한 실험 결과입니다. 의료기관에서 임상 성능을 검증하지 않았습니다.

<details>
<summary><b>사용 환경별 선택 기준과 남은 검증 과제</b></summary>

### MobileNetV3-Small · 폐렴 미검출을 줄이는 것이 우선일 때

종합병원의 흉부 X선 판독 보조나 건강검진센터의 이상 의심 영상 선별을 가정하면, 먼저 따질 것은 **검토 대상에서 빠지는 폐렴 사진 수**입니다. MobileNet의 공식 시험 정확도는 **90.06%**, 폐렴 재현율은 <strong>98.72%</strong>였습니다. 커스텀 CNN과 비교하면 폐렴 미검출이 **28장 → 5장**으로 줄었습니다.

다만 정상 사진 234장 중 **57장**도 폐렴으로 분류했습니다. 의심 영상을 먼저 검토하는 방식이라면 이 사진들을 추가로 확인할 여력이 있는지도 따져야 합니다. 촬영 품질에 편차가 있는 환경에서는 이번 실험의 밝기·명암 대비 변화에 상대적으로 덜 민감했던 MobileNet을 먼저 검토할 수 있습니다. 실제 촬영 조건에서 같은 결과가 나오는지는 별도로 확인해야 합니다.

### 커스텀 CNN · 저장 공간과 CPU 처리 시간이 제한될 때

저사양 PC나 이동식 검진 차량의 임베디드 장비에서 한 장씩 처리한다고 가정했습니다. 커스텀 CNN은 전체 파라미터가 **79,378개**이고, 추론용 가중치는 **0.327 MB**로 MobileNet보다 약 **91.5%** 작습니다. 개발 PC에서 CPU 평균 순수 추론은 **2.326 ms**, 전체 처리는 **5.696 ms**였습니다. 순수 추론만 비교하면 MobileNet보다 약 **5.7배** 빠릅니다.

반면 폐렴 390장 중 **28장**을 놓쳤고, 밝기와 명암 대비 변화에도 더 민감했습니다. 전산 인프라가 제한된 지역 보건시설이라도 먼저 미검출 허용 기준을 정해야 합니다. 그 기준을 충족하는 후보 중에서 실제 장비의 저장 공간과 응답 시간에 맞는 모델을 고릅니다.

### 종합 판단

| 사용 환경 | 우선 검토 모델 | 선택 이유 |
|---|---|---|
| 종합병원 · 흉부 X선 판독 보조 | **MobileNetV3-Small** | 시험 세트의 폐렴 사진 390장 중 5장을 놓쳐 커스텀 CNN보다 미검출이 23장 적었습니다. |
| 건강검진센터 · 이상 의심 영상 선별 | **MobileNetV3-Small** | 폐렴 재현율 98.72%와 함께 정상 오분류 57장에 따른 추가 검토 부담을 고려합니다. |
| 촬영 품질의 편차가 있는 환경 | **MobileNetV3-Small** | 네 가지 변형에서 판정이 바뀐 사진이 더 적었습니다. 실제 촬영 조건에서도 비교가 필요합니다. |
| 저사양 PC · 한 장씩 영상 분석 | **커스텀 CNN** | 요구 성능을 충족하면 CPU 전체 처리 시간 5.696 ms를 기준으로 목표 응답 시간을 검토합니다. |
| 이동식 검진 차량 · 임베디드 장비 | **커스텀 CNN** | 가중치가 0.327 MB여서 저장 공간을 아낄 수 있습니다. 실제 장비의 속도와 미검출률을 확인해야 합니다. |
| 지역 보건시설 · 전산 인프라 제약 | **미검출 기준에 따라 결정** | 미검출 감소가 우선이면 MobileNet을, 두 모델 모두 기준을 충족하고 장비 제약이 크면 커스텀 CNN을 검토합니다. |

> 위 활용 환경은 실험 결과를 바탕으로 가정한 적용 시나리오입니다. 실제 의료기관 및 해당 장비에서의 성능은 검증하지 않았으며, 임상 적용을 위해서는 별도의 검증이 필요합니다.

**향후 개선 방향**으로는 두 가지를 남겨 두었습니다. 폐렴 사진에서 명암 대비를 바꿨을 때 미검출이 늘어나는지, 외부 데이터에서도 두 모델의 성능 차이가 유지되는지 검증할 계획입니다.

</details>

<h2 align="center">자료와 실행 방법</h2>

[데이터 출처와 이용 조건](DATA_LICENSE.md) · [모델 구현](src/core.py) · [학습 설정과 가중치](runs/) · [시험 결과](web/results.json) · [서비스 코드](app.py)

[데이터 준비](src/prepare.py) · [모델 학습](src/experiment.py) · [튜닝](runs/custom_batch_dropout_v1/train_one.py) · [실험 비교](src/compare_runs.py) · [평가·Grad-CAM](src/finalize.py) · [실험 노트북](notebooks/LungLens_모델설계_학습_검증기록.ipynb) · [분석 스크립트](notebook_scripts/) · [학습 의존성](requirements-training.txt)

<details>
<summary><b>Python 환경과 Streamlit 실행</b></summary>

공개 저장소에는 앱이 사용하는 시험 사진, 모델별 가중치와 측정 결과가 포함돼 있습니다. [의존성 목록](requirements.txt)에 맞춰 저장소 루트에서 실행합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

화면은 [JavaScript](web/screen.js)와 [CSS](web/screen.css)를 이용해 Streamlit에 연결했습니다. 공개 앱에서는 제공된 시험 사진을 선택합니다. 학습·평가 코드와 실험 노트북은 별도로 보존했습니다. 전체 실험을 다시 실행하려면 원본 데이터와 당시의 중간 결과 파일이 필요합니다.

</details>
