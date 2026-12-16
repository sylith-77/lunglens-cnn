"""기존 예측과 원본 픽셀만으로 승인된 정상 성능 1차 분석을 추가한다."""
from pathlib import Path
from textwrap import dedent
import sys,copy,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.venv/notebook_tools'))
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
PATH=ROOT/'notebooks/LungLens_모델설계_학습_검증기록.ipynb'
original=nbformat.read(PATH,as_version=4)
cells=[]
def md(t): cells.append(nbformat.v4.new_markdown_cell(dedent(t).strip()))
def code(p,t):
    md('**코드의 목적:** '+p)
    cells.append(nbformat.v4.new_code_cell(dedent(t).strip()))

md('''
---
<a id="s18"></a>
## 18. 정상 재현율 하락의 1차 원인 분석 — 문제와 평가 조건

두 모델 모두 시험 균형 정확도가 낮아졌지만 폐렴 재현율 변화는 작거나 오히려 증가했다.
이번 질문은 **정상 이미지에서 늘어난 오분류를 평가 조건 차이나 밝기·명암 대비의 분포 차이로 얼마나 설명할 수 있는가**이다.
기존 1~17장과 출력을 보존하고, 아래 범위만 분석한다.

18. 평가 조건 차이 확인
19. 검증·시험 정상 이미지의 원본 픽셀 분포
20. 검증 기준 3구간과 구성비 보정
21. 시험 정상 이미지의 예측 확률
22. 공통 오답과 공통 정답 정상 이미지 특성
23. 근거와 한계의 종합

**가설:** 평가 경로 불일치, 밝기·대비 구간의 구성 변화, 같은 구간 안에서도 남는 성능 차이를 구분한다.
밝기·대비와 오답의 연관성은 살펴보지만 이를 바꾸어 추론하는 통제 실험은 하지 않는다.
저장된 검증 예측이 두 모델 모두 있으므로 추가 검증 추론도 없다. 시험은 기존 CSV만 사용한다.

### 필요한 코드만 비교한 결과

| 확인 항목 | 검증 | 시험 | 판단 |
|---|---|---|---|
| 입력·전처리 | 공식 uint8 224×224 흑백 → 3채널 복제 → /255 | 동일 `src/core.py:preprocess` | 크기·추가 자르기·증강 차이 없음 |
| 정규화 | ImageNet 평균 [.485,.456,.406], 표준편차 [.229,.224,.225] | 같은 함수·상수 | 차이 없음 |
| 가중치 | 선택 후 `best.pt` 재로딩, MobileNet 55 / 커스텀 6 epoch | 동일 후보 경로를 `load_model`로 재로딩 | 선택 조건 차이 없음 |
| 평가 모드 | `iterate`의 `train(False)`와 기울기 비활성화, 특징 추출 때도 eval | `eval()` 및 `inference_mode()` | BN 통계 고정·Dropout 비활성화는 동일 |
| 클래스·판정 | 0 정상 / 1 폐렴, softmax의 1번 확률 ≥0.5 | 동일 | 클래스 뒤바뀜·임계값 차이 발견 없음 |
| 실행 경로 | 커스텀 이미지 batch16, MobileNet 고정 특징 캐시 batch256(원래 특징 추출 batch16) | 전체 모델 이미지 batch1 | 경로·배치 차이는 존재 |

근거: `src/core.py`의 `preprocess`, `collate`, `MobileNet`, `load_model`, `metrics`;
`src/experiment.py`의 `feature_cache`, `iterate`, 최종 검증 예측 저장 부분;
12장의 `최종시험_승인후_1회`, 후보 설정과 `artifacts/features/val.json`.
MobileNet의 캐시 특징은 고정 사전학습 특징 추출부에서 만들어졌고 학습한 선형층은 선택 가중치를 사용한다.
평가 모드에서는 BN이 현재 배치 통계를 쓰지 않으므로 배치 크기 차이가 BN 동작 변경을 뜻하지 않는다.
FP32 연산 순서·캐시 경로의 미세한 수치 차이 가능성까지 배제하는 새 비교는 하지 않았다.
기존 재로딩 확인은 두 이미지의 캐시↔전체 모델 예측 일치를 확인한 기록이며 전체 데이터의 완전한 동등성 증명으로 확대하지 않는다.
**확인 범위에서 전처리나 분류 규칙의 불일치 오류는 발견하지 않았다.** 모델·평가 코드는 수정하지 않았다.
''')

code('선택된 후보의 기존 검증 예측과 시험 CSV를 이미지 ID로 연결하고, 정규화 전 uint8 픽셀에서 밝기·대비를 계산한다. 모델은 가져오거나 실행하지 않는다.',r'''
import os
후보원인 = 기록('artifacts/rng_correction_v1/candidates.json')['models']
원인시험 = pd.read_csv(ROOT / 'artifacts/final_test/predictions.csv')
원인검증 = {k: pd.read_csv(ROOT / v['run'] / 'validation_predictions.csv') for k,v in 후보원인.items()}
원본파일 = Path(os.environ.get('LUNGLENS_DATA', str(ROOT.parent/'LungLens-data'))) / 'pneumoniamnist_224.npz'
원인특성 = {}
원인픽셀 = {}
for split,title in [('val','검증'),('test','시험')]:
    # 승인된 두 분할의 원본 이미지·라벨만 읽는다. 모델 입력 정규화는 적용하지 않는다.
    with zipfile.ZipFile(원본파일) as archive:
        with archive.open(split+'_images.npy') as member:
            images=np.lib.format.read_array(member,allow_pickle=False)
        with archive.open(split+'_labels.npy') as member:
            labels=np.lib.format.read_array(member,allow_pickle=False).reshape(-1)
    indices=np.flatnonzero(labels==0)
    pixels=images[indices]
    원인픽셀[title]=pixels
    # 밝기=이미지 안의 픽셀 평균, 대비=동일 픽셀의 모집단 표준편차(ddof=0).
    # 각 이미지의 통계가 한 행이며 픽셀을 독립 이미지 표본으로 취급하지 않는다.
    frame=pd.DataFrame({'ID':[f'{split}_{i:05d}' for i in indices],
                        '밝기':pixels.mean(axis=(1,2)), '대비':pixels.std(axis=(1,2),ddof=0)})
    if split=='val':
        for kind in ['custom','mobilenet']:
            pred=원인검증[kind][['id','prediction']].rename(columns={'id':'ID','prediction':kind})
            frame=frame.merge(pred,on='ID',how='left')
    else:
        pred=원인시험[['이미지 식별자','커스텀 CNN 예측','MobileNet 예측']].rename(
            columns={'이미지 식별자':'ID','커스텀 CNN 예측':'custom','MobileNet 예측':'mobilenet'})
        frame=frame.merge(pred,on='ID',how='left')
    원인특성[title]=frame
원인모델명={'custom':'커스텀 CNN','mobilenet':'MobileNet'}
기본재현=[]
for title,frame in 원인특성.items():
    for kind in ['custom','mobilenet']:
        기본재현.append({'분할':title,'모델':원인모델명[kind],'정상(장)':len(frame),
                        '정상 정답(장)':int(frame[kind].eq(0).sum()),'정상 재현율(%)':frame[kind].eq(0).mean()*100})
표(pd.DataFrame(기본재현).round(3),'문제의 크기 — 기존 예측으로 계산한 정상 재현율')
print('추가 모델 추론: 없음. 기존 검증 예측 2개 및 시험 predictions.csv 재사용.')
''')

md('''
<a id="s19"></a>
## 19. 정상 이미지의 원본 밝기·대비·픽셀 분포

전처리 전 0~255 픽셀값을 사용한다. 밝기는 이미지별 평균, 명암 대비는 이미지별 픽셀 표준편차다.
공간적 위치와 병변 정보가 없는 전역 요약값이다. 분포 차이가 있어도 원인으로 바로 확정할 수 없다.
픽셀 분포는 정상 이미지 전체의 각 픽셀값 빈도를 전체 픽셀 수로 나눈다. 모든 이미지 크기가 같아 이미지마다 기여도가 같다.
''')
code('두 분할의 이미지별 요약 통계와 분포, 전체 픽셀값 분포를 같은 축에서 비교한다.',r'''
분포요약=[]
for title,frame in 원인특성.items():
    for feature in ['밝기','대비']:
        values=frame[feature]
        분포요약.append({'분할':title,'특성':feature,'이미지(장)':len(values),'평균':values.mean(),
                         '중앙값':values.median(),'25백분위':values.quantile(.25),'75백분위':values.quantile(.75)})
표(pd.DataFrame(분포요약).round(3),'정상 이미지별 전역 특성 — 단위: 원본 픽셀값')
fig,axes=plt.subplots(1,2,figsize=(12,4))
for ax,feature in zip(axes,['밝기','대비']):
    edges=np.linspace(min(f[feature].min() for f in 원인특성.values()),max(f[feature].max() for f in 원인특성.values()),21)
    for title,color in [('검증','#60758D'),('시험','#C27632')]:
        values=원인특성[title][feature]
        ax.hist(values,bins=edges,weights=np.ones(len(values))/len(values)*100,histtype='step',linewidth=2,label=title,color=color)
    ax.set(title='정상 이미지별 '+feature,xlabel=feature+'(픽셀값)',ylabel='해당 구간 이미지 비율(%)')
    ax.legend();ax.grid(alpha=.18)
그림(fig,'검증과 시험은 같은 구간과 축으로 표시했다. 이미지 수가 달라 빈도 대신 분할 안의 비율로 비교한다. 밝기·대비는 서로 다른 특성이므로 각각 읽는다.')
fig,ax=plt.subplots(figsize=(10,3.8))
픽셀분포={}
for title,color in [('검증','#60758D'),('시험','#C27632')]:
    h=np.bincount(원인픽셀[title].reshape(-1),minlength=256)
    p=h/h.sum()*100
    픽셀분포[title]=p.tolist()
    ax.plot(np.arange(256),p,label=title,color=color,linewidth=1.6)
ax.set(title='정상 이미지의 정규화 전 픽셀값 분포',xlabel='원본 픽셀값(0~255)',ylabel='전체 픽셀 중 비율(%)',xlim=(0,255))
ax.legend();ax.grid(alpha=.18)
그림(fig,'전체 픽셀의 밝기 빈도이며 해부학적 위치나 공간 패턴을 표현하지 않는다. 픽셀을 독립 표본으로 간주한 유의성 검정은 하지 않는다.')
''')

md('''
<a id="s20"></a>
## 20. 검증 기준 3구간과 구성비 보정

밝기와 대비 각각 **검증 정상 이미지의 1/3·2/3 분위수**를 경계로 낮음·중간·높음 구간을 정한다.
경계값은 검증에서만 정하고 시험에는 그대로 적용한다. 낮음은 첫 경계 이하, 중간은 첫 경계 초과~둘째 경계 이하,
높음은 둘째 경계 초과이며 시험의 검증 범위 밖 값도 끝 구간에 포함한다.

구간 k의 검증 구성비를 wᵥₖ, 시험 정상 재현율을 rₜₖ라 하면 **구성비 보정 시험 재현율 = Σ wᵥₖ rₜₖ**이다.
밝기와 대비는 **각각 별도로** 보정한다. 두 효과를 합치거나 공동 보정으로 해석하지 않는다.
이는 시험의 구간별 성능을 고정하고 구성비만 검증과 같게 둔 산술적 표준화다.
실제 관측 성능과 다르며, 이미지 보정이나 재추론의 결과가 아니다. 시험 표본이 없는 구간은 보정 불가로 표시한다.
''')
code('검증 삼분위 경계로 각 분할을 나누고 구간 구성비·정상 재현율 및 합의된 가중 평균을 계산한다.',r'''
구간결과=[];보정결과=[];경계결과=[]
for feature in ['밝기','대비']:
    q=원인특성['검증'][feature].quantile([1/3,2/3]).to_numpy()
    경계결과.append({'특성':feature,'첫 경계(픽셀값)':q[0],'둘째 경계(픽셀값)':q[1]})
    pieces={}
    for title,frame in 원인특성.items():
        tmp=frame.copy()
        tmp['구간']=pd.cut(tmp[feature],[-np.inf,*q,np.inf],labels=['낮음','중간','높음'],right=True)
        pieces[title]=tmp
    for segment in ['낮음','중간','높음']:
        row={'특성':feature,'구간':segment}
        for title,tmp in pieces.items():
            part=tmp[tmp['구간']==segment]
            row[title+' 정상(장)']=len(part);row[title+' 구성비(%)']=len(part)/len(tmp)*100
            for kind in ['custom','mobilenet']:
                row[title+' '+원인모델명[kind]+' 재현율(%)']=part[kind].eq(0).mean()*100 if len(part) else np.nan
        구간결과.append(row)
    # 검증 구성비는 전체 검증 정상 수를 분모로 사용한다.
    for kind in ['custom','mobilenet']:
        weights=[];rates=[]
        for segment in ['낮음','중간','높음']:
            v=pieces['검증'];t=pieces['시험']
            weights.append(v['구간'].eq(segment).mean())
            part=t[t['구간']==segment]
            rates.append(part[kind].eq(0).mean() if len(part) else np.nan)
        adjusted=float(np.dot(weights,rates))
        rv=원인특성['검증'][kind].eq(0).mean();rt=원인특성['시험'][kind].eq(0).mean()
        gap=rv-rt
        보정결과.append({'특성':feature,'모델':원인모델명[kind],
                         '검증 실측(%)':rv*100,'시험 실측(%)':rt*100,'구성비 보정 시험(%)':adjusted*100,
                         '실측 격차(%p)':gap*100,'보정 후 격차(%p)':(rv-adjusted)*100,
                         '격차 감소(%p)':(adjusted-rt)*100,
                         '실측 격차 대비 감소(%)':(adjusted-rt)/gap*100 if gap else np.nan})
표(pd.DataFrame(경계결과).round(4),'검증에서 고정한 구간 경계')
구간표=pd.DataFrame(구간결과);보정표=pd.DataFrame(보정결과)
for feature in ['밝기','대비']:
    part=구간표[구간표['특성']==feature]
    표(part.round(3),feature+'별 구성비와 정상 재현율 — 모두 기존 예측의 실측')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    x=np.arange(3)
    for offset,title,color in [(-.18,'검증','#60758D'),(.18,'시험','#C27632')]:
        axes[0].bar(x+offset,part[title+' 구성비(%)'],width=.35,label=title,color=color)
    for kind,key in [('custom','C기준'),('mobilenet','M60')]:
        for title,style in [('검증','--'),('시험','-')]:
            axes[1].plot(x,part[title+' '+원인모델명[kind]+' 재현율(%)'],style,marker='o',color=색[key],label=원인모델명[kind]+' '+title)
    for ax in axes:
        ax.set(xticks=x,xticklabels=part['구간'],xlabel=feature+' 구간');ax.legend(fontsize=9);ax.grid(axis='y',alpha=.18)
    axes[0].set(title=feature+' 구간 구성비',ylabel='분할 안 정상 이미지 비율(%)',ylim=(0,100))
    axes[1].set(title=feature+' 구간별 정상 재현율',ylabel='정상 재현율(%)',ylim=(0,105))
    그림(fig,'왼쪽은 구간 구성, 오른쪽은 같은 구간 안의 성능이다. 시험에 낮은 성능 구간이 늘었는지와 같은 구간에서도 검증보다 낮은지를 구분한다.')
표(보정표.round(3),'실측과 구성비 보정의 구분 — 격차 = 검증−시험, 격차 감소 양수는 줄어듦')
display(Markdown('**해석 기준:** 격차 감소는 구간 구성비만 바꾼 산술 결과다. 감소 비율을 밝기·대비의 인과적 기여율로 해석하지 않는다. '
                 '음수이면 해당 보정으로 격차가 오히려 커진다. 넓은 구간 안의 다른 차이도 남으므로 보정 후 격차의 원인을 이 분석만으로 특정할 수 없다.'))
''')

md('''
<a id="s21"></a>
## 21. 시험 정상 이미지의 폐렴 예측 확률

기존 시험 CSV의 실제 정상 행만 사용한다. 전체 정상·정상 정답·정상 오분류를 나누어 같은 확률 축에 표시한다.
점선은 기존 **0.5 분류 경계**다. 분포의 모양과 오답의 높은 점수를 확인하며 임계값을 탐색·변경하지 않는다.
''')
code('정상 정답과 오분류의 확률 요약과 히스토그램을 저장 예측에서 계산한다.',r'''
정상확률=원인시험[원인시험['실제 정답']==0]
확률요약=[]
fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True)
for row,(kind,prefix,key) in enumerate([('custom','커스텀 CNN','C기준'),('mobilenet','MobileNet','M60')]):
    for col,(title,mask) in enumerate([('전체 정상',np.ones(len(정상확률),dtype=bool)),
                                      ('정상 정답',정상확률[prefix+' 예측'].eq(0)),
                                      ('정상 오분류',정상확률[prefix+' 예측'].eq(1))]):
        values=정상확률.loc[mask,prefix+' 폐렴 확률']
        확률요약.append({'모델':prefix,'그룹':title,'이미지(장)':len(values),'평균 확률':values.mean(),
                         '중앙값':values.median(),'25백분위':values.quantile(.25),'75백분위':values.quantile(.75),'최대 확률':values.max()})
        ax=axes[row,col]
        ax.hist(values,bins=np.linspace(0,1,21),weights=np.ones(len(values))/len(values)*100,color=색[key],alpha=.85)
        ax.axvline(.5,color='#B33D3D',linestyle='--',label='분류 경계 0.5')
        ax.set(title=prefix+' · '+title+f' {len(values)}장',xlabel='폐렴 예측 확률',ylabel='그룹 내 이미지 비율(%)',xlim=(0,1),ylim=(0,100))
        ax.legend(fontsize=8);ax.grid(axis='y',alpha=.18)
표(pd.DataFrame(확률요약).round(4),'실제 정상 이미지의 폐렴 예측 확률 — 단위 0~1')
그림(fig,'각 패널의 비율 분모는 해당 그룹의 이미지 수다. 오분류는 정의상 0.5 이상에 있으며, 오른쪽 끝까지 분포하는지는 높은 점수의 오답 여부를 보여준다. softmax 확률의 보정 정확도는 이번 분석 대상이 아니다.')
''')

md('''
<a id="s22"></a>
## 22. 공통 오답과 공통 정답 정상 이미지의 특성

D-1·D-2와 기존 15장의 대표 이미지를 그대로 참고한다. 이미지를 새로 선정하거나 새 대표 그림을 만들지 않는다.
시험 정상 가운데 두 모델 모두 정답인 그룹과 둘 다 오답인 D-1을 밝기·대비로 비교한다.
''')
code('공통 오답 내 비율·각 모델 정상 오류 중 공통 비율과, 두 정상 그룹의 밝기·대비를 계산한다.',r'''
all_c=원인시험['커스텀 CNN 예측'];all_m=원인시험['MobileNet 예측'];truth=원인시험['실제 정답']
d1=(truth==0)&(all_c==1)&(all_m==1);d2=(truth==1)&(all_c==0)&(all_m==0)
공통오답총=int(d1.sum()+d2.sum())
공통비율=[{'그룹':g,'이미지(장)':int(mask.sum()),'공통 오답 내(%)':mask.sum()/공통오답총*100}
          for g,mask in [('D-1',d1),('D-2',d2)]]
표(pd.DataFrame(공통비율).round(3),'공통 오류의 실제 클래스 구성')
공통정상오류=[]
for prefix in ['커스텀 CNN','MobileNet']:
    count=int(((truth==0)&원인시험[prefix+' 예측'].eq(1)).sum())
    공통정상오류.append({'모델':prefix,'전체 정상 오류(장)':count,'공통 정상 오류 D-1(장)':int(d1.sum()),
                          '모델 정상 오류 중 공통(%)':d1.sum()/count*100})
표(pd.DataFrame(공통정상오류).round(3),'각 모델 정상 오분류 가운데 공통 이미지의 비율')
t=원인특성['시험']
공통특성그룹={'둘 다 정답 정상':t[(t['custom']==0)&(t['mobilenet']==0)],
               '둘 다 오답 정상(D-1)':t[(t['custom']==1)&(t['mobilenet']==1)]}
공통특성요약=[]
for group,part in 공통특성그룹.items():
    for feature in ['밝기','대비']:
        v=part[feature]
        공통특성요약.append({'그룹':group,'특성':feature,'이미지(장)':len(v),'평균':v.mean(),'중앙값':v.median(),
                             '25백분위':v.quantile(.25),'75백분위':v.quantile(.75)})
표(pd.DataFrame(공통특성요약).round(3),'시험 정상의 공통 정답 vs 공통 오답 — 원본 픽셀 단위')
fig,axes=plt.subplots(1,2,figsize=(12,4))
for ax,feature in zip(axes,['밝기','대비']):
    ax.boxplot([p[feature] for p in 공통특성그룹.values()],tick_labels=list(공통특성그룹),showmeans=True)
    ax.set(title='정상 공통 정답·오답의 '+feature,ylabel=feature+'(픽셀값)');ax.grid(axis='y',alpha=.18)
그림(fig,'상자는 25~75백분위, 가운데 선은 중앙값, 삼각형은 평균이다. 그룹 간 값의 차이와 겹침을 함께 읽는다. 관찰적 비교이며 이 특성을 바꾸면 예측이 바뀐다는 증거가 아니다.')
''')

md('''
<a id="s23"></a>
## 23. 1차 원인 분석 종합

아래 해석은 이번에 실제 계산한 분포·구간 성능·구성비 보정과 저장 예측을 근거로 작성한다.
평가 경로를 수정하거나 밝기·대비를 조절하여 추론하는 작업은 하지 않았다.
''')

def main():
    setup=copy.deepcopy(next(c for c in original.cells if c.cell_type=='code'))
    transfer=nbformat.v4.new_code_cell("print(json.dumps({'분포':분포요약,'구간':구간결과,'보정':보정결과,'확률':확률요약,'공통특성':공통특성요약,'공통비율':공통비율,'정상오류공통':공통정상오류},ensure_ascii=False))")
    work=nbformat.v4.new_notebook(cells=[setup]+cells+[transfer])
    manager=KernelManager(kernel_name='python3',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(ROOT/'.venv/notebook_kernels')]))
    client=NotebookClient(work,km=manager,timeout=180,allow_errors=False,resources={'metadata':{'path':str(ROOT)}},record_timing=True)
    try: client.execute()
    finally:
        if manager.has_kernel: manager.shutdown_kernel(now=True)
    raw=''.join(o.get('text','') for o in work.cells[-1].outputs if o.output_type=='stream')
    result=json.loads(raw)
    original.cells.extend(work.cells[1:-1])
    original.metadata['lunglens_normal_analysis_v1']=result
    nbformat.write(original,PATH)
    print(raw)
    print('추가 셀:',len(cells),'기존 셀:',len(original.cells)-len(cells))
if __name__=='__main__':main()
