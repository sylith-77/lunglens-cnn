from ll_control_base import *
import ast
assert 'lunglens_gradcam_v1' not in book.metadata
def source(marker):
    return next(c.source for c in book.cells if c.cell_type=='code' and marker in c.source)
def isolate(marker,name):
    s=source(marker)
    return ast.get_source_segment(s,next(a for a in ast.parse(s).body if isinstance(a,ast.FunctionDef) and a.name==name))
prefix=source("설명경로 = ROOT")+'\n'+isolate('def 독립변형','독립변형')
md('''
<a id="s31"></a>
## 31. 고정한 네 사례에만 Grad-CAM 적용

기존 [모델과 Grad-CAM 구현](../src/core.py)의 `load_model`, `gradcam`을 호출한다. 24장의 `독립변형`으로 각 원본의 평균을 중심으로 대비를 1.25배 늘린 뒤 픽셀을 0~255로 제한한다. 실수형을 유지하며 정규화는 기존 함수 안에서 수행한다.

특징 추출기가 동결된 MobileNet도 입력 텐서에 기울기를 허용하면 역전파 경로를 만들 수 있다. `gradcam`은 평가 모드에서 마지막 특징맵을 후크로 보관한 뒤 폐렴 로짓 하나만 역전파한다. 이어 채널별 기울기 평균과 특징맵을 곱해 합산하고, 음수를 제거한 뒤 224×224로 확대한다. 계산 후 후크와 기울기를 정리한다. 옵티마이저나 가중치 갱신은 없다.

원본 4장과 각 사진의 대비 증가 입력에 두 모델을 적용한다. **4장 × 2조건 × 2모델 = 16개**다. 그림에 쓰는 정규화 지도는 0~255의 256단계로 저장한다. 저장용 양자화는 Grad-CAM 계산이 끝난 뒤에만 적용한다.
''')
code('30장에서 고정한 사진의 두 입력을 준비하고 16개 지도를 계산한다. 완성본은 노트북 안에 저장된 지도를 읽어 다시 추론하지 않는다.',r'''
import sys
import zlib
import base64
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from src.core import DATA_FILE, load_model, gradcam

지도후보 = 기록('artifacts/rng_correction_v1/candidates.json')['models']
지도종류 = {'custom':'커스텀 CNN', 'mobilenet':'MobileNet'}
지도ID = [r['선정 ID'] for r in 사례목록]
# 원본 이미지 번호는 시험 CSV의 ID 끝부분에 기록돼 있다.
with np.load(DATA_FILE, allow_pickle=False) as 묶음:
    선정영상 = 묶음['test_images'][[int(i.split('_')[-1]) for i in 지도ID]]
지도입력 = {i:{'원본':x, '대비 +25%':독립변형(x,'C')} for i,x in zip(지도ID,선정영상)}

def 지도만들기():
    # 전체 네트워크를 기존 두 체크포인트에서 복원한다. 특징 캐시는 위치 정보를 잃으므로 쓰지 않는다.
    모델사전 = {k:load_model(ROOT/지도후보[k]['run'])[0].cpu().float().eval() for k in 지도종류}
    결과 = {}
    for 식별자 in 지도ID:
        결과[식별자] = {}
        for 조건, 영상 in 지도입력[식별자].items():
            결과[식별자][조건] = {}
            for 종류, 모델 in 모델사전.items():
                # target=1은 폐렴 로짓이다. 정상으로 예측해도 목표를 바꾸지 않는다.
                열지도, 정보 = gradcam(모델, 영상, target=1)
                # 원본 입력이나 가중치는 건드리지 않고 표시용 지도만 압축한다.
                바이트 = np.rint(열지도*255).astype(np.uint8).tobytes()
                결과[식별자][조건][종류] = {
                    '지도':base64.b64encode(zlib.compress(바이트)).decode('ascii'),
                    '특징맵':정보['feature_shape'], '목표':정보['target_class']}
    return 결과

저장지도 = 설명기록.get('lunglens_gradcam_v1')
if 저장지도 is None:
    저장지도 = 지도만들기()

def 지도읽기(식별자, 조건, 종류):
    # 복호화한 지도는 중첩용 상대값으로 복원한다. 같은 입력을 다시 순전파하지 않는다.
    자료 = 저장지도[식별자][조건][종류]['지도']
    배열 = np.frombuffer(zlib.decompress(base64.b64decode(자료)),dtype=np.uint8)
    return 배열.reshape(224,224).astype(float)/255

for 종류, 표시명 in 지도종류.items():
    모양 = 저장지도[지도ID[0]]['원본'][종류]['특징맵']
    print(표시명, '· 선택 epoch',지도후보[종류]['epoch'], '· 특징맵(채널, 높이, 너비)',모양)
print('폐렴 로짓 기준 Grad-CAM',sum(len(조건별) for 사례 in 저장지도.values() for 조건별 in 사례.values()),'개')
''')
md('''
**출력 읽기**  채널 수는 반응 종류의 수이고 높이와 너비는 위치를 구별하는 원래 격자의 크기다. 224×224로 확대해도 원래 격자보다 정밀한 위치 정보가 생기지 않는다.
''')
payload=execute(extra=prefix,end="print(json.dumps(저장지도,ensure_ascii=False))")
book.metadata['lunglens_gradcam_v1']=payload
save()
print([list(payload[x]) for x in payload])
print(book.cells[-2].outputs[0].text)

