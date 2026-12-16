from ll_control_base import *
import ast,base64
assert len(book.cells)==161 and 'lunglens_gradcam_v1' in book.metadata
def source(marker):
    return next(c.source for c in book.cells if c.cell_type=='code' and marker in c.source)
s=source('def 독립변형')
transform=ast.get_source_segment(s,next(v for v in ast.parse(s).body if isinstance(v,ast.FunctionDef) and v.name=='독립변형'))
s=source('def 지도만들기')
prefix=source('설명경로 = ROOT')+'\n'+transform+'\n'+s[:s.index('def 지도만들기')]+"\n저장지도 = 설명기록['lunglens_gradcam_v1']\n"+s[s.index('def 지도읽기'):s.index('for 종류, 표시명 in 지도종류.items()')]
md('''
<a id="s32"></a>
## 32. 네 사례의 원본과 대비 증가 비교

각 사례에서 첫 행은 원본, 둘째 행은 대비 +25%다. 왼쪽은 실제 입력, 가운데는 커스텀 CNN, 오른쪽은 MobileNet의 폐렴 Grad-CAM이다. 그림의 왼쪽·오른쪽은 **화면 기준**이다. 병변 위치나 환자의 해부학적 좌우를 뜻하지 않는다.

기존 [중첩 함수](../src/finalize.py)의 색상과 투명도 계산만 사용한다. 지도 값이 클수록 색이 더 선명하게 보인다. 아래에 적은 확률은 14장과 26장의 저장 예측이다. 영상 자체도 대비가 달라졌으므로 배경 명암과 색 영역의 변화를 구별해서 읽는다.
''')
code('각 사례의 두 입력에 해당 지도를 겹쳐 표시한다. 점수와 판정은 기존 CSV와 조건 C 기록에서 읽는다.',r'''
import matplotlib as mpl
from src.finalize import overlay

def 사례그림(순서):
    사례 = 사례목록[순서]
    사진 = 사례['선정 ID']
    fig, axes = plt.subplots(2,3,figsize=(11.2,8.6))
    fig.subplots_adjust(left=.07,right=.98,bottom=.105,top=.855,wspace=.08,hspace=.30)
    fig.suptitle(f"{순서+1:02d}   {사례['대비 증가 후 유형']}    |    {사진}    ·    실제 정상",
                 fontsize=17,weight='bold',y=.985,color='#20384C')
    for 행번호, 조건 in enumerate(['원본','대비 +25%']):
        영상 = 지도입력[사진][조건]
        axes[행번호,0].imshow(영상,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
        axes[행번호,0].set_title('입력 이미지',fontsize=13,pad=9)
        axes[행번호,0].set_ylabel(조건,fontsize=14,weight='bold',labelpad=12)
        for 열번호,(종류,모델명) in enumerate(지도종류.items(),start=1):
            if 조건=='원본':
                확률 = 원판정.loc[사진,모델명+' 폐렴 확률']
                판정 = 원판정.loc[사진,모델명+' 예측']
            else:
                확률 = 대비판정.loc[사진,종류]
                판정 = 대비판정.loc[사진,종류+'_판정']
            결과명 = ['정상','폐렴'][int(판정)]
            # 원본 지도는 원본에, 조건 C 지도는 변형 영상에만 겹친다.
            지도 = 지도읽기(사진,조건,종류)
            ax = axes[행번호,열번호]
            ax.imshow(overlay(영상,지도))
            ax.set_title(f'{모델명}  ·  예측 {결과명}\n폐렴 확률 {확률:.2%}',fontsize=12,
                         color=색['C기준' if 종류=='custom' else 'M60'],pad=7)
        for ax in axes[행번호]:
            ax.set_xticks([])
            ax.set_yticks([])
            for 테두리 in ax.spines.values():
                테두리.set_visible(False)
    # 색띠는 입력 배경과 혼합하기 전인 상대 지도 값의 범례다.
    범례축 = fig.add_axes([.26,.061,.50,.014])
    범례 = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0,1),cmap='jet'),
                     cax=범례축,orientation='horizontal',ticks=[0,.5,1])
    범례.ax.set_xticklabels(['0  낮음','지도별 상대 기여도','1  높음'])
    display(fig)
    plt.close(fig)
''')
for i,case in enumerate(book.metadata['lunglens_cam_cases']):
    md(f"### {i+1}. {case['대비 증가 후 유형']} · {case['선정 ID']}\n\n동일한 사진에서 위아래 각 열의 표시 영역과 폐렴 확률을 비교한다.")
    cells.append(nb.v4.new_code_cell(f'사례그림({i})'))
execute(extra=prefix)
save()
for i,c in enumerate(book.cells[-8::2]):
    outputs=book.cells[-7+i*2].outputs
    print(i,[(o.output_type,list(o.get('data',{})),o.get('text','')[:100]) for o in outputs])
    for o in outputs:
        if 'image/png' in o.get('data',{}):
            (root/f'.venv/notebook_previews/ll_cam_{i}.png').write_bytes(base64.b64decode(o.data['image/png']))

