export default function ({parentElement, data, setStateValue}) {
  const mount = parentElement.querySelector('#lens');
  const {ids, selected, rows, models} = data;
  const options = {original:'원본', A:'밝기 +7%', B:'밝기 -7%', C:'명암 대비 +25%', D:'명암 대비 -20%'};
  const names = ['정상','폐렴'];
  const paths = {
    lungs:'<path d="M28 4v15m8-15v15M32 19v6m0 0-7 6m7-6 7 6"/><path d="M24 22C23 13 18 13 13 20 8 27 2 42 3 50c1 8 9 9 16 6 8-3 8-10 8-22m13-12c1-9 6-9 11-2 5 7 11 22 10 30-1 8-9 9-16 6-8-3-8-10-8-22"/>',
    image:'<rect x="2" y="3" width="20" height="18" rx="2.5"/><circle cx="16.5" cy="8.5" r="1.5"/><path d="m2 16 6-6 7 7m-2-2 3-3 6 6"/>',
    bars:'<rect x="2" y="13" width="4" height="9" rx=".7"/><rect x="10" y="7" width="4" height="15" rx=".7"/><rect x="18" y="2" width="4" height="20" rx=".7"/>',
    chip:'<rect x="5" y="5" width="14" height="14" rx="2.4"/><path d="M8 2v3m4-3v3m4-3v3M8 19v3m4-3v3m4-3v3M2 8h3m-3 4h3m-3 4h3m14-8h3m-3 4h3m-3 4h3"/>',
    grid:'<rect x="2" y="2" width="8" height="8" rx="2"/><rect x="14" y="2" width="8" height="8" rx="2"/><rect x="2" y="14" width="8" height="8" rx="2"/><rect x="14" y="14" width="8" height="8" rx="2"/>',
    layers:'<path d="m12 2-11 5 11 5 11-5-11-5ZM1 12l11 5 11-5M1 17l11 5 11-5"/>',
    laptop:'<rect x="3" y="4" width="18" height="13" rx="1.5"/><path d="M3 17 1 20q0 1 2 1h18q2 0 2-1l-2-3"/>',
    server:'<rect x="2" y="3" width="20" height="8" rx="2"/><rect x="2" y="13" width="20" height="8" rx="2"/><path d="M6 7h.2m3 0h.2M6 17h.2m3 0h.2"/>',
    info:'<circle cx="12" cy="12" r="10"/><path d="M12 11v6m0-10v.4"/>',
    down:'<path d="m6 9 6 6 6-6"/>',
    yes:'<path d="m5 12 5 5 9-10"/>',no:'<path d="m6 6 12 12M6 18 18 6"/>'
  };
  const icon = k => `<svg aria-hidden="true" viewBox="0 0 ${k==='lungs'?'64 64':'24 24'}" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="${k==='lungs'?3.3:1.9}">${paths[k]}</svg>`;
  function output(row,model,compact=false){
    if(!model) return `<div class="scores truth"><div><span>실제 정답</span><b>${names[row.truth]}</b></div></div>`;
    const item=row[model.key], ok=item.prediction===row.truth;
    return `<div class="scores"><div>${compact?'':'<span>예측 결과</span>'}<b class="${ok?'yes':'no'}"><i aria-label="${ok?'정답':'오답'}">${icon(ok?'yes':'no')}</i>${names[item.prediction]}</b></div><div><span>폐렴 확률</span><b>${(100*item.prob).toFixed(2)}%</b></div></div>`;
  }
  const head = (model,small=false) => `<h2>${icon(model?'chip':'image')}${model?model.name:(small?'입력 X-ray':'원본 X-ray')}${model&&!small?'<small>Grad-CAM</small>':''}</h2>`;
  const picture = (row,m)=>`<div class="photo"><img alt="${options[row.condition]} ${m?m.name+' 폐렴 Grad-CAM':'X-ray'}" src="${m?row[m.key].image:row.input}"></div>`;
  const cols=[null,...models];
  const single = ()=>`<div class="singles">${cols.map(m=>`<article>${head(m)}${picture(rows[0],m)}${output(rows[0],m)}</article>`).join('')}</div>`;
  const compare = ()=>`<article class="pairs"><div class="titles">${cols.map(m=>head(m,true)).join('')}</div>${rows.map(r=>`<div class="pair"><em>${options[r.condition].replace('명암 ','')}</em>${cols.map(m=>`<section>${picture(r,m)}${output(r,m,true)}</section>`).join('')}</div>`).join('')}</article>`;
  const metrics=[
    ['정확도',m=>m.accuracy,'%'],['균형 정확도',m=>m.balanced,'%'],['폐렴 재현율',m=>m.recall,'%'],
    ['폐렴 미검출',m=>m.matrix[1][0],'장'],['정상 오분류',m=>m.matrix[0][1],'장']
  ];
  const sizes=[['전체 파라미터',m=>m.parameters,''],['가중치 용량',m=>m.mb,' MB'],['순수 추론',m=>m.forward,' ms'],['전체 처리',m=>m.total,' ms']];
  function table(items,highlight){
    return `<table><thead><tr><th>${highlight?'평가 지표':'측정 항목'}</th>${models.map(m=>`<th>${m.name}</th>`).join('')}</tr></thead><tbody>${items.map(([name,get,unit])=>{
      const vals=models.map(get);
      return `<tr><td>${name}</td>${vals.map((v,i)=>{
        const better=highlight && (unit==='%'?v>vals[1-i]:v<vals[1-i]);
        const str=unit==='%'?v.toFixed(2):unit==='장'?v:unit?v.toFixed(3):v.toLocaleString('en-US');
        return `<td class="${better?'better':''}">${str}${unit}</td>`;
      }).join('')}</tr>`;
    }).join('')}</tbody></table>`;
  }
  function matrix(m){
    return `<div class="matrix"><strong>${m.name}</strong><div></div><span>정상</span><span>폐렴</span>${m.matrix.map((row,i)=>`<span class="axis">${names[i]}</span>${row.map((v,j)=>`<b class="${i===j?'diag':''}">${v}</b>`).join('')}`).join('')}</div>`;
  }
  // 저장된 검증·후속 탐색 결과만 표시한다. 펼침 상태는 이 화면 안에서만 관리한다.
  function experimentTable(title, headers, values) {
    return `<table><caption>${title}</caption>
      <thead><tr>${headers.map(h=>`<th scope="col">${h}</th>`).join('')}</tr></thead>
      <tbody>${values.map(row=>`<tr>${row.map(v=>`<td>${v}</td>`).join('')}</tr>`).join('')}</tbody>
    </table>`;
  }
  const experiments=`<details class="experiments">
    <summary>${icon('bars')}커스텀 CNN 추가 성능 개선 실험${icon('down')}</summary>
    <div class="experiment-tables">
      ${experimentTable('① Batch Size 변경 실험',['Batch Size','검증 균형 정확도'],
        [[16,'93.32%'],[32,'91.40%'],[64,'89.39%']])}
      ${experimentTable('② Dropout 변경 실험',['Dropout','검증 균형 정확도'],
        [[0.1,'93.14%'],[0.2,'93.32%'],[0.3,'93.71%'],[0.4,'92.61%'],[0.5,'92.09%']])}
      ${experimentTable('③ 후속 시험 평가 및 최종 모델 유지 근거',['평가 항목','기존 0.2','신규 0.3'],
        [['정확도','86.86%','86.22%'],['균형 정확도','84.87%','83.25%'],
         ['폐렴 미검출','28장','19장'],['정상 오분류','54장','67장']])}
    </div>
    <p>Dropout 0.3은 폐렴을 9장 덜 놓쳤지만 정상 오분류가 13장 증가했습니다. 검증 성능의 개선이 시험 성능의 개선으로 이어지지 않아 기존 Dropout 0.2 모델을 유지했습니다.</p>
  </details>`;
  const performance=`<div class="dashboard"><div class="official-results">
    <article><h2>${icon('bars')}시험 성능</h2>${table(metrics,true)}</article>
    <article><h2>${icon('grid')}혼동행렬<small>행: 실제 · 열: 예측</small></h2><div class="matrices">${models.map(matrix).join('')}</div></article>
    <article><h2>${icon('chip')}모델 규모와 처리 시간<small>개발 PC · CPU 기준</small></h2>${table(sizes,false)}</article>
    <article><h2>${icon('layers')}사용 환경별 선택</h2><div class="uses">
    <section>${icon('laptop')}<div><b>Custom CNN</b><p>저장 공간이 제한되고 빠른 CPU 처리가 필요한 환경</p></div></section>
    <section>${icon('server')}<div><b>MobileNetV3-Small</b><p>분류 정확도와 폐렴 미검출 감소가 중요한 환경</p></div></section></div></article>
  </div>${experiments}</div>`;
  const dropdown=(id,title,items,value)=>`<label>${title}<div class="field"><select id="${id}" aria-label="${title}">${items.map(([v,t])=>`<option value="${v}" ${v===value?'selected':''}>${t}</option>`).join('')}</select>${icon('down')}</div></label>`;
  mount.innerHTML=`<header><div class="brand">${icon('lungs')}LungLens</div>
    <nav aria-label="주 메뉴"><button id="analysis">${icon('image')}이미지 분석</button><button id="stats">${icon('bars')}모델 성능 비교</button></nav></header>
    <main><div class="intro"><div><h1></h1><p></p></div><div class="controls">
    ${dropdown('photo','시험 이미지',ids.map(i=>[i,i]),selected.id)}
    ${dropdown('variation','변형 조건',Object.entries(options),selected.condition)}</div></div>
    <div class="body"><div class="results">${rows.length===1?single():compare()}</div>${performance}</div>
    <div class="notice">${icon('info')}연구·교육용 시연 화면으로 의료 진단에 사용할 수 없습니다.</div></main>`;
  const find=s=>mount.querySelector(s);
  function page(perf){
    mount.dataset.page=perf?'stats':'analysis';
    find('#analysis').setAttribute('aria-pressed',String(!perf));
    find('#stats').setAttribute('aria-pressed',String(perf));
    find('h1').textContent=perf?'모델 성능 비교':'이미지 분석';
    find('.intro p').textContent=perf?'공식 시험 이미지 624장에 대한 두 모델의 결과입니다.':'원본과 변형 조건에 따른 두 모델의 예측을 비교합니다.';
    find('.controls').hidden=perf;
    find('.dashboard').hidden=!perf;
    find('.results').hidden=perf;
  }
  page(mount.dataset.page==='stats');
  const dashboard=find('.dashboard'), details=find('.experiments');
  details.ontoggle=()=>{
    if(details.open) dashboard.scrollTop=details.offsetTop;
    else dashboard.scrollTop=0;
  };
  find('#analysis').onclick=()=>page(false);
  find('#stats').onclick=()=>page(true);
  function refresh(){
    find('.results').setAttribute('aria-busy','true');
    setStateValue('selection',{id:find('#photo').value,condition:find('#variation').value});
  }
  find('#photo').onchange=refresh;
  find('#variation').onchange=refresh;
}
