/* 本地工作台：配置、历史和展示；信号处理始终通过同一 Python 核心。 */
const $ = id => document.getElementById(id);
let runId = null, frame = 0, indices = [], view = null, lastCapture = null;
let cpiSpan = null;
function hasCpi(index) {
  return Number.isInteger(index) && (cpiSpan ?
    index >= cpiSpan.start && index < cpiSpan.start + cpiSpan.count : indices.includes(index));
}
function firstCpi() { return cpiSpan?.count ? cpiSpan.start : indices[0]; }
function lastCpi() { return cpiSpan?.count ? cpiSpan.start+cpiSpan.count-1 : indices.at(-1); }
let lastCaptureKind = 'recorded';
let followLatest = true, socket = null, revision = 0, selected = null, comparison = null;
const states = {created:'已创建', starting:'准备数据', running:'处理中', paused:'已暂停',
  warming_up:'重建前序状态',
  completed:'已完成', stopped:'已停止', failed:'失败', interrupted:'中断', unreadable:'无法读取'};
const opts = {responsive:true, displaylogo:false,
  modeBarButtonsToRemove:['lasso2d','select2d','sendChartToCloud']};
const layout = (x,y) => ({paper_bgcolor:'#121f2a', plot_bgcolor:'#121f2a',
  font:{color:'#9db4c4',size:11}, margin:{l:58,r:22,t:18,b:48},
  xaxis:{title:{text:x},gridcolor:'#253747',zerolinecolor:'#354958'},
  yaxis:{title:{text:y},gridcolor:'#253747',zerolinecolor:'#354958'},showlegend:false});

function message(text, error=false) {
  $('message').textContent=text; $('message').className='notice'+(error?' error':'');
}
async function api(path, body) {
  const response=await fetch(path,body===undefined?{}:{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const data=await response.json();
  if(!response.ok) throw Error(typeof data.detail==='string'?data.detail:JSON.stringify(data.detail));
  return data;
}
function setConfig(c) {
  $('config').value=JSON.stringify(c,null,2);
  $('sourceKind').value=c.source?.kind||'simulation';
  $('capturePath').value=c.source?.path||'';
  $('seekStart').value=c.run?.start_cpi??0;
  $('seekStop').value=c.run?.stop_cpi??'';
  $('seekCache').value=c.run?.checkpoint_directory??'artifacts/replay-cache';
  $('seekInterval').value=c.run?.checkpoint_interval_cpis??16;
}
function config() {
  const c=JSON.parse($('config').value);
  c.source={...(c.source||{}),kind:$('sourceKind').value};
  if(['recorded','frontend_recorded'].includes(c.source.kind)) c.source={kind:c.source.kind,path:$('capturePath').value,
    block_pulses:c.source.block_pulses||11};
  else {delete c.source.path;if(!c.run?.resume_from)delete c.source.record_boundary;}
  return c;
}
function download(value,name) {
  const a=document.createElement('a');
  const url=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));
  a.href=url;a.download=name;a.click();URL.revokeObjectURL(url);
}
function fmt(v,n=2){return v===null||v===undefined?'—':Number(v).toFixed(n);}
function remember(){history.replaceState(null,'',`#run=${encodeURIComponent(runId)}&cpi=${frame}`);}
function guarded(fn){return async()=>{try{await fn();}catch(e){message(e.message,true);}};}

async function refreshHistory() {
  const data=await api('/api/runs');
  for(const name of ['history','compareRun']) {
    const select=$(name), previous=select.value;
    select.replaceChildren(new Option(name==='history'?'选择已保存的运行':'选择同一观测的另一运行',''));
    for(const item of data.runs) {
      const date=item.created_at?new Date(item.created_at).toLocaleString():'';
      const label=`${date} · ${item.source_kind||''} · ${states[item.status]||item.status} · ${item.id}`;
      select.add(new Option(label,item.id));
    }
    const chosen=name==='history'&&runId?runId:previous;
    if([...select.options].some(o=>o.value===chosen))select.value=chosen;
  }
}
function resetRun(id) {
  socket?.close();socket=null;revision++;
  runId=id;indices=[];cpiSpan=null;frame=0;view=null;selected=null;lastCapture=null;
  $('comparison').hidden=true;comparison=null;$('points').textContent='—';
  $('time').textContent='—';$('count').textContent='0';
  $('detections').replaceChildren();$('tracks').replaceChildren();
  delete $('detections').dataset.cpi;delete $('detections').dataset.run;
  for(const id of ['rdm','profile','phase','angle'])Plotly.purge(id);
  $('currentRun').textContent=`当前运行：${id}`;
}
function subscribe(id) {
  socket=new WebSocket(`${location.protocol==='https:'?'wss':'ws'}://${location.host}/api/runs/${id}/events`);
  socket.onmessage=e=>{if(runId===id)update(JSON.parse(e.data));};
  socket.onerror=()=>{if(runId===id)message('状态连接中断；可从历史列表重新打开运行',true);};
}
async function openRun(id, index=null) {
  if(!id)throw Error('请选择一个历史运行');
  const s=await api(`/api/runs/${id}`);
  resetRun(id);followLatest=false;
  if(s.config_available)setConfig(await api(`/api/runs/${id}/config`));
  update(s);
  if(indices.length)await show(hasCpi(index)?index:firstCpi());
  else remember();
  if(s.live)subscribe(id);
  $('history').value=id;
}
function update(s) {
  $('status').textContent=states[s.status]||s.status;
  indices=s.cpi_indices||[];cpiSpan=s.cpi_span||null;$('count').textContent=s.cpi_count;
  $('frame').max=indices.length?lastCpi():0;
  $('frame').min=indices.length?firstCpi():0;
  lastCapture=s.capture||null;
  lastCaptureKind=s.capture_kind||'recorded';
  for(const id of ['pause','resume','step','stop'])$(id).disabled=!s.live||['completed','failed','stopped'].includes(s.status);
  message(s.error||`输出：${s.output}\n尾部丢弃脉冲：${s.dropped_tail_pulses}`+
    (s.resource_plan?`\n预计工作数据峰值：${(s.resource_plan.estimated_peak_working_bytes/2**20).toFixed(1)} MiB；传输块 ${s.resource_plan.source_chunk_pulses} 脉冲`:'')+
    (s.metrics?`\n处理累计 ${(s.metrics.processing_s||0).toFixed(2)} s；保存累计 ${(s.metrics.save_s||0).toFixed(2)} s`:'')+
    (s.metrics?.emitted_cpis!==undefined?`\n状态恢复 ${s.metrics.restored_cpis} CPI；前序重演 ${s.metrics.warmup_cpis} CPI；本次输出 ${s.metrics.emitted_cpis} CPI；缓存${s.metrics.replay_cache_hit?'命中':'未命中'}`:'')+
    (s.status==='interrupted'?'\n运行未正常结束；仅展示已完整保存的 CPI。':''),!!s.error);
  if(lastCapture)$('capturePath').value=lastCapture;
  if(indices.length&&followLatest&&(!view||frame!==lastCpi()))show(lastCpi());
  if(['completed','failed','stopped'].includes(s.status))refreshHistory().catch(e=>message(e.message,true));
}

async function snapshot(d,r) {
  if(!view)return;
  const id=runId,index=frame,token=revision;
  selected={d,r};
  try{
    const s=await api(`/api/runs/${id}/results/${index}/snapshot?d=${d}&r=${r}`);
    if(id!==runId||index!==frame||token!==revision||selected.d!==d||selected.r!==r)return;
    Plotly.react('phase',[{x:s.channel,y:s.phase_rad,type:'scatter',mode:'lines+markers',
      line:{color:'#6cd9bd'},customdata:s.real.map((v,i)=>[v,s.imag[i]]),
      hovertemplate:'通道 %{x}<br>相位 %{y:.4f} rad<br>IQ %{customdata[0]:.4g} + j%{customdata[1]:.4g}<extra></extra>'}],
      layout('接收通道','相对相位 / rad'),opts);
    const anglesOnly=s.statistic==='angles';
    const is2D=s.dimensions===2;
    const angleTrace=is2D?{x:s.angles_deg,y:s.elevations_deg,z:s.angle_power_db,type:'heatmap',colorscale:'Viridis',colorbar:{title:{text:s.angle_statistic}},hovertemplate:'方位 %{x:.2f}°<br>俯仰 %{y:.2f}°<br>谱值 %{z:.3f} dB<extra></extra>'}:anglesOnly?{x:s.estimated_angles_deg||[],y:(s.estimated_angles_deg||[]).map(()=>0),
      type:'scatter',mode:'markers',marker:{color:'#e4be75',size:12,symbol:'diamond'},
      hovertemplate:'候选方位 %{x:.2f}°<extra>无谱幅度</extra>'}:
      {x:s.angles_deg,y:s.angle_power_db,type:'scatter',line:{color:'#e4be75'}};
    const angleLayout=layout('方位角 / °',is2D?'俯仰角 / °':s.angle_statistic);
    if(anglesOnly)angleLayout.yaxis={visible:false,range:[-1,1]};
    const components=s.spatial_metadata?.association;
    const resolved=components?.resolved_angles_deg||[];
    const traces=[angleTrace];
    if(!is2D&&resolved.length)traces.push({x:resolved,y:resolved.map(theta=>anglesOnly?0:
      s.angle_power_db[s.angles_deg.reduce((best,x,i)=>Math.abs(x-theta)<Math.abs(s.angles_deg[best]-theta)?i:best,0)]),
      type:'scatter',mode:'markers',marker:{color:'#57d9bd',size:10,symbol:'circle-open'},
      hovertemplate:'已输出分量 %{x:.2f}°<extra>联合拟合通过工程门限</extra>'});
    if(is2D){
      const pairs=components?.resolved_directions_deg||s.estimated_directions_deg||[];
      if(pairs.length)traces.push({x:pairs.map(p=>p[0]),y:pairs.map(p=>p[1]),type:'scatter',mode:'markers',
        marker:{color:'#ffb46b',size:11,symbol:'x'},name:'成对方向候选',
        hovertemplate:'方位 %{x:.2f}° / 俯仰 %{y:.2f}°<extra>成对候选</extra>'});
    }
    Plotly.react('angle',traces,angleLayout,opts);
    $('angleTitle').textContent=s.method+' · '+s.angle_statistic;
    $('sample').textContent=`距离单元 ${r} · Doppler 单元 ${d} · ${view.phase_convention} · `+
      `${s.snapshot_scope} / ${s.n_snapshots} 快拍 · 悬停查看 IQ`+
      (is2D?' · 二维阵列通道按编号展示，相位曲线不要求是一条直线':'');
    const metadata=s.spatial_metadata||{},cov=metadata.covariance,selectionDetails=metadata.snapshots;
    const association=metadata.association;
    const associationLabels={ambiguous:'多个候选功率接近',model_mismatch:'候选模型残差过大',
      ill_conditioned:'候选方向难以区分',spatial_aliasing:'阵列存在角度模糊',
      no_candidates:'缺少候选角',no_energy:'单元没有能量',no_supported_components:'分量强度未通过检查',
      background_unavailable:'当前 Doppler 层分解背景不可用'};
    const resolvedLabel=is2D?(association?.resolved_directions_deg||[]).map(p=>`(${fmt(p[0])}°, ${fmt(p[1])}°)`).join(' / '):resolved.map(x=>fmt(x)).join(' / ')+'°';
    const componentBackground=association?.background_metadata;
    const componentBackgroundText=componentBackground?
      (componentBackground.status==='available'?
        `；分解背景：当前 Doppler 层，${componentBackground.reference.metadata.range_indices.length} 个训练距离格`+
        (componentBackground.reference.metadata.columns.length>1?`，含邻频共 ${componentBackground.reference.metadata.columns.length} 格`:'')+
        (componentBackground.covariance_structure?
          `；已按几何配对做前后向平均，原训练矩阵对称偏差 ${fmt(100*componentBackground.covariance_structure.relative_symmetry_discrepancy,1)}%（背景对称性为显式假设）`:''):
        `；分解背景：${componentBackground.message||'参考不可用'}`):'';
    const associationText=association?
      (association.status==='resolved_multiple'?`同一单元输出 ${resolved.length} 个方向：${resolvedLabel}`:
      association.status==='associated'?`已关联方位 ${fmt(association.azimuth_deg)}°`+(association.elevation_deg!=null?` / 俯仰 ${fmt(association.elevation_deg)}°`:'')+` ↔ ${fmt(association.doppler_hz)} Hz`:
        `未关联：${associationLabels[association.status]||association.status}`)+
      `；${association.background_metadata?.fit_metric?'白化残差':'残差'}比例 ${fmt(association.residual_fraction,4)}`+
      componentBackgroundText+
      (association.component_ratio_db?`；分量残差比 ${association.component_ratio_db.map(x=>fmt(x)).join(' / ')} dB（非 SNR / 概率）`:
      `；候选优势 ${fmt(association.dominance_db)} dB（非 SNR）`):
      (selectionDetails?.doppler_associated?'角度对应所选 Doppler 单元':'角度候选尚未关联到单个 Doppler 目标');
    const count=metadata.source_count;
    const countText=count?`源数估计 ${count.n_sources===null?'不可用':count.n_sources}（${count.method.toUpperCase()} / ${count.status}）`+
      ` · 使用样本数 ${count.sample_count_used} / 原始 ${count.n_samples}`+
      (count.warnings.length?' · 模型外诊断':' · 用户声明独立白背景模型')+' · ':'';
    const reference=cov?.noise_reference,noiseMeta=reference?.metadata;
    const spatialHistory=selectionDetails?.selection?.history;
    const historyText=spatialHistory?`跨 CPI 历史 ${spatialHistory.used_cpis??0}/${spatialHistory.retained_cpis} 帧`+
      ` · ${spatialHistory.transition} · `+
      (spatialHistory.range_alignment==='explicit_kinematic_lanczos'?
        `显式运动先验对齐至 ${fmt(spatialHistory.reference_time_s,6)} s · `:'固定距离格 · ')+
      `速度分辨率不变 · `:'';
    const screening=noiseMeta?.screening;
    const screeningText=screening?`训练一致性 ${screening.status} · 可疑格 ${screening.rejected_indices?.length??'未知'}`+
      '（工程门限，非概率）· ':'';
    const referenceText=reference?(reference.status?`空间参考不可用：${reference.message} · `:
      `空间预白化参考 · 训练 ${noiseMeta.sample_columns??'外部'} 列`+
      `（非独立样本数）· 条件数 ${fmt(reference.condition_number)} · `):'';
    $('spatialSummary').textContent=selectionDetails&&cov?
      `测角输入 (${selectionDetails.shape.join(', ')}) · 有效阵元 ${cov.effective_elements} · `+
      `加载功率 ${Number(cov.loading).toExponential(3)} · `+
      historyText+referenceText+screeningText+countText+associationText:
      (selectionDetails?.status?historyText+`空间快拍不可用：${selectionDetails.message}`:
        '历史结果或单元检查未保存完整空间节点诊断。');
    $('spatialMetadata').textContent=JSON.stringify(metadata,null,2);
  }catch(e){if(id===runId)message(e.message,true);}
}
async function show(index) {
  if(!runId||!hasCpi(index))return;
  const id=runId,token=++revision;frame=index;selected=null;view=null;
  $('frame').value=frame;$('compareFrame').value=frame;$('comparison').hidden=true;
  // 请求中的帧不能沿用上一帧可点击的点迹；编号与观测必须来自同一次响应。
  $('detections').replaceChildren();$('tracks').replaceChildren();
  delete $('detections').dataset.cpi;delete $('detections').dataset.run;
  $('sample').textContent='正在读取 CPI '+index;$('spatialSummary').textContent='';
  $('quality').textContent='正在读取 CPI '+index;
  try{
    const v=await api(`/api/runs/${id}/results/${index}`);
    if(id!==runId||token!==revision)return;
    view=v;remember();$('points').textContent=v.detections.length;$('time').textContent=fmt(v.start_time_s,6);
    $('rdm').querySelector('.empty')?.remove();
    $('rdmTitle').textContent='距离—速度 / Doppler 图 · '+(v.detector_metadata?.statistic_name||'观测功率');
    Plotly.react('rdm',[{x:v.range_m,y:v.slow_axis,z:v.power_db,type:'heatmap',colorscale:'Viridis',
      colorbar:{title:{text:'dB'},thickness:10},
      hovertemplate:'距离 %{x:.2f} m<br>纵轴 %{y:.2f}<br>功率 %{z:.2f} dB<extra></extra>'}],
      layout('距离 / m',v.slow_unit==='Hz'?'Doppler / Hz':'远离速度 / (m/s)'),opts);
    Plotly.react('profile',[{x:v.range_m,y:v.profile_db,type:'scatter',line:{color:'#6cd9bd'}}],
      layout('距离 / m','平均观测功率 / dB'),opts);
    const plot=$('rdm');plot.removeAllListeners('plotly_click');
    plot.on('plotly_click',event=>{const p=event.points[0];const di=v.slow_axis.indexOf(p.y),ri=v.range_m.indexOf(p.x);
      if(view&&token===revision&&di>=0&&ri>=0)snapshot(v.doppler_indices[di],v.range_indices[ri]);});
    $('detections').replaceChildren();
    for(const p of v.detections){
      const tr=document.createElement('tr');
      const cells=[fmt(p.range_m),fmt(p.velocity_mps),fmt(p.doppler_hz),
        p.azimuth_deg===null&&p.azimuth_candidates_deg.length?'候选：'+p.azimuth_candidates_deg.map(x=>fmt(x)).join(' / '):fmt(p.azimuth_deg),
        p.power.toExponential(3),p.threshold_power.toExponential(3),fmt(p.background_ratio_db),
        p.component_power==null?'—':p.component_power.toExponential(3),fmt(p.component_ratio_db),fmt(p.elevation_deg)];
      for(const value of cells){const td=document.createElement('td');td.textContent=value;tr.append(td);}
      tr.dataset.component=p.component_index??'';
      tr.title=`父单元 (${p.doppler_bin}, ${p.range_bin})；单元功率和门限不随分量分摊`;
      tr.onclick=()=>snapshot(p.doppler_bin,p.range_bin);$('detections').append(tr);
    }
    $('detections').dataset.cpi=String(index);$('detections').dataset.run=id;
    $('tracks').replaceChildren();
    for(const t of v.tracks||[]){const tr=document.createElement('tr');
      for(const value of [t.track_id,t.status,...t.position_m.map(x=>fmt(x)),...t.velocity_mps.map(x=>fmt(x)),t.misses]){
        const td=document.createElement('td');td.textContent=value;tr.append(td);}
      $('tracks').append(tr);}
    $('quality').textContent=[`后端：${v.backend}；检测通道：${v.detection_channels.join(', ')}。`,
      `距离像 (${v.input_shape.join(', ')}) → 复数 RDM (${v.rdm_shape.join(', ')})；有效距离单元 ${v.valid_range_bins}。`,
      ...(v.candidate_selection?[`候选筛选：${v.candidate_selection.raw_cell_count} 个检测单元 → ${v.candidate_selection.candidate_count} 个父候选 → 保留 ${v.candidate_selection.selected_count} 个，截断 ${v.candidate_selection.truncated_count} 个；排序 ${v.candidate_selection.metric}，聚合 ${v.candidate_selection.group_metric==='received_power'?'实际有效通道平均功率（received_power）':v.candidate_selection.group_metric}。排序分数不是 SNR。`]:[]),
      `IQ 单位：${v.iq_unit}；dB 相对该级单位功率。`,...v.quality_flags].join(' ');
    if(v.detections.length)await snapshot(v.detections[0].doppler_bin,v.detections[0].range_bin);
    else{Plotly.react('phase',[],layout('通道','相位 / rad'),opts);Plotly.react('angle',[],layout('方位角 / °','功率 / dB'),opts);}
  }catch(e){if(id===runId&&token===revision)message(e.message,true);}
}

$('validate').onclick=guarded(async()=>{const r=await api('/api/validate',config());
  message(`配置检查通过 · 每 CPI ${r.cpi_pulses} 脉冲\n${r.notes.join('\n')}`+
    (r.preflight?.pending_checks.length?`\n取得观测后继续检查：${r.preflight.pending_checks.join('；')}`:''));});
async function startConfigured(c) {
  const r=await api('/api/runs',c);resetRun(r.id);followLatest=true;
  $('status').textContent='准备数据';remember();subscribe(r.id);
}
$('start').onclick=guarded(()=>startConfigured(config()));
$('seekRun').onclick=guarded(async()=>{
  const c=config();
  if(c.source.kind!=='recorded') {
    if(!lastCapture||lastCaptureKind!=='recorded')throw Error('请选择完整的标准距离像记录，或先完成一次仿真保存。');
    c.source={kind:'recorded',path:lastCapture,block_pulses:11};
  }
  const start=Number($('seekStart').value),stop=$('seekStop').value===''?null:Number($('seekStop').value);
  const interval=Number($('seekInterval').value);
  if(!Number.isSafeInteger(start)||start<0||
     (stop!==null&&(!Number.isSafeInteger(stop)||stop<=start))||
     !Number.isSafeInteger(interval)||interval<1)throw Error('起点须为非负整数，终点须大于起点，缓存间隔须为正整数。');
  c.run={...(c.run||{}),start_cpi:start,checkpoint_interval_cpis:interval};
  for(const key of ['resume_from','checkpoint_path','output','start_paused'])delete c.run[key];
  if(stop===null)delete c.run.stop_cpi;else c.run.stop_cpi=stop;
  const cache=$('seekCache').value.trim();
  if(cache)c.run.checkpoint_directory=cache;else delete c.run.checkpoint_directory;
  setConfig(c);
  await startConfigured(c);
});
for(const action of ['pause','resume','step','stop'])$(action).onclick=guarded(async()=>{
  if(!runId)throw Error('请先开始运行');update(await api(`/api/runs/${runId}/control`,{action}));});
$('prev').onclick=()=>{followLatest=false;show(cpiSpan?frame-1:indices[indices.indexOf(frame)-1]);};
$('next').onclick=()=>{followLatest=false;show(cpiSpan?frame+1:indices[indices.indexOf(frame)+1]);};
$('frame').onchange=()=>{followLatest=false;const index=Number($('frame').value);
  if(!hasCpi(index))message('该 CPI 没有已保存结果，请使用上一/下一 CPI',true);else show(index);};
$('export').onclick=guarded(()=>download(config(),'radarforge-config.json'));
$('recover').onclick=guarded(async()=>{
  const c=JSON.parse($('config').value);
  const checkpoint=$('checkpointPath').value||c.run?.checkpoint_path||c.run?.resume_from;
  if(!checkpoint)throw Error('请填写采集检查点路径，或加载含 checkpoint_path 的原配置快照。');
  $('recover').disabled=true;message('正在校验并复制检查点确认的前缀，原记录保持不变…');
  try{
    const r=await api('/api/recovery',{checkpoint,configuration:c,destination:$('recoveryPath').value||undefined});
    setConfig(r.configuration);
    message(`恢复分支已就绪：${r.report.checkpoint}\n已处理 ${r.report.processed_pulses} 脉冲，已采集 ${r.report.acquired_pulses} 脉冲。原记录及后缀保留。点击“开始运行”续算。`);
  }finally{$('recover').disabled=false;}
});
$('replay').onclick=guarded(()=>{
  if(!lastCapture)throw Error('此运行没有完整采集目录，请手动选择标准记录。');
  const c=config();c.source={kind:lastCaptureKind,path:lastCapture,block_pulses:c.source.block_pulses||11};
  if(c.run){for(const key of ['resume_from','output','checkpoint_path','start_cpi','stop_cpi'])delete c.run[key];
    if(lastCaptureKind!=='recorded')delete c.run.checkpoint_directory;}
  setConfig(c);message('已选择本次记录。前端续算仅执行保存边界之后的步骤；可调整这些步骤后开始运行。');
});
$('refreshHistory').onclick=guarded(refreshHistory);
$('openHistory').onclick=guarded(()=>openRun($('history').value));
$('importRun').onclick=guarded(async()=>{const r=await api('/api/runs/import',{path:$('runPath').value});
  await refreshHistory();await openRun(r.id);});
$('loadConfig').onclick=guarded(async()=>{setConfig(await api('/api/config/load',{path:$('configPath').value}));
  message('配置已加载，文件中的相对路径已按配置目录解析。请检查配置后运行。');});
$('compare').onclick=guarded(async()=>{
  const id=runId,index=frame,target=$('compareRun').value;
  if(!id||!target)throw Error('请先打开结果并选择对比运行');
  const report=await api('/api/compare',{left:id,right:target,left_index:index,
    right_index:Number($('compareFrame').value),...(selected||{})});
  if(id!==runId||index!==frame)return;
  comparison={left_run:id,right_run:target,...report};$('comparison').hidden=false;
  $('compareSummary').textContent=`输入一致（${report.input_boundary||'complex_range_profile'} 边界）；RDM 最大复数差值 ${report.rdm_max_abs_difference.toExponential(3)}；`+
    `检测掩码${report.detection_mask_equal?'相同':'不同'}；门限${report.threshold_equal?'相同':'不同'}。\n`+
    `距离单元 ${report.range_bin} / Doppler 单元 ${report.doppler_bin}。\n${report.warnings.join('\n')}`;
  const sides=[report.left,report.right],colors=['#6cd9bd','#e4be75'];
  const legend={showlegend:true,legend:{orientation:'h',y:1.15}};
  const comparison2D=sides.some(side=>side.snapshot.dimensions===2);
  $('angleCompare').closest('.grid').classList.toggle('two-dimensional',comparison2D);
  if(comparison2D){
    const traces=[];
    const arrangement={...layout('方位角 / °','俯仰角 / °'),showlegend:false,margin:{l:62,r:80,t:48,b:54},
      xaxis:{title:{text:'当前 · 方位 / °'},domain:[0,0.43]},yaxis:{title:{text:'俯仰 / °'}},
      xaxis2:{title:{text:'对照 · 方位 / °'},domain:[0.57,1]},yaxis2:{title:{text:'俯仰 / °'},anchor:'x2'},
      annotations:sides.map((side,i)=>({text:side.snapshot.method+' · 相对峰值 dB',xref:'paper',yref:'paper',x:i?0.8:0.2,y:1.12,showarrow:false,xanchor:'center'}))};
    sides.forEach((side,i)=>{
      const s=side.snapshot,axis=i?'2':'';
      if(s.dimensions===2){
        traces.push({x:s.angles_deg,y:s.elevations_deg,z:s.relative_angle_db,type:'heatmap',
          xaxis:'x'+axis,yaxis:'y'+axis,colorscale:'Viridis',zmin:-40,zmax:0,showscale:!!i,
          colorbar:{title:{text:'相对峰值 dB'}},hovertemplate:'方位 %{x:.2f}°<br>俯仰 %{y:.2f}°<br>%{z:.2f} dB<extra></extra>'});
        const pairs=s.estimated_directions_deg||[];
        traces.push({x:pairs.map(p=>p[0]),y:pairs.map(p=>p[1]),type:'scatter',mode:'markers',xaxis:'x'+axis,yaxis:'y'+axis,marker:{color:'#ffb46b',symbol:'x',size:10}});
      }else{
        const only=s.statistic==='angles';
        traces.push({x:only?s.estimated_angles_deg:s.angles_deg,y:only?(s.estimated_angles_deg||[]).map(()=>0):s.relative_angle_db,type:'scatter',mode:only?'markers':'lines',xaxis:'x'+axis,yaxis:'y'+axis});
        arrangement['yaxis'+axis].title={text:'相对峰值 / dB'};
      }
    });
    await Plotly.react('angleCompare',traces,arrangement,opts);
  }else{
  await Plotly.react('angleCompare',sides.map((side,i)=>{
    const s=side.snapshot,anglesOnly=s.statistic==='angles';
    return {x:anglesOnly?s.estimated_angles_deg:s.angles_deg,
      y:anglesOnly?(s.estimated_angles_deg||[]).map(()=>0):s.relative_angle_db,
      type:'scatter',mode:anglesOnly?'markers':'lines',
      name:`${i?'对照':'当前'} ${s.method} · ${s.n_snapshots} 快拍`+(anglesOnly?' · 仅角度位置':''),
      marker:{color:colors[i],symbol:'diamond',size:11},line:{color:colors[i]},
      ...(anglesOnly?{hovertemplate:'候选方位 %{x:.2f}°<extra>无谱幅度</extra>'}:{})};}),
    {...layout('方位角 / °','各谱相对自身峰值 / dB；不是 SNR'),...legend},opts);
  }
  await Plotly.react('profileCompare',sides.map((side,i)=>({x:side.view.range_m,y:side.view.profile_db,
    type:'scatter',name:i?'对照':'当前',line:{color:colors[i],dash:i?'dot':'solid'}})),
    {...layout('距离 / m','平均观测功率 / dB'),...legend},opts);
  // 网格从双列切换为整行后，显式重算 Plotly 尺寸，避免沿用上次图宽。
  await Plotly.Plots.resize($('angleCompare'));
  await Plotly.Plots.resize($('profileCompare'));
  $('configDiff').textContent=JSON.stringify(report.config_differences,null,2);
});
$('exportComparison').onclick=guarded(()=>{if(!comparison)throw Error('请先执行比较');download(comparison,'radarforge-comparison.json');});

(async()=>{
  setConfig(await api('/api/config'));await refreshHistory();
  const params=new URLSearchParams(location.hash.slice(1));
  if(params.has('run'))await openRun(params.get('run'),Number(params.get('cpi')||0));
  else message('选择历史实验，或加载配置开始新的仿真。');
})().catch(e=>message(e.message,true));
