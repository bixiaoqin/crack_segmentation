/* 裂缝分割演示系统 · 前端逻辑 */
const $ = (id) => document.getElementById(id);
const state = {
  models: [],
  datasets: [],
  model: 'student',
  src: 'upload',
  file: null,
};

/* ---------------- 通用 ---------------- */
function fmt(v, n = 4) {
  return (v === null || v === undefined || isNaN(v)) ? '-' : Number(v).toFixed(n);
}
function fmtParams(n) {
  return (n / 1e6).toFixed(2) + ' M';
}
async function api(url, opt) {
  const r = await fetch(url, opt);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).error || msg; } catch (e) {}
    throw new Error(msg);
  }
  return r.json();
}

/* ---------------- 标签页 ---------------- */
document.querySelectorAll('.tab').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    $('tab-' + btn.dataset.tab).classList.add('active');
  });
});

/* ---------------- 模型 ---------------- */
function renderModelCards() {
  const box = $('modelCards');
  box.innerHTML = '';
  state.models.forEach(m => {
    const d = document.createElement('div');
    d.className = 'modelcard' + (m.key === state.model ? ' active' : '');
    d.innerHTML = `
      <div class="t">${m.label}</div>
      <div class="d">${m.desc}</div>
      <div class="d">参数量 ${m.params ? fmtParams(m.params) : '-'}
        · ${m.loaded ? '<span class="ok">权重已加载</span>' : '<span class="err">权重加载失败</span>'}
      </div>`;
    d.addEventListener('click', () => {
      state.model = m.key;
      renderModelCards();
    });
    box.appendChild(d);
  });
  const cur = state.models.find(m => m.key === state.model);
  $('modelHint').textContent = cur ? ('当前使用：' + cur.label) : '';
}

function fillModelSelect(sel) {
  sel.innerHTML = '';
  state.models.forEach(m => {
    const o = document.createElement('option');
    o.value = m.key;
    o.textContent = m.label;
    sel.appendChild(o);
  });
}

/* ---------------- 数据集 ---------------- */
function splitsOf(name) {
  const d = state.datasets.find(x => x.name === name);
  return d ? Object.keys(d.splits) : [];
}

function fillSplitSelect(splitSel, name) {
  splitSel.innerHTML = '';
  splitsOf(name).forEach(s => {
    const o = document.createElement('option');
    o.value = s;
    o.textContent = s;
    if (s === 'test') o.selected = true;
    splitSel.appendChild(o);
  });
}

function fillDatasetSelect(sel, splitSel) {
  sel.innerHTML = '';
  state.datasets.forEach(d => {
    const o = document.createElement('option');
    o.value = d.name;
    o.textContent = `${d.name}（共 ${d.total} 张）`;
    sel.appendChild(o);
  });
  fillSplitSelect(splitSel, sel.value);
  sel.onchange = () => fillSplitSelect(splitSel, sel.value);
}

function renderDatasetTable() {
  let html = '<table><thead><tr><th>数据集</th><th>train</th><th>val</th><th>test</th><th>合计</th><th>骨架标注</th></tr></thead><tbody>';
  state.datasets.forEach(d => {
    const s = d.splits;
    const ske = Object.values(s).some(v => v.skeleton) ? '有' : '无';
    html += `<tr><td>${d.name}</td>
      <td>${s.train ? s.train.count : '-'}</td>
      <td>${s.val ? s.val.count : '-'}</td>
      <td>${s.test ? s.test.count : '-'}</td>
      <td>${d.total}</td><td>${ske}</td></tr>`;
  });
  html += '</tbody></table>';
  $('dsTable').innerHTML = html;
}

/* ---------------- 单图检测 ---------------- */
document.querySelectorAll('#srcSeg button').forEach(b => {
  b.addEventListener('click', () => {
    document.querySelectorAll('#srcSeg button').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    state.src = b.dataset.src;
    $('uploadBox').style.display = state.src === 'upload' ? '' : 'none';
    $('dsField').style.display = state.src === 'dataset' ? '' : 'none';
    if (state.src === 'dataset') loadSamplePreview();
  });
});

$('drop').addEventListener('click', () => $('file').click());
$('file').addEventListener('change', e => {
  if (e.target.files.length) {
    state.file = e.target.files[0];
    $('fileName').textContent = '已选择：' + state.file.name;
  }
});
$('drop').addEventListener('dragover', e => { e.preventDefault(); $('drop').classList.add('over'); });
$('drop').addEventListener('dragleave', () => $('drop').classList.remove('over'));
$('drop').addEventListener('drop', e => {
  e.preventDefault();
  $('drop').classList.remove('over');
  if (e.dataTransfer.files.length) {
    state.file = e.dataTransfer.files[0];
    $('fileName').textContent = '已选择：' + state.file.name;
  }
});

$('threshold').addEventListener('input', e => {
  $('thVal').textContent = Number(e.target.value).toFixed(2);
});

async function loadSamplePreview() {
  const q = new URLSearchParams({
    dataset: $('dsName').value,
    split: $('dsSplit').value,
    index: $('dsIndex').value || 0,
  });
  try {
    const r = await fetch('/api/sample_image?' + q.toString());
    if (!r.ok) throw new Error('取样失败');
    const blob = await r.blob();
    $('resCard').style.display = '';
    $('resImages').innerHTML = `<div class="imgbox"><img src="${URL.createObjectURL(blob)}"></div>`;
    $('resStats').innerHTML = '';
    $('resEval').innerHTML = '';
  } catch (e) {
    console.error(e);
  }
}
['dsName', 'dsSplit', 'dsIndex'].forEach(id => {
  $(id).addEventListener('change', () => { if (state.src === 'dataset') loadSamplePreview(); });
});

async function runPredict(modelKey) {
  const fd = new FormData();
  fd.append('model', modelKey);
  fd.append('threshold', $('threshold').value);
  fd.append('min_area', $('minArea').value);
  if (state.src === 'upload') {
    if (!state.file) { alert('请先选择一张图片'); return null; }
    fd.append('file', state.file);
  } else {
    fd.append('dataset', $('dsName').value);
    fd.append('split', $('dsSplit').value);
    fd.append('index', $('dsIndex').value || 0);
  }
  return api('/api/predict', { method: 'POST', body: fd });
}

function renderSingle(res) {
  $('resCard').style.display = '';
  const g = res.geometry;
  const isDataset = res.eval !== null && res.eval !== undefined;
  let html = `
    <div class="imgbox"><img src="${res.overlay_url}"><div class="ph" style="display:none"></div></div>
    <div class="imgbox"><img src="${res.mask_url}"></div>`;
  if (state.src === 'upload' && state.file) {
    html += `<div class="imgbox"><img id="origImg" src="${URL.createObjectURL(state.file)}"></div>`;
  } else {
    const q = new URLSearchParams({
      dataset: $('dsName').value, split: $('dsSplit').value,
      index: $('dsIndex').value || 0,
    });
    html += `<div class="imgbox"><img src="/api/sample_image?${q.toString()}"></div>`;
  }
  $('resImages').innerHTML = html;
  $('resStats').innerHTML = `
    <div class="stat"><div class="k">裂缝面积占比</div><div class="v">${(g.area_ratio * 100).toFixed(2)}<span class="u"> %</span></div></div>
    <div class="stat"><div class="k">裂缝条数</div><div class="v">${g.count}<span class="u"> 条</span></div></div>
    <div class="stat"><div class="k">平均宽度</div><div class="v">${g.mean_width_px.toFixed(2)}<span class="u"> px</span></div></div>
    <div class="stat"><div class="k">最大宽度</div><div class="v">${g.max_width_px.toFixed(2)}<span class="u"> px</span></div></div>
    <div class="stat"><div class="k">骨架长度</div><div class="v">${g.skeleton_px}<span class="u"> px</span></div></div>
    <div class="stat"><div class="k">推理耗时</div><div class="v">${res.record.elapsed_ms}<span class="u"> ms</span></div></div>`;

  if (isDataset) {
    const e = res.eval;
    $('resEval').innerHTML = `<h3>与人工标注对比</h3>
      <table><thead><tr><th>IoU</th><th>F1</th><th>Precision</th><th>Recall</th></tr></thead>
      <tbody><tr><td>${fmt(e.iou)}</td><td>${fmt(e.f1)}</td><td>${fmt(e.precision)}</td>
      <td>${fmt(e.recall)}</td></tr></tbody></table>
      <table style="margin-top:10px"><thead><tr><th>量</th><th>预测</th><th>标注</th></tr></thead><tbody>
      <tr><td>面积占比</td><td>${(g.area_ratio * 100).toFixed(2)}%</td><td>${(e.gt_area_ratio * 100).toFixed(2)}%</td></tr>
      <tr><td>裂缝条数</td><td>${g.count}</td><td>${e.gt_count}</td></tr>
      <tr><td>平均宽度 (px)</td><td>${g.mean_width_px.toFixed(2)}</td><td>${e.gt_mean_width_px.toFixed(2)}</td></tr>
      <tr><td>骨架长度 (px)</td><td>${g.skeleton_px}</td><td>${e.gt_skeleton_px}</td></tr>
      </tbody></table>`;
  } else {
    $('resEval').innerHTML = '';
  }
}

$('btnRun').addEventListener('click', async () => {
  $('btnRun').disabled = true;
  try {
    const res = await runPredict(state.model);
    if (res) renderSingle(res);
  } catch (e) {
    alert('分割失败：' + e.message);
  } finally {
    $('btnRun').disabled = false;
  }
});

$('btnBoth').addEventListener('click', async () => {
  $('btnBoth').disabled = true;
  try {
    const keys = state.models.map(m => m.key);
    const results = [];
    for (const k of keys) {
      const r = await runPredict(k);
      if (r) results.push(r);
    }
    renderCompareOfSingle(results);
  } catch (e) {
    alert('分割失败：' + e.message);
  } finally {
    $('btnBoth').disabled = false;
  }
});

function renderCompareOfSingle(results) {
  $('resCard').style.display = '';
  let imgs = '';
  results.forEach(r => {
    imgs += `<div class="imgbox"><img src="${r.overlay_url}"></div>`;
  });
  $('resImages').innerHTML = imgs;
  $('resStats').innerHTML = '';
  let html = '<h3>两个模型对比</h3><table><thead><tr><th>模型</th><th>参数量</th><th>耗时(ms)</th><th>面积占比</th><th>条数</th><th>平均宽度(px)</th><th>IoU</th><th>F1</th></tr></thead><tbody>';
  results.forEach(r => {
    const m = state.models.find(x => x.key === r.record.model);
    html += `<tr><td>${m ? m.label : r.record.model}</td>
      <td>${m && m.params ? fmtParams(m.params) : '-'}</td>
      <td>${r.record.elapsed_ms}</td>
      <td>${(r.geometry.area_ratio * 100).toFixed(2)}%</td>
      <td>${r.geometry.count}</td>
      <td>${r.geometry.mean_width_px.toFixed(2)}</td>
      <td>${r.eval ? fmt(r.eval.iou) : '-'}</td>
      <td>${r.eval ? fmt(r.eval.f1) : '-'}</td></tr>`;
  });
  html += '</tbody></table>';
  $('resEval').innerHTML = html;
}

/* ---------------- 任务轮询 ---------------- */
async function pollTask(tid, onUpdate, btn) {
  while (true) {
    const t = await api('/api/task/' + tid);
    onUpdate(t);
    if (t.status === 'done' || t.status === 'failed') {
      if (btn) btn.disabled = false;
      return t;
    }
    await new Promise(r => setTimeout(r, 700));
  }
}

/* ---------------- 数据集评测 ---------------- */
$('btnEval').addEventListener('click', async () => {
  const body = {
    model: $('evModel').value,
    dataset: $('evDataset').value,
    split: $('evSplit').value,
    limit: Number($('evLimit').value || 0),
    threshold: Number($('evThreshold').value),
    with_ods: $('evOds').checked,
  };
  $('btnEval').disabled = true;
  $('evalCard').style.display = '';
  $('evResult').innerHTML = '';
  $('evStatus').textContent = '运行中';
  $('evStatus').className = 'chip';
  try {
    const { task_id } = await api('/api/evaluate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const t = await pollTask(task_id, (x) => {
      const pct = x.total ? Math.round(x.progress / x.total * 100) : 0;
      $('evBar').style.width = pct + '%';
      $('evMsg').textContent = `${x.message}（${x.progress}/${x.total}，${pct}%）`;
    }, $('btnEval'));
    if (t.status === 'failed') {
      $('evStatus').textContent = '失败';
      $('evStatus').className = 'chip err';
      $('evMsg').textContent = t.error;
    } else {
      $('evStatus').textContent = '完成';
      $('evStatus').className = 'chip ok';
      renderEvalResult(t.result);
    }
  } catch (e) {
    $('evStatus').textContent = '失败';
    $('evStatus').className = 'chip err';
    $('evMsg').textContent = e.message;
    $('btnEval').disabled = false;
  }
});

function renderEvalResult(r) {
  const m = r.metrics;
  let html = `<h3>${r.dataset} / ${r.split} · 阈值 ${r.threshold} · 共 ${m.n} 张</h3>
  <table><thead><tr><th>指标</th><th>IoU</th><th>F1</th><th>Precision</th><th>Recall</th></tr></thead><tbody>
  <tr><td>micro（按像素汇总）</td><td>${fmt(m.micro_iou)}</td><td>${fmt(m.micro_f1)}</td><td>${fmt(m.micro_precision)}</td><td>${fmt(m.micro_recall)}</td></tr>
  <tr><td>macro（按图平均）</td><td>${fmt(m.macro_iou)}</td><td>${fmt(m.macro_f1)}</td><td>${fmt(m.macro_precision)}</td><td>${fmt(m.macro_recall)}</td></tr>
  </tbody></table>
  <p class="hint">平均单张耗时 ${r.avg_ms} ms，总耗时 ${(r.total_ms / 1000).toFixed(1)} s</p>`;
  if (r.boundary) {
    html += `<h3>边界指标</h3>
    <table><thead><tr><th>ODS</th><th>ODS 对应阈值</th><th>OIS</th></tr></thead><tbody>
    <tr><td>${fmt(r.boundary.ods)}</td><td>${r.boundary.ods_threshold.toFixed(2)}</td><td>${fmt(r.boundary.ois)}</td></tr>
    </tbody></table>`;
  }
  $('evResult').innerHTML = html;
}

/* ---------------- 教师 vs 学生 ---------------- */
$('btnCompare').addEventListener('click', async () => {
  const body = {
    dataset: $('cmpDataset').value,
    split: $('cmpSplit').value,
    limit: Number($('cmpLimit').value || 30),
    threshold: Number($('cmpThreshold').value),
  };
  $('btnCompare').disabled = true;
  $('cmpCard').style.display = '';
  $('cmpResult').innerHTML = '';
  $('cmpStatus').textContent = '运行中';
  $('cmpStatus').className = 'chip';
  try {
    const { task_id } = await api('/api/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const t = await pollTask(task_id, (x) => {
      const pct = x.total ? Math.round(x.progress / x.total * 100) : 0;
      $('cmpBar').style.width = pct + '%';
      $('cmpMsg').textContent = `${x.message}（${x.progress}/${x.total}，${pct}%）`;
    }, $('btnCompare'));
    if (t.status === 'failed') {
      $('cmpStatus').textContent = '失败';
      $('cmpStatus').className = 'chip err';
      $('cmpMsg').textContent = t.error;
    } else {
      $('cmpStatus').textContent = '完成';
      $('cmpStatus').className = 'chip ok';
      renderCompareResult(t.result);
    }
  } catch (e) {
    $('cmpStatus').textContent = '失败';
    $('cmpStatus').className = 'chip err';
    $('cmpMsg').textContent = e.message;
    $('btnCompare').disabled = false;
  }
});

function renderCompareResult(r) {
  let html = `<h3>${r.dataset} / ${r.split} · 阈值 ${r.threshold} · 共 ${r.rows[0].metrics.n} 张</h3>
  <table><thead><tr><th>模型</th><th>参数量</th><th>平均耗时(ms)</th><th>micro IoU</th><th>micro F1</th><th>macro IoU</th><th>macro F1</th></tr></thead><tbody>`;
  r.rows.forEach(row => {
    const m = row.metrics;
    html += `<tr><td>${row.label}</td><td>${fmtParams(row.params)}</td><td>${row.avg_ms}</td>
      <td>${fmt(m.micro_iou)}</td><td>${fmt(m.micro_f1)}</td>
      <td>${fmt(m.macro_iou)}</td><td>${fmt(m.macro_f1)}</td></tr>`;
  });
  html += '</tbody></table>';
  if (r.rows.length === 2) {
    const [a, b] = r.rows;
    const speed = a.avg_ms / b.avg_ms;
    const sizeRatio = a.params / b.params;
    html += `<p class="hint">${a.label} 参数量是 ${b.label} 的 ${sizeRatio.toFixed(1)} 倍，
      单张耗时是它的 ${speed.toFixed(1)} 倍；精度差 ${fmt(Math.abs(a.metrics.micro_f1 - b.metrics.micro_f1))}（F1）。</p>`;
  }
  $('cmpResult').innerHTML = html;
}

/* ---------------- 初始化 ---------------- */
(async function init() {
  try {
    const m = await api('/api/models');
    state.models = m.models;
    $('hdrMeta').textContent = `计算设备：${m.device} · 已加载 ${m.models.filter(x => x.loaded).length} 个模型`;
    renderModelCards();
    fillModelSelect($('evModel'));

    const d = await api('/api/datasets');
    state.datasets = d.datasets;
    renderDatasetTable();
    fillDatasetSelect($('dsName'), $('dsSplit'));
    fillDatasetSelect($('evDataset'), $('evSplit'));
    fillDatasetSelect($('cmpDataset'), $('cmpSplit'));
  } catch (e) {
    $('hdrMeta').innerHTML = '<span class="err">初始化失败：' + e.message + '</span>';
  }
})();
