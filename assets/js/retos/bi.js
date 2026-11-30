// Lienzo de BI para los retos: una versión pequeña de Power BI dentro de la página.
// Campos que se arrastran a Eje / Valores / Filtros, medidas escritas en un subconjunto de DAX (ver dax.js) y visuales
// (barras, líneas, tabla, tarjeta). Todo corre en el navegador sobre los CSV del caso; no hay servidor.
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = (n, d = 2) => (Number.isFinite(n) ? n.toLocaleString('es-PE', { maximumFractionDigits: d }) : '—');

function parseCsv(text) {
  const rows = []; let row = [], cur = '', q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) { if (c === '"') { if (text[i + 1] === '"') { cur += '"'; i++; } else q = false; } else cur += c; }
    else if (c === '"') q = true;
    else if (c === ',') { row.push(cur); cur = ''; }
    else if (c === '\n') { row.push(cur); rows.push(row); row = []; cur = ''; }
    else if (c !== '\r') cur += c;
  }
  if (cur !== '' || row.length) { row.push(cur); rows.push(row); }
  return rows;
}

const AGG = { sum: 'SUM', avg: 'AVERAGE', min: 'MIN', max: 'MAX', count: 'COUNT', distinct: 'DISTINCTCOUNT' };
const AGG_LABEL = { sum: 'Suma', avg: 'Promedio', min: 'Mínimo', max: 'Máximo', count: 'Recuento', distinct: 'Recuento distinto' };
const NUM_AGGS = ['sum', 'avg', 'min', 'max', 'count', 'distinct'];
const TXT_AGGS = ['count', 'distinct'];
const CHARTS = [{ id: 'bar', label: 'Barras' }, { id: 'line', label: 'Líneas' }, { id: 'table', label: 'Tabla' }];
const MAX_VALUES = 4;

export async function mountBi(root, cfg, { slug = 'bi', hilo = 'bi', Q = '' } = {}) {
  root.innerHTML = '<p class="rt-bi-msg">Cargando datos…</p>';
  const { parseMeasure, createEngine, DaxError, FUNCTIONS } = await import('./dax.js' + Q);

  /* ------------------------------------------------------------------ datos */
  const tables = [];
  for (const f of cfg.files) {
    const r = await fetch(f.url);
    if (!r.ok) { root.innerHTML = `<p class="rt-bi-msg">No se pudo cargar ${esc(f.name)}.</p>`; return; }
    const rows = parseCsv(await r.text());
    const head = rows.shift().map((h) => h.trim());
    const data = rows.filter((x) => x.length === head.length);
    const cols = head.map((name, k) => {
      const vals = data.map((x) => x[k]);
      return { name, numeric: vals.every((v) => v === '' || /^-?\d*\.?\d+$/.test(v)), distinct: [...new Set(vals)] };
    });
    tables.push({ name: f.name.replace(/\.[^.]+$/, ''), cols, rows: data.map((x) => x.map((v, k) => (cols[k].numeric ? (v === '' ? null : Number(v)) : v))) });
  }
  const engine = createEngine(tables);
  const tbl = (n) => engine.findTable(n);
  const colOf = (t, c) => { const T = tbl(t); const i = T ? engine.findCol(T, c) : -1; return i < 0 ? null : { T, i, col: T.cols[i] }; };

  /* ------------------------------------------------------------------ estado (se guarda en el navegador) */
  // Las medidas DAX son de toda la historia (las creadas en un caso sirven en el siguiente); el visual es de cada caso.
  const KEY = 'retos:bi:' + slug, MKEY = 'retos:bi:medidas:' + hilo;
  let st = { axis: null, values: [], filters: [], chart: 'bar', order: 'orig', measures: [], editing: null, menu: '' };
  try {
    const ms = JSON.parse(localStorage.getItem(MKEY) || '[]');
    st.measures = (Array.isArray(ms) ? ms : []).filter((m) => m && m.id && m.src);
    const s = JSON.parse(localStorage.getItem(KEY) || 'null');
    if (s && typeof s === 'object') {
      st.axis = s.axis && colOf(s.axis.t, s.axis.c) ? s.axis : null;
      st.values = (s.values || []).filter((v) => (v.k === 'm' ? st.measures.some((m) => m.id === v.id) : colOf(v.t, v.c)));
      st.filters = (s.filters || []).filter((f) => colOf(f.t, f.c)).map((f) => ({ ...f, sel: f.sel || [] }));
      st.chart = ['bar', 'line', 'table'].includes(s.chart) ? s.chart : 'bar'; st.order = ['orig', 'asc', 'desc'].includes(s.order) ? s.order : 'orig';
    }
  } catch { /* estado nuevo */ }
  const save = () => {
    try {
      localStorage.setItem(KEY, JSON.stringify({ axis: st.axis, values: st.values, filters: st.filters, chart: st.chart, order: st.order }));
      localStorage.setItem(MKEY, JSON.stringify(st.measures));
    } catch { /* sin almacenamiento */ }
  };
  let mseq = st.measures.reduce((a, m) => Math.max(a, Number(String(m.id).slice(1)) || 0), 0);
  const measureById = (id) => st.measures.find((m) => m.id === id);

  /* ------------------------------------------------------------------ cálculo */
  function compiled() {
    const map = new Map(), errs = {};
    for (const m of st.measures) {
      try { const p = parseMeasure(m.src); m.name = p.name; map.set(p.name.toLowerCase(), { ast: p.ast }); } catch (e) { errs[m.id] = e.message; }
    }
    return { map, errs };
  }
  const valueLabel = (v) => (v.k === 'm' ? measureById(v.id)?.name || 'medida' : `${AGG_LABEL[v.agg]} de ${v.c}`);
  function fmtOf(v) {
    if (v.k === 'm') {
      const f = measureById(v.id)?.fmt;
      if (f === 'pct') return (x) => `${fmt(x * 100, 2)} %`;
      if (f === 'int') return (x) => fmt(Math.round(x), 0);
      return (x) => fmt(x, 2);
    }
    return ['count', 'distinct'].includes(v.agg) ? (x) => fmt(x, 0) : (x) => fmt(x, 2);
  }
  function compute() {
    const errors = new Set(); const { map, errs } = compiled();
    for (const v of st.values) if (v.k === 'm' && errs[v.id]) errors.add(`${valueLabel(v)}: ${errs[v.id]}`);
    const base = new Map();
    for (const f of st.filters) {
      if (!f.sel.length) continue;
      const c = colOf(f.t, f.c), set = new Set(f.sel);
      base.set(`${c.T.name}|${c.i}`, { t: c.T, ci: c.i, test: (x) => x != null && set.has(String(x)) });
    }
    const evalV = (v, filters) => {
      try {
        if (v.k === 'm') { const m = map.get((measureById(v.id)?.name || '').toLowerCase()); return m ? engine.evaluate(m.ast, filters, map) : null; }
        const ast = { t: 'call', fn: AGG[v.agg], args: [{ t: 'col', table: v.t, name: v.c }] };
        return engine.evaluate(ast, filters, map);
      } catch (e) { errors.add(`${valueLabel(v)}: ${e.message}`); return null; }
    };
    let rows;
    if (!st.axis) rows = [{ k: 'Total', vals: st.values.map((v) => evalV(v, base)) }];
    else {
      const c = colOf(st.axis.t, st.axis.c);
      const cats = [...new Set(engine.rowsOf(c.T, base).map((r) => r[c.i]).filter((x) => x != null).map(String))];
      rows = cats.map((cat) => {
        const fl = new Map(base); fl.set(`${c.T.name}|${c.i}`, { t: c.T, ci: c.i, test: (x) => String(x) === cat });
        return { k: cat, vals: st.values.map((v) => evalV(v, fl)) };
      }).filter((r) => r.vals.some((x) => x != null));
      if (st.order !== 'orig') rows.sort((a, b) => (st.order === 'asc' ? 1 : -1) * ((a.vals[0] ?? -Infinity) - (b.vals[0] ?? -Infinity)));
    }
    return { rows, errors: [...errors] };
  }

  /* ------------------------------------------------------------------ gráficos (SVG) */
  function chartBar(items, f) {
    const max = Math.max(...items.map((i) => i.v), 0) || 1;
    if (items.length > 8) {
      const rh = 26, W = 640, L = 110, H = items.length * rh + 14;
      return `<svg viewBox="0 0 ${W} ${H}" class="rt-svg" role="img" aria-label="Gráfico de barras">${items.map((it, i) => {
        const w = Math.max(0, (it.v / max) * (W - L - 90)), y = 8 + i * rh;
        return `<text x="${L - 8}" y="${y + 15}" text-anchor="end" class="rt-lb">${esc(it.k)}</text><rect x="${L}" y="${y + 3}" width="${w}" height="${rh - 9}" rx="4" class="rt-bar"/><text x="${L + w + 6}" y="${y + 15}" class="rt-val">${esc(f(it.v))}</text>`;
      }).join('')}</svg>`;
    }
    const W = 640, H = 290, T0 = 28, B = 46, L = 14, R = 14, bw = (W - L - R) / items.length;
    return `<svg viewBox="0 0 ${W} ${H}" class="rt-svg" role="img" aria-label="Gráfico de barras"><line x1="${L}" y1="${H - B}" x2="${W - R}" y2="${H - B}" class="rt-axis"/>${items.map((it, i) => {
      const h = Math.max(0, (it.v / max) * (H - B - T0)), x = L + i * bw + bw * 0.18;
      return `<rect x="${x}" y="${H - B - h}" width="${bw * 0.64}" height="${h}" rx="4" class="rt-bar"/><text x="${x + bw * 0.32}" y="${H - B - h - 7}" text-anchor="middle" class="rt-val">${esc(f(it.v))}</text><text x="${x + bw * 0.32}" y="${H - B + 18}" text-anchor="middle" class="rt-lb">${esc(it.k)}</text>`;
    }).join('')}</svg>`;
  }
  function chartLine(items, f) {
    const vals = items.map((i) => i.v), hi = Math.max(...vals), lo = Math.min(...vals), span = hi - lo || 1;
    const W = 640, H = 290, T0 = 34, B = 46, L = 34, R = 34, step = items.length > 1 ? (W - L - R) / (items.length - 1) : 0;
    const pts = items.map((it, i) => [L + i * step, T0 + (1 - (it.v - lo) / span) * (H - B - T0 - 10)]);
    return `<svg viewBox="0 0 ${W} ${H}" class="rt-svg" role="img" aria-label="Gráfico de líneas"><line x1="${L - 12}" y1="${H - B}" x2="${W - R + 12}" y2="${H - B}" class="rt-axis"/><polyline points="${pts.map((p) => p.join(',')).join(' ')}" class="rt-line"/>${pts.map((p, i) => `<circle cx="${p[0]}" cy="${p[1]}" r="4.5" class="rt-dot"/><text x="${p[0]}" y="${p[1] - 11}" text-anchor="middle" class="rt-val">${esc(f(items[i].v))}</text><text x="${p[0]}" y="${H - B + 18}" text-anchor="middle" class="rt-lb">${esc(items[i].k)}</text>`).join('')}</svg>`;
  }

  /* ------------------------------------------------------------------ visual central */
  const $v = () => root.querySelector('[data-view]');
  function renderView() {
    const el = $v(); if (!el) return;
    if (!st.values.length) {
      el.innerHTML = '<div class="rt-b2-empty"><b>Arma tu visual</b><p>Arrastra un campo numérico (o una medida) a <i>Valores</i>. Después arrastra un campo de texto a <i>Eje</i> para desglosarlo, o a <i>Filtros</i> para segmentar.</p><p class="rt-b2-hint">Si no puedes arrastrar (celular), toca un campo y elige adónde va.</p></div>';
      return;
    }
    const { rows, errors } = compute();
    const labels = st.values.map(valueLabel), f0 = fmtOf(st.values[0]);
    const err = errors.length ? `<div class="rt-b2-err" role="alert">${errors.map((e) => `<p>${esc(e)}</p>`).join('')}</div>` : '';
    let body;
    if (!st.axis) {
      body = `<div class="rt-kpis">${st.values.map((v, i) => `<div class="rt-card-kpi"><span>${esc(labels[i])}</span><strong>${rows[0].vals[i] == null ? '—' : esc(fmtOf(v)(rows[0].vals[i]))}</strong></div>`).join('')}</div>`;
    } else if (!rows.length) {
      body = '<p class="rt-bi-msg">Sin datos con esos filtros.</p>';
    } else if (st.chart === 'table') {
      body = `<table class="rt-bi-table"><thead><tr><th>${esc(st.axis.c)}</th>${labels.map((l) => `<th>${esc(l)}</th>`).join('')}</tr></thead><tbody>${rows.map((r) => `<tr><td>${esc(r.k)}</td>${r.vals.map((x, i) => `<td>${x == null ? '—' : esc(fmtOf(st.values[i])(x))}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
    } else {
      const items = rows.map((r) => ({ k: r.k, v: r.vals[0] })).filter((i) => Number.isFinite(i.v));
      body = items.length ? (st.chart === 'line' ? chartLine(items, f0) : chartBar(items, f0)) + (st.values.length > 1 ? '<p class="rt-b2-hint">El gráfico muestra la primera medida. Cambia a Tabla para ver todas.</p>' : '') : '<p class="rt-bi-msg">La medida no devuelve valores para este eje.</p>';
    }
    el.innerHTML = `<p class="rt-bi-title">${esc(labels.join(' · '))}${st.axis ? ' por ' + esc(st.axis.c) : ''}</p>${err}${body}`;
  }

  /* ------------------------------------------------------------------ campos (izquierda) */
  const dragData = (o) => esc(JSON.stringify(o));
  function renderFields() {
    const el = root.querySelector('[data-fields]'); if (!el) return;
    const { errs } = compiled();
    const open = st.menu;
    const menuFor = (key, isNum, isMeasure) => (open === key ? `<div class="rt-fmenu"><span>Añadir a:</span>${isMeasure ? '' : '<button type="button" data-addto="axis">Eje</button>'}<button type="button" data-addto="values">Valores</button>${isMeasure ? '' : '<button type="button" data-addto="filters">Filtros</button>'}</div>` : '');
    el.innerHTML = '<h4>Campos</h4>' + tables.map((T) => `<div class="rt-ftable"><b>${esc(T.name)}</b>${T.cols.map((c) => {
      const key = `c|${T.name}|${c.name}`;
      return `<div class="rt-field-wrap"><div class="rt-field" draggable="true" data-drag="${dragData({ k: 'col', t: T.name, c: c.name })}" data-menu="${esc(key)}" role="button" tabindex="0"><i>${c.numeric ? 'Σ' : 'Aa'}</i><span>${esc(c.name)}</span></div>${menuFor(key, c.numeric, false)}</div>`;
    }).join('')}</div>`).join('')
      + `<div class="rt-ftable"><b>Medidas</b>${st.measures.length ? st.measures.map((m) => {
        const key = `m|${m.id}`;
        return `<div class="rt-field-wrap"><div class="rt-field rt-field-m${errs[m.id] ? ' bad' : ''}" draggable="true" data-drag="${dragData({ k: 'm', id: m.id })}" data-menu="${key}" role="button" tabindex="0"><i>ƒ</i><span>${esc(m.name || 'medida')}</span><span class="rt-fact"><button type="button" data-edit="${m.id}" aria-label="Editar medida" title="Editar">✎</button><button type="button" data-del="${m.id}" aria-label="Borrar medida" title="Borrar">×</button></span></div>${menuFor(key, true, true)}</div>`;
      }).join('') : '<p class="rt-b2-hint">Aún no creaste ninguna. Usa «Nueva medida» abajo.</p>'}</div>`;
  }

  /* ------------------------------------------------------------------ zonas (derecha): Eje, Valores, Filtros */
  function renderWells() {
    const el = root.querySelector('[data-wells]'); if (!el) return;
    const axis = st.axis ? `<div class="rt-chip2"><span>${esc(st.axis.c)}</span><button type="button" data-rm="axis" aria-label="Quitar el eje">×</button></div>` : '<p class="rt-well-ph">Suelta aquí un campo</p>';
    const vals = st.values.length ? st.values.map((v, i) => `<div class="rt-chip2">${v.k === 'm'
      ? `<span><i>ƒ</i> ${esc(valueLabel(v))}</span>`
      : `<select data-agg="${i}" aria-label="Agregación de ${esc(v.c)}">${(colOf(v.t, v.c).col.numeric ? NUM_AGGS : TXT_AGGS).map((a) => `<option value="${a}"${a === v.agg ? ' selected' : ''}>${AGG_LABEL[a]}</option>`).join('')}</select><span>${esc(v.c)}</span>`}<button type="button" data-rm="v${i}" aria-label="Quitar">×</button></div>`).join('') : '<p class="rt-well-ph">Suelta aquí un campo o una medida</p>';
    const fils = st.filters.length ? st.filters.map((f, i) => {
      const c = colOf(f.t, f.c);
      return `<div class="rt-bi-filter"><div class="rt-bi-fh"><b>${esc(f.c)}</b><button type="button" data-rm="f${i}">Quitar</button></div><div class="rt-bi-chips">${c.col.distinct.map((v) => `<button type="button" data-chip="${i}" data-val="${esc(v)}" class="${f.sel.includes(v) ? 'on' : ''}">${esc(v)}</button>`).join('')}</div></div>`;
    }).join('') : '<p class="rt-well-ph">Suelta aquí un campo de texto</p>';
    el.innerHTML = `<h4>Eje</h4><div class="rt-well" data-well="axis">${axis}</div>
      <h4>Valores</h4><div class="rt-well" data-well="values">${vals}</div>
      <h4>Filtros</h4><div class="rt-well" data-well="filters">${fils}</div>
      <h4>Visual</h4><div class="rt-bi-seg3">${CHARTS.map((c) => `<button type="button" data-chart="${c.id}" class="${st.chart === c.id ? 'on' : ''}">${c.label}</button>`).join('')}</div>
      <label class="rt-b2-order">Orden<select data-order><option value="orig"${st.order === 'orig' ? ' selected' : ''}>Original</option><option value="desc"${st.order === 'desc' ? ' selected' : ''}>Mayor a menor</option><option value="asc"${st.order === 'asc' ? ' selected' : ''}>Menor a mayor</option></select></label>
      <p class="rt-b2-toast" data-toast role="status"></p>`;
  }

  /* ------------------------------------------------------------------ medidas DAX (abajo) */
  let editor = null;
  const EXAMPLE = `Disponibilidad =\nDIVIDE(\n    SUM(${tables[0].name}[${(tables[0].cols.find((c) => c.numeric) || tables[0].cols[0]).name}]),\n    SUM(${tables[0].name}[${(tables[0].cols.filter((c) => c.numeric)[1] || tables[0].cols[0]).name}])\n)`;
  async function openEditor(m) {
    st.editing = { id: m ? m.id : null, src: m ? m.src : EXAMPLE, fmt: m ? m.fmt || 'auto' : 'auto', err: '' };
    renderMeasures();
    const host = root.querySelector('[data-dax-editor]');
    const { createEditor } = await import('../../vendor/sqleditor.mjs' + Q);
    editor = createEditor(host, st.editing.src, { onRun: () => saveMeasure(), onChange: (v) => { st.editing.src = v; } });
    editor.focus();
  }
  function saveMeasure() {
    const e = st.editing; if (!e) return;
    e.src = editor ? editor.getValue() : e.src; e.fmt = root.querySelector('[data-dax-fmt]')?.value || 'auto';
    try {
      const p = parseMeasure(e.src);
      const dup = st.measures.some((m) => m.id !== e.id && m.name.toLowerCase() === p.name.toLowerCase());
      if (dup) throw new DaxError(`Ya existe una medida llamada «${p.name}».`);
      if (tables.some((T) => T.cols.some((c) => c.name.toLowerCase() === p.name.toLowerCase()))) throw new DaxError(`«${p.name}» ya es el nombre de una columna. Elige otro nombre.`);
      // se prueba una vez sin filtros para mostrar los errores de inmediato, como hace Power BI al crear la medida
      const map = compiled().map; map.set(p.name.toLowerCase(), { ast: p.ast });
      engine.evaluate(p.ast, new Map(), map);
      const rec = { id: e.id || `m${++mseq}`, name: p.name, src: e.src, fmt: e.fmt };
      const k = st.measures.findIndex((m) => m.id === rec.id);
      if (k >= 0) st.measures[k] = rec; else { st.measures.push(rec); st.values.push({ k: 'm', id: rec.id }); st.values = st.values.slice(-MAX_VALUES); }
      st.editing = null; editor = null; save(); renderAll();
    } catch (err) {
      e.err = err instanceof DaxError ? err.message : `Error inesperado: ${err.message}`;
      const box = root.querySelector('[data-dax-err]'); if (box) { box.textContent = e.err; box.hidden = false; }
    }
  }
  function renderMeasures() {
    const el = root.querySelector('[data-measures]'); if (!el) return;
    const guide = `<details class="rt-guide"><summary>Guía rápida de DAX</summary><div>${Object.entries(FUNCTIONS).map(([g, fs]) => `<p><b>${esc(g)}:</b> ${fs.map((f) => `<code>${esc(f)}</code>`).join(' ')}</p>`).join('')}
      <p>Columnas: <code>${esc(tables[0].name)}[columna]</code>. Una medida se escribe como <code>Nombre = expresión</code>. Comentarios con <code>//</code>.</p>
      <p>Ejemplos: <code>CALCULATE(SUM(t[a]), t[b] = "x")</code> · <code>COUNTROWS(FILTER(t, t[a] &lt; 50))</code> · <code>DIVIDE(SUM(t[a]), CALCULATE(SUM(t[a]), ALL(t[b])))</code></p>
      <p class="rt-b2-hint">Es un simulador con un subconjunto de DAX: no hay relaciones entre tablas ni columnas calculadas.</p></div></details>`;
    if (!st.editing) {
      el.innerHTML = `<div class="rt-b2-mhead"><h4>Medidas (DAX)</h4><button type="button" class="rt-btn rt-btn-run" data-newm>+ Nueva medida</button></div>${guide}`;
      return;
    }
    const e = st.editing;
    el.innerHTML = `<div class="rt-b2-mhead"><h4>${e.id ? 'Editar medida' : 'Nueva medida'}</h4>
      <span class="rt-b2-mbtns"><label>Formato <select data-dax-fmt><option value="auto"${e.fmt === 'auto' ? ' selected' : ''}>Número</option><option value="pct"${e.fmt === 'pct' ? ' selected' : ''}>Porcentaje (0.9 → 90 %)</option><option value="int"${e.fmt === 'int' ? ' selected' : ''}>Entero</option></select></label>
      <button type="button" class="rt-btn rt-btn-run" data-savem>Guardar medida</button><button type="button" class="rt-btn rt-btn-ghost" data-cancelm>Cancelar</button></span></div>
      <div class="rt-b2-editor" data-dax-editor></div><p class="rt-b2-err2" data-dax-err ${e.err ? '' : 'hidden'}>${esc(e.err)}</p>${guide}`;
  }

  /* ------------------------------------------------------------------ acciones */
  const toast = (m) => { const t = root.querySelector('[data-toast]'); if (t) { t.textContent = m; setTimeout(() => { if (t.textContent === m) t.textContent = ''; }, 4000); } };
  function addTo(well, it) {
    if (it.k === 'm') {
      if (well !== 'values') { renderWells(); return toast('Las medidas se arrastran a Valores.'); }
      if (st.values.some((v) => v.k === 'm' && v.id === it.id)) return toast('Esa medida ya está en Valores.');
      if (st.values.length >= MAX_VALUES) return toast(`Máximo ${MAX_VALUES} valores.`);
      st.values.push({ k: 'm', id: it.id });
    } else {
      const c = colOf(it.t, it.c); if (!c) return;
      if (well === 'axis') { if (c.col.distinct.length > 40) return toast('Ese campo tiene demasiados valores distintos para usarlo como eje.'); st.axis = { t: it.t, c: it.c }; }
      else if (well === 'values') {
        if (st.values.length >= MAX_VALUES) return toast(`Máximo ${MAX_VALUES} valores.`);
        st.values.push({ k: 'col', t: it.t, c: it.c, agg: c.col.numeric ? 'sum' : 'distinct' });
      } else if (well === 'filters') {
        if (c.col.numeric || c.col.distinct.length > 30) return toast('Los filtros se hacen con campos de texto con pocos valores.');
        if (st.filters.some((f) => f.t === it.t && f.c === it.c)) return toast('Ya filtras por ese campo.');
        st.filters.push({ t: it.t, c: it.c, sel: [] });
      }
    }
    st.menu = ''; save(); renderAll();
  }
  function renderAll() { renderFields(); renderWells(); renderView(); if (!st.editing) renderMeasures(); }

  root.innerHTML = `<div class="rt-b2">
    <aside class="rt-b2-fields" data-fields></aside>
    <section class="rt-b2-canvas" data-well="auto"><div class="rt-bi-view" data-view></div></section>
    <aside class="rt-b2-wells" data-wells></aside>
    <section class="rt-b2-measures" data-measures></section>
  </div>`;
  renderAll();

  /* ------------------------------------------------------------------ eventos */
  root.addEventListener('dragstart', (e) => {
    const d = e.target.closest?.('[data-drag]'); if (!d) return;
    e.dataTransfer.setData('text/plain', d.dataset.drag); e.dataTransfer.effectAllowed = 'copy';
  });
  root.addEventListener('dragover', (e) => { const w = e.target.closest?.('[data-well]'); if (w) { e.preventDefault(); w.classList.add('over'); } });
  root.addEventListener('dragleave', (e) => { e.target.closest?.('[data-well]')?.classList.remove('over'); });
  root.addEventListener('drop', (e) => {
    const w = e.target.closest?.('[data-well]'); if (!w) return;
    e.preventDefault(); w.classList.remove('over');
    let it; try { it = JSON.parse(e.dataTransfer.getData('text/plain')); } catch { return; }
    let well = w.dataset.well;
    if (well === 'auto') well = it.k === 'm' ? 'values' : colOf(it.t, it.c)?.col.numeric ? 'values' : 'axis';   // soltar sobre el visual: elige lo habitual
    addTo(well, it);
  });
  root.addEventListener('click', (e) => {
    const b = e.target.closest('button, [data-menu]'); if (!b) return;
    if (b.dataset.edit) { e.stopPropagation(); openEditor(measureById(b.dataset.edit)); return; }
    if (b.dataset.del) {
      e.stopPropagation(); const m = measureById(b.dataset.del);
      if (m && confirm(`¿Borrar la medida «${m.name}»?`)) { st.measures = st.measures.filter((x) => x.id !== m.id); st.values = st.values.filter((v) => !(v.k === 'm' && v.id === m.id)); save(); renderAll(); }
      return;
    }
    if (b.dataset.menu) { st.menu = st.menu === b.dataset.menu ? '' : b.dataset.menu; renderFields(); return; }
    if (b.dataset.addto) {
      const [k, a, c] = st.menu.split('|');
      addTo(b.dataset.addto, k === 'm' ? { k: 'm', id: a } : { k: 'col', t: a, c }); return;
    }
    if (b.dataset.rm) {
      const r = b.dataset.rm;
      if (r === 'axis') st.axis = null; else if (r[0] === 'v') st.values.splice(Number(r.slice(1)), 1); else if (r[0] === 'f') st.filters.splice(Number(r.slice(1)), 1);
      save(); renderAll(); return;
    }
    if (b.dataset.chip !== undefined) {
      const f = st.filters[Number(b.dataset.chip)], v = b.dataset.val;
      f.sel = f.sel.includes(v) ? f.sel.filter((x) => x !== v) : [...f.sel, v]; save(); renderWells(); renderView(); return;
    }
    if (b.dataset.chart) { st.chart = b.dataset.chart; save(); renderWells(); renderView(); return; }
    if (b.dataset.newm !== undefined) { openEditor(null); return; }
    if (b.dataset.savem !== undefined) { saveMeasure(); return; }
    if (b.dataset.cancelm !== undefined) { st.editing = null; editor = null; renderMeasures(); }
  });
  root.addEventListener('keydown', (e) => { if ((e.key === 'Enter' || e.key === ' ') && e.target.matches?.('[data-menu]')) { e.preventDefault(); e.target.click(); } });
  root.addEventListener('change', (e) => {
    const el = e.target;
    if (el.dataset.agg !== undefined) { st.values[Number(el.dataset.agg)].agg = el.value; save(); renderView(); }
    else if (el.dataset.order !== undefined) { st.order = el.value; save(); renderView(); }
  });
}
