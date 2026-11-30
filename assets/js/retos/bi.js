// Constructor de visuales para los retos de BI: una versión pequeña de Power BI dentro de la página.
// El visitante elige eje, medida (agregación o razón de sumas), filtros y tipo de gráfico, y lee la respuesta del visual.
// Todo corre en el navegador sobre los CSV del caso; no hay servidor.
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

const AGGS = [
  { id: 'sum', label: 'Suma', num: true },
  { id: 'avg', label: 'Promedio', num: true },
  { id: 'min', label: 'Mínimo', num: true },
  { id: 'max', label: 'Máximo', num: true },
  { id: 'count', label: 'Conteo de filas', num: false },
  { id: 'distinct', label: 'Conteo distinto', num: false },
];
const CHARTS = [{ id: 'bar', label: 'Barras' }, { id: 'line', label: 'Líneas' }, { id: 'table', label: 'Tabla' }];

export async function mountBi(root, cfg) {
  root.innerHTML = '<p class="rt-bi-msg">Cargando datos…</p>';
  const tables = [];
  for (const f of cfg.files) {
    const r = await fetch(f.url);
    if (!r.ok) { root.innerHTML = `<p class="rt-bi-msg">No se pudo cargar ${esc(f.name)}.</p>`; return; }
    const rows = parseCsv(await r.text());
    const head = rows.shift().map((h) => h.trim());
    const data = rows.filter((x) => x.length === head.length);
    const cols = head.map((name, k) => {
      const vals = data.map((x) => x[k]);
      const numeric = vals.every((v) => v === '' || /^-?\d*\.?\d+$/.test(v));
      return { name, k, numeric, distinct: [...new Set(vals)] };
    });
    tables.push({ name: f.name.replace(/\.[^.]+$/, ''), cols, rows: data.map((x) => x.map((v, k) => (cols[k].numeric ? (v === '' ? null : Number(v)) : v))) });
  }

  const st = { t: 0, axis: '', mtype: 'agg', agg: 'sum', field: '', num: '', den: '', pct: true, chart: 'bar', order: 'orig', filters: {} };
  const T = () => tables[st.t];
  const numCols = () => T().cols.filter((c) => c.numeric);
  const catCols = () => T().cols.filter((c) => !c.numeric && c.distinct.length <= 30);
  function resetTable() {
    st.axis = ''; st.filters = {}; st.field = numCols()[0]?.name || ''; st.num = numCols()[0]?.name || ''; st.den = (numCols()[1] || numCols()[0])?.name || '';
  }
  resetTable();

  /* ------------------------------------------------------------------ cálculo */
  const idx = (name) => T().cols.find((c) => c.name === name)?.k;
  function filtered() {
    const act = Object.entries(st.filters).filter(([, s]) => s.size);
    return T().rows.filter((r) => act.every(([f, s]) => s.has(String(r[idx(f)]))));
  }
  function measure(rows) {
    if (st.mtype === 'ratio') {
      const a = rows.reduce((t, r) => t + (r[idx(st.num)] || 0), 0), b = rows.reduce((t, r) => t + (r[idx(st.den)] || 0), 0);
      return b ? (a / b) * (st.pct ? 100 : 1) : NaN;
    }
    const k = idx(st.field);
    if (st.agg === 'count') return rows.length;
    if (st.agg === 'distinct') return new Set(rows.map((r) => r[k])).size;
    const v = rows.map((r) => r[k]).filter((x) => x != null);
    if (!v.length) return NaN;
    if (st.agg === 'sum') return v.reduce((a, b) => a + b, 0);
    if (st.agg === 'avg') return v.reduce((a, b) => a + b, 0) / v.length;
    if (st.agg === 'min') return Math.min(...v);
    return Math.max(...v);
  }
  const measureName = () => (st.mtype === 'ratio' ? `${st.num} ÷ ${st.den}${st.pct ? ' (%)' : ''}` : `${AGGS.find((a) => a.id === st.agg).label}${st.agg === 'count' ? '' : ' de ' + st.field}`);
  function series() {
    const rows = filtered();
    if (!st.axis) return { rows: rows.length, items: [{ k: measureName(), v: measure(rows) }] };
    const g = new Map(); const k = idx(st.axis);
    for (const r of rows) { const key = String(r[k]); if (!g.has(key)) g.set(key, []); g.get(key).push(r); }
    let items = [...g].map(([key, rs]) => ({ k: key, v: measure(rs) }));
    if (st.order === 'desc') items.sort((a, b) => b.v - a.v);
    if (st.order === 'asc') items.sort((a, b) => a.v - b.v);
    return { rows: rows.length, items };
  }

  /* ------------------------------------------------------------------ gráficos (SVG) */
  function chartBar(items) {
    const max = Math.max(...items.map((i) => i.v), 0) || 1;
    if (items.length > 8) { // horizontales
      const rh = 26, W = 640, L = 110, H = items.length * rh + 14;
      return `<svg viewBox="0 0 ${W} ${H}" class="rt-svg" role="img" aria-label="Gráfico de barras">${items.map((it, i) => {
        const w = Math.max(0, (it.v / max) * (W - L - 70)), y = 8 + i * rh;
        return `<text x="${L - 8}" y="${y + 15}" text-anchor="end" class="rt-lb">${esc(it.k)}</text><rect x="${L}" y="${y + 3}" width="${w}" height="${rh - 9}" rx="4" class="rt-bar"/><text x="${L + w + 6}" y="${y + 15}" class="rt-val">${fmt(it.v)}</text>`;
      }).join('')}</svg>`;
    }
    const W = 640, H = 290, T0 = 28, B = 46, L = 14, R = 14, bw = (W - L - R) / items.length;
    return `<svg viewBox="0 0 ${W} ${H}" class="rt-svg" role="img" aria-label="Gráfico de barras"><line x1="${L}" y1="${H - B}" x2="${W - R}" y2="${H - B}" class="rt-axis"/>${items.map((it, i) => {
      const h = Math.max(0, (it.v / max) * (H - B - T0)), x = L + i * bw + bw * 0.18;
      return `<rect x="${x}" y="${H - B - h}" width="${bw * 0.64}" height="${h}" rx="4" class="rt-bar"/><text x="${x + bw * 0.32}" y="${H - B - h - 7}" text-anchor="middle" class="rt-val">${fmt(it.v)}</text><text x="${x + bw * 0.32}" y="${H - B + 18}" text-anchor="middle" class="rt-lb">${esc(it.k)}</text>`;
    }).join('')}</svg>`;
  }
  function chartLine(items) {
    const vals = items.map((i) => i.v).filter(Number.isFinite);
    const hi = Math.max(...vals), lo = Math.min(...vals), span = hi - lo || 1;
    const W = 640, H = 290, T0 = 34, B = 46, L = 30, R = 30, step = items.length > 1 ? (W - L - R) / (items.length - 1) : 0;
    const pts = items.map((it, i) => [L + i * step, T0 + (1 - (it.v - lo) / span) * (H - B - T0 - 10)]);
    return `<svg viewBox="0 0 ${W} ${H}" class="rt-svg" role="img" aria-label="Gráfico de líneas"><line x1="${L - 10}" y1="${H - B}" x2="${W - R + 10}" y2="${H - B}" class="rt-axis"/><polyline points="${pts.map((p) => p.join(',')).join(' ')}" class="rt-line"/>${pts.map((p, i) => `<circle cx="${p[0]}" cy="${p[1]}" r="4.5" class="rt-dot"/><text x="${p[0]}" y="${p[1] - 11}" text-anchor="middle" class="rt-val">${fmt(items[i].v)}</text><text x="${p[0]}" y="${H - B + 18}" text-anchor="middle" class="rt-lb">${esc(items[i].k)}</text>`).join('')}</svg>`;
  }
  function chartTable(items) {
    return `<table class="rt-bi-table"><thead><tr><th>${esc(st.axis || 'Total')}</th><th>${esc(measureName())}</th></tr></thead><tbody>${items.map((i) => `<tr><td>${esc(i.k)}</td><td>${fmt(i.v)}</td></tr>`).join('')}</tbody></table>`;
  }

  /* ------------------------------------------------------------------ interfaz */
  const opts = (list, cur, get = (x) => x) => list.map((x) => `<option value="${esc(get(x))}"${get(x) === cur ? ' selected' : ''}>${esc(get(x))}</option>`).join('');
  function render() {
    const s = series();
    const numeric = numCols(), cats = catCols();
    const fl = Object.keys(st.filters);
    const free = cats.filter((c) => !fl.includes(c.name));
    const visual = !st.axis
      ? `<div class="rt-card-kpi"><span>${esc(s.items[0].k)}</span><strong>${fmt(s.items[0].v)}</strong><small>${s.rows} filas consideradas</small></div>`
      : st.chart === 'line' ? chartLine(s.items) : st.chart === 'table' ? chartTable(s.items) : chartBar(s.items);
    root.innerHTML = `
      <div class="rt-bi-grid">
        <div class="rt-bi-side">
          ${tables.length > 1 ? `<label>Tabla<select data-f="t">${tables.map((t, i) => `<option value="${i}"${i === st.t ? ' selected' : ''}>${esc(t.name)}</option>`).join('')}</select></label>` : ''}
          <label>Eje (agrupar por)<select data-f="axis"><option value="">(ninguno: un solo valor)</option>${opts(T().cols.filter((c) => c.distinct.length <= 40), st.axis, (c) => c.name)}</select></label>
          <div class="rt-bi-seg" role="group" aria-label="Tipo de medida"><button type="button" data-f="mtype" data-v="agg" class="${st.mtype === 'agg' ? 'on' : ''}">Agregación</button><button type="button" data-f="mtype" data-v="ratio" class="${st.mtype === 'ratio' ? 'on' : ''}">Razón de sumas</button></div>
          ${st.mtype === 'agg'
            ? `<label>Función<select data-f="agg">${AGGS.map((a) => `<option value="${a.id}"${a.id === st.agg ? ' selected' : ''}>${a.label}</option>`).join('')}</select></label>${['count'].includes(st.agg) ? '' : `<label>Campo<select data-f="field">${opts(st.agg === 'distinct' ? T().cols : numeric, st.field, (c) => c.name)}</select></label>`}`
            : `<label>Numerador (suma de)<select data-f="num">${opts(numeric, st.num, (c) => c.name)}</select></label><label>Denominador (suma de)<select data-f="den">${opts(numeric, st.den, (c) => c.name)}</select></label><label class="rt-check"><input type="checkbox" data-f="pct"${st.pct ? ' checked' : ''}> Mostrar como porcentaje (×100)</label>`}
          ${st.axis ? `<div class="rt-bi-row"><label>Gráfico<select data-f="chart">${CHARTS.map((c) => `<option value="${c.id}"${c.id === st.chart ? ' selected' : ''}>${c.label}</option>`).join('')}</select></label><label>Orden<select data-f="order"><option value="orig"${st.order === 'orig' ? ' selected' : ''}>Original</option><option value="desc"${st.order === 'desc' ? ' selected' : ''}>Mayor a menor</option><option value="asc"${st.order === 'asc' ? ' selected' : ''}>Menor a mayor</option></select></label></div>` : ''}
          <div class="rt-bi-filters"><h4>Segmentaciones</h4>
            ${fl.map((f) => `<div class="rt-bi-filter"><div class="rt-bi-fh"><b>${esc(f)}</b><button type="button" data-rm="${esc(f)}" aria-label="Quitar filtro ${esc(f)}">Quitar</button></div><div class="rt-bi-chips">${T().cols.find((c) => c.name === f).distinct.map((v) => `<button type="button" data-chip="${esc(f)}" data-val="${esc(v)}" class="${st.filters[f].has(v) ? 'on' : ''}">${esc(v)}</button>`).join('')}</div></div>`).join('')}
            ${free.length ? `<label>Agregar filtro<select data-add><option value="">Elegir campo…</option>${free.map((c) => `<option value="${esc(c.name)}">${esc(c.name)}</option>`).join('')}</select></label>` : ''}
          </div>
        </div>
        <div class="rt-bi-view"><p class="rt-bi-title">${esc(st.axis ? measureName() + ' por ' + st.axis : measureName())}</p>${visual}</div>
      </div>`;
  }

  root.addEventListener('change', (e) => {
    const el = e.target;
    if (el.dataset.add !== undefined) { if (el.value) st.filters[el.value] = new Set(); render(); return; }
    const f = el.dataset.f; if (!f) return;
    if (f === 't') { st.t = Number(el.value); resetTable(); }
    else if (f === 'pct') st.pct = el.checked;
    else st[f] = el.value;
    render();
  });
  root.addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    if (b.dataset.f === 'mtype') { st.mtype = b.dataset.v; render(); }
    else if (b.dataset.chip) { const s = st.filters[b.dataset.chip]; s.has(b.dataset.val) ? s.delete(b.dataset.val) : s.add(b.dataset.val); render(); }
    else if (b.dataset.rm) { delete st.filters[b.dataset.rm]; render(); }
  });
  render();
}
