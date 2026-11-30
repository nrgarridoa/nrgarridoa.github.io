// Hoja de cálculo para los retos de Excel: cuadrícula editable con barra de fórmulas, referencias, rangos,
// relleno hacia abajo/derecha y copiar/pegar con ajuste de referencias. El motor de fórmulas está en formula.js.
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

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

export async function mountSheet(root, cfg, { slug = 'sheet', Q = '' } = {}) {
  root.innerHTML = '<p class="rt-bi-msg">Cargando la hoja…</p>';
  const F = await import('./formula.js' + Q);
  const { createEvaluator, XlError, literal, shiftFormula, parseAddr, addr, colName, FUNCTION_NAMES } = F;

  /* ------------------------------------------------------------------ libro */
  const sheets = [];
  for (const f of cfg.files) {
    const r = await fetch(f.url);
    if (!r.ok) { root.innerHTML = `<p class="rt-bi-msg">No se pudo cargar ${esc(f.name)}.</p>`; return; }
    const raw = parseCsv(await r.text()); while (raw.length && raw[raw.length - 1].every((x) => x === '')) raw.pop();
    const dataCols = Math.max(...raw.map((x) => x.length));
    sheets.push({ name: f.name.replace(/\.[^.]+$/, ''), raw, rows: Math.max(raw.length + 14, 30), cols: Math.min(26, Math.max(dataCols + 8, 14)), dataRows: raw.length, dataCols });
  }
  const KEY = 'retos:xl:' + slug;
  let edits = {};
  try { edits = JSON.parse(localStorage.getItem(KEY) || '{}') || {}; } catch { edits = {}; }
  const persist = () => { try { localStorage.setItem(KEY, JSON.stringify(edits)); } catch { /* sin almacenamiento */ } };
  const key = (sh, r, c) => `${sh}|${r}|${c}`;
  const rawAt = (sh, r, c) => { const k = key(sh, r, c); return k in edits ? edits[k] : sheets[sh].raw[r]?.[c] ?? ''; };

  let cache = new Map(); const visiting = new Set(); let evaluator;
  const wb = {
    sheets,
    getCell(sh, r, c) {
      if (r < 0 || c < 0 || r >= sheets[sh].rows || c >= sheets[sh].cols) return null;
      const k = key(sh, r, c); if (cache.has(k)) return cache.get(k);
      const src = rawAt(sh, r, c); let v;
      if (src.startsWith('=')) {
        if (visiting.has(k)) return new XlError('#CIRC!');
        visiting.add(k); try { v = evaluator.evalFormula(src, sh); } finally { visiting.delete(k); }
      } else v = literal(src);
      cache.set(k, v); return v;
    },
  };
  evaluator = createEvaluator(wb);

  const fmtVal = (v) => {
    if (v == null) return '';
    if (v instanceof XlError) return v.code;
    if (typeof v === 'boolean') return v ? 'VERDADERO' : 'FALSO';
    if (typeof v === 'number') return Number.isInteger(v) ? String(v) : String(parseFloat(v.toFixed(6)));
    return String(v);
  };

  /* ------------------------------------------------------------------ estado de la interfaz */
  let cur = 0;                                // hoja activa
  let sel = { r: 0, c: 0, r2: 0, c2: 0 };     // celda activa (r,c) y extremo del rango (r2,c2)
  let dirty = false, dragging = false, clip = null;
  let els = [];                               // els[r][c] -> <td>

  root.innerHTML = `<div class="rt-xl">
    <div class="rt-xl-bar"><input class="rt-xl-name" data-name aria-label="Cuadro de nombres" value="A1" spellcheck="false"><span class="rt-xl-fx" aria-hidden="true">fx</span><input class="rt-xl-formula" data-formula aria-label="Barra de fórmulas" spellcheck="false" autocomplete="off"><button type="button" class="rt-btn rt-btn-ghost" data-reset>Restaurar datos</button></div>
    <div class="rt-xl-grid" data-grid tabindex="0" aria-label="Hoja de cálculo"></div>
    <div class="rt-xl-foot"><div class="rt-xl-tabs" data-tabs></div><span class="rt-xl-stat" data-stat></span></div>
    <details class="rt-guide rt-xl-guide"><summary>Guía rápida de fórmulas</summary><div>
      <p>Empiezan con <code>=</code>. Puedes usar nombres en español o inglés, y <code>;</code> o <code>,</code> entre argumentos. Referencias: <code>B2</code>, <code>B2:B20</code>, <code>$B$2</code>, <code>B:B</code>, <code>precios!A2:B4</code>.</p>
      <p>${FUNCTION_NAMES.map((f) => `<code>${esc(f)}</code>`).join(' ')}</p>
      <p>Atajos: <code>Ctrl+D</code> rellena hacia abajo, <code>Ctrl+R</code> a la derecha, <code>Ctrl+C / Ctrl+V</code> copian ajustando referencias, <code>F2</code> edita, <code>Supr</code> borra. Mientras escribes una fórmula, un clic en una celda inserta su referencia.</p>
    </div></details></div>`;
  const $ = (s) => root.querySelector(s);
  const gridEl = $('[data-grid]'), formulaEl = $('[data-formula]'), nameEl = $('[data-name]'), statEl = $('[data-stat]');

  function buildGrid() {
    const S = sheets[cur];
    let h = '<table class="rt-xl-table"><thead><tr><th class="rt-xl-corner"></th>';
    for (let c = 0; c < S.cols; c++) h += `<th data-ch="${c}">${colName(c)}</th>`;
    h += '</tr></thead><tbody>';
    for (let r = 0; r < S.rows; r++) {
      h += `<tr><th class="rt-xl-rh" data-rh="${r}">${r + 1}</th>`;
      for (let c = 0; c < S.cols; c++) h += `<td data-r="${r}" data-c="${c}"></td>`;
      h += '</tr>';
    }
    gridEl.innerHTML = h + '</tbody></table>';
    els = Array.from({ length: S.rows }, () => new Array(S.cols));
    gridEl.querySelectorAll('td').forEach((td) => { els[td.dataset.r][td.dataset.c] = td; });
    refresh(); paintSel();
  }
  function refresh() {   // recalcula y repinta el texto de todas las celdas
    cache = new Map(); const S = sheets[cur];
    for (let r = 0; r < S.rows; r++) for (let c = 0; c < S.cols; c++) {
      const td = els[r][c], v = wb.getCell(cur, r, c), txt = fmtVal(v);
      if (td.textContent !== txt) td.textContent = txt;
      const k = key(cur, r, c);
      td.className = (v instanceof XlError ? 'err ' : typeof v === 'number' ? 'num ' : typeof v === 'boolean' ? 'bool ' : '') + (r === 0 && c < S.dataCols && S.dataRows > 0 && !(k in edits) && S.raw[0] ? 'hdr ' : '') + (k in edits ? 'ed ' : '') + (td.className.match(/\b(sel|cur)\b/g) || []).join(' ');
    }
    const raw = rawAt(cur, sel.r, sel.c); if (document.activeElement !== formulaEl) formulaEl.value = raw;
    stats();
  }
  let painted = [];
  function paintSel() {
    painted.forEach((td) => td.classList.remove('sel', 'cur')); painted = [];
    const r1 = Math.min(sel.r, sel.r2), r2 = Math.max(sel.r, sel.r2), c1 = Math.min(sel.c, sel.c2), c2 = Math.max(sel.c, sel.c2);
    for (let r = r1; r <= r2; r++) for (let c = c1; c <= c2; c++) { const td = els[r]?.[c]; if (td) { td.classList.add('sel'); painted.push(td); } }
    const a = els[sel.r]?.[sel.c]; if (a) a.classList.add('cur');
    nameEl.value = (r1 === r2 && c1 === c2) ? addr(sel.r, sel.c) : `${addr(r1, c1)}:${addr(r2, c2)}`;
    if (document.activeElement !== formulaEl) formulaEl.value = rawAt(cur, sel.r, sel.c);
    // encabezados activos
    gridEl.querySelectorAll('th.on').forEach((t) => t.classList.remove('on'));
    gridEl.querySelector(`[data-ch="${sel.c}"]`)?.classList.add('on'); gridEl.querySelector(`[data-rh="${sel.r}"]`)?.classList.add('on');
    stats();
  }
  function stats() {
    const r1 = Math.min(sel.r, sel.r2), r2 = Math.max(sel.r, sel.r2), c1 = Math.min(sel.c, sel.c2), c2 = Math.max(sel.c, sel.c2);
    if (r1 === r2 && c1 === c2) { statEl.textContent = ''; return; }
    const nums = []; for (let r = r1; r <= r2; r++) for (let c = c1; c <= c2; c++) { const v = wb.getCell(cur, r, c); if (typeof v === 'number') nums.push(v); }
    if (!nums.length) { statEl.textContent = ''; return; }
    const s = nums.reduce((a, b) => a + b, 0);
    statEl.textContent = `Promedio: ${fmtVal(s / nums.length)}   Recuento: ${nums.length}   Suma: ${fmtVal(s)}`;
  }
  function tabs() {
    $('[data-tabs]').innerHTML = sheets.map((s, i) => `<button type="button" data-tab="${i}" class="${i === cur ? 'on' : ''}">${esc(s.name)}</button>`).join('');
  }

  /* ------------------------------------------------------------------ edición */
  function commit(r = sel.r, c = sel.c) {
    if (!dirty) return;
    dirty = false;
    const v = formulaEl.value, k = key(cur, r, c), orig = sheets[cur].raw[r]?.[c] ?? '';
    if (v === orig) delete edits[k]; else edits[k] = v;
    persist(); refresh();
  }
  const select = (r, c, extend = false) => {
    const S = sheets[cur]; r = Math.max(0, Math.min(S.rows - 1, r)); c = Math.max(0, Math.min(S.cols - 1, c));
    if (extend) { sel.r2 = r; sel.c2 = c; } else sel = { r, c, r2: r, c2: c };
    paintSel(); els[r][c].scrollIntoView({ block: 'nearest', inline: 'nearest' });
  };
  function pointMode() {
    if (document.activeElement !== formulaEl || !dirty || !formulaEl.value.startsWith('=')) return false;
    const p = formulaEl.selectionStart; const prev = formulaEl.value[p - 1];
    return !prev || '=(,;+-*/^&<>:'.includes(prev);
  }
  function setRange(r1, c1, r2, c2, fn) { for (let r = Math.min(r1, r2); r <= Math.max(r1, r2); r++) for (let c = Math.min(c1, c2); c <= Math.max(c1, c2); c++) fn(r, c); }
  const setRaw = (r, c, v) => { const k = key(cur, r, c), orig = sheets[cur].raw[r]?.[c] ?? ''; if (v === orig) delete edits[k]; else edits[k] = v; };
  function fill(dir) {
    const r1 = Math.min(sel.r, sel.r2), r2 = Math.max(sel.r, sel.r2), c1 = Math.min(sel.c, sel.c2), c2 = Math.max(sel.c, sel.c2);
    if (dir === 'down') { if (r1 === r2) return; for (let c = c1; c <= c2; c++) { const src = rawAt(cur, r1, c); for (let r = r1 + 1; r <= r2; r++) setRaw(r, c, shiftFormula(src, r - r1, 0)); } }
    else { if (c1 === c2) return; for (let r = r1; r <= r2; r++) { const src = rawAt(cur, r, c1); for (let c = c1 + 1; c <= c2; c++) setRaw(r, c, shiftFormula(src, 0, c - c1)); } }
    persist(); refresh();
  }

  /* ------------------------------------------------------------------ eventos */
  gridEl.addEventListener('mousedown', (e) => {
    const td = e.target.closest('td'); if (!td) return;
    const r = Number(td.dataset.r), c = Number(td.dataset.c);
    if (pointMode()) {   // al escribir una fórmula, un clic inserta la referencia
      e.preventDefault(); const p = formulaEl.selectionStart; const t = formulaEl.value;
      formulaEl.value = t.slice(0, p) + addr(r, c) + t.slice(formulaEl.selectionEnd); formulaEl.focus(); const np = p + addr(r, c).length; formulaEl.setSelectionRange(np, np); return;
    }
    if (dirty) commit();
    e.preventDefault(); gridEl.focus(); dragging = true; select(r, c, e.shiftKey);
  });
  gridEl.addEventListener('mouseover', (e) => { if (!dragging) return; const td = e.target.closest('td'); if (td) { sel.r2 = Number(td.dataset.r); sel.c2 = Number(td.dataset.c); paintSel(); } });
  document.addEventListener('mouseup', () => { dragging = false; });
  gridEl.addEventListener('dblclick', (e) => { if (e.target.closest('td')) { formulaEl.focus(); formulaEl.setSelectionRange(formulaEl.value.length, formulaEl.value.length); } });

  gridEl.addEventListener('keydown', (e) => {
    const mod = e.ctrlKey || e.metaKey; const k = e.key;
    if (mod && !['d', 'D', 'r', 'R'].includes(k)) return;     // copiar/pegar/seleccionar todo usan los eventos del navegador
    if (mod && (k === 'd' || k === 'D')) { e.preventDefault(); fill('down'); return; }
    if (mod && (k === 'r' || k === 'R')) { e.preventDefault(); fill('right'); return; }
    const ext = e.shiftKey, a = ext ? { r: sel.r2, c: sel.c2 } : { r: sel.r, c: sel.c };
    if (k === 'ArrowDown') { e.preventDefault(); select(a.r + 1, a.c, ext); }
    else if (k === 'ArrowUp') { e.preventDefault(); select(a.r - 1, a.c, ext); }
    else if (k === 'ArrowRight') { e.preventDefault(); select(a.r, a.c + 1, ext); }
    else if (k === 'ArrowLeft') { e.preventDefault(); select(a.r, a.c - 1, ext); }
    else if (k === 'Enter') { e.preventDefault(); select(sel.r + (ext ? -1 : 1), sel.c); }
    else if (k === 'Tab') { e.preventDefault(); select(sel.r, sel.c + (ext ? -1 : 1)); }
    else if (k === 'F2') { e.preventDefault(); formulaEl.focus(); formulaEl.setSelectionRange(formulaEl.value.length, formulaEl.value.length); }
    else if (k === 'Delete' || k === 'Backspace') { e.preventDefault(); setRange(sel.r, sel.c, sel.r2, sel.c2, (r, c) => setRaw(r, c, '')); persist(); refresh(); }
    else if (k.length === 1 && !e.altKey) { e.preventDefault(); formulaEl.focus(); formulaEl.value = k; dirty = true; }
  });
  formulaEl.addEventListener('input', () => { dirty = true; });
  formulaEl.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); const r = sel.r, c = sel.c; commit(r, c); gridEl.focus(); select(r + 1, c); }
    else if (e.key === 'Tab') { e.preventDefault(); const r = sel.r, c = sel.c; commit(r, c); gridEl.focus(); select(r, c + 1); }
    else if (e.key === 'Escape') { e.preventDefault(); dirty = false; formulaEl.value = rawAt(cur, sel.r, sel.c); gridEl.focus(); }
  });
  formulaEl.addEventListener('blur', () => { setTimeout(() => { if (document.activeElement !== formulaEl && dirty && !pointModeActive) commit(); }, 0); });
  let pointModeActive = false;
  gridEl.addEventListener('mousedown', () => { pointModeActive = pointMode(); }, true);
  nameEl.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter') return; e.preventDefault();
    const [a, b] = nameEl.value.split(':'); const p = parseAddr(a); if (!p) { paintSel(); return; }
    select(p.r, p.c); if (b) { const q = parseAddr(b); if (q) { sel.r2 = q.r; sel.c2 = q.c; paintSel(); } } gridEl.focus();
  });

  // copiar y pegar: texto separado por tabulaciones; si viene de esta hoja, se ajustan las referencias
  gridEl.addEventListener('copy', (e) => {
    const r1 = Math.min(sel.r, sel.r2), r2 = Math.max(sel.r, sel.r2), c1 = Math.min(sel.c, sel.c2), c2 = Math.max(sel.c, sel.c2);
    const rows = []; for (let r = r1; r <= r2; r++) { const row = []; for (let c = c1; c <= c2; c++) row.push(rawAt(cur, r, c)); rows.push(row); }
    const text = rows.map((x) => x.join('\t')).join('\n'); clip = { text, rows, r1, c1 };
    e.clipboardData.setData('text/plain', text); e.preventDefault();
  });
  gridEl.addEventListener('cut', (e) => {
    gridEl.dispatchEvent(new ClipboardEvent('copy', { clipboardData: e.clipboardData, bubbles: true, cancelable: true }));
    e.preventDefault(); setRange(sel.r, sel.c, sel.r2, sel.c2, (r, c) => setRaw(r, c, '')); persist(); refresh();
  });
  gridEl.addEventListener('paste', (e) => {
    e.preventDefault(); const text = e.clipboardData.getData('text/plain'); if (!text) return;
    const own = clip && clip.text === text;
    const rows = own ? clip.rows : text.replace(/\r/g, '').replace(/\n$/, '').split('\n').map((l) => l.split('\t'));
    const r0 = Math.min(sel.r, sel.r2), c0 = Math.min(sel.c, sel.c2), S = sheets[cur];
    rows.forEach((row, i) => row.forEach((v, j) => { const r = r0 + i, c = c0 + j; if (r < S.rows && c < S.cols) setRaw(r, c, own ? shiftFormula(v, r - (clip.r1 + i), c - (clip.c1 + j)) : v); }));
    persist(); refresh();
  });

  root.addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    if (b.dataset.tab !== undefined) { if (dirty) commit(); cur = Number(b.dataset.tab); sel = { r: 0, c: 0, r2: 0, c2: 0 }; tabs(); buildGrid(); }
    else if (b.dataset.reset !== undefined) { if (confirm('¿Restaurar los datos originales? Se borra todo lo que escribiste en este caso.')) { edits = {}; persist(); refresh(); paintSel(); } }
  });

  tabs(); buildGrid();
}
