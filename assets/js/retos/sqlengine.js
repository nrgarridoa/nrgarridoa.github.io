// Motor de SQL para Retos: SQLite compilado a WebAssembly (sql.js) corriendo en el navegador.
// Cada archivo CSV del caso se carga como una tabla (el nombre del archivo, sin extensión).
// Misma interfaz que el kernel de Python de app.js: run(code), reset(), start(), on(callback).
const SQLJS = 'https://cdn.jsdelivr.net/npm/sql.js@1.10.3/dist/';
const MAX_ROWS = 200;
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function loadScript(src) {
  return new Promise((res, rej) => {
    if (window.initSqlJs) return res();
    const s = document.createElement('script');
    s.src = src; s.onload = () => res(); s.onerror = () => rej(new Error('No se pudo descargar el motor de SQL'));
    document.head.appendChild(s);
  });
}

// CSV con comillas; devuelve filas de texto.
function parseCsv(text) {
  const rows = []; let row = [], cur = '', q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) {
      if (c === '"') { if (text[i + 1] === '"') { cur += '"'; i++; } else q = false; } else cur += c;
    } else if (c === '"') q = true;
    else if (c === ',') { row.push(cur); cur = ''; }
    else if (c === '\n') { row.push(cur); rows.push(row); row = []; cur = ''; }
    else if (c !== '\r') cur += c;
  }
  if (cur !== '' || row.length) { row.push(cur); rows.push(row); }
  return rows;
}

function colType(values) {
  let isInt = true, isNum = true, any = false;
  for (const v of values) {
    if (v === '') continue;
    any = true;
    if (!/^-?\d+$/.test(v)) isInt = false;
    if (!/^-?\d*\.?\d+(e[-+]?\d+)?$/i.test(v)) { isNum = false; break; }
  }
  if (!any) return 'TEXT';
  return isInt ? 'INTEGER' : isNum ? 'REAL' : 'TEXT';
}

export function createSqlEngine(cfg) {
  const listeners = new Set();
  const emit = (s, text) => listeners.forEach((f) => f(s, text));
  let db = null, starting = null, schema = [];

  async function build() {
    emit('loading', 'Preparando SQL…');
    await loadScript(SQLJS + 'sql-wasm.js');
    const SQL = await window.initSqlJs({ locateFile: (f) => SQLJS + f });
    db = new SQL.Database(); schema = [];
    for (const f of cfg.files) {
      const r = await fetch(f.url);
      if (!r.ok) throw new Error(`No se pudo cargar ${f.name}`);
      const rows = parseCsv(await r.text());
      const head = rows.shift().map((h) => h.trim());
      const data = rows.filter((x) => x.length === head.length);
      const types = head.map((_, k) => colType(data.map((x) => x[k])));
      const table = f.name.replace(/\.[^.]+$/, '');
      db.run(`CREATE TABLE "${table}" (${head.map((h, k) => `"${h}" ${types[k]}`).join(', ')})`);
      db.run('BEGIN');
      const st = db.prepare(`INSERT INTO "${table}" VALUES (${head.map(() => '?').join(',')})`);
      for (const x of data) st.run(x.map((v, k) => (v === '' ? null : types[k] === 'TEXT' ? v : Number(v))));
      st.free();
      db.run('COMMIT');
      schema.push({ name: table, rows: data.length, cols: head.map((h, k) => ({ name: h, type: types[k] })) });
    }
    emit('idle', 'SQL listo');
  }
  function start() {
    if (!starting) starting = build().catch((e) => { starting = null; emit('error', 'No se pudo iniciar SQL'); throw e; });
    return starting;
  }

  function table(res) {
    const n = res.values.length, shown = res.values.slice(0, MAX_ROWS);
    const head = res.columns.map((c) => `<th>${esc(c)}</th>`).join('');
    const body = shown.map((r) => `<tr>${r.map((v) => (v === null ? '<td class="rt-null">NULL</td>' : `<td>${esc(v)}</td>`)).join('')}</tr>`).join('');
    const note = `<p class="rt-note">${n === 1 ? '1 fila' : `${n} filas`}${n > MAX_ROWS ? `; se muestran las primeras ${MAX_ROWS}` : ''}.</p>`;
    return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>${note}`;
  }

  async function run(code) {
    try { await start(); } catch (e) { return { fatal: String((e && e.message) || e) }; }
    emit('busy', 'Ejecutando…');
    try {
      const out = db.exec(code);
      emit('idle', 'SQL listo');
      if (!out.length) return { stream: [{ k: 'stream', name: 'stdout', text: 'La consulta se ejecutó y no devolvió filas. Para ver datos usa SELECT.\n' }], display: [], figures: [] };
      // si hay varias sentencias con resultado, se muestran todas en orden
      return { stream: [], display: out.map((r) => ({ mime: 'text/html', data: table(r) })), figures: [] };
    } catch (e) {
      emit('idle', 'SQL listo');
      const m = String((e && e.message) || e);
      return { stream: [], display: [], figures: [], error: { ename: 'Error de SQL', evalue: m, traceback: m } };
    }
  }
  function reset() { try { db?.close(); } catch { /* nada */ } db = null; starting = null; emit('idle', 'SQL sin iniciar'); }

  return { run, reset, start, schema: () => schema, on: (f) => { listeners.add(f); } };
}
