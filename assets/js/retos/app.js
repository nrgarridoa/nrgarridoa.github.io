// Motor de un caso de Retos: editor de Python, ejecución en el navegador (Pyodide, en un Worker), pistas y validación.
// Reutiliza el kernel del aula (../aula/pyworker.js) y el editor del cuaderno (vendor/nbvendor.mjs).
import * as NB from '../../vendor/nbvendor.mjs';
const { sanitizeOutputHtml } = NB;


// La versión (?v=) de este archivo se reenvía a los módulos que importa, para que un despliegue nuevo no mezcle versiones en caché.
const Q = new URL(import.meta.url).search;
const { createSqlEngine } = await import('./sqlengine.js' + Q);

const S = window.RetosStore;
const cfg = JSON.parse(document.getElementById('reto-cfg').textContent);
const $ = (s, r = document) => r.querySelector(s);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

const BASE_PTS = 100, HINT_COST = 25, MIN_PTS = 25;
const slug = cfg.slug;

/* ------------------------------------------------------------------ acceso al caso (se abre al resolver el anterior) */
const locked = !!cfg.after && !S.isSolved(cfg.after);
// Si al iniciar sesión se recupera avance que abre este caso (o ya lo resuelve), se recarga la página una vez
window.addEventListener('retos:synced', () => {
  const nowLocked = !!cfg.after && !S.isSolved(cfg.after);
  if ((locked && !nowLocked) || (!locked && S.isSolved(slug) && !document.querySelector('[data-solved]')?.offsetParent)) location.reload();
});
if (locked) {
  $('[data-lock]').hidden = false;
  document.querySelectorAll('[data-gated]').forEach((el) => { el.hidden = true; });
} else {
  $('[data-lock]').hidden = true;
}

/* ------------------------------------------------------------------ kernel de Python */
function createKernel() {
  let worker = null, starting = null, active = null, initWait = null;
  const listeners = new Set();
  const emit = (s, text) => listeners.forEach((f) => f(s, text));

  async function start() {
    if (starting) return starting;
    emit('loading', 'Preparando Python…');
    starting = (async () => {
      const files = {};
      await Promise.all(cfg.files.map(async (f) => {
        const r = await fetch(f.url);
        if (!r.ok) throw new Error(`No se pudo cargar ${f.name}`);
        files[f.name] = await r.text();
      }));
      worker = new Worker(new URL('../aula/pyworker.js', import.meta.url));
      worker.onmessage = onMsg;
      worker.onerror = (e) => { if (initWait) initWait.rej(new Error(e.message || 'No se pudo iniciar Python')); };
      await new Promise((res, rej) => { initWait = { res, rej }; worker.postMessage({ type: 'init', cwd: '/work', files }); });
      initWait = null;
      emit('idle', 'Python listo');
    })().catch((e) => { starting = null; worker?.terminate(); worker = null; emit('error', 'No se pudo iniciar Python'); throw e; });
    return starting;
  }
  function onMsg(ev) {
    const m = ev.data;
    if (m.type === 'status') emit(initWait ? 'loading' : 'busy', m.msg);
    else if (m.type === 'ready') initWait?.res();
    else if (m.type === 'fatal') {
      if (initWait) initWait.rej(new Error(m.error));
      else if (active) { const a = active; active = null; emit('idle', 'Python listo'); a.res({ fatal: m.error }); }
    } else if (m.type === 'out') active?.out.push({ k: 'stream', name: m.stream, text: m.text });
    else if (m.type === 'result' && active) { const a = active; active = null; emit('idle', 'Python listo'); a.res(m); }
  }
  async function run(code) {
    try { await start(); } catch (e) { return { fatal: String((e && e.message) || e) }; }
    emit('busy', 'Ejecutando…');
    return new Promise((res) => {
      const out = [];
      active = { out, res: (m) => res({ ...m, stream: out }) };
      worker.postMessage({ type: 'run', cell: 0, code });
    });
  }
  function reset() {
    worker?.terminate(); worker = null; starting = null; initWait = null;
    if (active) { const a = active; active = null; a.res({ killed: true }); }
    emit('idle', 'Python sin iniciar');
  }
  return { run, reset, start, on: (f) => { listeners.add(f); } };
}
if (cfg.engine === 'bi') {
  // Tablero: no hay editor ni kernel; el visual se arma con controles.
  const { mountBi } = await import('./bi.js' + Q);
  if (!locked) mountBi($('[data-bi]'), cfg, { slug, hilo: cfg.hilo, Q });
} else if (cfg.engine === 'sheet') {
  // Hoja de cálculo: el libro se conserva entre los casos de una misma historia (como un archivo de Excel).
  const { mountSheet } = await import('./sheet.js' + Q);
  if (!locked) mountSheet($('[data-sheet]'), cfg, { slug: cfg.hilo, Q });
} else {
const IS_SQL = cfg.engine === 'sql';
const LANG = IS_SQL ? 'SQL' : 'Python';
const kernel = IS_SQL ? createSqlEngine(cfg) : createKernel();
// El editor de SQL es otro paquete (resaltado de SQL); el de Python es el del aula.
const { createEditor } = IS_SQL ? await import('../../vendor/sqleditor.mjs' + Q) : NB;

/* ------------------------------------------------------------------ editor y salida */
const statusEl = $('[data-status]');
const statusTxt = $('[data-status-text]');
kernel.on((s, text) => { statusEl.dataset.s = s; statusTxt.textContent = text; });
statusEl.dataset.s = 'idle'; statusTxt.textContent = `${LANG} sin iniciar`;

const outEl = $('[data-out]');
const saved = S.getCode(slug);
const editor = createEditor($('[data-editor]'), saved != null && saved.trim() ? saved : cfg.starter, {
  onRun: () => runCode(),
  onChange: (v) => S.setCode(slug, v),
});

function errorHtml(o) {
  return `<pre class="rt-err">${esc(o.traceback || `${o.ename}: ${o.evalue}`)}</pre>`;
}
function paint(res) {
  outEl.innerHTML = '';
  const add = (cls, html) => { const d = document.createElement('div'); d.className = cls; d.innerHTML = html; outEl.appendChild(d); };
  if (res.killed) { add('rt-pre', 'Se detuvo la ejecución.'); return; }
  if (res.fatal) { add('rt-err-box', esc(res.fatal)); return; }
  // Avisos internos de compatibilidad (numpy/pandas en Pyodide): no aportan nada al alumno
  const noise = (t) => /(Future|Deprecation)Warning/.test(t) || /^\s*$/.test(t);
  for (const o of (res.stream || []).filter((x) => !(x.name === 'stderr' && noise(x.text)))) add('rt-pre' + (o.name === 'stderr' ? ' is-err' : ''), esc(o.text));
  for (const d of res.display || []) {
    if (d.mime === 'text/html') add('rt-html', sanitizeOutputHtml(d.data));
    else if (d.mime === 'image/png') add('rt-img', `<img alt="Gráfico generado" src="data:image/png;base64,${d.data}">`);
    else add('rt-pre is-res', esc(d.data));
  }
  for (const b64 of res.figures || []) add('rt-img', `<img alt="Gráfico generado" src="data:image/png;base64,${b64}">`);
  if (res.error) add('rt-err-box', errorHtml(res.error));
  if (!outEl.childElementCount) add('rt-pre rt-muted', IS_SQL ? 'Listo.' : 'Listo. El código no devolvió nada para mostrar: escribe una expresión al final (por ejemplo el nombre de una tabla) o usa print().');
}

let running = false;
async function runCode() {
  if (running) return;
  running = true;
  const btn = $('[data-run]'); btn.disabled = true;
  outEl.innerHTML = '<div class="rt-pre rt-muted">Ejecutando…</div>';
  try { paint(await kernel.run(editor.getValue())); }
  finally { running = false; btn.disabled = false; }
}
$('[data-run]').addEventListener('click', runCode);
$('[data-restart]').addEventListener('click', () => { kernel.reset(); outEl.innerHTML = ''; if (IS_SQL) bootSql(); });

/* ------------------------------------------------------------------ SQL: tablas disponibles */
function renderSchema() {
  const box = $('[data-schema]'); if (!box) return;
  box.innerHTML = kernel.schema().map((t) => `<div class="rt-tbl"><h3>${esc(t.name)} <span>${t.rows} filas</span></h3><ul>${t.cols.map((c) => `<li><b>${esc(c.name)}</b> <i>${esc(c.type.toLowerCase())}</i></li>`).join('')}</ul></div>`).join('');
}
function bootSql() { kernel.start().then(renderSchema).catch(() => { /* el estado ya lo muestra */ }); }
if (IS_SQL && !locked) bootSql();
$('[data-restore]').addEventListener('click', () => { if (confirm('¿Restaurar el código inicial? Se pierde lo que escribiste en este caso.')) { editor.setValue(cfg.starter); S.setCode(slug, cfg.starter); } });
}

/* ------------------------------------------------------------------ pistas */
const hintBox = $('[data-hints]');
const hintBtn = $('[data-hint-btn]');
const hintNote = $('[data-hint-note]');
function renderHints() {
  const n = S.hints(slug);
  hintBox.innerHTML = cfg.hints.slice(0, n).map((h, i) => `<li><span class="rt-hn">${i + 1}</span><p>${esc(h)}</p></li>`).join('');
  const left = cfg.hints.length - n;
  hintBtn.hidden = left <= 0;
  hintBtn.textContent = n === 0 ? `Ver una pista (−${HINT_COST} pts)` : `Ver la siguiente pista (−${HINT_COST} pts)`;
  hintNote.textContent = n === 0 ? `${cfg.hints.length} pistas disponibles. Cada una resta ${HINT_COST} puntos de este caso.` : `Pistas usadas: ${n} de ${cfg.hints.length}.`;
}
hintBtn.addEventListener('click', () => { S.setHints(slug, Math.min(cfg.hints.length, S.hints(slug) + 1)); renderHints(); refreshPoints(); });
renderHints();

/* ------------------------------------------------------------------ respuesta */
const form = $('[data-answer-form]');
const input = $('[data-answer]');
const msg = $('[data-answer-msg]');
async function sha(s) {
  const b = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(s));
  return [...new Uint8Array(b)].map((x) => x.toString(16).padStart(2, '0')).join('');
}
function normalize(raw) {
  let s = String(raw).trim();
  if (cfg.numeric) {
    s = s.replace(/(?<=\d)[ .,](?=\d{3}(\D|$))/g, '');
    const m = s.match(/\d+(?:[.,]\d{1,2})?/);
    return m ? String(Math.round(parseFloat(m[0].replace(',', '.')))) : '';
  }
  return s.toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '').replace(/[^a-z0-9]/g, '');
}
const pointsNow = () => Math.max(MIN_PTS, BASE_PTS - HINT_COST * S.hints(slug));
function refreshPoints() {
  const el = $('[data-pts-now]');
  if (el) el.textContent = S.isSolved(slug) ? `${S.info(slug).pts} pts obtenidos` : `Valor actual: ${pointsNow()} pts`;
}
form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const n = normalize(input.value);
  if (!n) { msg.dataset.s = 'bad'; msg.textContent = 'Escribe tu respuesta.'; return; }
  const h = await sha(n);
  if (cfg.answers.includes(h)) {
    S.solve(slug, pointsNow());
    msg.dataset.s = 'ok'; msg.textContent = 'Respuesta correcta.';
    showSolved(true);
  } else {
    msg.dataset.s = 'bad';
    msg.textContent = 'Esa no es. Revisa tus datos y vuelve a intentarlo; las pistas pueden ayudarte.';
  }
});

/* ------------------------------------------------------------------ resuelto */
function showSolved(fresh) {
  const box = $('[data-solved]');
  box.hidden = false;
  $('[data-solution]').innerHTML = $('#reto-solution').innerHTML;
  const info = S.info(slug);
  $('[data-earned]').textContent = `+${info.pts} puntos`;
  const r = S.rank();
  $('[data-rank]').textContent = `Rango actual: ${r.name}${r.next ? ` · te faltan ${r.toNext} puntos para ${r.next}` : ''}`;
  form.hidden = true;
  hintBtn.hidden = true;
  refreshPoints();
  if (fresh) box.scrollIntoView({ behavior: 'smooth', block: 'start' });
}
if (!locked && S.isSolved(slug)) { showSolved(false); msg.textContent = ''; }
refreshPoints();
