// Motor de fórmulas tipo Excel para los retos de hoja de cálculo. Evalúa en el navegador un subconjunto de Excel:
// referencias (A1, $A$1, A1:B10, A:A, Hoja!A1), operadores, y funciones con nombres en español e inglés.
// Separadores de argumentos: «,» o «;». Decimales con punto.
export class XlError { constructor(code) { this.code = code; } toString() { return this.code; } }
const err = (c) => new XlError(c);

export const colName = (i) => { let s = ''; i++; while (i > 0) { const m = (i - 1) % 26; s = String.fromCharCode(65 + m) + s; i = Math.floor((i - 1) / 26); } return s; };
export const colIndex = (s) => s.toUpperCase().split('').reduce((a, ch) => a * 26 + ch.charCodeAt(0) - 64, 0) - 1;
export const addr = (r, c) => colName(c) + (r + 1);
export function parseAddr(s) {
  const m = /^\$?([A-Za-z]{1,3})\$?(\d+)$/.exec(String(s).trim()); if (!m) return null;
  return { r: Number(m[2]) - 1, c: colIndex(m[1]) };
}

/* ------------------------------------------------------------------ léxico */
const REF = /(?:('[^']+'|[A-Za-z_][\w.]*)!)?(\$?[A-Za-z]{1,3}\$?\d+(?::\$?[A-Za-z]{1,3}\$?\d+)?|\$?[A-Za-z]{1,3}:\$?[A-Za-z]{1,3})/y;
function tokenize(src) {
  const out = []; let i = 0; const n = src.length;
  while (i < n) {
    const c = src[i];
    if (/\s/.test(c)) { i++; continue; }
    if (c === '"') {
      let j = i + 1, s = '';
      while (j < n) { if (src[j] === '"') { if (src[j + 1] === '"') { s += '"'; j += 2; continue; } break; } s += src[j++]; }
      if (j >= n) throw err('#NAME?');
      out.push({ t: 'str', v: s, s: i, e: j + 1 }); i = j + 1; continue;
    }
    if (/\d/.test(c) || (c === '.' && /\d/.test(src[i + 1] || ''))) {
      const m = /\d*\.?\d+(?:[eE][+-]?\d+)?|\d+\.?/y; m.lastIndex = i; const r = m.exec(src);
      // si sigue una letra (por ejemplo 1A) no es número válido
      out.push({ t: 'num', v: parseFloat(r[0]), s: i, e: i + r[0].length }); i += r[0].length; continue;
    }
    REF.lastIndex = i; const rm = REF.exec(src);
    if (rm && !/[\w.(]/.test(src[i + rm[0].length] || ' ')) {
      out.push({ t: 'ref', sheet: rm[1] ? rm[1].replace(/^'|'$/g, '') : null, a: rm[2], s: i, e: i + rm[0].length }); i += rm[0].length; continue;
    }
    if (/[A-Za-z_À-ɏ]/.test(c)) {
      let j = i; while (j < n && /[A-Za-z0-9_.À-ɏ]/.test(src[j])) j++;
      out.push({ t: 'id', v: src.slice(i, j), s: i, e: j }); i = j; continue;
    }
    const two = src.slice(i, i + 2);
    if (['<>', '<=', '>='].includes(two)) { out.push({ t: 'op', v: two, s: i, e: i + 2 }); i += 2; continue; }
    if ('+-*/^&=<>%'.includes(c)) { out.push({ t: 'op', v: c, s: i, e: i + 1 }); i++; continue; }
    if ('(),;'.includes(c)) { out.push({ t: 'p', v: c, s: i, e: i + 1 }); i++; continue; }
    throw err('#NAME?');
  }
  return out;
}

/* ------------------------------------------------------------------ sintaxis */
function parseRefText(a) {
  const parts = a.split(':').map((x) => {
    const m = /^(\$?)([A-Za-z]{1,3})(\$?)(\d*)$/.exec(x);
    return { ac: m[1] === '$', c: colIndex(m[2]), ar: m[3] === '$', r: m[4] === '' ? null : Number(m[4]) - 1 };
  });
  return parts;
}
class Parser {
  constructor(tokens) { this.k = tokens; this.i = 0; }
  peek() { return this.k[this.i]; }
  isOp(...v) { const t = this.peek(); return t && t.t === 'op' && v.includes(t.v); }
  isP(v) { const t = this.peek(); return t && t.t === 'p' && t.v === v; }
  parse() { const e = this.cmp(); if (this.i < this.k.length) throw err('#NAME?'); return e; }
  cmp() { let l = this.cat(); while (this.isOp('=', '<>', '<', '>', '<=', '>=')) { const op = this.k[this.i++].v; l = { t: 'bin', op, l, r: this.cat() }; } return l; }
  cat() { let l = this.add(); while (this.isOp('&')) { this.i++; l = { t: 'bin', op: '&', l, r: this.add() }; } return l; }
  add() { let l = this.mul(); while (this.isOp('+', '-')) { const op = this.k[this.i++].v; l = { t: 'bin', op, l, r: this.mul() }; } return l; }
  mul() { let l = this.pow(); while (this.isOp('*', '/')) { const op = this.k[this.i++].v; l = { t: 'bin', op, l, r: this.pow() }; } return l; }
  pow() { let l = this.unary(); while (this.isOp('^')) { this.i++; l = { t: 'bin', op: '^', l, r: this.unary() }; } return l; }
  unary() { if (this.isOp('-', '+')) { const op = this.k[this.i++].v; const e = this.unary(); return op === '-' ? { t: 'un', e } : e; } return this.post(); }
  post() { let e = this.primary(); while (this.isOp('%')) { this.i++; e = { t: 'pct', e }; } return e; }
  primary() {
    const t = this.k[this.i++];
    if (!t) throw err('#NAME?');
    if (t.t === 'num') return { t: 'num', v: t.v };
    if (t.t === 'str') return { t: 'str', v: t.v };
    if (t.t === 'p' && t.v === '(') { const e = this.cmp(); if (!this.isP(')')) throw err('#NAME?'); this.i++; return e; }
    if (t.t === 'ref') {
      const p = parseRefText(t.a);
      if (p.length === 1) return { t: 'ref', sheet: t.sheet, r: p[0].r, c: p[0].c };
      return { t: 'range', sheet: t.sheet, r1: p[0].r, c1: p[0].c, r2: p[1].r, c2: p[1].c };
    }
    if (t.t === 'id') {
      const up = t.v.toUpperCase();
      if (this.isP('(')) {
        this.i++; const args = [];
        if (!this.isP(')')) { for (;;) { args.push(this.cmp()); if (this.isP(',') || this.isP(';')) this.i++; else break; } }
        if (!this.isP(')')) throw err('#NAME?');
        this.i++; return { t: 'call', fn: up, args };
      }
      if (up === 'TRUE' || up === 'VERDADERO') return { t: 'bool', v: true };
      if (up === 'FALSE' || up === 'FALSO') return { t: 'bool', v: false };
    }
    throw err('#NAME?');
  }
}
export function parseFormula(src) { return new Parser(tokenize(src)).parse(); }

// Mueve las referencias relativas de una fórmula (para rellenar o pegar en otra celda).
export function shiftFormula(src, dr, dc) {
  if (!src.startsWith('=')) return src;
  let toks; try { toks = tokenize(src.slice(1)); } catch { return src; }
  let out = '=', last = 0; const body = src.slice(1);
  for (const t of toks) {
    if (t.t !== 'ref') continue;
    out += body.slice(last, t.s);
    const parts = t.a.split(':').map((x) => {
      const m = /^(\$?)([A-Za-z]{1,3})(\$?)(\d*)$/.exec(x);
      let c = colIndex(m[2]), r = m[4] === '' ? null : Number(m[4]) - 1;
      if (!m[1]) c += dc; if (!m[3] && r != null) r += dr;
      if (c < 0 || (r != null && r < 0)) return '#REF!';
      return `${m[1]}${colName(c)}${m[3]}${r == null ? '' : r + 1}`;
    });
    out += (t.sheet ? (/[\s']/.test(t.sheet) ? `'${t.sheet}'` : t.sheet) + '!' : '') + parts.join(':');
    last = t.e;
  }
  return out + body.slice(last);
}

/* ------------------------------------------------------------------ evaluación */
const ALIAS = {
  SUMA: 'SUM', PROMEDIO: 'AVERAGE', CONTAR: 'COUNT', CONTARA: 'COUNTA', 'CONTAR.SI': 'COUNTIF', 'CONTAR.SI.CONJUNTO': 'COUNTIFS',
  'SUMAR.SI': 'SUMIF', 'SUMAR.SI.CONJUNTO': 'SUMIFS', 'PROMEDIO.SI': 'AVERAGEIF', 'PROMEDIO.SI.CONJUNTO': 'AVERAGEIFS',
  SI: 'IF', 'SI.ERROR': 'IFERROR', Y: 'AND', O: 'OR', NO: 'NOT', REDONDEAR: 'ROUND', 'REDONDEAR.MAS': 'ROUNDUP', 'REDONDEAR.MENOS': 'ROUNDDOWN',
  RAIZ: 'SQRT', RESIDUO: 'MOD', ENTERO: 'INT', POTENCIA: 'POWER', BUSCARV: 'VLOOKUP', BUSCARX: 'XLOOKUP', INDICE: 'INDEX', COINCIDIR: 'MATCH',
  CONCATENAR: 'CONCAT', IZQUIERDA: 'LEFT', DERECHA: 'RIGHT', EXTRAE: 'MID', LARGO: 'LEN', MAYUSC: 'UPPER', MINUSC: 'LOWER', ESPACIOS: 'TRIM',
  SUMAPRODUCTO: 'SUMPRODUCT', MEDIANA: 'MEDIAN', 'K.ESIMO.MAYOR': 'LARGE', 'K.ESIMO.MENOR': 'SMALL', ESNUMERO: 'ISNUMBER', ESBLANCO: 'ISBLANK', ESERROR: 'ISERROR',
  MAX: 'MAX', MIN: 'MIN', ABS: 'ABS', MAXA: 'MAX', MINA: 'MIN', 'MAYOR': 'LARGE', 'MENOR': 'SMALL', 'CONTAR.BLANCO': 'COUNTBLANK',
};
export const FUNCTION_NAMES = ['SUMA (SUM)', 'PROMEDIO (AVERAGE)', 'MIN', 'MAX', 'CONTAR (COUNT)', 'CONTARA', 'CONTAR.SI', 'CONTAR.SI.CONJUNTO', 'SUMAR.SI', 'SUMAR.SI.CONJUNTO', 'PROMEDIO.SI', 'SI (IF)', 'SI.ERROR', 'Y', 'O', 'NO', 'REDONDEAR', 'ABS', 'RAIZ', 'RESIDUO', 'BUSCARV (VLOOKUP)', 'BUSCARX (XLOOKUP)', 'INDICE (INDEX)', 'COINCIDIR (MATCH)', 'SUMAPRODUCTO', 'MEDIANA', 'K.ESIMO.MAYOR', 'K.ESIMO.MENOR', 'CONCATENAR', 'IZQUIERDA', 'DERECHA', 'EXTRAE', 'LARGO', 'MAYUSC', 'MINUSC'];

const isErr = (v) => v instanceof XlError;
const isRange = (v) => v && typeof v === 'object' && v.rg;
function toNum(v) {
  if (isErr(v)) throw v;
  if (v == null || v === '') return 0;
  if (typeof v === 'number') return v;
  if (typeof v === 'boolean') return v ? 1 : 0;
  const s = String(v).trim(); const n = Number(s);
  if (s === '' || Number.isNaN(n)) throw err('#VALUE!');
  return n;
}
const toStr = (v) => (v == null ? '' : typeof v === 'boolean' ? (v ? 'TRUE' : 'FALSE') : String(v));
const truthy = (v) => { if (isErr(v)) throw v; if (typeof v === 'string') { const u = v.toUpperCase(); if (u === 'TRUE' || u === 'VERDADERO') return true; if (u === 'FALSE' || u === 'FALSO') return false; throw err('#VALUE!'); } return !!v; };
const rank = (v) => (v == null ? 0 : typeof v === 'number' ? 1 : typeof v === 'string' ? 2 : 3);
function compare(a, b) {
  if (a == null) a = typeof b === 'string' ? '' : typeof b === 'boolean' ? false : 0;
  if (b == null) b = typeof a === 'string' ? '' : typeof a === 'boolean' ? false : 0;
  if (rank(a) !== rank(b)) return rank(a) - rank(b);
  if (typeof a === 'string') { const x = a.toLowerCase(), y = b.toLowerCase(); return x < y ? -1 : x > y ? 1 : 0; }
  return a < b ? -1 : a > b ? 1 : 0;
}
function crit(c) {
  if (isErr(c)) throw c;
  if (typeof c === 'number') return (v) => typeof v === 'number' && v === c;
  if (typeof c === 'boolean') return (v) => v === c;
  const m = /^(<=|>=|<>|=|<|>)?([\s\S]*)$/.exec(toStr(c)); const op = m[1] || '='; const rest = m[2];
  const n = rest.trim() !== '' && !Number.isNaN(Number(rest)) ? Number(rest) : null;
  const wild = /[*?]/.test(rest) ? new RegExp('^' + rest.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*').replace(/\?/g, '.') + '$', 'i') : null;
  return (v) => {
    if (n !== null) {
      if (typeof v !== 'number') return op === '<>';
      return op === '=' ? v === n : op === '<>' ? v !== n : op === '<' ? v < n : op === '>' ? v > n : op === '<=' ? v <= n : v >= n;
    }
    if (op === '=' || op === '<>') {
      const eq = wild ? typeof v === 'string' && wild.test(v) : toStr(v).toLowerCase() === rest.toLowerCase() && v != null;
      return op === '=' ? eq : !eq;
    }
    if (typeof v !== 'string') return false;
    const d = compare(v, rest);
    return op === '<' ? d < 0 : op === '>' ? d > 0 : op === '<=' ? d <= 0 : d >= 0;
  };
}

// workbook: { sheets: [{ name, rows, cols }], getCell(sheetIndex, r, c) -> valor evaluado (puede ser XlError) }
export function createEvaluator(workbook) {
  const findSheet = (name, cur) => { if (!name) return cur; const i = workbook.sheets.findIndex((s) => s.name.toLowerCase() === name.toLowerCase()); if (i < 0) throw err('#REF!'); return i; };
  const rng = (sh, r1, c1, r2, c2) => {
    const S = workbook.sheets[sh];
    if (r1 == null) { r1 = 0; r2 = S.rows - 1; }
    const R1 = Math.min(r1, r2), R2 = Math.max(r1, r2), C1 = Math.min(c1, c2), C2 = Math.max(c1, c2);
    return { rg: true, sh, r1: R1, c1: C1, r2: Math.min(R2, S.rows - 1), c2: Math.min(C2, S.cols - 1), get: (r, c) => workbook.getCell(sh, R1 + r, C1 + c), h: Math.min(R2, S.rows - 1) - R1 + 1, w: Math.min(C2, S.cols - 1) - C1 + 1 };
  };
  const cellsOf = (g) => { const o = []; for (let r = 0; r < g.h; r++) for (let c = 0; c < g.w; c++) o.push(g.get(r, c)); return o; };

  function ev(n, cur) {
    switch (n.t) {
      case 'num': case 'str': case 'bool': return n.v;
      case 'pct': return toNum(ev(n.e, cur)) / 100;
      case 'un': return -toNum(scalar(ev(n.e, cur)));
      case 'ref': { const v = workbook.getCell(findSheet(n.sheet, cur), n.r, n.c); if (isErr(v)) throw v; return v; }
      case 'range': return rng(findSheet(n.sheet, cur), n.r1, n.c1, n.r2, n.c2);
      case 'bin': {
        const l = scalar(ev(n.l, cur)), r = scalar(ev(n.r, cur));
        if (isErr(l)) throw l; if (isErr(r)) throw r;
        if (n.op === '&') return toStr(l) + toStr(r);
        if (['=', '<>', '<', '>', '<=', '>='].includes(n.op)) { const d = compare(l, r); return n.op === '=' ? d === 0 : n.op === '<>' ? d !== 0 : n.op === '<' ? d < 0 : n.op === '>' ? d > 0 : n.op === '<=' ? d <= 0 : d >= 0; }
        const a = toNum(l), b = toNum(r);
        if (n.op === '+') return a + b;
        if (n.op === '-') return a - b;
        if (n.op === '*') return a * b;
        if (n.op === '/') { if (b === 0) throw err('#DIV/0!'); return a / b; }
        const p = a ** b; if (!Number.isFinite(p)) throw err('#NUM!'); return p;
      }
      case 'call': return call(n, cur);
      default: throw err('#NAME?');
    }
  }
  function scalar(v) { if (isRange(v)) { if (v.h === 1 && v.w === 1) return v.get(0, 0); throw err('#VALUE!'); } return v; }
  // valores numéricos de los argumentos (rangos: solo números; escalares: convertidos)
  function numbers(args, cur, { skipErr = false } = {}) {
    const out = [];
    for (const a of args) {
      const v = ev(a, cur);
      if (isRange(v)) { for (const x of cellsOf(v)) { if (isErr(x)) { if (skipErr) continue; throw x; } if (typeof x === 'number') out.push(x); } }
      else { if (isErr(v)) { if (skipErr) continue; throw v; } if (v != null && v !== '') out.push(toNum(v)); }
    }
    return out;
  }
  function pairs(args, cur, from) {   // (rango, criterio) repetidos desde la posición `from`
    const ps = [];
    for (let i = from; i + 1 < args.length; i += 2) {
      const g = ev(args[i], cur); if (!isRange(g)) throw err('#VALUE!');
      ps.push({ g, t: crit(scalar(ev(args[i + 1], cur))) });
    }
    if (ps.some((p) => p.g.h !== ps[0].g.h || p.g.w !== ps[0].g.w)) throw err('#VALUE!');
    return ps;
  }
  const matches = (ps, r, c) => ps.every((p) => { const v = p.g.get(r, c); return !isErr(v) && p.t(v); });
  const arg = (a, i, cur, def) => (a[i] === undefined ? def : ev(a[i], cur));

  function call(n, cur) {
    const fn = ALIAS[n.fn] || n.fn, a = n.args;
    const need = (k) => { if (a.length < k) throw err('#VALUE!'); };
    switch (fn) {
      case 'SUM': return numbers(a, cur).reduce((x, y) => x + y, 0);
      case 'AVERAGE': { const v = numbers(a, cur); if (!v.length) throw err('#DIV/0!'); return v.reduce((x, y) => x + y, 0) / v.length; }
      case 'MIN': { const v = numbers(a, cur); return v.length ? Math.min(...v) : 0; }
      case 'MAX': { const v = numbers(a, cur); return v.length ? Math.max(...v) : 0; }
      case 'MEDIAN': { const v = numbers(a, cur).sort((x, y) => x - y); if (!v.length) throw err('#NUM!'); const m = v.length >> 1; return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2; }
      case 'COUNT': return numbers(a, cur, { skipErr: true }).length;
      case 'COUNTA': { let k = 0; for (const x of a) { const v = ev(x, cur); if (isRange(v)) k += cellsOf(v).filter((y) => y != null && y !== '').length; else if (v != null) k++; } return k; }
      case 'COUNTBLANK': { let k = 0; for (const x of a) { const v = ev(x, cur); if (isRange(v)) k += cellsOf(v).filter((y) => y == null || y === '').length; } return k; }
      case 'COUNTIF': { need(2); const ps = pairs(a, cur, 0); let k = 0; for (let r = 0; r < ps[0].g.h; r++) for (let c = 0; c < ps[0].g.w; c++) if (matches(ps, r, c)) k++; return k; }
      case 'COUNTIFS': { need(2); const ps = pairs(a, cur, 0); let k = 0; for (let r = 0; r < ps[0].g.h; r++) for (let c = 0; c < ps[0].g.w; c++) if (matches(ps, r, c)) k++; return k; }
      case 'SUMIF': case 'AVERAGEIF': {
        need(2); const ps = pairs(a.slice(0, 2), cur, 0); const sg = a[2] ? ev(a[2], cur) : ps[0].g; if (!isRange(sg)) throw err('#VALUE!');
        let s = 0, k = 0; for (let r = 0; r < ps[0].g.h; r++) for (let c = 0; c < ps[0].g.w; c++) if (matches(ps, r, c)) { const v = sg.get(r, c); if (isErr(v)) throw v; if (typeof v === 'number') { s += v; k++; } }
        if (fn === 'SUMIF') return s; if (!k) throw err('#DIV/0!'); return s / k;
      }
      case 'SUMIFS': case 'AVERAGEIFS': {
        need(3); const sg = ev(a[0], cur); if (!isRange(sg)) throw err('#VALUE!'); const ps = pairs(a, cur, 1);
        if (ps[0].g.h !== sg.h || ps[0].g.w !== sg.w) throw err('#VALUE!');
        let s = 0, k = 0; for (let r = 0; r < sg.h; r++) for (let c = 0; c < sg.w; c++) if (matches(ps, r, c)) { const v = sg.get(r, c); if (isErr(v)) throw v; if (typeof v === 'number') { s += v; k++; } }
        if (fn === 'SUMIFS') return s; if (!k) throw err('#DIV/0!'); return s / k;
      }
      case 'SUMPRODUCT': {
        need(1); const gs = a.map((x) => ev(x, cur)); if (gs.some((g) => !isRange(g) || g.h !== gs[0].h || g.w !== gs[0].w)) throw err('#VALUE!');
        let s = 0; for (let r = 0; r < gs[0].h; r++) for (let c = 0; c < gs[0].w; c++) { let p = 1; for (const g of gs) { const v = g.get(r, c); if (isErr(v)) throw v; p *= typeof v === 'number' ? v : 0; } s += p; } return s;
      }
      case 'LARGE': case 'SMALL': { need(2); const v = numbers([a[0]], cur).sort((x, y) => x - y); const k = toNum(ev(a[1], cur)); if (k < 1 || k > v.length) throw err('#NUM!'); return fn === 'LARGE' ? v[v.length - k] : v[k - 1]; }
      case 'IF': { need(2); return truthy(scalar(ev(a[0], cur))) ? scalar(ev(a[1], cur)) : a[2] ? scalar(ev(a[2], cur)) : false; }
      case 'IFERROR': { need(2); try { const v = scalar(ev(a[0], cur)); if (isErr(v)) throw v; return v; } catch (e) { if (e instanceof XlError) return scalar(ev(a[1], cur)); throw e; } }
      case 'AND': { need(1); return a.every((x) => { const v = ev(x, cur); return isRange(v) ? cellsOf(v).filter((y) => y != null).every((y) => truthy(y)) : truthy(v); }); }
      case 'OR': { need(1); return a.some((x) => { const v = ev(x, cur); return isRange(v) ? cellsOf(v).filter((y) => y != null).some((y) => truthy(y)) : truthy(v); }); }
      case 'NOT': need(1); return !truthy(scalar(ev(a[0], cur)));
      case 'ROUND': case 'ROUNDUP': case 'ROUNDDOWN': {
        need(1); const v = toNum(scalar(ev(a[0], cur))), d = a[1] ? toNum(ev(a[1], cur)) : 0, f = 10 ** d, x = v * f;
        const y = fn === 'ROUND' ? Math.sign(x) * Math.round(Math.abs(x) + 1e-9) : fn === 'ROUNDUP' ? Math.sign(x) * Math.ceil(Math.abs(x) - 1e-9) : Math.sign(x) * Math.floor(Math.abs(x) + 1e-9);
        return y / f;
      }
      case 'ABS': need(1); return Math.abs(toNum(scalar(ev(a[0], cur))));
      case 'SQRT': { need(1); const v = toNum(scalar(ev(a[0], cur))); if (v < 0) throw err('#NUM!'); return Math.sqrt(v); }
      case 'INT': need(1); return Math.floor(toNum(scalar(ev(a[0], cur))));
      case 'MOD': { need(2); const x = toNum(ev(a[0], cur)), y = toNum(ev(a[1], cur)); if (y === 0) throw err('#DIV/0!'); return x - y * Math.floor(x / y); }
      case 'POWER': need(2); return toNum(ev(a[0], cur)) ** toNum(ev(a[1], cur));
      case 'ISNUMBER': { need(1); try { const v = scalar(ev(a[0], cur)); return typeof v === 'number'; } catch { return false; } }
      case 'ISBLANK': { need(1); try { const v = scalar(ev(a[0], cur)); return v == null || v === ''; } catch { return false; } }
      case 'ISERROR': { need(1); try { const v = scalar(ev(a[0], cur)); return isErr(v); } catch (e) { return e instanceof XlError; } }
      case 'CONCAT': return a.map((x) => { const v = ev(x, cur); return isRange(v) ? cellsOf(v).map(toStr).join('') : toStr(v); }).join('');
      case 'LEFT': { need(1); return toStr(scalar(ev(a[0], cur))).slice(0, a[1] ? toNum(ev(a[1], cur)) : 1); }
      case 'RIGHT': { need(1); const s = toStr(scalar(ev(a[0], cur))), k = a[1] ? toNum(ev(a[1], cur)) : 1; return k ? s.slice(-k) : ''; }
      case 'MID': { need(3); const s = toStr(scalar(ev(a[0], cur))), st = toNum(ev(a[1], cur)), k = toNum(ev(a[2], cur)); return s.slice(st - 1, st - 1 + k); }
      case 'LEN': need(1); return toStr(scalar(ev(a[0], cur))).length;
      case 'UPPER': need(1); return toStr(scalar(ev(a[0], cur))).toUpperCase();
      case 'LOWER': need(1); return toStr(scalar(ev(a[0], cur))).toLowerCase();
      case 'TRIM': need(1); return toStr(scalar(ev(a[0], cur))).trim().replace(/\s+/g, ' ');
      case 'VLOOKUP': {
        need(3); const key = scalar(ev(a[0], cur)), g = ev(a[1], cur), ci = toNum(ev(a[2], cur)); if (isErr(key)) throw key; if (!isRange(g)) throw err('#VALUE!');
        if (ci < 1 || ci > g.w) throw err('#REF!');
        const exact = a[3] !== undefined && !truthy(scalar(ev(a[3], cur)));
        if (exact) { for (let r = 0; r < g.h; r++) { const k = g.get(r, 0); if (!isErr(k) && k != null && compare(k, key) === 0 && rank(k) === rank(key)) { const v = g.get(r, ci - 1); if (isErr(v)) throw v; return v; } } throw err('#N/A'); }
        let hit = -1; for (let r = 0; r < g.h; r++) { const k = g.get(r, 0); if (k == null || isErr(k) || rank(k) !== rank(key)) continue; if (compare(k, key) <= 0) hit = r; else break; }
        if (hit < 0) throw err('#N/A'); const v = g.get(hit, ci - 1); if (isErr(v)) throw v; return v;
      }
      case 'XLOOKUP': {
        need(3); const key = scalar(ev(a[0], cur)), la = ev(a[1], cur), ra = ev(a[2], cur); if (isErr(key)) throw key;
        if (!isRange(la) || !isRange(ra)) throw err('#VALUE!'); const vert = la.w === 1;
        const len = vert ? la.h : la.w;
        for (let i = 0; i < len; i++) { const k = vert ? la.get(i, 0) : la.get(0, i); if (!isErr(k) && k != null && rank(k) === rank(key) && compare(k, key) === 0) { const v = vert ? ra.get(i, 0) : ra.get(0, i); if (isErr(v)) throw v; return v; } }
        if (a[3]) return scalar(ev(a[3], cur)); throw err('#N/A');
      }
      case 'MATCH': {
        need(2); const key = scalar(ev(a[0], cur)), g = ev(a[1], cur), t = a[2] ? toNum(ev(a[2], cur)) : 1; if (isErr(key)) throw key; if (!isRange(g)) throw err('#VALUE!');
        const vals = cellsOf(g);
        if (t === 0) { const i = vals.findIndex((v) => v != null && !isErr(v) && rank(v) === rank(key) && (typeof key === 'string' ? crit('=' + key)(v) : compare(v, key) === 0)); if (i < 0) throw err('#N/A'); return i + 1; }
        let hit = -1; vals.forEach((v, i) => { if (v == null || isErr(v) || rank(v) !== rank(key)) return; const d = compare(v, key); if (t > 0 ? d <= 0 : d >= 0) hit = i; });
        if (hit < 0) throw err('#N/A'); return hit + 1;
      }
      case 'INDEX': {
        need(2); const g = ev(a[0], cur); if (!isRange(g)) throw err('#VALUE!'); const rr = toNum(ev(a[1], cur)), cc = a[2] ? toNum(ev(a[2], cur)) : (g.h === 1 ? 0 : 1);
        let r = rr, c = cc; if (g.h === 1 && !a[2]) { r = 1; c = rr; } else if (g.w === 1 && !a[2]) { c = 1; }
        if (r < 1 || c < 1 || r > g.h || c > g.w) throw err('#REF!'); const v = g.get(r - 1, c - 1); if (isErr(v)) throw v; return v;
      }
      default: throw err('#NAME?');
    }
  }

  return {
    // Evalúa el texto de una celda en una hoja. Devuelve número | cadena | booleano | null | XlError.
    evalFormula(src, sheetIdx) {
      try { const v = scalar(ev(parseFormula(src.slice(1)), sheetIdx)); return isRange(v) ? err('#VALUE!') : v; }
      catch (e) { if (e instanceof XlError) return e; throw e; }
    },
  };
}

// Valor de una celda cruda (texto escrito o cargado del CSV)
export function literal(raw) {
  if (raw == null) return null;
  const s = String(raw);
  if (s === '') return null;
  const t = s.trim();
  if (/^-?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(t)) return Number(t);
  const u = t.toUpperCase(); if (u === 'TRUE' || u === 'VERDADERO') return true; if (u === 'FALSE' || u === 'FALSO') return false;
  return s;
}
