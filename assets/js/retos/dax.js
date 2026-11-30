// Intérprete de un subconjunto de DAX para los retos de BI. No es el motor de Power BI: evalúa en el navegador
// un conjunto de funciones habituales con contexto de filtro (CALCULATE, ALL, FILTER) y contexto de fila (iteradores).
// Sin relaciones entre tablas: cada medida trabaja sobre las tablas del caso por separado.
export class DaxError extends Error {}

export const FUNCTIONS = {
  'Agregación': ['SUM', 'AVERAGE', 'MIN', 'MAX', 'COUNT', 'COUNTROWS', 'DISTINCTCOUNT'],
  'Iteradores': ['SUMX', 'AVERAGEX', 'MINX', 'MAXX'],
  'Contexto': ['CALCULATE', 'FILTER', 'ALL', 'REMOVEFILTERS'],
  'Lógica y cálculo': ['DIVIDE', 'IF', 'AND', 'OR', 'NOT', 'ROUND', 'ABS', 'BLANK', 'VAR … RETURN'],
};
const KNOWN = new Set(['SUM', 'AVERAGE', 'MIN', 'MAX', 'COUNT', 'COUNTA', 'COUNTROWS', 'DISTINCTCOUNT', 'SUMX', 'AVERAGEX', 'MINX', 'MAXX', 'CALCULATE', 'FILTER', 'ALL', 'REMOVEFILTERS', 'DIVIDE', 'IF', 'AND', 'OR', 'NOT', 'ROUND', 'ABS', 'BLANK']);

/* ------------------------------------------------------------------ léxico */
function tokenize(src) {
  const out = []; let i = 0;
  const n = src.length;
  while (i < n) {
    const c = src[i];
    if (/\s/.test(c)) { i++; continue; }
    if ((c === '/' && src[i + 1] === '/') || (c === '-' && src[i + 1] === '-')) { while (i < n && src[i] !== '\n') i++; continue; }
    if (c === '/' && src[i + 1] === '*') { const e = src.indexOf('*/', i + 2); i = e < 0 ? n : e + 2; continue; }
    if (/\d/.test(c) || (c === '.' && /\d/.test(src[i + 1] || ''))) {
      let j = i; while (j < n && /[\d.]/.test(src[j])) j++;
      out.push({ t: 'num', v: parseFloat(src.slice(i, j)), p: i }); i = j; continue;
    }
    if (c === '"') {
      let j = i + 1, s = '';
      while (j < n) { if (src[j] === '"') { if (src[j + 1] === '"') { s += '"'; j += 2; continue; } break; } s += src[j++]; }
      if (j >= n) throw new DaxError('Falta cerrar unas comillas (").');
      out.push({ t: 'str', v: s, p: i }); i = j + 1; continue;
    }
    if (c === "'") {
      const e = src.indexOf("'", i + 1); if (e < 0) throw new DaxError("Falta cerrar unas comillas simples (').");
      out.push({ t: 'qid', v: src.slice(i + 1, e), p: i }); i = e + 1; continue;
    }
    if (c === '[') {
      const e = src.indexOf(']', i + 1); if (e < 0) throw new DaxError('Falta cerrar un corchete ].');
      out.push({ t: 'br', v: src.slice(i + 1, e).trim(), p: i }); i = e + 1; continue;
    }
    const two = src.slice(i, i + 2);
    if (['<>', '<=', '>=', '&&', '||'].includes(two)) { out.push({ t: 'op', v: two, p: i }); i += 2; continue; }
    if ('+-*/=<>&'.includes(c)) { out.push({ t: 'op', v: c, p: i }); i++; continue; }
    if ('(),{}'.includes(c)) { out.push({ t: 'p', v: c, p: i }); i++; continue; }
    if (/[A-Za-z_À-ɏ]/.test(c)) {
      let j = i; while (j < n && /[A-Za-z0-9_À-ɏ.]/.test(src[j])) j++;
      out.push({ t: 'id', v: src.slice(i, j), p: i }); i = j; continue;
    }
    throw new DaxError(`Carácter no reconocido: «${c}».`);
  }
  return out;
}

/* ------------------------------------------------------------------ sintaxis */
class Parser {
  constructor(tokens) { this.k = tokens; this.i = 0; }
  peek(o = 0) { return this.k[this.i + o]; }
  next() { return this.k[this.i++]; }
  isP(v) { const t = this.peek(); return t && t.t === 'p' && t.v === v; }
  isOp(v) { const t = this.peek(); return t && t.t === 'op' && t.v === v; }
  isId(v) { const t = this.peek(); return t && t.t === 'id' && t.v.toUpperCase() === v; }
  expectP(v) {
    if (!this.isP(v)) { const t = this.peek(); throw new DaxError(`Se esperaba «${v}»${t ? ` y se encontró «${t.v}»` : ' al final de la fórmula'}.`); }
    return this.next();
  }
  parse() {
    if (!this.k.length) throw new DaxError('La fórmula está vacía.');
    const e = this.expr();
    if (this.i < this.k.length) throw new DaxError(`Sobra «${this.peek().v}» en la fórmula. Revisa paréntesis y comas.`);
    return e;
  }
  expr() {
    if (this.isId('VAR')) {
      const decls = [];
      while (this.isId('VAR')) {
        this.next(); const nm = this.next();
        if (!nm || nm.t !== 'id') throw new DaxError('Después de VAR va el nombre de la variable.');
        if (!this.isOp('=')) throw new DaxError(`Después de VAR ${nm.v} va «=».`);
        this.next(); decls.push({ name: nm.v.toLowerCase(), e: this.or() });
      }
      if (!this.isId('RETURN')) throw new DaxError('Después de las variables falta RETURN.');
      this.next();
      return { t: 'vars', decls, body: this.expr() };
    }
    return this.or();
  }
  or() { let l = this.and(); while (this.isOp('||')) { this.next(); l = { t: 'bin', op: '||', l, r: this.and() }; } return l; }
  and() { let l = this.cmp(); while (this.isOp('&&')) { this.next(); l = { t: 'bin', op: '&&', l, r: this.cmp() }; } return l; }
  cmp() {
    const l = this.add(); const t = this.peek();
    if (t && t.t === 'op' && ['=', '<>', '<', '>', '<=', '>='].includes(t.v)) { this.next(); return { t: 'bin', op: t.v, l, r: this.add() }; }
    if (this.isId('IN')) {
      this.next(); this.expectP('{'); const items = [];
      while (!this.isP('}')) { items.push(this.add()); if (this.isP(',')) this.next(); else break; }
      this.expectP('}'); return { t: 'in', l, items };
    }
    return l;
  }
  add() { let l = this.mul(); while (this.isOp('+') || this.isOp('-')) { const op = this.next().v; l = { t: 'bin', op, l, r: this.mul() }; } return l; }
  mul() { let l = this.unary(); while (this.isOp('*') || this.isOp('/')) { const op = this.next().v; l = { t: 'bin', op, l, r: this.unary() }; } return l; }
  unary() { if (this.isOp('-')) { this.next(); return { t: 'un', e: this.unary() }; } return this.primary(); }
  primary() {
    const t = this.next();
    if (!t) throw new DaxError('La fórmula termina antes de tiempo.');
    if (t.t === 'num') return { t: 'num', v: t.v };
    if (t.t === 'str') return { t: 'str', v: t.v };
    if (t.t === 'p' && t.v === '(') { const e = this.expr(); this.expectP(')'); return e; }
    if (t.t === 'br') return { t: 'ref', name: t.v };
    if (t.t === 'qid') return this.afterTable(t.v);
    if (t.t === 'id') {
      const up = t.v.toUpperCase();
      if (up === 'TRUE') return { t: 'bool', v: true };
      if (up === 'FALSE') return { t: 'bool', v: false };
      if (this.isP('(')) {
        this.next(); const args = [];
        if (!this.isP(')')) { for (;;) { args.push(this.expr()); if (this.isP(',')) this.next(); else break; } }
        this.expectP(')');
        if (!KNOWN.has(up)) throw new DaxError(`La función ${up} no está disponible en este simulador. Disponibles: ${Object.values(FUNCTIONS).flat().filter((x) => !x.includes(' ')).join(', ')}.`);
        return { t: 'call', fn: up, args };
      }
      return this.afterTable(t.v);
    }
    throw new DaxError(`No se entiende «${t.v}» en esa posición.`);
  }
  afterTable(name) {
    const t = this.peek();
    if (t && t.t === 'br') { this.next(); return { t: 'col', table: name, name: t.v }; }
    return { t: 'name', name };       // tabla o variable; se resuelve al evaluar
  }
}

export function parseMeasure(src) {
  const m = /^\s*([^=\n]+?)\s*=\s*([\s\S]*)$/.exec(src);
  if (!m) throw new DaxError('Escribe la medida como  Nombre = expresión  (por ejemplo: Total = SUM(tabla[columna])).');
  let name = m[1].trim().replace(/^\[|\]$/g, '').replace(/^'|'$/g, '').trim();
  if (!name || /[()+\-*/<>,"]/.test(name)) throw new DaxError('El nombre de la medida no es válido. Usa letras, números y espacios.');
  return { name, ast: new Parser(tokenize(m[2])).parse() };
}

/* ------------------------------------------------------------------ evaluación */
const isNum = (x) => typeof x === 'number' && Number.isFinite(x);
const lc = (x) => (typeof x === 'string' ? x.toLowerCase() : x);
function cmpTest(op, val) {
  const v = lc(val);
  return (x) => {
    if (x == null) return false;
    const a = lc(x);
    const c = typeof a === 'number' && typeof v === 'number' ? a - v : String(a) < String(v) ? -1 : String(a) > String(v) ? 1 : 0;
    return op === '=' ? c === 0 : op === '<>' ? c !== 0 : op === '<' ? c < 0 : op === '>' ? c > 0 : op === '<=' ? c <= 0 : c >= 0;
  };
}

export function createEngine(tables) {
  const findTable = (name) => tables.find((t) => t.name.toLowerCase() === String(name).toLowerCase());
  const findCol = (t, name) => t.cols.findIndex((c) => c.name.toLowerCase() === String(name).toLowerCase());
  let uid = 0;

  function colRef(n, env) {
    if (n.t === 'col') {
      const t = findTable(n.table);
      if (!t) throw new DaxError(`No existe la tabla «${n.table}». Tablas: ${tables.map((x) => x.name).join(', ')}.`);
      const ci = findCol(t, n.name);
      if (ci < 0) throw new DaxError(`La tabla «${t.name}» no tiene la columna «${n.name}». Columnas: ${t.cols.map((c) => c.name).join(', ')}.`);
      return { t, ci };
    }
    if (n.t === 'ref') {          // [col] sin tabla: columna de la tabla de la fila actual, o de la única tabla
      const t = env.row ? env.row.table : tables.length === 1 ? tables[0] : null;
      const ci = t ? findCol(t, n.name) : -1;
      if (ci >= 0) return { t, ci };
    }
    throw new DaxError('Aquí se esperaba una columna, por ejemplo tabla[columna].');
  }
  function rowsOf(t, filters) {
    const fs = [...filters.values()].filter((f) => f.t === t);
    if (!fs.length) return t.rows;
    return t.rows.filter((r) => fs.every((f) => (f.rows ? f.rows.has(r) : f.test(r[f.ci]))));
  }
  const tableLike = (n) => n.t === 'name' || (n.t === 'call' && ['FILTER', 'ALL'].includes(n.fn));
  function tableExpr(n, env) {
    if (n.t === 'name') {
      const t = findTable(n.name);
      if (!t) throw new DaxError(`«${n.name}» no es una tabla. Tablas: ${tables.map((x) => x.name).join(', ')}.`);
      return { t, rows: rowsOf(t, env.filters) };
    }
    if (n.t === 'call' && n.fn === 'ALL') {
      if (n.args[0] && n.args[0].t === 'name') { const t = findTable(n.args[0].name); if (!t) throw new DaxError(`«${n.args[0].name}» no es una tabla.`); return { t, rows: t.rows }; }
      throw new DaxError('ALL(columna) solo se usa dentro de CALCULATE. Aquí usa ALL(tabla).');
    }
    if (n.t === 'call' && n.fn === 'FILTER') {
      if (n.args.length !== 2) throw new DaxError('FILTER necesita dos argumentos: FILTER(tabla, condición).');
      const src = tableExpr(n.args[0], env);
      const rows = src.rows.filter((r) => truthy(ev(n.args[1], { ...env, row: { table: src.t, row: r } })));
      return { t: src.t, rows };
    }
    throw new DaxError('Aquí se esperaba una tabla (por ejemplo la tabla, FILTER(...) o ALL(tabla)).');
  }
  const truthy = (x) => x === true || (isNum(x) && x !== 0);
  const num = (x) => (x == null || x === false ? 0 : x === true ? 1 : x);
  const scalar = (x, what) => { if (x && typeof x === 'object' && x.rows) throw new DaxError(`${what} devuelve una tabla; aquí se necesita un valor.`); return x; };

  // Filtros que CALCULATE añade o quita
  function applyFilter(arg, env, filters) {
    if (arg.t === 'call' && (arg.fn === 'ALL' || arg.fn === 'REMOVEFILTERS')) {
      const a = arg.args[0];
      if (!a) { filters.clear(); return; }
      if (a.t === 'name') { const t = findTable(a.name); if (!t) throw new DaxError(`«${a.name}» no es una tabla.`); for (const [k, f] of [...filters]) if (f.t === t) filters.delete(k); return; }
      const { t, ci } = colRef(a, env); filters.delete(`${t.name}|${ci}`); return;
    }
    if (arg.t === 'call' && arg.fn === 'FILTER') {
      const r = tableExpr(arg, env); filters.set(`#${uid++}`, { t: r.t, rows: new Set(r.rows) }); return;
    }
    const preds = [];
    (function walk(n) {
      if (n.t === 'bin' && n.op === '&&') { walk(n.l); walk(n.r); return; }
      if (n.t === 'bin' && ['=', '<>', '<', '>', '<=', '>='].includes(n.op) && (n.l.t === 'col' || n.l.t === 'ref')) {
        const c = colRef(n.l, env); const val = scalar(ev(n.r, { ...env, row: null }), 'El valor del filtro');
        preds.push({ ...c, test: cmpTest(n.op, val) }); return;
      }
      if (n.t === 'in' && (n.l.t === 'col' || n.l.t === 'ref')) {
        const c = colRef(n.l, env); const set = new Set(n.items.map((it) => lc(scalar(ev(it, { ...env, row: null }), 'El valor del filtro'))));
        preds.push({ ...c, test: (x) => x != null && set.has(lc(x)) }); return;
      }
      throw new DaxError('Ese filtro no es compatible. Usa tabla[columna] = valor (o <, >, <>, IN {…}), FILTER(tabla, condición) o ALL(…).');
    })(arg);
    // un filtro nuevo sobre una columna reemplaza el que hubiera en el contexto (como en Power BI)
    for (const p of preds) filters.set(`${p.t.name}|${p.ci}`, { t: p.t, ci: p.ci, test: p.test });
  }

  function aggregate(fn, n, env) {
    const { t, ci } = colRef(n, env);
    const rows = rowsOf(t, env.filters);
    if (fn === 'DISTINCTCOUNT') return new Set(rows.map((r) => r[ci]).filter((x) => x != null)).size;
    const v = rows.map((r) => r[ci]).filter((x) => x != null);
    if (fn === 'COUNT' || fn === 'COUNTA') return v.length;
    if (!t.cols[ci].numeric) throw new DaxError(`${fn} necesita una columna numérica; «${t.cols[ci].name}» es de texto.`);
    if (!v.length) return null;
    if (fn === 'SUM') return v.reduce((a, b) => a + b, 0);
    if (fn === 'AVERAGE') return v.reduce((a, b) => a + b, 0) / v.length;
    return fn === 'MIN' ? Math.min(...v) : Math.max(...v);
  }

  function call(n, env) {
    const { fn, args } = n;
    const need = (k) => { if (args.length < k) throw new DaxError(`${fn} necesita al menos ${k} argumento${k > 1 ? 's' : ''}.`); };
    switch (fn) {
      case 'SUM': case 'AVERAGE': case 'MIN': case 'MAX': case 'COUNT': case 'COUNTA': case 'DISTINCTCOUNT':
        need(1); return aggregate(fn, args[0], env);
      case 'COUNTROWS': need(1); return tableExpr(args[0], env).rows.length;
      case 'SUMX': case 'AVERAGEX': case 'MINX': case 'MAXX': {
        need(2); const src = tableExpr(args[0], env);
        const v = src.rows.map((r) => scalar(ev(args[1], { ...env, row: { table: src.t, row: r } }), fn)).filter((x) => isNum(x));
        if (!v.length) return null;
        if (fn === 'SUMX') return v.reduce((a, b) => a + b, 0);
        if (fn === 'AVERAGEX') return v.reduce((a, b) => a + b, 0) / v.length;
        return fn === 'MINX' ? Math.min(...v) : Math.max(...v);
      }
      case 'CALCULATE': {
        need(1); const filters = new Map(env.filters);
        for (const f of args.slice(1)) applyFilter(f, env, filters);
        return ev(args[0], { ...env, filters });
      }
      case 'DIVIDE': {
        need(2); const a = scalar(ev(args[0], env), 'DIVIDE'), b = scalar(ev(args[1], env), 'DIVIDE');
        if (a == null || !isNum(b) || b === 0) return args[2] ? ev(args[2], env) : null;
        return a / b;
      }
      case 'IF': { need(2); return truthy(ev(args[0], env)) ? ev(args[1], env) : args[2] ? ev(args[2], env) : null; }
      case 'AND': need(2); return truthy(ev(args[0], env)) && truthy(ev(args[1], env));
      case 'OR': need(2); return truthy(ev(args[0], env)) || truthy(ev(args[1], env));
      case 'NOT': need(1); return !truthy(ev(args[0], env));
      case 'ROUND': { need(1); const v = ev(args[0], env), d = args[1] ? ev(args[1], env) : 0; return v == null ? null : Math.round(v * 10 ** d) / 10 ** d; }
      case 'ABS': { need(1); const v = ev(args[0], env); return v == null ? null : Math.abs(v); }
      case 'BLANK': return null;
      case 'FILTER': case 'ALL': case 'REMOVEFILTERS':
        throw new DaxError(`${fn} devuelve una tabla o un filtro; úsala dentro de CALCULATE, COUNTROWS o un iterador (SUMX…).`);
      default: throw new DaxError(`Función no disponible: ${fn}.`);
    }
  }

  function ev(n, env) {
    switch (n.t) {
      case 'num': case 'str': case 'bool': return n.v;
      case 'un': return -num(scalar(ev(n.e, env), 'El valor'));
      case 'vars': {
        const vars = new Map(env.vars);
        for (const d of n.decls) vars.set(d.name, ev(d.e, { ...env, vars }));
        return ev(n.body, { ...env, vars });
      }
      case 'name': {
        const k = n.name.toLowerCase();
        if (env.vars && env.vars.has(k)) return env.vars.get(k);
        return tableExpr(n, env);     // una tabla sola se devuelve como tabla
      }
      case 'col': {
        const { t, ci } = colRef(n, env);
        if (env.row && env.row.table === t) return env.row.row[ci];
        throw new DaxError(`No puedes usar ${t.name}[${t.cols[ci].name}] suelta. Agrégala con SUM, AVERAGE… o recórrela con un iterador como SUMX.`);
      }
      case 'ref': {
        const m = env.measures.get(n.name.toLowerCase());
        if (m) {
          if ((env.depth || 0) > 20) throw new DaxError('Hay una medida que se llama a sí misma.');
          return ev(m.ast, { ...env, depth: (env.depth || 0) + 1, row: null });
        }
        if (env.row) { const { t, ci } = colRef(n, env); return env.row.row[ci]; }
        throw new DaxError(`No existe la medida [${n.name}].`);
      }
      case 'call': return call(n, env);
      case 'in': {
        const v = lc(scalar(ev(n.l, env), 'El valor')); return n.items.some((it) => lc(ev(it, env)) === v);
      }
      case 'bin': {
        if (n.op === '&&') return truthy(ev(n.l, env)) && truthy(ev(n.r, env));
        if (n.op === '||') return truthy(ev(n.l, env)) || truthy(ev(n.r, env));
        const l = scalar(ev(n.l, env), 'El valor'), r = scalar(ev(n.r, env), 'El valor');
        if (['=', '<>', '<', '>', '<=', '>='].includes(n.op)) return l == null || r == null ? (n.op === '<>' ? l !== r : false) : cmpTest(n.op, r)(l);
        const a = num(l), b = num(r);
        if (n.op === '+') return a + b;
        if (n.op === '-') return a - b;
        if (n.op === '*') return a * b;
        if (b === 0) return null;
        return a / b;
      }
      default: throw new DaxError('Expresión no reconocida.');
    }
  }

  return {
    findTable, findCol, rowsOf,
    // Evalúa un AST en un contexto de filtro (Map). measures: Map nombre(minúsculas) -> {ast}
    evaluate(ast, filters, measures) {
      const r = ev(ast, { filters, measures, row: null, vars: new Map() });
      if (r && typeof r === 'object' && r.rows) throw new DaxError('La medida devuelve una tabla. Una medida debe devolver un solo valor (usa COUNTROWS, SUM…).');
      return typeof r === 'boolean' ? (r ? 1 : 0) : r;
    },
  };
}
