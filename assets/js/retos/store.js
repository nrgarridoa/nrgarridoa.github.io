// Avance de Retos guardado en el navegador (localStorage). Clásico (no módulo) para usarlo igual desde Alpine y desde app.js.
(function () {
  var KEY = 'retos:v1';
  var RANKS = [
    { min: 0, name: 'Pasante' },
    { min: 100, name: 'Analista' },
    { min: 250, name: 'Analista senior' }
  ];
  function read() {
    var d = {};
    try { d = JSON.parse(localStorage.getItem(KEY) || '{}') || {}; } catch (e) { d = {}; }
    d.solved = d.solved || {};
    d.hints = d.hints || {};
    return d;
  }
  function write(d, silent) {
    try { localStorage.setItem(KEY, JSON.stringify(d)); } catch (e) { /* sin almacenamiento */ }
    if (!silent) { try { window.dispatchEvent(new CustomEvent('retos:change')); } catch (e) { /* nada */ } }   // avisa a la nube (si hay sesión)
  }
  var S = {
    isSolved: function (slug) { return !!read().solved[slug]; },
    info: function (slug) { return read().solved[slug] || null; },
    hints: function (slug) { return read().hints[slug] || 0; },
    setHints: function (slug, n) { var d = read(); d.hints[slug] = n; write(d); },
    solve: function (slug, pts) {
      var d = read();
      if (!d.solved[slug]) d.solved[slug] = { pts: pts, at: new Date().toISOString() };
      write(d);
      return d.solved[slug];
    },
    points: function () {
      var s = read().solved, t = 0;
      Object.keys(s).forEach(function (k) { t += s[k].pts || 0; });
      return t;
    },
    count: function () { return Object.keys(read().solved).length; },
    rank: function (p) {
      if (p == null) p = S.points();
      var r = RANKS[0], next = null;
      RANKS.forEach(function (x) { if (p >= x.min) r = x; });
      RANKS.forEach(function (x) { if (!next && x.min > p) next = x; });
      return { name: r.name, next: next ? next.name : '', toNext: next ? next.min - p : 0 };
    },
    getCode: function (slug) { try { return localStorage.getItem('retos:code:' + slug); } catch (e) { return null; } },
    setCode: function (slug, v) { try { localStorage.setItem('retos:code:' + slug, v); } catch (e) { /* nada */ } },
    // Para la nube: lo que se sincroniza es solo lo resuelto y las pistas usadas (no el código escrito)
    export: function () { var d = read(); return { solved: d.solved, hints: d.hints }; },
    import: function (x) { var d = read(); d.solved = x.solved || {}; d.hints = x.hints || {}; write(d, true); },
    reset: function () { try { localStorage.removeItem(KEY); } catch (e) { /* nada */ } }
  };
  window.RetosStore = S;
})();
