// Aula virtual — Nilson Garrido
// SPA sin build: Firebase (Auth con Google + Firestore) cargado como módulo ES.
// Estructura pública de los cursos: /aula/catalog.json (generada por Jekyll).
// Contenido privado (videos, materiales, evaluaciones), alumnos, progreso y
// certificados: Firestore (ver /firestore.rules).
import { firebaseConfig, ADMIN_EMAIL, NOTIFY_URL } from './firebase-config.js';

const FB = 'https://www.gstatic.com/firebasejs/10.14.1/';
const root = document.getElementById('aula-root');
const DEMO = ['localhost', '127.0.0.1'].includes(location.hostname) && new URLSearchParams(location.search).has('demo');
const PASS_DEFAULT = 70;
const NOTIFY = DEMO ? (new URLSearchParams(location.search).get('notify') || '') : NOTIFY_URL;

/* ---------- utilidades ---------- */
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const safeUrl = (u) => (/^https:\/\//i.test(u || '') ? u : '#');
const norm = (e) => String(e || '').trim().toLowerCase();
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
const fmtDate = (iso) => { try { return new Date(iso).toLocaleDateString('es-PE', { day: 'numeric', month: 'long', year: 'numeric' }); } catch { return ''; } };
const ICON = {
  lock: '<svg class="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 018 0v3"/></svg>',
  chev: '<svg class="chev h-4 w-4 shrink-0 text-white/40 transition-transform" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 6l6 6-6 6"/></svg>',
  clock: '<svg class="h-3.5 w-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
  arrowL: '<svg class="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 6l-6 6 6 6"/></svg>',
  arrowR: '<svg class="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 6l6 6-6 6"/></svg>',
  ext: '<svg class="h-3.5 w-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 01-1 1H5a1 1 0 01-1-1V7a1 1 0 011-1h5"/></svg>',
  jupyter: '<svg class="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M5 9c1.8-2 4.2-3 7-3s5.2 1 7 3M5 15c1.8 2 4.2 3 7 3s5.2-1 7-3"/><circle cx="19.5" cy="5" r="1.2" fill="currentColor"/><circle cx="4.5" cy="19" r="1.2" fill="currentColor"/><circle cx="12" cy="12" r="1.6" fill="currentColor"/></svg>',
  note: '<svg class="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9M16.5 3.5a2.1 2.1 0 013 3L7 19l-4 1 1-4z"/></svg>',
  close: '<svg class="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg>',
  sidebar: '<svg class="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16"/></svg>',
  down: '<svg class="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 4v11m0 0l-4-4m4 4l4-4M5 20h14"/></svg>',
  expand: '<svg class="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/></svg>',
  book: '<svg class="h-5 w-5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 5a2 2 0 012-2h13v16H6a2 2 0 00-2 2zM4 19a2 2 0 012-2h13"/></svg>',
  tick: '<svg class="h-5 w-5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.7 2.7L16 9.5"/></svg>',
  award: '<svg class="h-5 w-5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="9" r="6"/><path d="M8.5 14.5L7 21l5-3 5 3-1.5-6.5"/></svg>',
  check: '<svg class="h-3 w-3" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="M5 13l4 4L19 7"/></svg>',
  file: '<svg class="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 3H7a2 2 0 00-2 2v14a2 2 0 002 2h10a2 2 0 002-2V8z"/><path d="M14 3v5h5"/></svg>',
  quiz: '<svg class="h-3.5 w-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M9.5 9.5a2.5 2.5 0 114 2c-.8.6-1.5 1-1.5 2M12 17h.01"/></svg>',
};

function parseVideo(v) {
  v = String(v || '').trim();
  if (!v) return null;
  let m;
  if ((m = v.match(/drive\.google\.com\/file\/d\/([\w-]+)/))) return { src: `https://drive.google.com/file/d/${m[1]}/preview` };
  if ((m = v.match(/(?:youtu\.be\/|[?&]v=|embed\/)([\w-]{11})/))) return { src: `https://www.youtube-nocookie.com/embed/${m[1]}?rel=0`, yt: m[1] };
  return null;
}

// Formato de evaluaciones (texto editable en administración):
//   ? Pregunta
//   - Opción incorrecta
//   + Opción correcta
//   = Explicación (opcional)
// Una línea en blanco separa preguntas.
function parseQuiz(text) {
  const questions = [];
  const blocks = String(text || '').split(/\n\s*\n/).map((b) => b.trim()).filter(Boolean);
  blocks.forEach((b, i) => {
    const q = { q: '', options: [], answer: -1, explain: '' };
    b.split('\n').forEach((raw) => {
      const l = raw.trim();
      if (l.startsWith('?')) q.q = l.slice(1).trim();
      else if (l.startsWith('+')) { q.answer = q.options.length; q.options.push(l.slice(1).trim()); }
      else if (l.startsWith('-')) q.options.push(l.slice(1).trim());
      else if (l.startsWith('=')) q.explain = l.slice(1).trim();
    });
    if (!q.q) throw new Error(`Pregunta ${i + 1}: falta el enunciado (línea que empieza con ?).`);
    if (q.options.length < 2) throw new Error(`Pregunta ${i + 1}: necesita al menos 2 opciones.`);
    if (q.answer < 0 || b.split('\n').filter((l) => l.trim().startsWith('+')).length !== 1) throw new Error(`Pregunta ${i + 1}: debe tener exactamente 1 opción correcta (línea que empieza con +).`);
    if (!q.explain) delete q.explain;
    questions.push(q);
  });
  return questions;
}
const quizToText = (questions) => (questions || []).map((q) => [`? ${q.q}`, ...q.options.map((o, i) => `${i === q.answer ? '+' : '-'} ${o}`), ...(q.explain ? [`= ${q.explain}`] : [])].join('\n')).join('\n\n');

function newCode() {
  const A = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
  const b = crypto.getRandomValues(new Uint8Array(12));
  const s = [...b].map((x) => A[x % A.length]).join('');
  return `NG-${s.slice(0, 4)}-${s.slice(4, 8)}-${s.slice(8, 12)}`;
}

/* ---------- capa de datos ---------- */
async function firebaseApi() {
  const [{ initializeApp }, A, F] = await Promise.all([
    import(FB + 'firebase-app.js'),
    import(FB + 'firebase-auth.js'),
    import(FB + 'firebase-firestore.js'),
  ]);
  const app = initializeApp(firebaseConfig);
  const auth = A.getAuth(app);
  const db = F.getFirestore(app);
  const read = async (ref) => { const s = await F.getDoc(ref); return s.exists() ? s.data() : null; };
  const certs = async (q) => (await F.getDocs(q)).docs.map((d) => ({ code: d.id, ...d.data() }));
  return {
    onAuth: (cb) => A.onAuthStateChanged(auth, (u) => cb(u && u.email ? { email: norm(u.email), name: u.displayName || u.email, photo: u.photoURL || '' } : null)),
    async signIn() {
      const p = new A.GoogleAuthProvider();
      p.setCustomParameters({ prompt: 'select_account' });
      try { await A.signInWithPopup(auth, p); }
      catch (e) {
        if (e.code === 'auth/popup-blocked' || e.code === 'auth/cancelled-popup-request') await A.signInWithRedirect(auth, p);
        else if (e.code !== 'auth/popup-closed-by-user') throw e;
      }
    },
    signOut: () => A.signOut(auth),
    idToken: async () => (auth.currentUser ? auth.currentUser.getIdToken() : ''),
    getEnrollment: (e) => read(F.doc(db, 'enrollments', e)),
    // Contenido privado: documento del curso (solo datos generales) + un documento por sesion/evaluacion
    // en courses/{curso}/content/{id}. Las reglas solo dejan leer los liberados al alumno.
    getPrivate: async (c, asAdmin, light) => {
      const meta = (await read(F.doc(db, 'courses', c)).catch(() => null)) || {};
      const out = { pass: meta.pass, requiredSessions: meta.requiredSessions || 0, requiredQuizzes: meta.requiredQuizzes || 0, quizMeta: meta.quizMeta || {}, sessions: {}, quizzes: {} };
      if (asAdmin && !light) {
        (await F.getDocs(F.collection(db, 'courses', c, 'content'))).forEach((d) => {
          if (d.id.startsWith('q-')) out.quizzes[d.id.slice(2)] = d.data(); else out.sessions[d.id] = d.data();
        });
        out.quizMeta = Object.fromEntries(Object.entries(out.quizzes).map(([m, z]) => [m, { ...(meta.quizMeta?.[m] || {}), n: (z.questions || []).length }]));
      }
      if (light) out._light = true;
      return out;
    },
    getItem: (c, item) => read(F.doc(db, 'courses', c, 'content', item)),
    // Evaluaciones: las entrega y califica el script (intentos, tiempo y plazo se controlan allí).
    quiz: async (payload) => {
      if (!NOTIFY_URL) throw new Error('Las evaluaciones no están disponibles');
      const idToken = await auth.currentUser.getIdToken();
      const r = await fetch(NOTIFY_URL, { method: 'POST', headers: { 'Content-Type': 'text/plain;charset=utf-8' }, body: JSON.stringify({ ...payload, idToken }) });
      const j = await r.json();
      if (!j.ok) throw new Error(j.error || 'No se pudo completar la acción');
      return j;
    },
    watchEnrollment: (e, cb) => F.onSnapshot(F.doc(db, 'enrollments', e), (sn) => cb(sn.exists() ? sn.data() : null), () => {}),
    releaseBatch: async (items) => {
      for (let i = 0; i < items.length; i += 400) {
        const b = F.writeBatch(db);
        items.slice(i, i + 400).forEach(({ email, patch }) => b.set(F.doc(db, 'enrollments', email), patch, { merge: true }));
        await b.commit();
      }
    },
    getProgress: (e, c) => read(F.doc(db, 'users', e, 'progress', c)).catch(() => null),
    saveProgress: (e, c, data) => {
      // una sesion desmarcada se borra del mapa (las reglas del certificado cuentan las completadas)
      let d = data.done ? { ...data, done: Object.fromEntries(Object.entries(data.done).map(([k, v]) => [k, v === false ? F.deleteField() : v])) } : data;
      if (d.doneAt) d = { ...d, doneAt: Object.fromEntries(Object.entries(d.doneAt).map(([k, v]) => [k, v === null ? F.deleteField() : v])) };
      return F.setDoc(F.doc(db, 'users', e, 'progress', c), { ...d, updatedAt: F.serverTimestamp() }, { merge: true });
    },
    listEnrollments: async () => (await F.getDocs(F.collection(db, 'enrollments'))).docs.map((d) => ({ email: d.id, ...d.data() })),
    saveEnrollment: (e, data) => F.setDoc(F.doc(db, 'enrollments', e), data, { merge: true }),
    deleteEnrollment: (e) => F.deleteDoc(F.doc(db, 'enrollments', e)),
    savePrivate: async (c, d, ids) => {
      const b = F.writeBatch(db), keep = new Set();
      b.set(F.doc(db, 'courses', c), { pass: d.pass, requiredSessions: d.requiredSessions, requiredQuizzes: d.requiredQuizzes, quizMeta: d.quizMeta });
      for (const [sid, v] of Object.entries(d.sessions)) { b.set(F.doc(db, 'courses', c, 'content', sid), v); keep.add(sid); }
      for (const [mid, v] of Object.entries(d.quizzes)) { b.set(F.doc(db, 'courses', c, 'content', 'q-' + mid), v); keep.add('q-' + mid); }
      for (const id of ids) if (!keep.has(id)) b.delete(F.doc(db, 'courses', c, 'content', id));
      await b.commit();
    },
    listMyCerts: (e) => certs(F.query(F.collection(db, 'certificates'), F.where('ownerEmail', '==', e))).catch(() => []),
    requestCert: (code, data) => F.setDoc(F.doc(db, 'certificates', code), data),
    listCerts: () => certs(F.collection(db, 'certificates')),
    updateCert: (code, patch) => F.setDoc(F.doc(db, 'certificates', code), patch, { merge: true }),
    deleteCert: (code) => F.deleteDoc(F.doc(db, 'certificates', code)),
    listMyApps: (e) => certs(F.query(F.collection(db, 'applications'), F.where('ownerEmail', '==', e))).catch(() => []),
    listApps: () => certs(F.collection(db, 'applications')),
    updateApp: (id, patch) => F.setDoc(F.doc(db, 'applications', id), patch, { merge: true }),
    deleteApp: (id) => F.deleteDoc(F.doc(db, 'applications', id)),
  };
}

// Modo demostración: solo en localhost con ?demo=1 (datos ficticios en memoria, sin Firebase).
function demoApi() {
  const qs = new URLSearchParams(location.search);
  const asAdmin = qs.has('admin');
  const user = { email: asAdmin ? ADMIN_EMAIL : 'alumno@gmail.com', name: asAdmin ? 'Nilson (demo)' : 'Alumno Demo', photo: '' };
  const enr = {
    'alumno@gmail.com': { name: 'Alumno Demo', courses: ['pbi-mineria', 'python-mineria'], active: true, groups: ['cohorte-1'], ...(qs.has('locked') ? { released: { 'pbi-mineria': ['m1s1', 'm1s2'] } } : { releaseAll: ['pbi-mineria', 'python-mineria', 'python-geologia'] }) },
    'maria@gmail.com': { name: 'María Pérez', courses: ['pbi-mineria'], active: true, groups: ['cohorte-1'], released: { 'pbi-mineria': ['m1s1'] } },
    'pedro@gmail.com': { name: 'Pedro Quispe', courses: ['pbi-mineria', 'python-geologia'], active: true, groups: ['cohorte-2'] },
  };
  let watcher = null;
  const quizA = {};
  const priv = {
    'pbi-mineria': { pass: 70, quizMeta: { m1: { attempts: 2, time: 0 } }, sessions: {
      m1s1: { video: 'https://www.youtube.com/watch?v=M7lc1UVf-VE', resources: [{ label: 'Guía de la sesión (PDF)', url: 'https://drive.google.com/' }] },
    }, quizzes: { m1: { questions: [
      { q: '¿Qué es una medida en DAX?', options: ['Una columna calculada', 'Una expresión evaluada en contexto', 'Una tabla'], answer: 1, explain: 'Las medidas se calculan al consultar, según el contexto de filtro.' },
      { q: '¿Qué herramienta transforma datos antes de modelar?', options: ['Power Query', 'Power Pivot', 'Power Apps'], answer: 0 },
    ] } } },
  };
  const allDone = {};
  const prog = { 'alumno@gmail.com|pbi-mineria': { done: { m1s1: true }, last: 'm1s1' } };
  if (qs.has('complete')) {
    ['m1', 'm2', 'm3', 'm4', 'm5'].forEach((m) => [1, 2, 3].forEach((n) => { allDone[`${m}s${n}`] = true; }));
    prog['alumno@gmail.com|pbi-mineria'] = { done: allDone, quiz: { m1: { score: 100, passed: true, attempts: 1, best: 100 } } };
  }
  if (qs.has('activity')) {
    const day = (n, h = 10) => { const d = new Date(); d.setDate(d.getDate() - n); d.setHours(h, 0, 0, 0); return d.toISOString(); };
    Object.assign(prog['alumno@gmail.com|pbi-mineria'], { done: { m1s1: true, m1s2: true, m1s3: true, m2s1: true }, doneAt: { m1s1: day(3), m1s2: day(2), m1s3: day(1, 9), m2s1: day(0, 8) },
      quiz: { m1: { score: 90, best: 90, attempts: 1, passed: true, at: day(1, 11) } } });
  }
  const certs = [];
  if (qs.has('pending')) certs.push({ code: 'NG-DEMO-PEND-0001', ownerEmail: 'maria@gmail.com', name: 'María Pérez', courseId: 'pbi-mineria', courseTitle: 'Power BI para Minería', hours: 24, status: 'pending', requestedAt: new Date().toISOString() });
  if (qs.has('issued')) certs.push({ code: 'NG-DEMO-ABCD-WXYZ', ownerEmail: 'alumno@gmail.com', name: 'Alumno Demo', courseId: 'pbi-mineria', courseTitle: 'Power BI para Minería', hours: 24, status: 'issued', requestedAt: new Date().toISOString(), issuedAt: new Date().toISOString() });
  const apps = [];
  if (qs.has('apps')) {
    apps.push({ code: 'ana@gmail.com__pbi-mineria', ownerEmail: 'ana@gmail.com', name: 'Ana Torres', courseId: 'pbi-mineria', courseTitle: 'Power BI para Minería', linkedin: 'https://www.linkedin.com/in/ana-torres', profile: 'Analista de planeamiento en una minera de Arequipa, 3 años de experiencia con Excel avanzado.', goal: 'Automatizar los reportes semanales de producción.', status: 'pending', createdAt: new Date().toISOString() });
    apps.push({ code: 'luis@gmail.com__python-mineria', ownerEmail: 'luis@gmail.com', name: 'Luis Rojas', courseId: 'python-mineria', courseTitle: 'Python para Minería', linkedin: 'https://www.linkedin.com/in/luis-rojas', profile: 'Estudiante de Ingeniería de Minas, 9.º ciclo.', goal: 'Aplicar Python en mi tesis de voladura.', status: 'pending', createdAt: new Date().toISOString() });
  }
  return {
    onAuth: (cb) => setTimeout(() => cb(user), 50),
    signIn: async () => {}, signOut: async () => location.reload(), idToken: async () => 'demo',
    getEnrollment: async (e) => (enr[e] ? JSON.parse(JSON.stringify(enr[e])) : null),
    getPrivate: async (c, admin) => {
      const q = priv[c]; if (!q) return null;
      const quizMeta = Object.fromEntries(Object.entries(q.quizzes || {}).map(([m, z]) => [m, { ...(q.quizMeta?.[m] || {}), n: (z.questions || []).length }]));
      return { pass: q.pass, quizMeta, requiredSessions: 0, requiredQuizzes: 0, sessions: admin ? q.sessions : {}, quizzes: admin ? q.quizzes : {} };
    },
    getItem: async (c, item) => {
      const e = enr[user.email];
      if (!(asAdmin || e?.releaseAll?.includes(c) || (e?.released?.[c] || []).includes(item))) throw Object.assign(new Error('denied'), { code: 'permission-denied' });
      const q = priv[c] || {};
      return item.startsWith('q-') ? (q.quizzes?.[item.slice(2)] || null) : (q.sessions?.[item] || null);
    },
    watchEnrollment: (e, cb) => { watcher = () => cb(enr[e] ? JSON.parse(JSON.stringify(enr[e])) : null); window.__aulaDemo = { enr, push: () => watcher && watcher() }; return () => {}; },
    releaseBatch: async (items) => { for (const { email, patch } of items) { const cur = enr[email] || (enr[email] = {}); if (patch.released) cur.released = { ...(cur.released || {}), ...patch.released }; if (patch.releaseAll) cur.releaseAll = patch.releaseAll; } },
    getProgress: async (e, c) => prog[e + '|' + c] || null,
    saveProgress: async (e, c, d) => {
      const k = e + '|' + c; const p = prog[k] || (prog[k] = {});
      for (const [key, val] of Object.entries(d)) p[key] = (val && typeof val === 'object') ? { ...(p[key] || {}), ...val } : val;
    },
    listEnrollments: async () => Object.entries(enr).map(([email, d]) => ({ email, ...d })),
    saveEnrollment: async (e, d) => { enr[e] = { ...(enr[e] || {}), ...d }; },
    deleteEnrollment: async (e) => { delete enr[e]; },
    savePrivate: async (c, d) => { priv[c] = { pass: d.pass, sessions: d.sessions, quizzes: d.quizzes, quizMeta: d.quizMeta }; },
    // Motor de evaluaciones de la demostración: replica las reglas del script (intentos, tiempo, plazo, calificación).
    quiz: async (pl) => {
      const cid = pl.courseId, mid = pl.mid, z = priv[cid]?.quizzes?.[mid];
      if (!z) throw new Error('Esta evaluación aún no está disponible');
      const e = enr[user.email] || {};
      if (!(asAdmin || e.releaseAll?.includes(cid) || (e.released?.[cid] || []).includes('q-' + mid))) throw new Error('Bloqueada: aún no está habilitada');
      const base = priv[cid].quizMeta?.[mid] || {}, ov = e.quizOverrides?.[cid]?.[mid] || {};
      const pick = (k, d) => (ov[k] != null && ov[k] !== '' ? ov[k] : (base[k] != null && base[k] !== '' ? base[k] : d));
      const st = { n: z.questions.length, time: Number(qs.get('qtime') || pick('time', 0)), attempts: Number(pick('attempts', 0)), due: String(pick('due', '')), pass: priv[cid].pass || 70 };
      const key = `${user.email}|${cid}|${mid}`;
      const A = quizA[key] || (quizA[key] = { count: 0, best: 0, passed: false, open: null });
      const now = Date.now(), dueMs = st.due ? Date.parse(st.due + 'T23:59:59-05:00') : 0;
      const rem = () => (st.time && A.open ? Math.max(0, Math.round((A.open.at + st.time * 60000 - now) / 1000)) : null);
      const finish = (score) => { A.best = Math.max(A.best, score); A.passed = A.passed || score >= st.pass; (prog[user.email + '|' + cid] ||= {}); const P = prog[user.email + '|' + cid]; (P.quiz ||= {})[mid] = { score, best: A.best, attempts: A.count, passed: A.passed }; return P.quiz[mid]; };
      if (A.open && st.time && now > A.open.at + st.time * 60000 + 20000) { A.open = null; finish(0); }
      if (pl.action === 'quiz_info') return { ok: true, n: st.n, time: st.time, attempts: st.attempts, used: A.count, due: st.due, pass: st.pass, closed: !!(dueMs && now > dueMs), best: A.best, passed: A.passed, open: A.open ? { remaining: rem() } : null };
      if (pl.action === 'quiz_start') {
        if (!A.open) {
          if (dueMs && now > dueMs) throw new Error('El plazo de esta evaluación ya venció');
          if (st.attempts && A.count >= st.attempts) throw new Error('No te quedan intentos disponibles');
          A.count += 1; A.open = { id: 'att' + A.count, at: now };
        }
        return { ok: true, attemptId: A.open.id, attemptNo: A.count, questions: z.questions.map((q) => ({ q: q.q, options: q.options })), remaining: rem(), time: st.time, attempts: st.attempts, pass: st.pass };
      }
      if (pl.action === 'quiz_submit') {
        if (!A.open || A.open.id !== pl.attemptId) throw new Error('Este intento ya no está abierto');
        const late = !!(st.time && now > A.open.at + st.time * 60000 + 20000);
        const marks = z.questions.map((q, i) => !late && Number(pl.answers[i]) === q.answer);
        const correct = marks.filter(Boolean).length, score = Math.round((correct / z.questions.length) * 100), passed = score >= st.pass;
        A.open = null; const progress = finish(score);
        const left = st.attempts ? Math.max(0, st.attempts - A.count) : null, reveal = passed || (st.attempts > 0 && left === 0);
        return { ok: true, score, correct, total: z.questions.length, passed, late, left, reveal, pass: st.pass, progress,
          review: z.questions.map((q, i) => ({ ok: marks[i], yours: Number(pl.answers[i]), correct: reveal ? q.answer : null, explain: reveal ? (q.explain || '') : '' })) };
      }
      throw new Error('Acción no válida');
    },
    listMyCerts: async (e) => certs.filter((c) => c.ownerEmail === e),
    requestCert: async (code, d) => { certs.push({ code, ...d }); },
    listCerts: async () => certs.slice(),
    updateCert: async (code, patch) => { Object.assign(certs.find((c) => c.code === code), patch); },
    deleteCert: async (code) => { certs.splice(certs.findIndex((c) => c.code === code), 1); },
    listMyApps: async (e) => apps.filter((a) => a.ownerEmail === e),
    listApps: async () => apps.slice(),
    updateApp: async (id, patch) => { Object.assign(apps.find((a) => a.code === id), patch); },
    deleteApp: async (id) => { apps.splice(apps.findIndex((a) => a.code === id), 1); },
  };
}

/* ---------- estado y modelo de progreso ---------- */
const S = { api: null, user: null, isAdmin: false, enr: null, catalog: [], priv: {}, prog: {}, certs: [], myApps: [], pending: 0, flash: '', admin: null, error: '', graded: null, quizMsg: '', files: {}, pdf: null };
const quizzesOf = (cid) => S.priv[cid]?.quizzes || {};
const quizN = (cid, mid) => S.priv[cid]?.quizMeta?.[mid]?.n || 0;
const hasQuiz = (cid, mid) => quizN(cid, mid) > 0;

// Liberacion de contenido por alumno: ninguna por defecto. enr.released[curso] = ids liberados; enr.releaseAll = cursos abiertos.
const isRel = (enr, cid, id) => !!(enr && (enr.releaseAll?.includes(cid) || enr.released?.[cid]?.includes(id)));
const isReleased = (cid, id) => S.isAdmin || isRel(S.enr, cid, id);
const relIds = (c, enr) => seqOf(c).filter((x) => x.status !== 'soon' && isRel(enr, c.id, x.id)).length;
const passOf = (cid) => S.priv[cid]?.pass || PASS_DEFAULT;

// Secuencia del curso: sesiones de cada módulo seguidas de su evaluación (si existe).
function seqOf(c) {
  const out = [];
  for (const m of c.modules) {
    m.sessions.forEach((s) => out.push({ ...s, mid: m.id, mtitle: m.title, type: 'session' }));
    if (hasQuiz(c.id, m.id)) out.push({ id: 'q-' + m.id, type: 'quiz', mid: m.id, mtitle: m.title, title: 'Evaluación del módulo', duration: `${quizN(c.id, m.id)} preguntas`, status: 'available' });
  }
  return out.map((x) => ({ ...x, locked: !isReleased(c.id, x.id) }));
}
const trackable = (c) => seqOf(c).filter((s) => s.status !== 'soon');
const isDone = (p, s) => (s.type === 'quiz' ? !!p?.quiz?.[s.mid]?.passed : !!p?.done?.[s.id]);
const doneCount = (c, p) => trackable(c).filter((s) => isDone(p, s)).length;
const pct = (c, p) => { const n = trackable(c).length; return n ? Math.round((doneCount(c, p) / n) * 100) : 0; };
const isComplete = (c, p) => seqOf(c).every((s) => s.status !== 'soon' && !s.locked) && trackable(c).length > 0 && doneCount(c, p) === trackable(c).length;
const curOf = (c, sid) => { const all = seqOf(c); return all.find((s) => s.id === sid) || all.find((s) => s.id === (S.prog[c.id] || {}).last) || trackable(c)[0] || all[0]; };

// Lee el contenido de la sesion actual solo si esta liberada (las reglas de Firestore lo exigen).
async function ensureItem(cid, it) {
  const P = S.priv[cid];
  if (!P || !it || it.locked || it.status === 'soon' || S.isAdmin || it.type === 'quiz') return;
  const got = (P._got ||= {});
  if (got[it.id]) return;
  got[it.id] = 1;
  try {
    const v = await S.api.getItem(cid, it.id);
    if (v) { if (it.type === 'quiz') P.quizzes[it.mid] = v; else P.sessions[it.id] = v; }
  } catch { delete got[it.id]; }
}

// Cambios en tu inscripcion en tiempo real: cuando se libera una sesion en clase aparece sin recargar.
function onEnrChange(d) {
  const sig = (x) => JSON.stringify([x?.released, x?.releaseAll, x?.courses, x?.active]);
  if (sig(S.enr) === sig(d)) { S.enr = d; return; }
  S.enr = d;
  const r = parseRoute();
  if (r.v === 'course') {
    const sec = root.querySelector('[data-session]');
    const c = S.catalog.find((x) => x.id === r.cid);
    if (!sec || !c) { render(); return; }
    if ((sec.dataset.locked === '1') !== !isReleased(r.cid, sec.dataset.session)) { render(); return; }
    const cur = seqOf(c).find((x) => x.id === sec.dataset.session);
    const html = sidebarHtml(c, cur, S.prog[r.cid] || {});
    const a = document.getElementById('side-d'), m = document.getElementById('side-m');
    if (a) a.innerHTML = html; if (m) m.innerHTML = html;
  } else if (r.v === 'home') render();
}
const myCourses = () => (S.isAdmin ? S.catalog : S.catalog.filter((c) => (S.enr?.courses || []).includes(c.id)));
const certFor = (cid, email) => S.certs.find((x) => x.courseId === cid && x.ownerEmail === (email || S.user.email));

async function loadUserData() {
  S.enr = await S.api.getEnrollment(S.user.email).catch(() => null);
  S.prog = {}; S.priv = {};
  if (!S.isAdmin && !S.unwatch) S.unwatch = S.api.watchEnrollment(S.user.email, onEnrChange);
  await Promise.all(myCourses().map(async (c) => {
    S.priv[c.id] = (await S.api.getPrivate(c.id, S.isAdmin, S.isAdmin)) || {};   // el admin entra con lo ligero; el contenido completo se pide al abrir un curso o la administracion
    S.prog[c.id] = (await S.api.getProgress(S.user.email, c.id)) || {};
  }));
  S.certs = await S.api.listMyCerts(S.user.email);
  S.myApps = (!S.isAdmin && !(S.enr?.courses || []).length) ? await S.api.listMyApps(S.user.email) : [];
  if (S.isAdmin) await refreshPending();
}
// Pide al script de Apps Script que envíe un correo. Devuelve true si se envió.
async function notify(payload) {
  if (!NOTIFY) return null;
  try {
    const idToken = await S.api.idToken();
    const r = await fetch(NOTIFY, { method: 'POST', headers: { 'Content-Type': 'text/plain;charset=utf-8' }, body: JSON.stringify({ ...payload, idToken }) });
    return !!(await r.json()).ok;
  } catch { return false; }
}
async function refreshPending() {
  S.pending = (await S.api.listApps().catch(() => [])).filter((a) => a.status === 'pending').length;
}

/* ---------- archivos del curso (Drive, vía Apps Script) y visor ---------- */
const KINDS = { clase: 'aula/clase.html', soluciones: 'aula/soluciones.html', presentacion: 'aula/presentacion.pdf', notebook: 'notebook.ipynb', pptx: 'presentacion.pptx', paquete: 'paquete_curso.zip', runtime: 'runtime_curso.zip' };
const FILES_ON = DEMO ? new URLSearchParams(location.search).has('files') : !!NOTIFY_URL;
const b64ToBytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));

async function fetchFile(cid, folder, kind, sid) {
  const key = `${cid}|${folder}|${kind}`;
  if (S.files[key]) return S.files[key];
  let bytes;
  if (DEMO) {
    const base = new URLSearchParams(location.search).get('files');
    const r = await fetch(`${base}/${(kind === 'paquete' || kind === 'runtime') ? '' : folder + '/'}${KINDS[kind]}`);
    if (!r.ok) throw new Error('Archivo no disponible todavía');
    bytes = new Uint8Array(await r.arrayBuffer());
  } else {
    const idToken = await S.api.idToken();
    const r = await fetch(NOTIFY_URL, { method: 'POST', headers: { 'Content-Type': 'text/plain;charset=utf-8' }, body: JSON.stringify({ action: 'file', courseId: cid, sid, kind, idToken }) });
    const j = await r.json();
    if (!j.ok) throw new Error(j.error === 'Archivo no válido' ? 'El servidor de archivos aún no tiene la última versión (falta publicar el script nuevo).' : (j.error || 'No se pudo cargar el archivo'));
    bytes = b64ToBytes(j.b64);
  }
  if (Object.keys(S.files).length > 12) S.files = {};
  return (S.files[key] = bytes);
}

const VTABS = [['clase', 'Clase'], ['practica', 'Práctica'], ['materiales', 'Materiales'], ['presentacion', 'Presentación'], ['soluciones', 'Soluciones']];
function viewerHtml(cid, cur) {
  const item = (kind, title, sub) => `<button type="button" data-act="vdl" data-kind="${kind}"><span class="font-medium">${title}</span><small>${sub}</small></button>`;
  return `<div id="viewer" class="${card} mt-6 overflow-clip" data-cid="${esc(cid)}" data-sid="${esc(cur.id)}" data-folder="${esc(cur.folder)}">
    <div class="au-vbar">
      <div class="au-seg" role="tablist" aria-label="Material de la sesión">${VTABS.map(([k, l]) => `<button type="button" role="tab" data-act="vtab" data-tab="${k}" aria-selected="false">${l}</button>`).join('')}</div>
      <span class="flex-1"></span>
      <button type="button" data-act="open-jupyter" class="au-ghost" title="Abre este notebook en Jupyter, en una pestaña nueva. Tu trabajo allí se guarda en este navegador.">${ICON.jupyter}<span>Abrir en Jupyter</span></button>
      <details class="au-menu"><summary class="au-ghost">${ICON.down}Descargas</summary>
        <div class="au-pop">${item('notebook', 'Notebook (.ipynb)', 'La clase para ejecutar en tu computadora')}${item('pptx', 'Presentación (.pptx)', 'Las diapositivas de esta sesión')}${item('paquete', 'Paquete del curso (.zip)', 'Datos y herramientas para los ejercicios')}</div></details>
      <button type="button" data-act="vfull" class="au-ghost !px-3" aria-label="Pantalla completa" title="Pantalla completa">${ICON.expand}</button>
    </div>
    <p id="vnote" class="hidden px-4 pt-3 text-xs text-white/45"></p>
    <div id="vbody" class="au-vbody" style="min-height:240px"></div>
  </div>`;
}

const canRunPython = () => typeof WebAssembly === 'object' && typeof Worker === 'function' && !(navigator.deviceMemory && navigator.deviceMemory < 2);
// ---- Video de YouTube: se retoma donde el alumno se quedó (la posición se guarda en su progreso) ----
let ytApi;
const loadYT = () => (ytApi ||= new Promise((res, rej) => {
  if (window.YT?.Player) return res(window.YT);
  window.onYouTubeIframeAPIReady = () => res(window.YT);
  const sc = document.createElement('script'); sc.src = 'https://www.youtube.com/iframe_api'; sc.onerror = () => { ytApi = null; rej(new Error('yt')); };
  document.head.appendChild(sc); setTimeout(() => { if (!window.YT?.Player) { ytApi = null; rej(new Error('yt')); } }, 8000);
}));
const mmss = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;
function disposeYT() {
  const y = S.yt; if (!y) return;
  clearInterval(y.timer); y.flush?.();
  try { y.player?.destroy(); } catch { /* ya destruido */ }
  S.yt = null;
}
async function initYouTube() {
  disposeYT();
  const host = root.querySelector('.au-video'), sec = root.querySelector('[data-session]'); if (!host || !sec) return;
  const cid = sec.dataset.course, sid = sec.dataset.session, id = host.dataset.yt, info = document.getElementById('yt-info');
  const p = S.prog[cid] || (S.prog[cid] = {}), saved = p.video?.[sid] || null;
  const y = (S.yt = { host, player: null, timer: null });
  let lastSaved = saved?.t || 0;
  const record = (force) => {
    const pl = y.player; if (!pl?.getCurrentTime) return;
    const t = Math.floor(pl.getCurrentTime() || 0), d = Math.floor(pl.getDuration() || 0); if (!d) return;
    const cur = (p.video ||= {})[sid] || {};
    const val = { t, d, max: Math.max(cur.max || 0, Math.min(100, Math.round((t / d) * 100))), at: new Date().toISOString() };
    p.video[sid] = val;
    if (force || Math.abs(t - lastSaved) >= 15) { lastSaved = t; S.api.saveProgress(S.user.email, cid, { video: { [sid]: val } }).catch(() => {}); }
  };
  y.flush = () => record(true);
  try {
    const YT = await loadYT();
    if (S.yt !== y) return;
    const resume = saved && saved.t >= 15 && saved.d && saved.t < saved.d - 15 ? saved.t : 0;
    y.player = new YT.Player('yt-player', {
      host: 'https://www.youtube-nocookie.com', videoId: id, width: '100%', height: '100%',
      playerVars: { rel: 0, modestbranding: 1, playsinline: 1, start: resume },
      events: {
        onReady: () => {
          if (resume && info) {
            info.className = 'mt-2 flex items-center gap-3 text-xs text-white/60';
            info.innerHTML = `<span>Retomamos donde lo dejaste (${mmss(resume)}).</span><button type="button" data-act="yt-restart" class="underline decoration-dotted underline-offset-2 hover:text-emerald-300">Ver desde el inicio</button>`;
            setTimeout(() => { if (S.yt === y) info.className = 'hidden'; }, 12000);
          }
        },
        onStateChange: (e) => {
          clearInterval(y.timer);
          if (e.data === 1) y.timer = setInterval(() => record(false), 4000);
          else if (e.data === 2 || e.data === 0) record(true);
        },
      },
    });
  } catch {
    // sin acceso a la API de YouTube: se muestra el reproductor normal, sin guardar posición
    if (S.yt === y) host.innerHTML = `<div class="aspect-video"><iframe src="https://www.youtube-nocookie.com/embed/${esc(id)}?rel=0" title="Video" class="h-full w-full" allow="autoplay; encrypted-media; fullscreen" allowfullscreen referrerpolicy="strict-origin-when-cross-origin"></iframe></div>`;
  }
}
window.addEventListener('pagehide', () => S.yt?.flush?.());

function disposeNb() {
  const x = S.sess;
  if (x) { x.clase?.dispose(); x.practica?.dispose(); x.kernel?.dispose(); }
  S.sess = null; S.nbKey = ''; S.nbHost = null;
}

function showFrame(host, v, tab, bytes) {
  const f = document.createElement('iframe');
  f.title = tab === 'clase' ? 'Clase' : 'Soluciones'; f.className = 'block w-full bg-white'; f.dataset.k = `${v.dataset.cid}|${v.dataset.sid}|${tab}`; f.style.height = ((S.vh ||= {})[f.dataset.k] || '70vh');
  // Sin acceso al aula (origen aislado). Se quitan los scripts del documento y solo se inyecta el aviso de altura.
  f.setAttribute('sandbox', 'allow-scripts allow-popups allow-popups-to-escape-sandbox');
  const html = new TextDecoder('utf-8').decode(bytes).replace(/<script[\s\S]*?<\/script>/gi, '');
  const probe = '<script>(function(){function h(){var b=document.body,c=getComputedStyle(b);parent.postMessage({aulaH:Math.ceil(b.getBoundingClientRect().height+parseFloat(c.marginTop)+parseFloat(c.marginBottom))},"*")}addEventListener("load",h);new ResizeObserver(h).observe(document.body);h()})()<\/script>';
  f.srcdoc = /<\/body>/i.test(html) ? html.replace(/<\/body>/i, probe + '</body>') : html + probe;
  host.innerHTML = ''; host.appendChild(f);
}

const fmtBytes = (n) => (n > 1048576 ? `${(n / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`);
function resourcesHtml(cid, sid) {
  const res = ((S.priv[cid]?.sessions?.[sid]?.resources) || []).filter((r) => r && r.url);
  return res.length ? `<ul class="mt-3 space-y-2">${res.map((r) => `<li><a href="${esc(safeUrl(r.url))}" target="_blank" rel="noopener noreferrer" class="au-lift group flex items-center gap-3 ${card} px-4 py-3 text-sm">
      <span class="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-emerald-400/10 text-emerald-300">${ICON.file}</span>
      <span class="min-w-0 flex-1"><span class="block truncate font-medium">${esc(r.label || 'Material')}</span><span class="block text-xs text-white/45">${esc(matMeta(r.url))}</span></span>
      <span class="flex shrink-0 items-center gap-1 text-xs text-white/50 group-hover:text-white/80">Abrir ${ICON.ext}</span></a></li>`).join('')}</ul>`
    : `<p class="mt-3 rounded-xl border border-dashed border-white/10 px-4 py-6 text-center text-sm text-white/50">Aún no hay enlaces publicados para esta sesión.</p>`;
}

// Materiales: datos que usa el notebook (salen del paquete de ejecución) + enlaces que publique el instructor.
async function showMateriales(host, v, sess) {
  const cid = v.dataset.cid, sid = v.dataset.sid, folder = v.dataset.folder;
  let data = '';
  try {
    const zip = await fetchFile(cid, folder, 'runtime', sid);
    const { unzipSync, strFromU8 } = await import('../../vendor/nbvendor.mjs');
    const capId = (folder.match(/\/c(\d+\.\d+)_/) || [])[1];
    const man = JSON.parse(strFromU8(unzipSync(zip, { filter: (f) => f.name === 'data/_manifest.json' })['data/_manifest.json']));
    const names = man[capId] || [];
    const files = names.length ? unzipSync(zip, { filter: (f) => names.includes(f.name.replace(/^data\//, '')) && f.name.startsWith('data/') }) : {};
    sess.dataFiles = Object.fromEntries(Object.entries(files).map(([k, u8]) => [k.replace(/^data\//, ''), u8]));
    data = names.length ? `<ul class="mt-3 grid gap-2 sm:grid-cols-2">${names.map((n) => `<li class="${card} flex items-center gap-3 px-4 py-3">
        <span class="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-cyan-400/10 text-cyan-300">${ICON.file}</span>
        <span class="min-w-0 flex-1"><span class="block truncate font-mono text-[13px] font-medium">${esc(n)}</span><span class="block text-xs text-white/45">${fmtBytes(sess.dataFiles[n]?.length || 0)}</span></span>
        <button type="button" data-act="dl-data" data-name="${esc(n)}" class="au-ghost !px-3 !py-1.5">${ICON.down}Descargar</button></li>`).join('')}</ul>`
      : '<p class="mt-3 rounded-xl border border-dashed border-white/10 px-4 py-5 text-center text-sm text-white/50">Esta cápsula no usa archivos de datos.</p>';
  } catch (e) {
    data = `<p class="mt-3 rounded-xl border border-dashed border-white/10 px-4 py-5 text-center text-sm text-white/50">${esc(e.message || 'No se pudo leer la lista de datos')}</p>`;
  }
  if (S.sess !== sess) return;
  host.innerHTML = `<div class="space-y-8 p-5">
    <section><h3 class="au-sec">Datos de esta cápsula</h3><p class="mt-1 text-sm text-white/60">Los archivos que usa el notebook. Ya están cargados dentro del cuaderno interactivo; descárgalos si prefieres trabajar en tu computadora.</p>${data}</section>
    <section><h3 class="au-sec">Enlaces del instructor</h3>${resourcesHtml(cid, sid)}</section></div>`;
}

async function mountClase(sess, v, pane) {
  const cid = v.dataset.cid, sid = v.dataset.sid, folder = v.dataset.folder;
  const bytes = await fetchFile(cid, folder, 'notebook', sid);
  const nb = JSON.parse(new TextDecoder('utf-8').decode(bytes));
  const { mountNotebook } = await import('./notebook.js');
  if (S.sess !== sess) return;
  const p = S.prog[cid] || (S.prog[cid] = {});
  pane.innerHTML = '';
  sess.clase = mountNotebook(pane, {
    nb, kernel: sess.kernel, storeKey: `aula:nb:${S.user.email}:${cid}:${sid}`, saved: p.ex?.[sid] || null,
    onExercises: (st) => {
      (p.ex ||= {})[sid] = { ok: st.ok, total: st.total };
      S.api.saveProgress(S.user.email, cid, { ex: { [sid]: p.ex[sid] } }).catch(() => {});
      const c = S.catalog.find((x) => x.id === cid), cur = c && seqOf(c).find((x) => x.id === sid);
      if (cur) { const html = sidebarHtml(c, cur, p); const a = document.getElementById('side-d'), m = document.getElementById('side-m'); if (a) a.innerHTML = html; if (m) m.innerHTML = html; }
    },
    onStatic: async () => { sess.clase?.dispose(); sess.clase = null; showFrame(pane, v, 'clase', await fetchFile(cid, folder, 'clase', sid)); },
  });
}
async function mountPractica(sess, v, pane) {
  const { mountNotebook } = await import('./notebook.js');
  if (S.sess !== sess) return;
  pane.innerHTML = '';
  sess.practica = mountNotebook(pane, { scratch: true, kernel: sess.kernel, storeKey: `aula:sc:${S.user.email}:${v.dataset.cid}:${v.dataset.sid}` });
}

async function showTab(tab) {
  const v = document.getElementById('viewer'); if (!v) return;
  const body = document.getElementById('vbody'), note = document.getElementById('vnote');
  const key = `${v.dataset.cid}|${v.dataset.sid}`;
  if (!S.sess || S.sess.key !== key || S.sess.body !== body) {
    disposeNb();
    S.sess = { key, body, tok: 0, kernel: null, clase: null, practica: null, dataFiles: {} };
    body.innerHTML = '<div data-pane="clase" hidden></div><div data-pane="practica" hidden></div><div data-pane="otro" hidden></div>';
    S.nbKey = key; S.nbHost = body;
  }
  const sess = S.sess; S.vtab = tab;
  const pane = (n) => body.querySelector(`[data-pane=${n}]`);
  const show = (n) => ['clase', 'practica', 'otro'].forEach((x) => { pane(x).hidden = x !== n; });
  v.querySelectorAll('[data-act=vtab]').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.tab === tab)));
  const run = canRunPython();
  const live = (tab === 'clase' || tab === 'practica') && run;
  note.classList.toggle('hidden', tab === 'presentacion' || tab === 'materiales' || live);
  note.classList.toggle('text-amber-200/80', tab === 'soluciones'); note.classList.toggle('text-white/45', tab !== 'soluciones');
  note.textContent = tab === 'soluciones' ? 'Revisa las soluciones después de intentar los ejercicios por tu cuenta: es la forma de que se quede.'
    : 'Este dispositivo no puede ejecutar Python en el navegador. Para practicar, descarga el notebook y el paquete del curso (menú Descargas) y sigue la cápsula 0.1.';
  const cid = v.dataset.cid, sid = v.dataset.sid, folder = v.dataset.folder;
  const loading = '<p class="flex items-center justify-center px-6 py-16 text-sm text-white/60">Cargando…</p>';
  const token = (sess.tok = Math.random());
  const fail = (e, host) => { if (S.sess === sess) host.innerHTML = `<p class="px-6 py-14 text-center text-sm text-white/60">${esc(e.message || 'No se pudo cargar')}</p>`; };
  try {
    if (tab === 'clase' || tab === 'practica') {
      const host = pane(tab === 'clase' ? 'clase' : tab === 'practica' && run ? 'practica' : 'otro');
      if (!run) {
        show('otro'); const o = pane('otro');
        if (tab === 'clase') { o.innerHTML = loading; showFrame(o, v, 'clase', await fetchFile(cid, folder, 'clase', sid)); }
        else o.innerHTML = '<p class="px-6 py-14 text-center text-sm text-white/60">La práctica libre necesita ejecutar Python en el navegador, algo que este dispositivo no permite.</p>';
        return;
      }
      show(tab);
      if (!sess.kernel) {
        const { createKernel } = await import('./notebook.js');
        sess.kernel = createKernel({ cwd: `/course/${folder}`, loadZip: async () => { const u = await fetchFile(cid, folder, 'runtime', sid); return u.buffer.slice(u.byteOffset, u.byteOffset + u.byteLength); } });
      }
      if (!sess[tab]) {
        if (sess.mounting?.[tab]) return;
        (sess.mounting ||= {})[tab] = true; host.innerHTML = loading;
        try { await (tab === 'clase' ? mountClase(sess, v, host) : mountPractica(sess, v, host)); } catch (e) { fail(e, host); } finally { if (sess.mounting) sess.mounting[tab] = false; }
      }
      return;
    }
    show('otro'); const o = pane('otro'); o.innerHTML = loading;
    if (tab === 'materiales') { await showMateriales(o, v, sess); return; }
    const bytes = await fetchFile(cid, folder, tab, sid);
    if (sess.tok !== token || S.sess !== sess) return;
    if (tab === 'presentacion') await showPdf(o, bytes, token, sess);
    else showFrame(o, v, tab, bytes);
  } catch (e) { fail(e, pane('otro')); }
}

window.addEventListener('message', (e) => {
  const f = [...document.querySelectorAll('#vbody iframe')].find((x) => x.contentWindow === e.source);
  if (f && e.data && Number.isFinite(e.data.aulaH)) { f.style.height = Math.min(Math.max(360, e.data.aulaH + 4), 120000) + 'px'; (S.vh ||= {})[f.dataset.k] = f.style.height; }
});
let pdfjs;
async function showPdf(body, bytes, token, sess) {
  pdfjs ||= await import(new URL('../../vendor/pdfjs/pdf.min.mjs', import.meta.url).href);
  pdfjs.GlobalWorkerOptions.workerSrc = new URL('../../vendor/pdfjs/pdf.worker.min.mjs', import.meta.url).href;
  const doc = await pdfjs.getDocument({ data: bytes.slice() }).promise;
  if (sess.tok !== token || S.sess !== sess) return;
  S.pdf = { doc, n: 1 };
  const btn = 'au-ghost';
  body.innerHTML = `<div id="slides" class="flex flex-col" style="background:#0d1f3a">
      <div class="relative bg-black"><canvas id="slide-canvas" class="block w-full"></canvas></div>
      <div class="flex items-center justify-center gap-3 px-3 py-3">
        <button type="button" data-act="slide-prev" class="${btn}">Anterior</button>
        <span id="slide-count" class="min-w-[5rem] text-center text-sm text-white/70"></span>
        <button type="button" data-act="slide-next" class="${btn}">Siguiente</button>
      </div></div>`;
  await drawSlide();
}
async function drawSlide() {
  const P = S.pdf, cv = document.getElementById('slide-canvas'); if (!P || !cv) return;
  P.n = Math.min(Math.max(P.n, 1), P.doc.numPages);
  const page = await P.doc.getPage(P.n);
  const vp1 = page.getViewport({ scale: 1 });
  const w = cv.parentElement.clientWidth || 800, dpr = Math.min(window.devicePixelRatio || 1, 2);
  const vp = page.getViewport({ scale: (w / vp1.width) * dpr });
  cv.width = vp.width; cv.height = vp.height;
  await page.render({ canvasContext: cv.getContext('2d'), viewport: vp }).promise;
  const c = document.getElementById('slide-count'); if (c) c.textContent = `${P.n} / ${P.doc.numPages}`;
}
function initViewer() { if (document.getElementById('viewer')) showTab('clase'); }
async function downloadKind(cid, folder, kind, sid) {
  const bytes = await fetchFile(cid, folder, kind, sid);
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([bytes]));
  a.download = kind === 'paquete' ? `${cid}.zip` : folder.split('/').pop() + (kind === 'pptx' ? '.pptx' : '.ipynb');
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}

/* ---------- vistas ---------- */
const btnPrimary = 'au-btn inline-flex items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-sm';
const gradient = 'background:linear-gradient(135deg, #10B981, #34D399);';
const card = 'au-card';
const bar = (n) => `<div class="au-bar" role="progressbar" aria-valuenow="${n}" aria-valuemin="0" aria-valuemax="100"><i style="width:${n}%"></i></div>`;
// Anillo de progreso (módulos): muestra el número y se llena con el avance; completo = marca de verificación.
const ring = (n, label, full) => { const r = 15, c = 2 * Math.PI * r;
  return `<svg class="shrink-0" width="38" height="38" viewBox="0 0 38 38" aria-hidden="true"><circle cx="19" cy="19" r="${r}" fill="none" stroke="#E2E8F0" stroke-width="3"/>
    ${n > 0 ? `<circle cx="19" cy="19" r="${r}" fill="none" stroke="#10B981" stroke-width="3" stroke-linecap="round" stroke-dasharray="${(c * n / 100).toFixed(1)} ${c.toFixed(1)}" transform="rotate(-90 19 19)"/>` : ''}
    ${full ? '<path d="M12.5 19.5l4.2 4.2 8.3-8.6" fill="none" stroke="#34D399" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>' : `<text x="19" y="22.5" text-anchor="middle" font-size="${String(label).length > 3 ? 9.5 : 11}" font-weight="700" fill="#0F172A">${esc(label)}</text>`}</svg>`; };

// La cabecera vive fuera del contenido (sticky, de borde a borde); topbar() queda vacío por compatibilidad.
const bigRing = (n) => { const r = 26, c = 2 * Math.PI * r;
  return `<div class="au-bigring"><svg width="64" height="64" viewBox="0 0 64 64" aria-hidden="true"><circle cx="32" cy="32" r="${r}" fill="none" stroke="#E2E8F0" stroke-width="6"/>
    ${n > 0 ? `<circle cx="32" cy="32" r="${r}" fill="none" stroke="#10B981" stroke-width="6" stroke-linecap="round" stroke-dasharray="${(c * n / 100).toFixed(1)} ${c.toFixed(1)}" transform="rotate(-90 32 32)"/>` : ''}</svg><span>${n}%</span></div>`; };
function topbar() { return ''; }
function paintHeader() {
  const h = document.getElementById('aula-header'); if (!h) return;
  const r = parseRoute();
  const active = r.v === 'admin' ? 'admin' : r.v === 'certs' ? 'certs' : 'home';
  const link = (href, label, key, extra = '') => `<a href="${href}" class="au-link ${active === key ? 'is-active' : ''}" ${active === key ? 'aria-current="page"' : ''}>${label}${extra}</a>`;
  const nav = S.user ? `<nav class="au-nav" aria-label="Aula">${link('#/', 'Mis cursos', 'home')}${!S.isAdmin && S.certs.length ? link('#/certs', 'Certificados', 'certs') : ''}${S.isAdmin ? link('#/admin', 'Administración', 'admin', S.pending ? `<span class="au-badge">${S.pending}</span>` : '') : ''}</nav>` : '';
  const user = S.user ? `<div class="au-user">${S.user.photo ? `<img src="${esc(S.user.photo)}" referrerpolicy="no-referrer" alt="">` : ''}<span class="au-uname">${esc(S.user.name)}</span><button data-act="signout" class="au-ghost">Salir</button></div>` : '';
  h.innerHTML = `<div class="au-hwrap"><a href="#/" class="au-brand">${MARK}<span class="au-bt"><strong>Aula virtual</strong><small>Nilson Garrido</small></span></a>${nav}<span class="flex-1"></span><a href="/" class="au-site">Ir al sitio</a>${user}</div>`;
}
document.getElementById('aula-header')?.addEventListener('click', (e) => { if (e.target.closest('[data-act=signout]')) S.api.signOut(); });

// Isotipo de la marca (cubo de bloques); las juntas toman el color del fondo.
const MARK = '<svg class="au-isotipo" width="38" height="38" viewBox="0 0 64 64" style="color:#0B1120" aria-hidden="true"><polygon points="32,6 54.5,19 32,32 9.5,19" fill="#6EE7B7"/><polygon points="9.5,19 32,32 32,58 9.5,45" fill="#10B981"/><polygon points="54.5,19 54.5,45 32,58 32,32" fill="#047857"/><polygon points="54.5,19 54.5,32 43.25,38.5 43.25,25.5" fill="#FBBF24"/><g stroke="currentColor" stroke-width="1.8" stroke-linecap="round" fill="none"><path d="M43.25 12.5 L20.75 25.5 M20.75 12.5 L43.25 25.5 M9.5 32 L32 45 M20.75 25.5 L20.75 51.5 M54.5 32 L32 45 M43.25 25.5 L43.25 51.5"/></g></svg>';

function loginView() {
  return `<div class="mx-auto mt-10 max-w-md ${card} p-8 text-center" style="box-shadow:0 30px 80px -40px rgba(16,185,129,.35)">
    <span class="mx-auto inline-flex" style="width:56px;height:56px;color:#fff">${MARK.replace('width="38" height="38"','width="56" height="56"').replace('color:#0B1120','color:#fff')}</span>
    <h1 class="mt-4 text-2xl font-display font-extrabold">Aula virtual</h1>
    <p class="mt-2 text-sm text-white/70">Acceso solo por invitación. Ingresa con la cuenta de Google con la que te inscribiste.</p>
    ${S.error ? `<p class="mt-4 text-sm text-red-300">${esc(S.error)}</p>` : ''}
    <button data-act="signin" class="${btnPrimary} mt-6 w-full py-3" style="${gradient}">Continuar con Google</button>
    <p class="mt-5 text-xs text-white/50">¿Aún no tienes acceso? Revisa los <a class="underline hover:text-emerald-300" href="/cursos/">cursos</a> y postula desde ahí.</p>
  </div>`;
}

function noAccessView() {
  return `${topbar('home')}<div class="max-w-xl ${card} p-8">
    <h1 class="text-xl font-bold">Tu cuenta aún no tiene cursos asignados</h1>
    <p class="mt-2 text-sm text-white/70">Ingresaste como <strong>${esc(S.user.email)}</strong>.</p>
    ${S.myApps.length ? `<h2 class="mt-5 text-sm font-semibold uppercase tracking-wider text-white/50">Tus postulaciones</h2>
      <ul class="mt-2 space-y-2">${S.myApps.map((a) => `<li class="flex items-center justify-between gap-3 rounded-lg bg-white/5 px-3 py-2 text-sm"><span>${esc(a.courseTitle)}</span><span class="text-xs ${a.status === 'rejected' ? 'text-red-300' : 'text-amber-300'}">${a.status === 'rejected' ? 'No seleccionada' : a.status === 'approved' ? 'Aprobada' : 'En revisión'}</span></li>`).join('')}</ul>`
      : `<p class="mt-3 text-sm text-white/70">Si quieres acceder a un curso, envía tu postulación desde la sección de cursos con esta misma cuenta.</p>`}
    <a href="/cursos/" class="inline-flex mt-5 rounded-lg border border-white/15 px-4 py-2 text-sm text-white/80 hover:text-white">Ver cursos</a>
  </div>`;
}

const certUrl = (code) => `${location.origin}/certificado/?c=${encodeURIComponent(code)}`;
const linkedinUrl = (ct) => {
  const d = new Date(ct.issuedAt || Date.now());
  return 'https://www.linkedin.com/profile/add?' + new URLSearchParams({ startTask: 'CERTIFICATION_NAME', name: ct.courseTitle, organizationName: 'Nilson Garrido',
    issueYear: String(d.getFullYear()), issueMonth: String(d.getMonth() + 1), certUrl: certUrl(ct.code), certId: ct.code }).toString();
};

// Vista "Certificados": los del alumno con ver/descargar, LinkedIn y copiar enlace.
function certsView() {
  const mine = S.certs.slice().sort((a, b) => String(b.issuedAt || b.requestedAt).localeCompare(String(a.issuedAt || a.requestedAt)));
  const act = 'inline-flex items-center justify-center rounded-lg border border-white/15 px-3.5 py-2 text-sm text-white/80 transition hover:border-white/30 hover:text-white';
  const cards = mine.map((ct) => {
    const issued = ct.status === 'issued';
    return `<div class="${card} flex flex-col gap-4 p-5 sm:flex-row sm:items-center sm:justify-between">
      <div class="min-w-0"><p class="text-lg font-semibold">${esc(ct.courseTitle)}</p>
        <p class="mt-0.5 text-sm text-white/60">${esc(ct.hours)} h · ${issued ? 'Emitido el ' + esc(fmtDate(ct.issuedAt)) : 'Solicitado el ' + esc(fmtDate(ct.requestedAt))}</p>
        ${issued ? `<p class="mt-1 font-mono text-xs text-white/40">${esc(ct.code)}</p>` : '<p class="mt-1 text-sm text-amber-300/90">Pendiente de aprobación. Te avisaremos por correo cuando esté emitido.</p>'}</div>
      ${issued ? `<div class="flex flex-wrap gap-2"><a href="${esc(certUrl(ct.code))}" target="_blank" rel="noopener" class="${btnPrimary}" style="${gradient}">Ver y descargar</a>
        <a href="${esc(linkedinUrl(ct))}" target="_blank" rel="noopener noreferrer" class="${act}">Añadir a LinkedIn</a>
        <button data-act="cert-copy" data-code="${esc(ct.code)}" class="${act}">Copiar enlace</button></div>` : ''}</div>`;
  }).join('');
  return `${topbar('certs')}
    <h1 class="text-2xl font-display font-bold">Mis certificados</h1>
    <p class="mt-1 text-sm text-white/60">Cada certificado tiene un código y un QR para verificar su autenticidad.</p>
    <div class="mt-6 space-y-3">${cards || `<div class="${card} px-5 py-10 text-center text-sm text-white/55">Aún no tienes certificados. Aparecerán aquí cuando completes un curso.</div>`}</div>`;
}

function certBlock(c, p) {
  const ct = certFor(c.id);
  if (ct?.status === 'issued') return `<a href="/certificado/?c=${encodeURIComponent(ct.code)}" target="_blank" rel="noopener" class="mt-3 flex items-center justify-center rounded-lg border border-emerald-400/50 bg-emerald-500/15 px-4 py-2 text-sm font-semibold text-emerald-200 hover:bg-emerald-500/25">Ver certificado</a>`;
  if (ct) return '<p class="mt-3 text-center text-xs text-amber-300/90">Certificado solicitado: pendiente de aprobación.</p>';
  if (isComplete(c, p)) return `<button data-act="cert-request" data-cid="${esc(c.id)}" class="mt-3 w-full rounded-lg border border-white/20 px-4 py-2 text-sm font-semibold text-white hover:bg-white/10">Solicitar certificado</button>`;
  return '<p class="mt-3 text-center text-xs text-white/40">El certificado se habilita al completar todo el contenido del curso.</p>';
}

// Curso con actividad más reciente (para "Continúa donde lo dejaste").
function lastActive(cs) {
  let best = null, bt = -1;
  for (const c of cs) {
    const p = S.prog[c.id] || {};
    if (!p.last && !doneCount(c, p)) continue;
    const t = (p.updatedAt && (p.updatedAt.seconds || p.updatedAt)) || 0;
    if (best === null || t > bt) { best = c; bt = t; }
  }
  return best;
}

// Actividad del alumno: sesiones completadas y evaluaciones aprobadas, con su fecha.
const dayKey = (d) => new Date(d).toLocaleDateString('en-CA');
function activityEvents(cs) {
  const ev = [];
  for (const c of cs) {
    const p = S.prog[c.id] || {}, seq = seqOf(c);
    for (const [sid, at] of Object.entries(p.doneAt || {})) if (at && p.done?.[sid]) ev.push({ at, title: seq.find((x) => x.id === sid)?.title || sid, course: c.title, cid: c.id, sid, kind: 'sesión' });
    for (const [mid, q] of Object.entries(p.quiz || {})) if (q?.passed && q.at) ev.push({ at: q.at, title: `Evaluación aprobada (${q.best ?? q.score}%)`, course: c.title, cid: c.id, sid: 'q-' + mid, kind: 'evaluación' });
  }
  return ev.filter((e) => !Number.isNaN(Date.parse(e.at))).sort((a, b) => String(b.at).localeCompare(String(a.at)));
}
const agoText = (iso) => {
  const d = Math.round((new Date(dayKey(Date.now())) - new Date(dayKey(iso))) / 86400000);
  return d <= 0 ? 'hoy' : d === 1 ? 'ayer' : d < 7 ? `hace ${d} días` : fmtDate(iso);
};
function activityPanel(cs) {
  const ev = activityEvents(cs);
  const per = {}; ev.forEach((e) => { const k = dayKey(e.at); per[k] = (per[k] || 0) + 1; });
  const days = Array.from({ length: 7 }, (_, i) => { const d = new Date(); d.setDate(d.getDate() - (6 - i)); return { k: dayKey(d), label: d.toLocaleDateString('es-PE', { weekday: 'short' }).replace('.', '').slice(0, 3), n: per[dayKey(d)] || 0, today: i === 6 }; });
  const week = days.reduce((n, d) => n + d.n, 0), max = Math.max(1, ...days.map((d) => d.n));
  let streak = 0; { const d = new Date(); if (!per[dayKey(d)]) d.setDate(d.getDate() - 1); while (per[dayKey(d)]) { streak++; d.setDate(d.getDate() - 1); } }
  const bars = days.map((d) => `<div class="flex flex-1 flex-col items-center gap-1.5"><span class="text-[11px] font-semibold ${d.n ? 'text-emerald-300' : 'text-transparent'}">${d.n || 0}</span>
      <div class="flex h-36 w-full items-end justify-center"><div class="w-full max-w-[34px] rounded-t-lg" style="height:${d.n ? Math.max(14, Math.round((d.n / max) * 100)) : 5}%;background:${d.today ? 'linear-gradient(180deg,#34D399,#10B981)' : d.n ? '#A7F3D0' : '#E2E8F0'}"></div></div>
      <span class="text-[11px] uppercase ${d.today ? 'font-bold text-white' : 'text-white/45'}">${esc(d.label)}</span></div>`).join('');
  const recent = ev.slice(0, 5).map((e) => `<li><a href="#/c/${esc(e.cid)}/${esc(e.sid)}" class="au-lift flex items-start gap-3 rounded-xl border border-white/10 px-3 py-2 text-sm"><span class="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-emerald-500 text-white">${ICON.check}</span>
      <span class="min-w-0 flex-1"><span class="block truncate font-medium">${esc(e.title)}</span><span class="block truncate text-xs text-white/45">${esc(e.course)} · ${esc(agoText(e.at))}</span></span></a></li>`).join('');
  return `<section class="mb-8 grid gap-4 lg:grid-cols-3">
    <div class="${card} p-5 lg:col-span-2"><div class="flex flex-wrap items-baseline justify-between gap-2"><h2 class="au-sec">Tu actividad de la semana</h2>
        <p class="text-sm text-white/60"><strong class="text-white">${week}</strong> ${week === 1 ? 'actividad' : 'actividades'}${streak >= 2 ? ` · racha de <strong class="text-white">${streak}</strong> días` : ''}</p></div>
      <div class="mt-4 flex gap-2">${bars}</div>
      ${ev.length ? '' : '<p class="mt-3 text-sm text-white/55">Cuando completes sesiones o apruebes evaluaciones, verás aquí tu ritmo semanal.</p>'}</div>
    <div class="${card} p-5"><h2 class="au-sec">Actividad reciente</h2>
      ${recent ? `<ul class="mt-3 space-y-2">${recent}</ul>` : '<p class="mt-3 text-sm text-white/55">Todavía no hay actividad registrada.</p>'}</div></section>`;
}

function homeView() {
  const cs = myCourses();
  const first = esc((S.user.name || '').split(' ')[0]);
  const issued = S.certs.filter((x) => x.status === 'issued');
  const totalDone = cs.reduce((n, c) => n + doneCount(c, S.prog[c.id] || {}), 0);
  const totalAll = cs.reduce((n, c) => n + trackable(c).length, 0);
  const bests = cs.flatMap((c) => Object.values(S.prog[c.id]?.quiz || {}).map((q) => q?.best).filter((n) => Number.isFinite(n)));
  const avgQuiz = bests.length ? Math.round(bests.reduce((a, b) => a + b, 0) / bests.length) : null;
  const stat = (icon, label, value, sub) => `<div class="${card} au-stat"><span class="au-sicon">${icon}</span>
    <div><p class="text-[11px] font-semibold uppercase tracking-wider text-white/45">${label}</p><p class="font-display text-2xl font-extrabold leading-tight">${value}</p><p class="text-xs text-white/50">${sub}</p></div></div>`;

  const cur = lastActive(cs);
  let hero = '';
  if (cur) {
    const p = S.prog[cur.id] || {};
    const ls = seqOf(cur).find((s) => s.id === p.last);
    const n = pct(cur, p);
    hero = `<section class="au-hero mb-8"><img src="${esc(cur.cover.replace(/cover\.png$/, 'art.png'))}" alt="" onerror="this.onerror=null;this.src='${esc(cur.cover)}'">
      <div class="max-w-xl p-6 sm:p-8">
        <p class="au-eyebrow">Continúa donde lo dejaste</p>
        <h2 class="mt-2 font-display text-2xl font-extrabold leading-tight">${esc(cur.title)}</h2>
        ${ls ? `<p class="mt-2 text-sm text-white/65">Última sesión: ${esc(ls.title)}</p>` : ''}
        <div class="mt-5 max-w-sm"><div class="mb-1.5 flex justify-between text-xs text-white/65"><span>${doneCount(cur, p)} de ${trackable(cur).length} actividades</span><strong class="text-emerald-300">${n}%</strong></div>${bar(n)}</div>
        <a href="#/c/${esc(cur.id)}/${esc(p.last || '')}" class="${btnPrimary} mt-6 px-7 py-3" style="${gradient}">Continuar ${ICON.arrowR}</a>
      </div></section>`;
  }

  const cards = cs.map((c) => {
    const p = S.prog[c.id] || {};
    const seq = trackable(c);
    const target = p.last || (seq[0] || seqOf(c)[0])?.id || '';
    const n = pct(c, p);
    const chip = n === 100 ? '<span class="absolute left-3 top-3 rounded-full bg-emerald-500 px-2.5 py-0.5 text-[11px] font-bold text-[#04140E]">Completado</span>'
      : c.status === 'in_development' ? '<span class="absolute left-3 top-3 rounded-full bg-amber-400 px-2.5 py-0.5 text-[11px] font-bold text-slate-900">En desarrollo</span>' : '';
    return `<article class="${card} au-lift flex flex-col overflow-hidden">
      <div class="relative"><img src="${esc(c.cover)}" alt="Portada de ${esc(c.title)}" class="aspect-[2/1] w-full object-cover" loading="lazy">${chip}</div>
      <div class="flex flex-1 flex-col p-5 pt-3">
        <h3 class="font-display text-lg font-bold leading-snug">${esc(c.title)}</h3>
        <p class="mt-1 line-clamp-2 text-sm text-white/65">${esc(c.subtitle)}</p>
        <div class="mt-4">
          <div class="mb-1.5 flex justify-between text-xs text-white/60"><span>${doneCount(c, p)} de ${seq.length} actividades</span><strong class="text-emerald-300">${n}%</strong></div>
          ${bar(n)}
        </div>
        <a href="#/c/${esc(c.id)}/${esc(target)}" class="${btnPrimary} mt-5" style="${gradient}">${n === 0 ? 'Comenzar' : n === 100 ? 'Repasar' : 'Continuar'}</a>
        ${certBlock(c, p)}
      </div>
    </article>`;
  }).join('');

  const certs = issued.length ? `<section class="mt-10"><div class="mb-3 flex items-center justify-between"><h2 class="au-sec">Mis certificados</h2><a href="#/certs" class="text-xs text-emerald-300 hover:text-emerald-200">Ver todos</a></div>
    <ul class="grid gap-3 sm:grid-cols-2">${issued.map((ct) => `<li class="${card} flex items-center justify-between gap-3 px-4 py-3">
      <div class="flex min-w-0 items-center gap-3"><span class="au-sicon !h-9 !w-9">${ICON.award}</span><div class="min-w-0"><p class="truncate text-sm font-semibold">${esc(ct.courseTitle)}</p><p class="text-xs text-white/50">Emitido el ${esc(fmtDate(ct.issuedAt))}</p></div></div>
      <a href="/certificado/?c=${encodeURIComponent(ct.code)}" target="_blank" rel="noopener" class="au-ghost shrink-0">Ver</a></li>`).join('')}</ul></section>` : '';

  return `<header class="mb-7"><h1 class="font-display text-3xl font-extrabold">Hola, ${first}</h1>
    <p class="mt-1 text-sm text-white/60">Este es tu espacio de aprendizaje.</p></header>
    <div class="mb-8 grid gap-3 sm:grid-cols-3">
      ${stat(ICON.book, 'Cursos', cs.length, 'asignados')}
      ${stat(ICON.tick, 'Actividades', totalDone, `de ${totalAll} completadas`)}
      ${stat(ICON.award, 'Evaluaciones', avgQuiz === null ? '—' : avgQuiz + '%', 'promedio de tus mejores resultados')}
    </div>
    ${hero}
    ${activityPanel(cs)}
    <h2 class="au-sec mb-4">Mis cursos</h2>
    <div class="grid gap-6 sm:grid-cols-2 lg:grid-cols-3">${cards}</div>
    ${certs}`;
}

function sidebarHtml(c, cur, p) {
  const seq = seqOf(c);
  const mods = c.modules.map((m, mi) => {
    const items = seq.filter((x) => x.mid === m.id);
    const track = items.filter((x) => x.status !== 'soon');
    const md = track.filter((x) => isDone(p, x)).length;
    const full = track.length > 0 && md === track.length;
    const modPct = track.length ? Math.round((md / track.length) * 100) : 0;
    const mins = items.reduce((n, x) => n + (parseInt(x.duration, 10) || 0), 0);
    const hasCur = items.some((x) => x.id === cur.id);
    const parts = String(m.title).split(' · '), mk = parts.length > 1 ? parts[0] : `Módulo ${mi + (c.moduleStart ?? 1)}`, mt = parts.length > 1 ? parts.slice(1).join(' · ') : m.title;
    const lis = items.map((x) => {
      const done = isDone(p, x), soon = x.status === 'soon', lockd = x.locked && !soon, isCur = x.id === cur.id, q = x.type === 'quiz';
      const node = (soon || lockd) ? `<span class="au-node lock">${ICON.lock.replace('h-4 w-4', 'h-2 w-2')}</span>`
        : done ? `<span class="au-node done">${ICON.check}</span>`
        : `<span class="au-node ${q ? 'quiz' : ''} ${isCur ? 'cur' : ''}"></span>`;
      return `<li>${node}<a href="#/c/${esc(c.id)}/${esc(x.id)}" ${isCur ? 'aria-current="page"' : ''} class="au-it ${isCur ? 'is-cur' : ''} ${(soon || lockd) ? 'is-lock' : ''}">
        <span class="block">${q ? ICON.quiz.replace('class="', 'class="mr-1 inline -mt-0.5 text-cyan-300 ') : ''}${esc(x.title)}</span><small>${esc(x.duration || '')}${soon ? ' · Próximamente' : lockd ? ' · Bloqueada' : ''}${p.ex?.[x.id]?.total ? ` · ${p.ex[x.id].ok.length}/${p.ex[x.id].total} ejercicios` : ''}${p.video?.[x.id]?.max > 0 && p.video[x.id].max < 100 && !done ? ` · visto ${p.video[x.id].max}%` : ''}</small></a></li>`;
    }).join('');
    return `<details class="au-m" ${hasCur ? 'open' : ''}>
      <summary class="au-msum">${ring(modPct, modPct + '%', full)}
        <span class="min-w-0 flex-1"><span class="au-mk">${esc(mk)}</span><span class="au-mt">${esc(mt)}</span><span class="au-ms">${md} de ${track.length} completadas${mins ? ` · ${mins} min` : ''}</span></span>${ICON.chev}</summary>
      <ul class="au-tl">${lis}</ul></details>`;
  }).join('');
  return mods;
}

/* ---------- evaluaciones: intentos, tiempo y plazo (calificadas por el servidor) ---------- */
const LETTERS = 'ABCDEFGH';
const fmtClock = (sec) => { sec = Math.max(0, Math.round(sec)); return `${String(Math.floor(sec / 60)).padStart(2, '0')}:${String(sec % 60).padStart(2, '0')}`; };
let examTimer = null;
const examStop = () => { clearInterval(examTimer); examTimer = null; };
const examKey = (E) => `aula:exam:${E.attemptId}`;
const examHere = (cid, sid) => !!(S.exam && S.exam.cid === cid && S.exam.sid === sid);
const examFocus = () => !!S.exam && ['run', 'review', 'sending'].includes(S.exam.phase);

async function examLoadInfo(cid, cur) {
  const E = (S.exam = { cid, sid: cur.id, mid: cur.mid, phase: 'loading' });
  try { E.info = await S.api.quiz({ action: 'quiz_info', courseId: cid, mid: cur.mid }); E.phase = 'info'; }
  catch (e) { E.phase = 'error'; E.msg = e.message || 'No se pudo cargar la evaluación'; }
  if (S.exam === E) await render();
}

async function examStart() {
  const E = S.exam; E.busy = true; E.msg = ''; await render();
  try {
    const r = await S.api.quiz({ action: 'quiz_start', courseId: E.cid, mid: E.mid });
    let saved = null; try { saved = JSON.parse(localStorage.getItem(`aula:exam:${r.attemptId}`)); } catch { /* sin respaldo local */ }
    Object.assign(E, { attemptId: r.attemptId, attemptNo: r.attemptNo, questions: r.questions, time: r.time, pass: r.pass, attempts: r.attempts });
    E.answers = r.questions.map((_, i) => (Array.isArray(saved) && Number.isInteger(saved[i]) ? saved[i] : -1));
    const first = E.answers.findIndex((a) => a < 0);
    E.idx = first < 0 ? 0 : first;
    E.endAt = r.remaining == null ? null : Date.now() + r.remaining * 1000;
    E.phase = 'run'; E.busy = false; E.result = null;
  } catch (e) { E.busy = false; E.msg = e.message || 'No se pudo iniciar la evaluación'; E.phase = 'info'; }
  await render();
  examTickStart();
}

function examTickStart() { examStop(); if (S.exam?.endAt != null && examFocus()) { examTimer = setInterval(examTick, 1000); examTick(); } }
function examTick() {
  const E = S.exam; if (!E || E.endAt == null) { examStop(); return; }
  const left = Math.round((E.endAt - Date.now()) / 1000), el = document.getElementById('exam-timer');
  if (el) {
    const ratio = E.time ? left / (E.time * 60) : 1;
    const tone = left <= 60 || ratio <= 0.15 ? 'red' : ratio <= 0.35 ? 'amber' : 'ok';
    el.textContent = fmtClock(left);
    el.parentElement.className = 'inline-flex items-center gap-2 rounded-lg border px-4 py-2 text-base font-semibold tabular-nums ' +
      (tone === 'red' ? 'border-red-400/40 bg-red-500/15 text-red-300' : tone === 'amber' ? 'border-amber-400/40 bg-amber-400/15 text-amber-200' : 'border-white/10 bg-white/5 text-white');
  }
  if (left <= 0 && E.phase !== 'sending') { examStop(); examSubmit(true); }
}

async function examSubmit(auto) {
  const E = S.exam; if (!E || E.phase === 'sending') return;
  examStop(); E.phase = 'sending'; await render();
  try {
    const r = await S.api.quiz({ action: 'quiz_submit', courseId: E.cid, mid: E.mid, attemptId: E.attemptId, answers: E.answers });
    try { localStorage.removeItem(examKey(E)); } catch { /* nada */ }
    E.result = r; E.auto = !!auto; E.phase = 'result'; E.info = null;
    const p = S.prog[E.cid] || (S.prog[E.cid] = {}); (p.quiz ||= {})[E.mid] = r.progress;
  } catch (e) { E.phase = 'review'; E.msg = e.message || 'No se pudo enviar. Inténtalo de nuevo.'; }
  await render();
}

async function examClick(act, b) {
  const E = S.exam; if (!E) return;
  if (act === 'exam-start') { await examStart(); return; }
  if (act === 'exam-reload') { const c = S.catalog.find((x) => x.id === E.cid); await examLoadInfo(E.cid, { id: E.sid, mid: E.mid }); return; }
  if (act === 'exam-exit') {
    if (!confirm(E.endAt != null ? 'Si sales, el tiempo sigue corriendo. Podrás continuar el intento desde esta evaluación. ¿Salir?' : '¿Salir? Podrás continuar el intento desde esta evaluación.')) return;
    examStop(); S.exam = null; await render(); return;
  }
  if (act === 'exam-pick') {
    E.answers[Number(b.dataset.i)] = Number(b.dataset.j) === E.answers[Number(b.dataset.i)] ? E.answers[Number(b.dataset.i)] : Number(b.dataset.j);
    try { localStorage.setItem(examKey(E), JSON.stringify(E.answers)); } catch { /* nada */ }
    const y = window.scrollY; await render(); window.scrollTo({ top: y }); return;
  }
  if (act === 'exam-next') { if (E.answers[E.idx] < 0) return; if (E.idx < E.questions.length - 1) E.idx += 1; else E.phase = 'review'; E.msg = ''; await render(); return; }
  if (act === 'exam-prev') { if (E.phase === 'review') { E.phase = 'run'; E.idx = E.questions.length - 1; } else E.idx = Math.max(0, E.idx - 1); await render(); return; }
  if (act === 'exam-goto') { E.idx = Number(b.dataset.i); E.phase = 'run'; await render(); examTick(); return; }
  if (act === 'exam-submit') {
    const blank = E.answers.filter((a) => a < 0).length;
    if (blank && !confirm(`Tienes ${blank} pregunta${blank === 1 ? '' : 's'} sin responder. Se contarán como incorrectas. ¿Enviar de todos modos?`)) return;
    await examSubmit(false);
  }
}

function examTimerHtml(E) {
  if (E.endAt == null) return '<span class="text-sm text-white/40">Sin límite de tiempo</span>';
  return `<div class="inline-flex items-center gap-2 rounded-lg border border-white/10 bg-white/5 px-4 py-2 text-base font-semibold tabular-nums text-white">${ICON.clock.replace('h-3.5 w-3.5', 'h-4 w-4')}<span id="exam-timer">${fmtClock((E.endAt - Date.now()) / 1000)}</span></div>`;
}

// Pantalla completa de la evaluación: una pregunta a la vez, sin menús.
function examFocusView() {
  const E = S.exam, c = S.catalog.find((x) => x.id === E.cid), mod = c.modules.find((m) => m.id === E.mid);
  const total = E.questions.length, done = E.answers.filter((a) => a >= 0).length;
  const btn = 'rounded-lg border border-white/15 px-5 py-2.5 text-sm font-medium text-white/80 transition hover:border-white/30 hover:text-white';
  const head = `<header class="flex items-center justify-between gap-4 border-b border-white/10 px-5 py-3">
      <div class="min-w-0"><p class="truncate text-xs text-white/50">${esc(c.title)}</p><p class="truncate text-sm font-semibold">Evaluación · ${esc(mod?.title || '')}</p></div>
      <div class="hidden w-56 sm:block"><div class="mb-1 flex justify-between text-[11px] text-white/50"><span>${done} de ${total} respondidas</span></div>${bar(Math.round((done / total) * 100))}</div>
      <button data-act="exam-exit" class="shrink-0 text-xs text-white/60 hover:text-white">Salir</button></header>`;
  const shell = (inner) => `<div class="fixed inset-0 z-[60] flex flex-col overflow-y-auto" style="background:#F3F6F9">${head}${inner}</div>`;

  if (E.phase === 'sending') return shell('<main class="flex flex-1 items-center justify-center px-6"><p class="text-white/70">Calificando tu evaluación…</p></main>');

  if (E.phase === 'review') {
    const rows = E.questions.map((q, i) => {
      const a = E.answers[i];
      return `<li class="${card} flex items-start gap-4 p-4"><span class="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg ${a < 0 ? 'bg-amber-400/20 text-amber-200' : 'bg-white/10 text-white/70'} text-xs font-bold">${i + 1}</span>
        <div class="min-w-0 flex-1"><p class="text-sm font-medium">${esc(q.q)}</p>
          <p class="mt-1 text-sm ${a < 0 ? 'text-amber-200' : 'text-white/70'}">${a < 0 ? 'Sin responder' : `${LETTERS[a]}. ${esc(q.options[a])}`}</p></div>
        <button data-act="exam-goto" data-i="${i}" class="shrink-0 text-xs text-cyan-300 hover:text-cyan-200">Editar</button></li>`;
    }).join('');
    return shell(`<main class="mx-auto w-full max-w-3xl flex-1 px-5 py-8">
        <h2 class="text-2xl font-display font-bold">Resumen de tus respuestas</h2>
        <p class="mt-1 text-sm text-white/60">Revisa cada pregunta. Puedes editar cualquier respuesta antes de enviar.</p>
        ${E.msg ? `<p class="mt-3 rounded-lg border border-amber-400/40 bg-amber-400/10 px-3 py-2 text-sm text-amber-200">${esc(E.msg)}</p>` : ''}
        <ol class="mt-5 space-y-3">${rows}</ol></main>
      <footer class="grid grid-cols-3 items-center border-t border-white/10 px-5 py-4"><div><button data-act="exam-prev" class="${btn}">Volver</button></div>
        <div class="flex justify-center">${examTimerHtml(E)}</div>
        <div class="flex justify-end"><button data-act="exam-submit" class="${btnPrimary} px-6 py-3" style="${gradient}">Enviar respuestas</button></div></footer>`);
  }

  const q = E.questions[E.idx], a = E.answers[E.idx], last = E.idx === total - 1;
  const opts = q.options.map((o, j) => `<button type="button" data-act="exam-pick" data-i="${E.idx}" data-j="${j}" role="radio" aria-checked="${a === j}"
      class="flex w-full items-start gap-3 rounded-xl border-2 p-4 text-left transition ${a === j ? 'border-emerald-400/70 bg-emerald-400/10 text-white' : 'border-white/15 bg-[#fff] text-white/80 hover:border-emerald-400/60 hover:bg-emerald-400/5'}">
      <span class="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg text-sm font-bold ${a === j ? 'bg-emerald-400 text-slate-900' : 'bg-white/10 text-white/70'}">${LETTERS[j]}</span><span class="pt-0.5">${esc(o)}</span></button>`).join('');
  return shell(`<main class="mx-auto grid w-full max-w-6xl flex-1 content-start gap-8 px-5 py-8 md:grid-cols-2 md:gap-12 md:py-12">
      <section><p class="text-xs font-semibold uppercase tracking-[0.18em] text-emerald-300/90">Pregunta ${E.idx + 1} de ${total}</p>
        <h2 class="mt-3 text-xl font-semibold leading-snug sm:text-2xl">${esc(q.q)}</h2></section>
      <section role="radiogroup" aria-label="Opciones de respuesta"><p class="mb-4 text-sm text-white/60">Elige la respuesta correcta</p><div class="space-y-3">${opts}</div>
        <p class="mt-4 hidden text-xs text-white/35 md:block">Atajos: A, B, C, D para responder · Enter para continuar</p></section></main>
    <footer class="grid grid-cols-3 items-center border-t border-white/10 px-5 py-4">
      <div>${E.idx > 0 ? `<button data-act="exam-prev" class="${btn}">Anterior</button>` : ''}</div>
      <div class="flex justify-center">${examTimerHtml(E)}</div>
      <div class="flex justify-end"><button data-act="exam-next" ${a < 0 ? 'disabled' : ''} class="${btnPrimary} px-6 py-3 ${a < 0 ? 'cursor-not-allowed !bg-white/10 !text-white/40' : ''}" style="${a < 0 ? '' : gradient}">${last ? 'Revisar' : 'Siguiente'}</button></div></footer>`);
}

// Dentro del aula: información previa, resultados y errores.
function quizMain(c, cur, p) {
  const E = examHere(c.id, cur.id) ? S.exam : null;
  const head = `<p class="text-xs text-white/50">${esc(cur.mtitle)}</p><h1 class="mt-1 text-2xl font-display font-bold">Evaluación del módulo</h1>`;
  if (!E || E.phase === 'loading') return `${head}<p class="${card} mt-5 px-5 py-10 text-center text-sm text-white/60">Cargando la evaluación…</p>`;
  if (E.phase === 'error') return `${head}<div class="${card} mt-5 px-5 py-8 text-center"><p class="text-sm text-white/70">${esc(E.msg)}</p><button data-act="exam-reload" class="mt-4 rounded-lg border border-white/20 px-4 py-2 text-sm text-white hover:bg-white/10">Reintentar</button></div>`;

  if (E.phase === 'result') {
    const r = E.result;
    const list = r.review.map((x, i) => {
      const q = E.questions[i];
      const mine = x.yours >= 0 ? `${LETTERS[x.yours]}. ${esc(q.options[x.yours])}` : 'Sin responder';
      return `<li class="${card} p-4"><div class="flex items-start gap-3"><span class="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-xs font-bold ${x.ok ? 'bg-emerald-500/20 text-emerald-300' : 'bg-red-500/20 text-red-300'}">${i + 1}</span>
        <div class="min-w-0 flex-1"><p class="text-sm font-medium">${esc(q.q)}</p>
        <p class="mt-1 text-xs ${x.ok ? 'text-emerald-300' : 'text-red-300'}">${x.ok ? 'Correcta' : 'Incorrecta'} · Tu respuesta: ${mine}</p>
        ${!x.ok && x.correct != null ? `<p class="mt-1 text-xs text-white/70">Respuesta correcta: ${LETTERS[x.correct]}. ${esc(q.options[x.correct])}</p>` : ''}
        ${x.explain ? `<p class="mt-1 text-xs text-white/55">${esc(x.explain)}</p>` : ''}</div></div></li>`;
    }).join('');
    const again = r.left === null || r.left > 0;
    return `${head}
      <div class="${card} mt-5 p-5 ${r.passed ? 'border-emerald-400/50' : 'border-amber-400/50'}">
        <p class="text-sm ${r.passed ? 'text-emerald-300' : 'text-amber-300'} font-semibold">${r.passed ? 'Evaluación aprobada' : 'Aún no alcanzas el puntaje mínimo'}</p>
        <p class="mt-1 text-4xl font-display font-bold">${r.score}%</p>
        <p class="mt-1 text-sm text-white/60">${r.correct} de ${r.total} correctas · puntaje mínimo ${r.pass}%${r.late ? ' · se agotó el tiempo' : ''}</p>
        ${!r.passed ? `<p class="mt-2 text-sm text-white/60">${r.left === null ? 'Puedes volver a intentarlo.' : r.left > 0 ? `Te ${r.left === 1 ? 'queda 1 intento' : `quedan ${r.left} intentos`}.` : 'Ya no te quedan intentos. Escríbeme si necesitas uno más.'}</p>` : ''}
        ${!r.passed && again ? `<button data-act="exam-reload" class="mt-4 rounded-lg border border-white/20 px-4 py-2 text-sm text-white hover:bg-white/10">Volver a la evaluación</button>` : ''}</div>
      ${!r.reveal ? '<p class="mt-4 text-xs text-white/50">Las respuestas correctas se muestran cuando apruebas o agotas tus intentos.</p>' : ''}
      <ol class="mt-4 space-y-3">${list}</ol>`;
  }

  const i = E.info, due = i.due ? new Date(i.due + 'T12:00:00').toLocaleDateString('es-PE', { day: 'numeric', month: 'long', year: 'numeric' }) : '';
  const cell = (label, value) => `<div class="${card} px-4 py-3"><p class="text-[11px] uppercase tracking-wider text-white/40">${label}</p><p class="mt-1 text-lg font-semibold">${value}</p></div>`;
  const noAttempts = i.attempts > 0 && i.used >= i.attempts && !i.open;
  let cta;
  if (i.closed && !i.open) cta = '<p class="text-sm text-amber-300">El plazo de esta evaluación venció. Escríbeme si necesitas una ampliación.</p>';
  else if (noAttempts) cta = '<p class="text-sm text-amber-300">No te quedan intentos disponibles. Escríbeme si necesitas uno más.</p>';
  else cta = `<button data-act="exam-start" ${E.busy ? 'disabled' : ''} class="${btnPrimary} px-7 py-3" style="${gradient}">${E.busy ? 'Preparando…' : i.open ? 'Continuar intento' + (i.open.remaining != null ? ` (quedan ${fmtClock(i.open.remaining)})` : '') : 'Comenzar evaluación'}</button>`;
  return `${head}
    <p class="mt-2 max-w-2xl text-sm text-white/70">Debes aprobarla para completar el módulo. Se muestra una pregunta a la vez y puedes revisar tus respuestas antes de enviarlas.</p>
    <div class="mt-5 grid grid-cols-2 gap-3 lg:grid-cols-4">
      ${cell('Preguntas', i.n)}${cell('Tiempo', i.time ? `${i.time} min` : 'Sin límite')}
      ${cell('Intentos', i.attempts ? `${i.used} de ${i.attempts}` : `${i.used} · ilimitados`)}${cell('Puntaje mínimo', `${i.pass}%`)}</div>
    ${due ? `<p class="mt-3 text-sm ${i.closed ? 'text-amber-300' : 'text-white/60'}">Plazo: ${esc(due)}</p>` : ''}
    ${i.best ? `<p class="mt-3 text-sm text-white/70">Tu mejor resultado: <strong>${i.best}%</strong>${i.passed ? ' · aprobada' : ''}</p>` : ''}
    ${i.time && !i.open ? '<p class="mt-3 text-xs text-white/50">El tiempo empieza a correr al comenzar y no se detiene si sales o recargas la página.</p>' : ''}
    ${E.msg ? `<p class="mt-4 text-sm text-amber-300">${esc(E.msg)}</p>` : ''}
    <div class="mt-6">${cta}</div>`;
}

// Etiqueta corta según el destino de un material.
function matMeta(url) {
  try {
    const u = new URL(url); const h = u.hostname.replace(/^www\./, '');
    if (/(^|\.)(drive|docs)\.google\.com$/.test(h)) return 'Drive';
    if (/colab\.research\.google\.com$/.test(h)) return 'Colab';
    if (/github\.com$/.test(h)) return 'GitHub';
    if (/\.pdf$/i.test(u.pathname)) return 'PDF';
    return h;
  } catch { return 'Enlace'; }
}

// Notas: botón flotante siempre disponible, con panel que se puede abrir y cerrar.
function notesPanel(cur, p) {
  const open = localStorage.getItem('aula:notes') === '1';
  return `<button type="button" data-act="notes-toggle" class="au-fab" aria-label="Mis notas" aria-expanded="${open}" title="Mis notas">${ICON.note}<span class="hidden sm:inline">Notas</span></button>
    <div class="au-notes ${open ? '' : 'hidden'}" id="notes-panel" role="dialog" aria-label="Mis notas">
      <div class="au-notes-h"><div><p class="text-sm font-semibold">Mis notas</p><p class="truncate text-xs text-white/50">${esc(cur.title)}</p></div>
        <div class="flex items-center gap-2"><span id="note-status" class="text-xs text-white/40"></span><button type="button" data-act="notes-toggle" class="au-iconbtn !h-8 !w-8" aria-label="Cerrar notas">${ICON.close}</button></div></div>
      <textarea id="note" placeholder="Escribe tus apuntes de esta sesión…" class="au-note" aria-label="Notas de la sesión">${esc(p.notes?.[cur.id] || '')}</textarea></div>`;
}

function courseView(cid, sid) {
  const c = S.catalog.find((x) => x.id === cid);
  if (!c || !myCourses().includes(c)) return `${topbar('home')}<p class="text-white/70">No tienes acceso a este curso. <a class="underline" href="#/">Volver</a></p>`;
  const all = seqOf(c);
  const p = S.prog[cid] || (S.prog[cid] = {});
  const cur = curOf(c, sid);
  const idx = all.findIndex((x) => x.id === cur.id);
  const prev = all[idx - 1], next = all[idx + 1];
  const prevHref = prev ? `#/c/${cid}/${prev.id}` : '', nextHref = next ? `#/c/${cid}/${next.id}` : '';
  const total = trackable(c).length, done = doneCount(c, p), n = pct(c, p);

  const actionBar = () => '';   // los controles de navegacion viven en la barra superior
  let toolbarDone = '';

  let main;
  if (cur.locked && cur.status !== 'soon') {
    main = `<p class="au-eyebrow">${esc(cur.mtitle)}</p>
      <h1 class="au-h1 mt-2">${esc(cur.title)}</h1>
      <div class="${card} mt-6 flex flex-col items-center px-6 py-14 text-center"><span class="text-white/40">${ICON.lock.replace('h-4 w-4', 'h-7 w-7')}</span>
        <p class="mt-3 font-semibold">${cur.type === 'quiz' ? 'Evaluación bloqueada' : 'Sesión bloqueada'}</p>
        <p class="mt-1 max-w-md text-sm text-white/60">${cur.type === 'quiz' ? 'Se habilita cuando se liberan todas las sesiones de su módulo.' : 'Tu instructor la habilitará a medida que avancen las clases. Aparecerá aquí en cuanto esté disponible.'}</p></div>
      ${actionBar('')}`;
  } else if (cur.type === 'quiz') {
    main = `${quizMain(c, cur, p)}${actionBar('')}`;
  } else {
    const ov = S.priv[cid]?.sessions?.[cur.id] || {};
    const video = parseVideo(ov.video);
    const res = (ov.resources || []).filter((r) => r && r.url);
    const soon = cur.status === 'soon';
    const isDone = !!p.done?.[cur.id];

    const media = soon
      ? `<div class="${card} mt-6 flex flex-col items-center px-6 py-14 text-center"><span class="text-white/40">${ICON.lock.replace('h-4 w-4', 'h-7 w-7')}</span>
          <p class="mt-3 font-semibold">Esta sesión se publicará próximamente</p><p class="mt-1 text-sm text-white/60">Podrás verla aquí en cuanto esté disponible.</p></div>`
      : video?.yt ? `<div class="au-video mt-6 overflow-hidden rounded-2xl border border-white/10 bg-black shadow-soft" data-yt="${esc(video.yt)}"><div class="aspect-video"><div id="yt-player" class="h-full w-full"></div></div></div>
          <div id="yt-info" class="mt-2 hidden items-center gap-3 text-xs text-white/60"></div>`
      : video ? `<div class="mt-6 aspect-video overflow-hidden rounded-2xl border border-white/10 bg-black shadow-soft">
          <iframe src="${esc(video.src)}" title="${esc(cur.title)}" class="h-full w-full" allow="autoplay; encrypted-media; fullscreen" allowfullscreen loading="lazy" referrerpolicy="strict-origin-when-cross-origin"></iframe></div>` : '';

    const resHtml = res.length ? `<ul class="mt-3 space-y-2">${res.map((r) => `<li><a href="${esc(safeUrl(r.url))}" target="_blank" rel="noopener noreferrer"
        class="au-lift group flex items-center gap-3 ${card} px-4 py-3 text-sm">
        <span class="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-emerald-400/10 text-emerald-300">${ICON.file}</span>
        <span class="min-w-0 flex-1"><span class="block truncate font-medium">${esc(r.label || 'Material')}</span><span class="block text-xs text-white/45">${esc(matMeta(r.url))}</span></span>
        <span class="flex shrink-0 items-center gap-1 text-xs text-white/50 group-hover:text-white/80">Abrir ${ICON.ext}</span></a></li>`).join('')}</ul>`
      : `<p class="mt-3 rounded-xl border border-dashed border-white/10 px-4 py-6 text-center text-sm text-white/50">Aún no hay materiales publicados para esta sesión.</p>`;

    const doneBtn = soon ? '' : isDone
      ? `<button data-act="toggle-done" title="Clic para desmarcar" class="${btnPrimary} au-done">${ICON.check.replace('h-3 w-3', 'h-4 w-4')} Completada</button>`
      : `<button data-act="toggle-done" class="${btnPrimary}" style="${gradient}"><span class="sm:hidden">Completar</span><span class="hidden sm:inline">Marcar como completada</span></button>`;
    toolbarDone = doneBtn;

    main = `<p class="au-eyebrow">${esc(cur.mtitle)}</p>
      <h1 class="au-h1 mt-2">${esc(cur.title)}</h1>
      ${cur.summary ? `<p class="mt-3 max-w-3xl text-[15px] leading-relaxed text-white/70">${esc(cur.summary)}</p>` : ''}
      <div class="mt-4 flex flex-wrap items-center gap-2">${cur.duration ? `<span class="au-chip">${ICON.clock}${esc(cur.duration)}</span>` : ''}${isDone ? `<span class="au-chip ok">${ICON.check.replace('h-3 w-3', 'h-3.5 w-3.5')} Completada</span>` : ''}</div>
      ${media}
      ${!soon && cur.folder && FILES_ON ? viewerHtml(cid, cur) : ''}
      ${actionBar(doneBtn)}`;
  }

  const cb = isComplete(c, p) ? certBlock(c, p).replace('mt-3 ', '') : '';
  const certBanner = isComplete(c, p) ? `<div class="mb-6 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-emerald-400/40 p-4" style="background:linear-gradient(135deg,#ECFDF5,#D1FAE5)">
      <div><p class="font-semibold text-emerald-200">Completaste el curso</p><p class="text-sm text-emerald-100/70">${trackable(c).length} actividades${c.hours ? ` · ${esc(c.hours)} horas` : ''}${(() => { const q = Object.values(p.quiz || {}).map((x) => x.best).filter((n) => Number.isFinite(n)); return q.length ? ` · promedio en evaluaciones ${Math.round(q.reduce((a, b) => a + b, 0) / q.length)}%` : ''; })()}. Ya puedes solicitar tu certificado.</p></div>
      ${cb ? `<div class="w-full sm:w-60">${cb}</div>` : ''}</div>` : '';

  const side = sidebarHtml(c, cur, p);
  const outlineOff = localStorage.getItem('aula:outline') === '0';
  const hoursTxt = c.hours ? ` · ${esc(c.hours)} horas` : '';
  const iconBtn = (href, label, icon, key) => (href
    ? `<a href="${href}" class="au-iconbtn" title="${label} (${key})" aria-label="${label}">${icon}</a>`
    : `<span class="au-iconbtn is-off" aria-hidden="true">${icon}</span>`);
  const toolbar = `<div class="au-toolbar">
      <div class="min-w-0 flex-1"><p class="truncate text-[13px] text-white/60"><span class="font-semibold text-emerald-300">${esc(cur.mtitle)}</span><span class="mx-1.5 text-white/30">/</span>${esc(cur.title)}</p></div>
      <div class="flex shrink-0 items-center gap-2">${iconBtn(prevHref, 'Anterior', ICON.arrowL, '←')}${iconBtn(nextHref, 'Siguiente', ICON.arrowR, '→')}${toolbarDone}
        <button data-act="outline-toggle" class="au-iconbtn hidden lg:inline-flex" title="${outlineOff ? 'Mostrar el contenido del curso' : 'Ocultar el contenido y ampliar la clase'}" aria-label="Contenido del curso">${ICON.sidebar}</button></div></div>`;
  const endNav = `<nav class="mt-12 grid gap-3 sm:grid-cols-2" aria-label="Navegación de sesiones">
      ${prev ? `<a href="${prevHref}" class="${card} au-lift block p-4"><p class="au-sec">Anterior</p><p class="mt-1 font-semibold leading-snug">${esc(prev.title)}</p></a>` : '<span></span>'}
      ${next ? `<a href="${nextHref}" class="${card} au-lift block p-4 sm:text-right"><p class="au-sec">Siguiente</p><p class="mt-1 font-semibold leading-snug">${esc(next.title)}</p></a>` : ''}</nav>`;
  const paneHead = `<div class="au-phead"><a href="#/" class="au-crumb">← Mis cursos</a>
      <div class="mt-3 flex items-center gap-3"><img src="${esc(c.cover)}" alt="" class="au-thumb !h-11 !w-[84px]">
        <div class="min-w-0"><h2 class="au-ctitle !text-[15px] leading-snug">${esc(c.title)}</h2><p class="mt-0.5 text-xs text-white/55">${c.modules.length} módulos · ${total} actividades${hoursTxt}</p></div></div>
      <div class="mt-3"><div class="mb-1.5 flex justify-between text-xs text-white/65"><span>${done} de ${total} completadas</span><strong class="text-emerald-300">${n}%</strong></div>${bar(n)}</div></div>`;
  return `<div class="lg:hidden"><div class="${card} au-coursebar mb-4">
    <div class="min-w-[55%] flex-1"><a href="#/" class="au-crumb">← Mis cursos</a>
      <h2 class="au-ctitle">${esc(c.title)}</h2>
      <p class="mt-0.5 text-xs text-white/55">${c.modules.length} módulos · ${total} actividades${hoursTxt}</p></div>
    <div class="flex items-center gap-3"><div class="text-right"><p class="text-sm font-semibold">${done} de ${total}</p><p class="text-xs text-white/55">completadas</p></div>${bigRing(n)}</div>
  </div>
  <details class="${card} mb-4"><summary class="flex cursor-pointer list-none items-center justify-between px-4 py-3 text-sm font-semibold"><span>Contenido del curso</span><span class="text-xs font-normal text-white/50">${done}/${total}</span></summary><div id="side-m" class="px-2 pb-3">${side}</div></details></div>
  ${notesPanel(cur, p)}
  <div class="au-app ${outlineOff ? 'no-outline' : ''}">
    <aside class="au-pane-l ${outlineOff ? 'hidden' : 'hidden lg:flex'}">${paneHead}
      <div class="au-outhead !py-2.5"><p class="au-sec">Contenido del curso</p></div>
      <div id="side-d" class="au-outbody">${side}</div></aside>
    <section class="au-pane-r min-w-0">${toolbar}
      <div class="au-content">${certBanner}
        <div data-session="${esc(cur.id)}" data-course="${esc(cid)}" data-type="${cur.type}" data-locked="${cur.locked && cur.status !== 'soon' ? 1 : 0}" data-prev="${esc(prevHref)}" data-next="${esc(nextHref)}">${main}${endNav}</div></div></section>
  </div>`;
}

/* ---------- administración ---------- */
async function loadAdmin() {
  const enrollments = (await S.api.listEnrollments()).sort((a, b) => a.email.localeCompare(b.email));
  await Promise.all(S.catalog.map(async (c) => { if (!(c.id in S.priv) || S.priv[c.id]._light) S.priv[c.id] = (await S.api.getPrivate(c.id, true)) || {}; }));
  const progress = {};
  await Promise.all(enrollments.flatMap((e) => (e.courses || []).map(async (cid) => {
    (progress[e.email] ||= {})[cid] = (await S.api.getProgress(e.email, cid)) || {};
  })));
  const certs = (await S.api.listCerts()).sort((a, b) => String(b.requestedAt).localeCompare(String(a.requestedAt)));
  const apps = (await S.api.listApps()).sort((a, b) => String(b.createdAt).localeCompare(String(a.createdAt)));
  S.pending = apps.filter((a) => a.status === 'pending').length;
  S.admin = { enrollments, progress, certs, apps, courseId: S.admin?.courseId || S.catalog[0]?.id };
}

// Filtra la lista de alumnos (búsqueda y curso) sin volver a dibujar la página.
function filterStudents() {
  const q = (document.getElementById('al-q')?.value || '').trim().toLowerCase();
  const cid = document.getElementById('al-course')?.value || '';
  const grp = document.getElementById('al-group')?.value || '';
  let n = 0;
  root.querySelectorAll('[data-row]').forEach((el) => {
    const ok = (!q || el.dataset.search.includes(q)) && (!cid || el.dataset.courses.includes(',' + cid + ',')) && (!grp || el.dataset.groups.includes(',' + grp + ','));
    el.classList.toggle('hidden', !ok);
    if (ok) n++;
  });
  const cnt = document.getElementById('al-count'); if (cnt) cnt.textContent = `${n} alumno${n === 1 ? '' : 's'}`;
  const empty = document.getElementById('al-empty'); if (empty) empty.classList.toggle('hidden', n !== 0);
}

// Descarga la lista de alumnos con su avance en un CSV (abre bien en Excel).
function exportCsv(only) {
  const A = S.admin;
  const q = (v) => `"${String(v ?? '').replace(/"/g, '""')}"`;
  const rows = [['Nombre', 'Correo', 'Activo', 'Curso', 'Avance %', 'Actividades completadas', 'Actividades totales', 'Alta'].map(q).join(',')];
  for (const e of A.enrollments.filter((x) => !only || (x.courses || []).includes(only))) {
    const cs = (e.courses || []).filter((id) => !only || id === only).map((id) => S.catalog.find((c) => c.id === id)).filter(Boolean);
    if (!cs.length) rows.push([e.name, e.email, e.active !== false ? 'Sí' : 'No', '', '', '', '', e.createdAt || ''].map(q).join(','));
    for (const c of cs) {
      const pr = A.progress[e.email]?.[c.id];
      rows.push([e.name, e.email, e.active !== false ? 'Sí' : 'No', c.title, pct(c, pr), doneCount(c, pr), trackable(c).length, e.createdAt || ''].map(q).join(','));
    }
  }
  const blob = new Blob(['\ufeff' + rows.join('\r\n')], { type: 'text/csv;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = `alumnos-${new Date().toISOString().slice(0, 10)}.csv`;
  document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(a.href);
}

// Libera o bloquea contenido a varios alumnos de una vez. `fn(ids, enrollment)` edita el conjunto de ids
// liberados de ese alumno y puede devolver { all: true|false } para activar o quitar el acceso completo.
// Las evaluaciones se habilitan solas cuando todas las sesiones de su módulo están liberadas; además se pueden liberar o bloquear a mano.
async function applyRelease(emails, cid, fn) {
  const c = S.catalog.find((x) => x.id === cid), items = [];
  for (const email of emails) {
    const en = S.admin.enrollments.find((x) => x.email === email); if (!en) continue;
    const ids = new Set(en.released?.[cid] || []);
    const extra = fn(ids, en) || {};
    for (const m of c.modules) {
      if (!hasQuiz(cid, m.id)) continue;
      const need = m.sessions.filter((x) => x.status !== 'soon'), q = 'q-' + m.id;
      if (need.length && need.every((x) => ids.has(x.id))) ids.add(q);
    }
    const patch = { released: { [cid]: [...ids] } };
    if ('all' in extra) { const ra = new Set(en.releaseAll || []); extra.all ? ra.add(cid) : ra.delete(cid); patch.releaseAll = [...ra]; }
    items.push({ email, patch });
  }
  await S.api.releaseBatch(items);
  for (const { email, patch } of items) {
    const en = S.admin.enrollments.find((x) => x.email === email);
    en.released = { ...(en.released || {}), ...patch.released };
    if (patch.releaseAll) en.releaseAll = patch.releaseAll;
  }
  return items.length;
}
function rerenderAdmin() { const y = window.scrollY; root.innerHTML = adminView(); window.scrollTo({ top: y }); }
const sessionsOf = (c) => c.modules.flatMap((m) => m.sessions.filter((x) => x.status !== 'soon').map((x) => ({ ...x, mtitle: m.title })));

// Sesiones y evaluaciones liberables, en orden de temario (la evaluacion va al final de su modulo).
const relItems = (c) => c.modules.flatMap((m) => [...m.sessions.filter((x) => x.status !== 'soon').map((x) => ({ ...x, mtitle: m.title })),
  ...(hasQuiz(c.id, m.id) ? [{ id: 'q-' + m.id, title: 'Evaluación · ' + m.title, mtitle: m.title, quiz: true, mid: m.id }] : [])]);

function adminView() {
  const A = S.admin;
  // Dos niveles: inicio (resumen y postulaciones) y dentro de un curso (alumnos, liberar, contenido, certificados).
  const R = parseRoute();
  const cid = R.cid && S.catalog.some((x) => x.id === R.cid) ? R.cid : '';
  const tab = cid ? (['alumnos', 'liberar', 'contenido', 'certificados'].includes(R.tab) ? R.tab : 'alumnos') : (['resumen', 'postulaciones'].includes(R.tab) ? R.tab : 'resumen');
  const curso = cid ? S.catalog.find((x) => x.id === cid) : null;
  if (cid) A.courseId = cid;
  const scoped = cid ? A.enrollments.filter((e) => (e.courses || []).includes(cid)) : [];
  const pendingApps = A.apps.filter((a) => a.status === 'pending');
  const doneApps = A.apps.filter((a) => a.status !== 'pending');
  const pendingCerts = A.certs.filter((x) => x.status !== 'issued');
  const issuedCerts = A.certs.filter((x) => x.status === 'issued');
  const activeN = A.enrollments.filter((e) => e.active !== false).length;

  const flash = S.flash ? `<div class="mb-6 rounded-xl border border-emerald-400/40 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-200">${esc(S.flash)}</div>` : '';
  S.flash = '';

  const progOf = (email, cid) => { const c = S.catalog.find((x) => x.id === cid); return c ? pct(c, A.progress[email]?.[cid]) : 0; };
  const pairs = A.enrollments.flatMap((e) => (e.courses || []).map((cid) => progOf(e.email, cid)));
  const avgProg = pairs.length ? Math.round(pairs.reduce((a, b) => a + b, 0) / pairs.length) : null;
  const badge = (n, warn) => (n ? `<span class="ml-1.5 rounded-md px-1.5 py-0.5 text-[11px] font-semibold ${warn ? 'bg-amber-400/90 text-slate-900' : 'bg-white/10 text-white/70'}">${n}</span>` : '');
  const ghost = 'rounded-lg border border-white/15 px-3.5 py-2 text-sm text-white/80 transition hover:border-white/30 hover:text-white';
  const input = 'w-full rounded-lg border border-white/10 bg-white/5 px-3 py-2 text-sm placeholder-white/30 focus:border-white/30 focus:outline-none';

  /* ---- piezas reutilizables ---- */
  const appCard = (a) => `<div class="${card} p-4">
      <div class="flex flex-wrap items-start justify-between gap-3">
        <div class="min-w-0"><div class="text-sm font-medium">${esc(a.name)} <span class="text-xs text-white/50">· ${esc(a.ownerEmail)}</span>${a.linkedin ? ` <a href="${esc(safeUrl(a.linkedin))}" target="_blank" rel="noopener noreferrer" class="ml-1 text-xs text-cyan-300 hover:text-cyan-200">LinkedIn ↗</a>` : ''}</div>
          <div class="mt-0.5 text-xs text-emerald-300/90">${esc(a.courseTitle)} · ${esc(fmtDate(a.createdAt))}</div></div>
        <div class="flex flex-wrap items-center gap-2 text-xs">
          ${a.status === 'pending' ? `<button data-act="app-approve" data-code="${esc(a.code)}" class="rounded-lg bg-emerald-500/20 px-3 py-1.5 font-semibold text-emerald-200 hover:bg-emerald-500/30">Aprobar e inscribir</button><button data-act="app-reject" data-code="${esc(a.code)}" class="rounded-lg border border-white/15 px-3 py-1.5 text-red-300 hover:border-red-300/40">Rechazar</button>`
            : `<span class="${a.status === 'approved' ? 'text-emerald-300' : 'text-white/40'}">${a.status === 'approved' ? 'Aprobada' : 'Rechazada'}</span>`}
          <button data-act="app-delete" data-code="${esc(a.code)}" class="text-white/35 hover:text-white/70">Eliminar</button></div></div>
      <p class="mt-3 text-xs text-white/45">Perfil</p><p class="text-sm text-white/80 whitespace-pre-line">${esc(a.profile)}</p>
      <p class="mt-2 text-xs text-white/45">Qué espera aplicar</p><p class="text-sm text-white/80 whitespace-pre-line">${esc(a.goal)}</p></div>`;

  const certCard = (ct) => {
    const issued = ct.status === 'issued';
    const c = S.catalog.find((x) => x.id === ct.courseId);
    const pr = A.progress[ct.ownerEmail]?.[ct.courseId];
    const n = c && pr ? pct(c, pr) : null;
    return `<div class="${card} flex flex-wrap items-center justify-between gap-3 p-4">
      <div class="min-w-0"><p class="text-sm font-medium">${esc(ct.name)} <span class="text-xs text-white/50">· ${esc(ct.ownerEmail)}</span></p>
        <p class="mt-0.5 text-xs text-emerald-300/90">${esc(ct.courseTitle)}${n !== null ? ` · Progreso ${n}%` : ''}</p>
        <p class="mt-0.5 text-xs text-white/35">${esc(ct.code)} · ${issued ? 'Emitido el ' + esc(fmtDate(ct.issuedAt)) : 'Solicitado el ' + esc(fmtDate(ct.requestedAt))}</p></div>
      <div class="flex flex-wrap items-center gap-2 text-xs">
        ${issued ? `<a class="rounded-lg border border-white/15 px-3 py-1.5 text-cyan-300 hover:border-cyan-300/40" target="_blank" rel="noopener" href="/certificado/?c=${encodeURIComponent(ct.code)}">Ver</a>`
          : `<button data-act="cert-issue" data-code="${esc(ct.code)}" class="rounded-lg bg-emerald-500/20 px-3 py-1.5 font-semibold text-emerald-200 hover:bg-emerald-500/30">Aprobar y emitir</button>`}
        <button data-act="cert-delete" data-code="${esc(ct.code)}" class="text-red-300 hover:text-red-200">${issued ? 'Revocar' : 'Rechazar'}</button></div></div>`;
  };

  const sessCount = (c) => c.modules.reduce((n, m) => n + m.sessions.length, 0);
  const hasContent = (cid, sid) => { const o = S.priv[cid]?.sessions?.[sid]; return !!(o && (o.video || (o.resources || []).length)); };
  const coverage = (c) => c.modules.reduce((n, m) => n + m.sessions.filter((x) => hasContent(c.id, x.id)).length, 0);
  const quizCount = (c) => Object.values(S.priv[c.id]?.quizzes || {}).filter((z) => (z.questions || []).length).length;

  /* ---- pestañas ---- */
  const cPending = A.certs.filter((x) => x.courseId === cid && x.status !== 'issued');
  const cIssued = A.certs.filter((x) => x.courseId === cid && x.status === 'issued');
  const tabs = cid ? [['alumnos', 'Alumnos', badge(scoped.length, false)], ['liberar', 'Liberar', ''], ['contenido', 'Contenido', ''], ['certificados', 'Certificados', badge(cPending.length, true)]]
    : [['resumen', 'Cursos y resumen', ''], ['postulaciones', 'Postulaciones', badge(pendingApps.length, true)]];
  const base = cid ? `#/admin/c/${cid}/` : '#/admin/';
  const nav = `<nav class="mb-7 flex gap-1 overflow-x-auto overflow-y-hidden border-b border-white/10" aria-label="Secciones de administración">${tabs.map(([k, label, b]) =>
    `<a href="${base}${k}" ${k === tab ? 'aria-current="page"' : ''} class="-mb-px shrink-0 border-b-2 px-4 py-2.5 text-sm transition ${k === tab ? 'border-emerald-400 font-semibold text-white' : 'border-transparent text-white/60 hover:text-white'}">${label}${b}</a>`).join('')}</nav>`;

  let body = '';

  /* ---- RESUMEN ---- */
  if (tab === 'resumen') {
    const stat = (label, value, sub, warn) => `<div class="${card} px-4 py-3 ${warn ? 'border-amber-400/40' : ''}"><p class="text-[11px] uppercase tracking-wider text-white/40">${label}</p>
      <p class="mt-1 font-display text-2xl font-bold ${warn ? 'text-amber-300' : ''}">${value}</p><p class="text-xs text-white/50">${sub}</p></div>`;
    const attention = pendingApps.length || pendingCerts.length
      ? `${pendingApps.length ? `<div><div class="mb-2 flex items-center justify-between"><h3 class="text-sm font-semibold">Postulaciones pendientes</h3><a href="#/admin/postulaciones" class="text-xs text-cyan-300 hover:text-cyan-200">Ver todas</a></div><div class="space-y-3">${pendingApps.slice(0, 3).map(appCard).join('')}</div></div>` : ''}
         ${pendingCerts.length ? `<div><div class="mb-2 flex items-center justify-between"><h3 class="text-sm font-semibold">Certificados por aprobar</h3><a href="#/admin/c/${esc(pendingCerts[0].courseId)}/certificados" class="text-xs text-cyan-300 hover:text-cyan-200">Abrir curso</a></div><div class="space-y-3">${pendingCerts.slice(0, 3).map(certCard).join('')}</div></div>` : ''}`
      : `<div class="${card} px-5 py-6 text-center"><p class="font-semibold text-emerald-300">Todo al día</p><p class="mt-1 text-sm text-white/60">No tienes postulaciones ni certificados pendientes.</p></div>`;
    const courseCards = S.catalog.map((c) => {
      const enrolled = A.enrollments.filter((e) => (e.courses || []).includes(c.id));
      const ap = enrolled.length ? Math.round(enrolled.reduce((n, e) => n + progOf(e.email, c.id), 0) / enrolled.length) : null;
      const pc = A.certs.filter((x) => x.courseId === c.id && x.status !== 'issued').length;
      return `<a href="#/admin/c/${esc(c.id)}/alumnos" class="${card} au-lift group flex flex-col overflow-hidden">
        <img src="${esc(c.cover)}" alt="" class="aspect-[2/1] w-full object-cover">
        <div class="flex flex-1 flex-col p-4"><p class="font-display text-base font-bold leading-snug">${esc(c.title)}${c.status === 'in_development' ? ' <span class="ml-1 rounded bg-amber-400/90 px-1.5 py-0.5 align-middle text-[10px] font-semibold text-slate-900">En desarrollo</span>' : ''}</p>
          <dl class="mt-3 grid grid-cols-4 gap-2 text-center">
            <div><dt class="text-[10px] uppercase tracking-wider text-white/40">Alumnos</dt><dd class="text-sm font-semibold">${enrolled.length}</dd></div>
            <div><dt class="text-[10px] uppercase tracking-wider text-white/40">Avance</dt><dd class="text-sm font-semibold">${ap === null ? '—' : ap + '%'}</dd></div>
            <div><dt class="text-[10px] uppercase tracking-wider text-white/40">Con video</dt><dd class="text-sm font-semibold">${coverage(c)}/${sessCount(c)}</dd></div>
            <div><dt class="text-[10px] uppercase tracking-wider text-white/40">Eval.</dt><dd class="text-sm font-semibold">${quizCount(c)}</dd></div></dl>
          <p class="mt-3 flex items-center justify-between text-sm font-semibold text-emerald-300">Administrar este curso <span aria-hidden="true">→</span></p>
          ${pc ? `<p class="mt-1 text-xs text-amber-300">${pc} certificado${pc === 1 ? '' : 's'} por aprobar</p>` : ''}</div></a>`;
    }).join('');
    body = `<div class="mb-8 grid grid-cols-2 gap-3 lg:grid-cols-4">
        ${stat('Alumnos activos', activeN, `de ${A.enrollments.length} registrados`)}
        ${stat('Postulaciones', pendingApps.length, pendingApps.length === 1 ? 'pendiente' : 'pendientes', pendingApps.length > 0)}
        ${stat('Certificados', pendingCerts.length, pendingCerts.length === 1 ? 'por aprobar' : 'por aprobar', pendingCerts.length > 0)}
        ${stat('Avance promedio', avgProg === null ? '—' : avgProg + '%', 'de los alumnos inscritos')}
      </div>
      <section class="mb-8 space-y-5"><h2 class="text-sm font-semibold uppercase tracking-wider text-white/50">Requiere tu atención</h2>${attention}</section>
      <section><h2 class="mb-3 text-sm font-semibold uppercase tracking-wider text-white/50">Cursos · elige uno para administrarlo</h2>
        <div class="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">${courseCards}</div></section>`;
  }

  /* ---- POSTULACIONES ---- */
  if (tab === 'postulaciones') {
    body = `<p class="mb-4 text-sm text-white/60">Llegan desde el formulario de la vitrina. Al aprobar, el postulante queda inscrito con su cuenta de Google y recibe un correo.</p>
      <div class="space-y-3">${pendingApps.map(appCard).join('') || `<div class="${card} px-5 py-8 text-center text-sm text-white/55">Sin postulaciones pendientes.</div>`}</div>
      ${doneApps.length ? `<details class="mt-6"><summary class="cursor-pointer text-sm text-white/60 hover:text-white">Historial (${doneApps.length})</summary><div class="mt-3 space-y-3">${doneApps.map(appCard).join('')}</div></details>` : ''}`;
  }

  /* ---- ALUMNOS ---- */
  if (tab === 'alumnos') {
    const openRel = A.openRel || (A.openRel = new Set());
    const lbl = (x, mi, j) => { const m = String(x.title).match(/(\d+(?:\.\d+)+)/); return m ? m[1] : `${mi + 1}.${j + 1}`; };
    // Ajustes de evaluación solo para este alumno (vacío = los del curso).
    const qov = (e, c) => {
      const mods = c.modules.filter((m) => hasQuiz(c.id, m.id));
      if (!mods.length) return '';
      const rows = mods.map((m) => {
        const ov = e.quizOverrides?.[c.id]?.[m.id] || {}, base = S.priv[c.id]?.quizMeta?.[m.id] || {};
        const f = (k, type, ph) => `<input type="${type}" data-act="qov" data-email="${esc(e.email)}" data-cid="${esc(c.id)}" data-mid="${esc(m.id)}" data-k="${k}" value="${esc(ov[k] ?? '')}" placeholder="${esc(ph)}" aria-label="${esc(k)} de ${esc(m.title)}" class="${input} !py-1 !text-xs">`;
        return `<div class="grid items-center gap-2 sm:grid-cols-[1fr_6rem_6rem_9rem]"><span class="truncate text-[11px] text-white/45">${esc(m.title)}</span>${f('attempts', 'number', `Intentos (${base.attempts || '∞'})`)}${f('time', 'number', `Min (${base.time || '∞'})`)}${f('due', 'date', base.due || '')}</div>`;
      }).join('');
      return `<div class="mt-3 border-t border-white/10 pt-3"><p class="text-xs text-white/50">Evaluaciones de este alumno: intentos, minutos y plazo. Vacío = valores del curso.</p><div class="mt-2 space-y-1.5">${rows}</div></div>`;
    };
    const relPanel = (e) => {
      const cs = [curso];
      if (!cs.length) return '';
      const tot = (c) => sessionsOf(c).length + c.modules.filter((m) => hasQuiz(c.id, m.id)).length;
      const sum = cs.map((c) => (e.releaseAll?.includes(c.id) ? 'todo' : `${relIds(c, e)}/${tot(c)}`)).join(' · ');
      const secs = cs.map((c) => {
        const all = !!e.releaseAll?.includes(c.id);
        const mods = c.modules.map((m, mi) => {
          const chips = m.sessions.map((x, j) => `<label class="cursor-pointer" title="${esc(x.title)}"><input type="checkbox" class="peer sr-only" data-act="rel-toggle" data-email="${esc(e.email)}" data-cid="${esc(c.id)}" data-id="${esc(x.id)}" ${all || isRel(e, c.id, x.id) ? 'checked' : ''} ${x.status === 'soon' || all ? 'disabled' : ''}>
            <span class="inline-flex min-w-[2.25rem] justify-center rounded-md border border-white/10 px-1.5 py-1 text-[11px] text-white/40 transition peer-checked:border-emerald-400/40 peer-checked:bg-emerald-400/10 peer-checked:text-emerald-200 peer-disabled:opacity-40 peer-focus-visible:ring-2 peer-focus-visible:ring-cyan-400/60">${esc(lbl(x, mi, j))}</span></label>`).join('');
          const q = hasQuiz(c.id, m.id) ? `<label class="cursor-pointer" title="Evaluación del módulo: se habilita sola al liberar todas sus sesiones; también puedes liberarla o bloquearla a mano"><input type="checkbox" class="peer sr-only" data-act="rel-toggle" data-email="${esc(e.email)}" data-cid="${esc(c.id)}" data-id="q-${esc(m.id)}" ${all || isRel(e, c.id, 'q-' + m.id) ? 'checked' : ''} ${all ? 'disabled' : ''}>
            <span class="inline-flex justify-center rounded-md border border-white/10 px-1.5 py-1 text-[11px] text-white/40 transition peer-checked:border-cyan-400/40 peer-checked:bg-cyan-400/10 peer-checked:text-cyan-200 peer-disabled:opacity-40 peer-focus-visible:ring-2 peer-focus-visible:ring-cyan-400/60">Eval.</span></label>` : '';
          return `<div class="flex flex-wrap items-center gap-1.5"><span class="w-full truncate text-[11px] text-white/45 sm:w-60 sm:shrink-0">${esc(m.title)}</span>${chips}${q}</div>`;
        }).join('');
        return `<div class="mt-3 rounded-xl border border-white/10 p-3"><div class="flex flex-wrap items-center justify-between gap-2">
          <p class="text-sm font-semibold">${esc(c.title)} <span class="ml-2 text-xs font-normal text-white/50">${all ? 'Acceso completo' : `${relIds(c, e)} de ${tot(c)} liberadas`}</span></p>
          <div class="flex flex-wrap gap-2 text-xs"><button data-act="rel-all" data-email="${esc(e.email)}" data-cid="${esc(c.id)}" data-on="${all ? 0 : 1}" class="${ghost} !px-2.5 !py-1">${all ? 'Quitar acceso completo' : 'Acceso completo'}</button>
          <button data-act="rel-none" data-email="${esc(e.email)}" data-cid="${esc(c.id)}" class="${ghost} !px-2.5 !py-1">Bloquear todo</button></div></div>
          <div class="mt-3 space-y-2">${mods}</div>${qov(e, c)}</div>`;
      }).join('');
      return `<details data-rel="${esc(e.email)}" ${openRel.has(e.email) ? 'open' : ''} class="mt-3 rounded-xl border border-white/10 bg-white/[.03]">
        <summary class="flex cursor-pointer list-none items-center justify-between px-3.5 py-2.5 text-sm"><span class="font-medium">Contenido liberado</span><span class="text-xs text-white/50">${esc(sum)}</span></summary>
        <div class="px-3.5 pb-3.5">${secs}</div></details>`;
    };
    const groupOpts = [...new Set(scoped.flatMap((e) => e.groups || []))].sort();
    const checks = `<label class="inline-flex items-center gap-1.5 text-sm text-white/70"><input type="checkbox" name="new-course" value="${esc(curso.id)}" checked disabled> Se inscribe en ${esc(curso.title)}</label>`;
    const rows = scoped.map((e) => {
      const chips = [curso].map((c) => `<label class="cursor-pointer"><input type="checkbox" class="peer sr-only" data-act="enr-course" data-email="${esc(e.email)}" data-cid="${esc(c.id)}" ${(e.courses || []).includes(c.id) ? 'checked' : ''}>
        <span class="inline-flex items-center rounded-lg border border-white/10 px-2.5 py-1 text-xs text-white/40 transition peer-checked:border-emerald-400/40 peer-checked:bg-emerald-400/10 peer-checked:text-emerald-200 peer-focus-visible:ring-2 peer-focus-visible:ring-cyan-400/60">${esc(c.title)}</span></label>`).join('');
      const bars = [cid].map((cid) => { const c = S.catalog.find((x) => x.id === cid); if (!c) return ''; const n = progOf(e.email, cid);
        return `<div class="min-w-[9rem] flex-1"><div class="mb-1 flex justify-between text-[11px] text-white/45"><span class="truncate pr-2">${esc(c.title)}</span><span>${n}%</span></div>${bar(n)}</div>`; }).join('');
      return `<div data-row data-search="${esc(((e.name || '') + ' ' + e.email).toLowerCase())}" data-courses=",${esc((e.courses || []).join(','))}," data-groups=",${esc((e.groups || []).join(','))}," class="${card} p-4">
        <div class="flex flex-wrap items-start justify-between gap-3">
          <div class="min-w-0"><p class="text-sm font-medium">${esc(e.name || '—')}</p><p class="text-xs text-white/50">${esc(e.email)}</p></div>
          <div class="flex items-center gap-4 text-xs">
            <label class="inline-flex cursor-pointer items-center gap-2 text-white/70"><input type="checkbox" data-act="enr-active" data-email="${esc(e.email)}" ${e.active !== false ? 'checked' : ''}> Activo</label>
            <button data-act="enr-delete" data-email="${esc(e.email)}" class="text-red-300 hover:text-red-200">Eliminar</button></div></div>
        <div class="mt-3 flex flex-wrap gap-2">${chips}</div>
        ${bars ? `<div class="mt-3 flex flex-wrap gap-x-5 gap-y-2">${bars}</div>` : ''}
        <div class="mt-3 flex flex-wrap items-center gap-2 text-xs text-white/50"><label for="g-${esc(e.email)}">Grupos</label>
          <input id="g-${esc(e.email)}" data-act="enr-groups" data-email="${esc(e.email)}" value="${esc((e.groups || []).join(', '))}" placeholder="p. ej. cohorte-1" style="width:14rem" class="${input} !py-1.5"></div>
        ${relPanel(e)}</div>`;
    }).join('');
    body = `<div class="mb-5 flex flex-wrap items-center gap-3">
        <input id="al-q" type="search" placeholder="Buscar por nombre o correo…" class="${input} sm:w-72" aria-label="Buscar alumno">
        <input type="hidden" id="al-course" value="${esc(cid)}">
        <select id="al-group" class="rounded-lg border border-white/10 bg-base px-3 py-2 text-sm text-white/90" aria-label="Filtrar por grupo"><option value="">Todos los grupos</option>${groupOpts.map((g) => `<option value="${esc(g)}">${esc(g)}</option>`).join('')}</select>
        <span id="al-count" class="text-sm text-white/50">${scoped.length} alumno${scoped.length === 1 ? '' : 's'}</span>
        <div class="ml-auto flex gap-2"><button data-act="export-csv" class="${ghost}">Exportar CSV</button></div></div>
      <details class="${card} mb-5"><summary class="flex cursor-pointer list-none items-center justify-between px-4 py-3 text-sm font-semibold"><span>Agregar alumno manualmente</span>${ICON.chev}</summary>
        <form data-act="enr-add" class="grid items-end gap-3 border-t border-white/10 p-4 md:grid-cols-[1fr_1fr_auto]">
          <div><label class="text-xs text-white/50">Cuenta de Google</label><input name="email" type="email" required placeholder="alumno@gmail.com" class="mt-1 ${input}"></div>
          <div><label class="text-xs text-white/50">Nombre</label><input name="name" type="text" placeholder="Nombre y apellido" class="mt-1 ${input}"></div>
          <button class="${btnPrimary}" style="${gradient}">Agregar</button>
          <div class="flex flex-wrap gap-x-5 gap-y-2 md:col-span-3">${checks}</div></form></details>
      <div class="space-y-3">${rows}</div>
      <p id="al-empty" class="${scoped.length ? 'hidden ' : ''}${card} px-5 py-8 text-center text-sm text-white/55">${scoped.length ? 'Ningún alumno coincide con la búsqueda.' : 'Aún no hay alumnos en este curso. Se agregan al aprobar una postulación o con «Agregar alumno manualmente».'}</p>`;
  }

  /* ---- LIBERAR (clase en vivo) ---- */
  if (tab === 'liberar') {
    const L = A.live || (A.live = { cid: '', group: '', item: '', off: new Set() });
    if (L.cid !== cid) { L.cid = cid; L.group = ''; L.item = ''; L.off = new Set(); }
    const c = curso;
    const items = relItems(c);
    if (!items.some((x) => x.id === L.item)) L.item = items[0]?.id || '';
    const inCourse = A.enrollments.filter((e) => e.active !== false && (e.courses || []).includes(c.id));
    const groups = [...new Set(inCourse.flatMap((e) => e.groups || []))].sort();
    if (L.group && !groups.includes(L.group)) L.group = '';
    const list = inCourse.filter((e) => !L.group || (e.groups || []).includes(L.group));
    const sel = 'rounded-lg border border-white/10 bg-base px-3 py-2 text-sm text-white/90';
    const itemOpts = c.modules.map((m) => `<optgroup label="${esc(m.title)}">${relItems(c).filter((x) => x.mtitle === m.title).map((x) => `<option value="${esc(x.id)}" ${x.id === L.item ? 'selected' : ''}>${esc(x.title)}</option>`).join('')}</optgroup>`).join('');
    const rows = list.map((e) => {
      const on = isRel(e, c.id, L.item);
      const tot = items.length + c.modules.filter((m) => hasQuiz(c.id, m.id)).length;
      const n = progOf(e.email, c.id);
      return `<tr class="border-t border-white/10"><td class="py-2.5 pr-3"><input type="checkbox" data-act="live-pick" data-email="${esc(e.email)}" ${L.off.has(e.email) ? '' : 'checked'} aria-label="Elegir a ${esc(e.name || e.email)}"></td>
        <td class="py-2.5 pr-4"><p class="text-sm font-medium">${esc(e.name || '—')}</p><p class="text-xs text-white/45">${esc(e.email)}${(e.groups || []).length ? ' · ' + esc(e.groups.join(', ')) : ''}</p></td>
        <td class="hidden py-2.5 pr-4 text-sm text-white/70 sm:table-cell">${n}%</td>
        <td class="py-2.5 pr-4 text-sm text-white/70">${e.releaseAll?.includes(c.id) ? 'todo' : `${relIds(c, e)} de ${tot}`}</td>
        <td class="py-2.5 text-sm">${on ? '<span class="rounded-md bg-emerald-500/15 px-2 py-0.5 text-xs font-semibold text-emerald-300">Liberada</span>' : '<span class="rounded-md bg-white/5 px-2 py-0.5 text-xs text-white/50">Bloqueada</span>'}</td></tr>`;
    }).join('');
    body = `<p class="mb-4 text-sm text-white/60">Elige el curso y la sesión, marca a los alumnos presentes y libera. Aparece en su pantalla al instante, sin que recarguen. Las evaluaciones se habilitan solas al liberar todo su módulo, y también puedes liberarlas aparte eligiéndolas en la lista.</p>
      <div class="mb-5 flex flex-wrap items-center gap-3">
        <select data-act="live-group" class="${sel}" aria-label="Grupo"><option value="">Todos los grupos</option>${groups.map((g) => `<option value="${esc(g)}" ${g === L.group ? 'selected' : ''}>${esc(g)}</option>`).join('')}</select>
        <select data-act="live-item" class="${sel} min-w-0 flex-1 sm:max-w-xl" aria-label="Sesión">${itemOpts}</select></div>
      <div class="mb-4 flex flex-wrap gap-2">
        <button data-act="live-apply" data-mode="only" class="${btnPrimary}" style="${gradient}">Liberar esta sesión</button>
        <button data-act="live-apply" data-mode="upto" class="${ghost}">Liberar hasta esta (incluida)</button>
        <button data-act="live-apply" data-mode="block" class="${ghost}">Bloquear esta sesión</button>
        <button data-act="live-apply" data-mode="all" class="${ghost}">Acceso completo</button></div>
      ${L.item.startsWith('q-') ? (() => { const base = S.priv[c.id]?.quizMeta?.[L.item.slice(2)] || {}, fld = (k, type, lab, ph) => `<label class="text-xs text-white/50">${lab}<input type="${type}" data-lq="${k}" placeholder="${esc(ph)}" class="mt-1 ${sel} w-full !py-1.5"></label>`;
        return `<div class="${card} mb-4 p-4"><p class="text-sm font-medium">Intentos, tiempo y plazo de esta evaluación para los alumnos marcados</p>
          <p class="mt-0.5 text-xs text-white/50">Todo es opcional: un campo vacío deja el valor general del curso (intentos ${base.attempts || '∞'}, minutos ${base.time || '∞'}, plazo ${base.due || 'sin plazo'}). Elige un grupo arriba para aplicarlo a todo el grupo.</p>
          <div class="mt-3 grid items-end gap-3 sm:grid-cols-[6rem_6rem_10rem_auto_auto]">${fld('attempts', 'number', 'Intentos', '—')}${fld('time', 'number', 'Minutos', '—')}${fld('due', 'date', 'Plazo (último día)', '')}
            <button data-act="live-qset" data-mode="set" class="${btnPrimary}" style="${gradient}">Aplicar</button><button data-act="live-qset" data-mode="clear" class="${ghost}">Quitar ajustes</button></div></div>`; })() : ''}
      ${list.length ? `<div class="${card} overflow-x-auto p-4"><table class="w-full text-left"><thead><tr class="text-[11px] uppercase tracking-wider text-white/40">
        <th class="pb-2 pr-3"><input type="checkbox" data-act="live-all" ${list.every((e) => !L.off.has(e.email)) ? 'checked' : ''} aria-label="Elegir a todos"></th><th class="pb-2 pr-4">Alumno</th><th class="hidden pb-2 pr-4 sm:table-cell">Avance</th><th class="pb-2 pr-4">Liberado</th><th class="pb-2">Esta sesión</th></tr></thead><tbody>${rows}</tbody></table></div>`
        : `<div class="${card} px-5 py-8 text-center text-sm text-white/55">No hay alumnos activos inscritos en este curso${L.group ? ' y grupo' : ''}.</div>`}`;
  }

  /* ---- CERTIFICADOS ---- */
  if (tab === 'certificados') {
    body = `<p class="mb-4 text-sm text-white/60">Los alumnos de este curso lo solicitan al completarlo. Antes de aprobar, revisa su progreso: es un dato que registra el propio alumno.</p>
      <h2 class="mb-3 text-sm font-semibold uppercase tracking-wider text-white/50">Por aprobar${badge(cPending.length, true)}</h2>
      <div class="space-y-3">${cPending.map(certCard).join('') || `<div class="${card} px-5 py-6 text-center text-sm text-white/55">Sin solicitudes pendientes.</div>`}</div>
      <h2 class="mb-3 mt-8 text-sm font-semibold uppercase tracking-wider text-white/50">Emitidos${badge(cIssued.length, false)}</h2>
      <div class="space-y-3">${cIssued.map(certCard).join('') || `<div class="${card} px-5 py-6 text-center text-sm text-white/55">Aún no has emitido certificados de este curso.</div>`}</div>`;
  }

  /* ---- CONTENIDO ---- */
  if (tab === 'contenido') {
    const course = curso;
    const pv = S.priv[course.id] || {};
    const ovs = pv.sessions || {};
    const mods = course.modules.map((m, mi) => {
      const covM = m.sessions.filter((x) => hasContent(course.id, x.id)).length;
      const hasQ = (pv.quizzes?.[m.id]?.questions || []).length > 0;
      const sess = m.sessions.map((x) => {
        const o = ovs[x.id] || {};
        const nRes = (o.resources || []).length;
        const has = !!(o.video || nRes);
        const resText = (o.resources || []).map((r) => `${r.label} | ${r.url}`).join('\n');
        const state = has ? [o.video ? 'Video' : '', nRes ? `${nRes} material${nRes === 1 ? '' : 'es'}` : ''].filter(Boolean).join(' · ') : 'Sin contenido';
        return `<div class="rounded-xl border border-white/10 bg-white/[0.03] p-3" data-sform="${esc(x.id)}">
          <div class="flex items-center justify-between gap-2"><p class="text-sm font-medium">${esc(x.title)} <span class="text-xs text-white/35">(${esc(x.id)})</span></p><span class="shrink-0 text-[11px] ${has ? 'text-emerald-300' : 'text-white/35'}">${esc(state)}</span></div>
          <div class="mt-3 grid gap-3 md:grid-cols-2">
            <div><label class="text-xs text-white/50">Video (URL de Drive o YouTube) — opcional</label><input type="text" data-f="video" value="${esc(o.video || '')}" placeholder="https://drive.google.com/file/d/…/view" class="mt-1 ${input}"></div>
            <div><label class="text-xs text-white/50">Materiales — Etiqueta | https://enlace (uno por línea)</label><textarea data-f="res" rows="2" placeholder="Guía (PDF) | https://drive.google.com/…" class="mt-1 ${input}">${esc(resText)}</textarea></div></div></div>`;
      }).join('');
      return `<details class="overflow-hidden rounded-xl border border-white/10 bg-white/5" ${mi === 0 ? 'open' : ''}>
        <summary class="flex cursor-pointer list-none items-center gap-3 px-4 py-3 hover:bg-white/5">
          <span class="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-white/10 text-xs font-bold text-white/70">${mi + (course.moduleStart ?? 1)}</span>
          <span class="min-w-0 flex-1"><span class="block text-sm font-semibold">${esc(m.title)}</span>
          <span class="block text-xs text-white/45">${covM} de ${m.sessions.length} sesiones con contenido · ${hasQ ? 'con evaluación' : 'sin evaluación'}</span></span>${ICON.chev}</summary>
        <div class="space-y-3 border-t border-white/10 p-4">${sess}
          <div class="rounded-xl border border-white/10 bg-white/[0.03] p-3"><p class="text-sm font-medium">Evaluación del módulo <span class="text-xs text-white/35">(${esc(m.id)})</span></p>
            <textarea data-qform="${esc(m.id)}" rows="6" placeholder="? Pregunta&#10;- Opción incorrecta&#10;+ Opción correcta&#10;= Explicación (opcional)&#10;&#10;? Otra pregunta…" class="mt-2 ${input} font-mono">${esc(quizToText(pv.quizzes?.[m.id]?.questions))}</textarea>
            <div class="mt-3 grid gap-3 sm:grid-cols-3" data-qset="${esc(m.id)}">
              <label class="text-xs text-white/50">Tiempo (minutos, 0 = sin límite)<input type="number" min="0" data-k="time" value="${esc(pv.quizMeta?.[m.id]?.time ?? 0)}" class="mt-1 ${input}"></label>
              <label class="text-xs text-white/50">Intentos (0 = ilimitados)<input type="number" min="0" data-k="attempts" value="${esc(pv.quizMeta?.[m.id]?.attempts ?? 0)}" class="mt-1 ${input}"></label>
              <label class="text-xs text-white/50">Plazo (último día)<input type="date" data-k="due" value="${esc(pv.quizMeta?.[m.id]?.due || '')}" class="mt-1 ${input}"></label></div></div></div></details>`;
    }).join('');
    body = `<div class="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div><p class="text-sm text-white/60">La estructura (módulos y sesiones) sale de la vitrina. Aquí agregas el video, los materiales y las evaluaciones.</p></div>
</div>
      <details class="${card} mb-5"><summary class="flex cursor-pointer list-none items-center justify-between px-4 py-3 text-sm"><span>Formato de las evaluaciones</span>${ICON.chev}</summary>
        <div class="border-t border-white/10 px-4 py-3 text-xs leading-relaxed text-white/60"><code>?</code> pregunta · <code>-</code> opción incorrecta · <code>+</code> opción correcta (una sola) · <code>=</code> explicación opcional. Deja una línea en blanco entre preguntas. Un módulo sin texto no tiene evaluación. Las respuestas correctas no llegan al navegador del alumno: las corrige el servidor.</div></details>
      <div class="${card} mb-5 flex flex-wrap items-center justify-between gap-3 px-4 py-3"><div><p class="text-sm font-medium">Cargar evaluaciones desde un archivo</p><p class="text-xs text-white/50">Archivo .json con las evaluaciones de los módulos. Llena los formularios de abajo para que los revises; no se publica nada hasta que pulses Guardar contenido.</p></div>
        <label class="${btnPrimary} cursor-pointer px-4 py-2 text-sm" style="${gradient}">Elegir archivo<input type="file" accept=".json,application/json" data-act="quiz-import" class="sr-only"></label></div>
      <div class="space-y-3">${mods}</div>
      <div class="sticky bottom-3 z-10 mt-6"><div class="flex flex-wrap items-center gap-3 rounded-2xl border border-white/10 px-4 py-3 shadow-soft backdrop-blur" style="background:rgba(255,255,255,.94);">
        <label class="text-sm text-white/70">Puntaje mínimo para aprobar (%) <input data-f="pass" type="number" min="1" max="100" value="${esc(pv.pass || PASS_DEFAULT)}" class="ml-2 w-20 rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-sm"></label>
        <button data-act="save-content" class="${btnPrimary}" style="${gradient}">Guardar contenido</button><span id="admin-status" class="text-sm text-white/60"></span></div></div>`;
  }

  return `${topbar('admin')}
  ${cid ? `<nav class="mb-1 text-sm" aria-label="Ruta"><a href="#/admin" class="text-emerald-300 hover:text-emerald-200">← Todos los cursos</a></nav>
  <h1 class="mb-5 flex flex-wrap items-center gap-3 font-display text-2xl font-bold">${esc(curso.title)}<span class="rounded-full border border-white/15 px-2.5 py-0.5 text-xs font-medium text-white/60">Administración del curso</span></h1>`
    : `<h1 class="mb-5 font-display text-2xl font-bold">Administración</h1>`}
  ${flash}${nav}${body}`;
}

/* ---------- render y rutas ---------- */
function parseRoute() {
  const p = location.hash.replace(/^#\/?/, '').split('/');
  if (p[0] === 'c' && p[1]) return { v: 'course', cid: p[1], sid: p[2] };
  if (p[0] === 'admin') return p[1] === 'c' && p[2] ? { v: 'admin', cid: p[2], tab: p[3] || '' } : { v: 'admin', tab: p[1] || '' };
  if (p[0] === 'certs') return { v: 'certs' };
  return { v: 'home' };
}

async function render() {
  try {
    paintHeader();
    const rr = parseRoute();
    const appMode = !!S.user && rr.v === 'course' && !examFocus();
    document.body.classList.toggle('aula-app', appMode);
    root.className = appMode ? 'au-rootapp' : 'max-w-7xl mx-auto px-4 sm:px-6 py-8 min-h-[60vh]';
    const prevScroll = S.lastKey === location.hash ? (document.querySelector('.au-pane-r')?.scrollTop || 0) : 0;
    if (!S.user) { root.innerHTML = loginView(); return; }
    const r = parseRoute();
    const noAccess = !S.isAdmin && (!S.enr || S.enr.active === false || !(S.enr.courses || []).length);
    if (noAccess) { root.innerHTML = noAccessView(); return; }
    if (r.v === 'certs') {
      if (S.isAdmin) { location.hash = '#/admin'; return; }
      root.innerHTML = certsView();
    } else if (r.v === 'admin') {
      if (!S.isAdmin) { location.hash = '#/'; return; }
      if (!S.admin) { root.innerHTML = `${topbar('admin')}<p class="text-white/60 text-sm">Cargando…</p>`; await loadAdmin(); }
      for (const c of S.catalog) if (!(c.id in S.priv) || S.priv[c.id]._light) S.priv[c.id] = (await S.api.getPrivate(c.id, true)) || {};
      root.innerHTML = adminView();
    } else if (r.v === 'course') {
      if (!(r.cid in S.priv) || S.priv[r.cid]._light) S.priv[r.cid] = (await S.api.getPrivate(r.cid, S.isAdmin)) || {};
      { const cc = S.catalog.find((x) => x.id === r.cid); if (cc && myCourses().includes(cc)) await ensureItem(r.cid, curOf(cc, r.sid)); }
      { // evaluación: información previa o pantalla completa
        const cc = S.catalog.find((x) => x.id === r.cid), it = cc && myCourses().includes(cc) ? curOf(cc, r.sid) : null;
        if (it?.type === 'quiz' && !it.locked && !examHere(r.cid, it.id)) { examLoadInfo(r.cid, it); }
        if (it && examFocus() && examHere(r.cid, it.id)) { root.innerHTML = examFocusView(); examTickStart(); return; }
        if (!(it?.type === 'quiz') && S.exam) { examStop(); S.exam = null; }
      }
      const keepNb = (S.sess && S.nbHost?.isConnected && S.nbKey === `${r.cid}|${curOf(S.catalog.find((x) => x.id === r.cid), r.sid)?.id}`) ? S.nbHost : null;
      root.innerHTML = courseView(r.cid, r.sid);
      if (keepNb && document.getElementById('vbody')) {
        document.getElementById('vbody').replaceWith(keepNb);
        document.querySelectorAll('[data-act=vtab]').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.tab === (S.vtab || 'clase'))));
        document.getElementById('vnote')?.classList.add('hidden');
      } else initViewer();
      initYouTube();
      { const sd = document.getElementById('side-d'), cu = sd?.querySelector('.is-cur'); if (sd && cu) sd.scrollTop = Math.max(0, cu.offsetTop - sd.clientHeight / 3); }
      const sec = root.querySelector('[data-session]');
      if (sec) {
        const p = S.prog[r.cid] || (S.prog[r.cid] = {});
        if (p.last !== sec.dataset.session) { p.last = sec.dataset.session; S.api.saveProgress(S.user.email, r.cid, { last: p.last }).catch(() => {}); }
      }
    } else {
      root.innerHTML = homeView();
    }
    const pr = document.querySelector('.au-pane-r');
    if (pr) { pr.scrollTop = prevScroll; if (S.lastKey !== location.hash) window.scrollTo({ top: 0 }); } else window.scrollTo({ top: 0 });
    S.lastKey = location.hash;
  } catch (e) {
    console.error(e);
    root.innerHTML = `${S.user ? topbar('') : ''}<div class="${card} p-6 max-w-xl"><h1 class="font-semibold">No se pudo cargar</h1><p class="mt-2 text-sm text-white/70">${esc(e.message || e)}</p></div>`;
  }
}

/* ---------- eventos ---------- */
const saveNote = debounce(async (cid, sid, text) => {
  const st = document.getElementById('note-status');
  try {
    const p = S.prog[cid] || (S.prog[cid] = {});
    (p.notes ||= {})[sid] = text;
    await S.api.saveProgress(S.user.email, cid, { notes: { [sid]: text } });
    if (st) st.textContent = 'Guardado';
  } catch (e) { if (st) st.textContent = 'No se pudo guardar'; }
}, 800);

root.addEventListener('toggle', (e) => {
  const d = e.target; if (!d?.dataset?.rel || !S.admin) return;
  const set = S.admin.openRel || (S.admin.openRel = new Set());
  d.open ? set.add(d.dataset.rel) : set.delete(d.dataset.rel);
}, true);

root.addEventListener('input', (e) => {
  if (e.target.id === 'al-q') { filterStudents(); return; }
  if (e.target.id === 'note') {
    const sec = root.querySelector('[data-session]');
    const st = document.getElementById('note-status'); if (st) st.textContent = 'Guardando…';
    saveNote(sec.dataset.course, sec.dataset.session, e.target.value);
  }
});

root.addEventListener('change', async (e) => {
  const t = e.target, act = t.dataset.act;
  if (t.id === 'al-course' || t.id === 'al-group') { filterStudents(); return; }
  try {
    if (act === 'admin-course') {
      S.admin.courseId = t.value;
      if (!(t.value in S.priv) || S.priv[t.value]._light) S.priv[t.value] = (await S.api.getPrivate(t.value, true)) || {};
      root.innerHTML = adminView();
    }
    if (act === 'quiz-import') {
      const f = t.files && t.files[0]; if (!f) return;
      const data = JSON.parse(await f.text()); let n = 0, q = 0;
      for (const [mid, v] of Object.entries(data)) {
        const ta = root.querySelector(`[data-qform="${mid}"]`); if (!ta) continue;
        const text = typeof v === 'string' ? v : v.text; ta.value = text; n += 1; q += parseQuiz(text).length;
        for (const k of ['time', 'attempts', 'due']) { const el = root.querySelector(`[data-qset="${mid}"] [data-k="${k}"]`); if (el && v && v[k] !== undefined) el.value = v[k]; }
        ta.closest('details')?.setAttribute('open', '');
      }
      t.value = ''; const st = document.getElementById('admin-status'); if (st) st.textContent = `Cargadas ${q} preguntas en ${n} módulos. Revisa y pulsa Guardar contenido.`;
    }
    if (act === 'enr-course') {
      const en = S.admin.enrollments.find((x) => x.email === t.dataset.email);
      const set = new Set(en.courses || []); t.checked ? set.add(t.dataset.cid) : set.delete(t.dataset.cid);
      en.courses = [...set]; await S.api.saveEnrollment(en.email, { courses: en.courses });
      const row = t.closest('[data-row]'); if (row) row.dataset.courses = ',' + en.courses.join(',') + ',';
    }
    if (act === 'enr-active') {
      const en = S.admin.enrollments.find((x) => x.email === t.dataset.email);
      en.active = t.checked; await S.api.saveEnrollment(en.email, { active: en.active });
    }
    if (act === 'enr-groups') {
      const en = S.admin.enrollments.find((x) => x.email === t.dataset.email);
      en.groups = [...new Set(t.value.split(',').map((g) => g.trim().toLowerCase().replace(/\s+/g, '-')).filter(Boolean))];
      await S.api.saveEnrollment(en.email, { groups: en.groups }); t.value = en.groups.join(', ');
    }
    if (act === 'qov') {
      const en = S.admin.enrollments.find((x) => x.email === t.dataset.email), cid = t.dataset.cid, mid = t.dataset.mid;
      const row = t.closest('div'), val = (k) => { const v = row.querySelector(`[data-k=${k}]`).value; return v === '' ? null : (k === 'due' ? v : Number(v)); };
      const o = { attempts: val('attempts'), time: val('time'), due: val('due') };
      await S.api.saveEnrollment(en.email, { quizOverrides: { [cid]: { [mid]: o } } });
      ((en.quizOverrides ||= {})[cid] ||= {})[mid] = o;
    }
    if (act === 'rel-toggle') {
      await applyRelease([t.dataset.email], t.dataset.cid, (ids) => { t.checked ? ids.add(t.dataset.id) : ids.delete(t.dataset.id); });
      rerenderAdmin();
    }
    if (act === 'live-course') { const L = S.admin.live; L.cid = t.value; L.group = ''; L.item = ''; L.off = new Set(); rerenderAdmin(); }
    if (act === 'live-group') { const L = S.admin.live; L.group = t.value; L.off = new Set(); rerenderAdmin(); }
    if (act === 'live-item') { S.admin.live.item = t.value; rerenderAdmin(); }
    if (act === 'live-pick') { const L = S.admin.live; t.checked ? L.off.delete(t.dataset.email) : L.off.add(t.dataset.email); }
    if (act === 'live-all') {
      const L = S.admin.live; L.off = new Set();
      root.querySelectorAll('[data-act=live-pick]').forEach((i) => { i.checked = t.checked; if (!t.checked) L.off.add(i.dataset.email); });
    }
  } catch (err) { alert('Error: ' + (err.message || err)); }
});

root.addEventListener('submit', async (e) => {
  if (e.target.dataset.act !== 'enr-add') return;
  e.preventDefault();
  const f = e.target;
  const email = norm(f.email.value);
  const prev = S.admin?.enrollments.find((x) => x.email === email);
  const courses = [...new Set([...(prev?.courses || []), S.admin.courseId])];
  try {
    await S.api.saveEnrollment(email, { name: f.name.value.trim() || prev?.name || '', courses, active: true, ...(prev ? {} : { createdAt: new Date().toISOString() }) });
    S.admin = null; await render();
  } catch (err) { alert('Error: ' + (err.message || err)); }
});

document.addEventListener('click', (e) => { document.querySelectorAll('.au-menu[open]').forEach((d) => { if (!d.contains(e.target)) d.removeAttribute('open'); }); });
root.addEventListener('click', async (e) => {
  const b = e.target.closest('button[data-act]');
  if (!b) return;
  const act = b.dataset.act;
  try {
    if (act.startsWith('exam-')) { await examClick(act, b); return; }
    if (act === 'open-jupyter') {
      const v = document.getElementById('viewer'), cid = v.dataset.cid, sid = v.dataset.sid, folder = v.dataset.folder;
      const w = window.open('about:blank', '_blank');   // se abre ya, dentro del clic, para que no lo bloquee el navegador
      const old = b.innerHTML; b.disabled = true; b.innerHTML = 'Preparando Jupyter…';
      try {
        const [nbBytes, zip] = await Promise.all([fetchFile(cid, folder, 'notebook', sid), fetchFile(cid, folder, 'runtime', sid)]);
        const { unzipSync } = await import('../../vendor/nbvendor.mjs');
        const { seedJupyter, prepareNotebook, notebookUsesObspy } = await import('./jupyterseed.js');
        const nb = JSON.parse(new TextDecoder('utf-8').decode(nbBytes));
        if (notebookUsesObspy(nb)) { w?.close(); alert('Esta cápsula usa ObsPy, que todavía no funciona en el navegador. Descarga el notebook y el paquete del curso (menú Descargas) y ábrela en tu Jupyter.'); return; }
        const files = Object.entries(unzipSync(zip)).filter(([n]) => !n.endsWith('/') && n !== 'data/_manifest.json').map(([path, bytes]) => ({ path, bytes, overwrite: true }));
        const path = `${folder}/notebook.ipynb`;
        await seedJupyter({ files, notebook: { path, json: prepareNotebook(nb) } });
        const url = `${new URL('../jupyter/notebooks/index.html', location.href.replace(/[#?].*$/, '')).href}?path=${encodeURIComponent(path)}`;
        if (w) w.location.href = url; else location.href = url;
      } catch (err) { w?.close(); alert('No se pudo abrir Jupyter: ' + (err.message || err)); }
      finally { b.disabled = false; b.innerHTML = old; }
      return;
    }
    if (act === 'yt-restart') { S.yt?.player?.seekTo?.(0, true); const i = document.getElementById('yt-info'); if (i) i.className = 'hidden'; return; }
    if (act === 'notes-toggle') {
      const pn = document.getElementById('notes-panel'); pn.classList.toggle('hidden');
      const on = !pn.classList.contains('hidden'); localStorage.setItem('aula:notes', on ? '1' : '0');
      document.querySelector('.au-fab')?.setAttribute('aria-expanded', String(on)); if (on) document.getElementById('note')?.focus();
      return;
    }
    if (act === 'dl-data') {
      const u8 = S.sess?.dataFiles?.[b.dataset.name]; if (!u8) return;
      const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([u8])); a.download = b.dataset.name; document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 4000);
      return;
    }
    if (act === 'outline-toggle') { localStorage.setItem('aula:outline', localStorage.getItem('aula:outline') === '0' ? '1' : '0'); await render(); return; }
    if (act === 'cert-copy') {
      try { await navigator.clipboard.writeText(certUrl(b.dataset.code)); b.textContent = 'Enlace copiado'; setTimeout(() => { b.textContent = 'Copiar enlace'; }, 2000); }
      catch { prompt('Copia este enlace:', certUrl(b.dataset.code)); }
      return;
    }
    if (act === 'rel-all' || act === 'rel-none') {
      const cid = b.dataset.cid, c = S.catalog.find((x) => x.id === cid);
      if (act === 'rel-none' && !confirm('¿Bloquear todo el contenido de este curso para este alumno?')) return;
      await applyRelease([b.dataset.email], cid, (ids) => { if (act === 'rel-none') { ids.clear(); return { all: false }; } return { all: b.dataset.on === '1' }; });
      rerenderAdmin(); return;
    }
    if (act === 'live-qset') {
      const L = S.admin.live, mid = L.item.slice(2), emails = [...root.querySelectorAll('[data-act=live-pick]:checked')].map((i) => i.dataset.email);
      if (!emails.length) { alert('Marca al menos un alumno.'); return; }
      const g = (k) => root.querySelector(`[data-lq=${k}]`).value;
      const clear = b.dataset.mode === 'clear';
      const o = clear ? { attempts: null, time: null, due: null } : { attempts: g('attempts') === '' ? null : Number(g('attempts')), time: g('time') === '' ? null : Number(g('time')), due: g('due') || null };
      for (const email of emails) {
        const en = S.admin.enrollments.find((x) => x.email === email); if (!en) continue;
        await S.api.saveEnrollment(email, { quizOverrides: { [L.cid]: { [mid]: o } } });
        ((en.quizOverrides ||= {})[L.cid] ||= {})[mid] = o;
      }
      S.flash = clear ? `Se quitaron los ajustes de la evaluación a ${emails.length} alumno(s).` : `Ajustes de la evaluación aplicados a ${emails.length} alumno(s).`;
      rerenderAdmin();
    }
    if (act === 'live-apply') {
      const L = S.admin.live, c = S.catalog.find((x) => x.id === L.cid), items = relItems(c);
      const emails = [...root.querySelectorAll('[data-act=live-pick]:checked')].map((i) => i.dataset.email);
      if (!emails.length) { alert('Marca al menos un alumno.'); return; }
      const mode = b.dataset.mode, at = items.findIndex((x) => x.id === L.item);
      if (mode !== 'all' && at < 0) { alert('Elige una sesión.'); return; }
      if (mode === 'all' && !confirm(`¿Dar acceso completo a ${emails.length} alumno(s)?`)) return;
      const n = await applyRelease(emails, L.cid, (ids, en) => {
        if (mode === 'all') return { all: true };
        if (mode === 'only') ids.add(L.item);
        if (mode === 'upto') items.slice(0, at + 1).forEach((x) => ids.add(x.id));
        if (mode === 'block') {
          if (en.releaseAll?.includes(L.cid)) { items.forEach((x) => ids.add(x.id)); ids.delete(L.item); return { all: false }; }
          ids.delete(L.item);
        }
      });
      const what = { only: 'Se liberó', upto: 'Se liberó hasta', block: 'Se bloqueó', all: 'Acceso completo para' }[mode];
      S.flash = mode === 'all' ? `${what} ${n} alumno(s).` : `${what} «${items[at].title}» a ${n} alumno(s).`;
      rerenderAdmin(); return;
    }
    if (act === 'vtab') { showTab(b.dataset.tab); return; }
    if (act === 'vfull') { const t = document.getElementById('vbody'); if (document.fullscreenElement) document.exitFullscreen(); else t.requestFullscreen?.(); return; }
    if (act === 'vdl') {
      b.closest('.au-menu')?.removeAttribute('open');
      const v = document.getElementById('viewer'), old = b.innerHTML;
      b.disabled = true; b.textContent = 'Descargando…';
      try { await downloadKind(v.dataset.cid, v.dataset.folder, b.dataset.kind, v.dataset.sid); } catch (err) { alert(err.message || 'No se pudo descargar'); }
      b.disabled = false; b.innerHTML = old; return;
    }
    if (act === 'slide-prev' || act === 'slide-next') { if (S.pdf) { S.pdf.n += act === 'slide-next' ? 1 : -1; await drawSlide(); } return; }
    if (act === 'signin') { S.error = ''; await S.api.signIn(); }
    if (act === 'signout') { await S.api.signOut(); }
    if (act === 'toggle-done') {
      const sec = root.querySelector('[data-session]');
      const cid = sec.dataset.course, sid = sec.dataset.session;
      if (!isReleased(cid, sid)) return;
      const p = S.prog[cid] || (S.prog[cid] = {});
      const v = !p.done?.[sid];
      (p.done ||= {})[sid] = v;
      const patch = { done: { [sid]: v } };
      if (v) { const at = new Date().toISOString(); (p.doneAt ||= {})[sid] = at; patch.doneAt = { [sid]: at }; }
      else { if (p.doneAt) delete p.doneAt[sid]; patch.doneAt = { [sid]: null }; }
      await S.api.saveProgress(S.user.email, cid, patch);
      const note = document.getElementById('note')?.value;
      await render();
      if (note != null) { const n = document.getElementById('note'); if (n) n.value = note; }
    }
    if (act === 'cert-request') {
      const cid = b.dataset.cid; const c = S.catalog.find((x) => x.id === cid);
      if (!isComplete(c, S.prog[cid] || {}) || certFor(cid)) return;
      const data = { ownerEmail: S.user.email, name: S.user.name, courseId: cid, courseTitle: c.title, hours: c.hours, status: 'pending', requestedAt: new Date().toISOString() };
      const code = newCode();
      await S.api.requestCert(code, data);
      S.certs.push({ code, ...data }); await render();
    }
    if (act === 'export-csv') exportCsv(S.admin.courseId);
    if (act === 'enr-delete') {
      if (!confirm('¿Eliminar a ' + b.dataset.email + '? Perderá el acceso.')) return;
      await S.api.deleteEnrollment(b.dataset.email); S.admin = null; await render();
    }
    if (act === 'cert-issue') {
      const ct = S.admin.certs.find((x) => x.code === b.dataset.code);
      const name = prompt('Nombre que aparecerá en el certificado:', ct.name);
      if (!name || !name.trim()) return;
      const patch = { status: 'issued', name: name.trim(), issuedAt: new Date().toISOString() };
      await S.api.updateCert(ct.code, patch); Object.assign(ct, patch); root.innerHTML = adminView();
    }
    if (act === 'app-approve') {
      const ap = S.admin.apps.find((x) => x.code === b.dataset.code);
      const en = S.admin.enrollments.find((e) => e.email === ap.ownerEmail);
      const courses = [...new Set([...(en?.courses || []), ap.courseId])];
      await S.api.saveEnrollment(ap.ownerEmail, { name: en?.name || ap.name, courses, active: true, ...(en ? {} : { createdAt: new Date().toISOString() }) });
      await S.api.updateApp(ap.code, { status: 'approved', reviewedAt: new Date().toISOString() });
      const sent = await notify({ action: 'approved', to: ap.ownerEmail, name: ap.name, course: ap.courseTitle });
      S.flash = sent === null ? `${ap.name} quedó inscrito/a. Los correos automáticos no están activados.`
        : sent ? `${ap.name} quedó inscrito/a y se le envió el correo de aprobación.`
        : `${ap.name} quedó inscrito/a, pero no se pudo enviar el correo de aprobación. Avísale tú.`;
      S.admin = null; await refreshPending(); await render();
    }
    if (act === 'app-reject') {
      await S.api.updateApp(b.dataset.code, { status: 'rejected', reviewedAt: new Date().toISOString() });
      S.admin = null; await refreshPending(); await render();
    }
    if (act === 'app-delete') {
      if (!confirm('¿Eliminar esta postulación?')) return;
      await S.api.deleteApp(b.dataset.code); S.admin = null; await refreshPending(); await render();
    }
    if (act === 'cert-delete') {
      if (!confirm('¿Eliminar este certificado? Dejará de ser verificable.')) return;
      await S.api.deleteCert(b.dataset.code); S.admin.certs = S.admin.certs.filter((x) => x.code !== b.dataset.code); root.innerHTML = adminView();
    }
    if (act === 'save-content') {
      const cid = S.admin.courseId;
      const sessions = {};
      root.querySelectorAll('[data-sform]').forEach((el) => {
        const video = el.querySelector('[data-f=video]').value.trim();
        const resources = el.querySelector('[data-f=res]').value.split('\n').map((l) => l.trim()).filter(Boolean).map((l) => {
          const i = l.indexOf('|');
          return { label: i > -1 ? l.slice(0, i).trim() : 'Material', url: (i > -1 ? l.slice(i + 1) : l).trim() };
        }).filter((r) => /^https:\/\//i.test(r.url));
        if (video || resources.length) sessions[el.dataset.sform] = { ...(video ? { video } : {}), ...(resources.length ? { resources } : {}) };
      });
      const quizzes = {};
      for (const el of root.querySelectorAll('[data-qform]')) {
        let questions;
        try { questions = parseQuiz(el.value); } catch (err) { alert(`${el.dataset.qform.replace('m', 'Módulo ')}: ${err.message}`); return; }
        if (questions.length) quizzes[el.dataset.qform] = { questions };
      }
      const pass = Math.min(100, Math.max(1, Number(root.querySelector('[data-f=pass]').value) || PASS_DEFAULT));
      const course = S.catalog.find((x) => x.id === cid);
      const quizMeta = Object.fromEntries(Object.entries(quizzes).map(([m, z]) => {
        const g = (k) => root.querySelector(`[data-qset=${m}] [data-k=${k}]`)?.value || '';
        return [m, { n: z.questions.length, time: Math.max(0, Number(g('time')) || 0), attempts: Math.max(0, Number(g('attempts')) || 0), due: g('due') }];
      }));
      const requiredSessions = course.modules.reduce((n, m) => n + m.sessions.filter((x) => x.status !== 'soon').length, 0);
      const ids = course.modules.flatMap((m) => [...m.sessions.map((x) => x.id), 'q-' + m.id]);
      const doc = { sessions, quizzes, pass, quizMeta, requiredSessions, requiredQuizzes: Object.keys(quizzes).length };
      await S.api.savePrivate(cid, doc, ids);
      S.priv[cid] = doc;
      const st = document.getElementById('admin-status'); if (st) st.textContent = 'Guardado ✓';
    }
  } catch (err) {
    if (act === 'signin') { S.error = 'No se pudo iniciar sesión: ' + (err.message || err); await render(); }
    else alert('Error: ' + (err.message || err));
  }
});

// Atajos: flechas izquierda/derecha para cambiar de sesión.
window.addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.target.closest('input, textarea, select, [contenteditable]')) return;
  if (S.exam?.phase === 'run') {
    const E = S.exam, k = e.key.toLowerCase(), j = /^[1-9]$/.test(k) ? Number(k) - 1 : 'abcdefgh'.indexOf(k);
    if (j >= 0 && j < E.questions[E.idx].options.length && k.length === 1) { examClick('exam-pick', { dataset: { i: E.idx, j } }); return; }
    if (e.key === 'Enter' && E.answers[E.idx] >= 0) { e.preventDefault(); examClick('exam-next', {}); }
    return;
  }
  const sec = root.querySelector('[data-session]');
  if (!sec) return;
  if (e.key === 'ArrowRight' && sec.dataset.next) location.hash = sec.dataset.next;
  if (e.key === 'ArrowLeft' && sec.dataset.prev) location.hash = sec.dataset.prev;
});

window.addEventListener('hashchange', () => { disposeYT(); examStop(); S.exam = null; const k = location.hash.split('/'); if (S.sess && S.nbKey !== `${k[2]}|${k[3]}`) disposeNb(); render(); });
window.addEventListener('beforeunload', (e) => { if (examFocus()) { e.preventDefault(); e.returnValue = ''; } });

/* ---------- arranque ---------- */
(async function init() {
  try {
    const [catalog, api] = await Promise.all([
      fetch(new URL('catalog.json', location.href.replace(/[#?].*$/, '')).href).then((r) => r.json()),
      DEMO ? demoApi() : firebaseApi(),
    ]);
    S.catalog = catalog.courses;
    S.api = api;
    api.onAuth(async (u) => {
      S.user = u; S.isAdmin = !!u && u.email === norm(ADMIN_EMAIL);
      S.priv = {}; S.admin = null; S.certs = []; S.myApps = []; S.pending = 0;
      if (S.unwatch) { S.unwatch(); S.unwatch = null; }
      if (u) { root.innerHTML = '<p class="text-white/60 text-sm">Cargando tus cursos…</p>'; await loadUserData(); }
      await render();
    });
  } catch (e) {
    console.error(e);
    root.innerHTML = `<div class="${card} p-6 max-w-xl"><h1 class="font-semibold">No se pudo iniciar el aula</h1><p class="mt-2 text-sm text-white/70">${esc(e.message || e)}</p></div>`;
  }
})();
