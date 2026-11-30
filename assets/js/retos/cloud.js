// Guardado opcional del avance de Retos en la nube. Usa el mismo proyecto de Firebase del aula (inicio de sesión con Google).
// Sin sesión, todo sigue funcionando y se guarda solo en este navegador. Con sesión, el avance se une entre equipos.
// Los datos viven en Firestore: retos/{correo} = { solved, hints, updatedAt } (ver /firestore.rules).
import { firebaseConfig } from '../aula/firebase-config.js';

const S = window.RetosStore;
const FB = 'https://www.gstatic.com/firebasejs/10.14.1/';
const FLAG = 'retos:cloud';
const params = new URLSearchParams(location.search);
if (params.get('cloud') === 'demo') { try { sessionStorage.setItem('retos:cloud-demo', '1'); } catch { /* nada */ } }
const DEMO = (() => { try { return sessionStorage.getItem('retos:cloud-demo') === '1'; } catch { return false; } })();
const box = document.querySelector('[data-cloud]');
const flagged = (() => { try { return localStorage.getItem(FLAG) === '1'; } catch { return false; } })();
async function boot() {

  const norm = (s) => String(s || '').trim().toLowerCase();
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ------------------------------------------------------------------ servicios */
  async function realBackend() {
    const [{ initializeApp }, A, F] = await Promise.all([import(FB + 'firebase-app.js'), import(FB + 'firebase-auth.js'), import(FB + 'firebase-firestore.js')]);
    const app = initializeApp(firebaseConfig); const auth = A.getAuth(app); const db = F.getFirestore(app);
    return {
      onAuth: (cb) => A.onAuthStateChanged(auth, (u) => cb(u && u.email ? { email: norm(u.email), name: u.displayName || u.email, photo: u.photoURL || '' } : null)),
      async signIn() {
        const p = new A.GoogleAuthProvider(); p.setCustomParameters({ prompt: 'select_account' });
        try { await A.signInWithPopup(auth, p); }
        catch (e) { if (e.code === 'auth/popup-blocked' || e.code === 'auth/cancelled-popup-request') await A.signInWithRedirect(auth, p); else if (e.code !== 'auth/popup-closed-by-user') throw e; }
      },
      signOut: () => A.signOut(auth),
      async load(email) { const s = await F.getDoc(F.doc(db, 'retos', email)); return s.exists() ? s.data() : null; },
      save: (email, data) => F.setDoc(F.doc(db, 'retos', email), { solved: data.solved, hints: data.hints, updatedAt: F.serverTimestamp() }),
    };
  }
  // Modo demostración (?cloud=demo): simula la cuenta y la nube en este navegador, para probar sin Google.
  function demoBackend() {
    const U = 'retos:demo-user', D = (e) => 'retos:demo-cloud:' + e; let cb = null;
    const user = () => { try { return JSON.parse(localStorage.getItem(U) || 'null'); } catch { return null; } };
    return {
      onAuth: (f) => { cb = f; setTimeout(() => f(user()), 0); },
      async signIn() { localStorage.setItem(U, JSON.stringify({ email: 'demo@ejemplo.pe', name: 'Persona de prueba', photo: '' })); cb?.(user()); },
      async signOut() { localStorage.removeItem(U); cb?.(null); },
      async load(email) { try { return JSON.parse(localStorage.getItem(D(email)) || 'null'); } catch { return null; } },
      async save(email, data) { if (localStorage.getItem('retos:demo-deny')) { const e = new Error('denegado'); e.code = 'permission-denied'; throw e; } localStorage.setItem(D(email), JSON.stringify({ solved: data.solved, hints: data.hints })); },
    };
  }

  /* ------------------------------------------------------------------ unión de avances */
  function merge(a, b) {
    const solved = { ...(b.solved || {}) };
    for (const [k, v] of Object.entries(a.solved || {})) {
      const o = solved[k];
      solved[k] = !o ? v : { pts: Math.max(v.pts || 0, o.pts || 0), at: (v.at || '9') < (o.at || '9') ? v.at : o.at };
    }
    const hints = { ...(b.hints || {}) };
    for (const [k, n] of Object.entries(a.hints || {})) hints[k] = Math.max(n || 0, hints[k] || 0);
    return { solved, hints };
  }
  const same = (x, y) => JSON.stringify([x.solved || {}, x.hints || {}]) === JSON.stringify([y.solved || {}, y.hints || {}]);

  /* ------------------------------------------------------------------ interfaz y sincronización */
  let be, me = null, state = 'loading', msg = '', timer = null;
  function paint() {
    if (!box) return;
    const btn = 'rounded-xl border border-white/15 px-4 py-2 text-sm font-semibold transition hover:border-emerald-300/50';
    if (state === 'loading') { box.innerHTML = '<p class="text-sm text-white/50">Comprobando sesión…</p>'; return; }
    if (!me) {
      box.innerHTML = `<button type="button" data-cloud-in class="${btn} bg-emerald-400/10 text-emerald-200">Guardar mi avance con Google</button><p class="mt-2 max-w-xs text-xs text-white/50">Opcional. Sin cuenta tu avance se guarda solo en este navegador.</p>${msg ? `<p class="mt-2 max-w-xs text-xs text-amber-200">${esc(msg)}</p>` : ''}`;
      return;
    }
    const first = esc((me.name || me.email).split(' ')[0]);
    box.innerHTML = `<p class="text-sm text-white/85"><span class="text-emerald-300">●</span> ${first}: avance ${state === 'saving' ? 'guardando…' : state === 'error' ? 'solo en este navegador' : 'guardado en tu cuenta'}</p><button type="button" data-cloud-out class="mt-2 text-xs text-white/55 underline hover:text-white">Cerrar sesión</button>${msg ? `<p class="mt-2 max-w-xs text-xs text-amber-200">${esc(msg)}</p>` : ''}`;
  }
  const explain = (e) => (e && (e.code === 'permission-denied' || /permission/i.test(e.message || ''))
    ? 'El guardado en la nube todavía no está activado en este sitio. Tu avance sigue guardándose en este navegador.'
    : 'No se pudo guardar en la nube ahora. Tu avance sigue guardándose en este navegador.');

  async function sync() {
    state = 'saving'; msg = ''; paint();
    try {
      const remote = (await be.load(me.email)) || { solved: {}, hints: {} };
      const merged = merge(S.export(), remote);
      S.import(merged);
      if (!same(merged, remote)) await be.save(me.email, merged);
      state = 'ok';
    } catch (e) { state = 'error'; msg = explain(e); }
    paint(); window.dispatchEvent(new CustomEvent('retos:synced'));
  }
  window.addEventListener('retos:change', () => {
    if (!me) return;
    clearTimeout(timer);
    timer = setTimeout(async () => {
      state = 'saving'; paint();
      try { await be.save(me.email, S.export()); state = 'ok'; msg = ''; } catch (e) { state = 'error'; msg = explain(e); }
      paint();
    }, 700);
  });
  box?.addEventListener('click', async (e) => {
    if (e.target.closest('[data-cloud-in]')) {
      msg = '';
      try { await be.signIn(); try { localStorage.setItem(FLAG, '1'); } catch { /* nada */ } }
      catch (err) { msg = 'No se pudo iniciar sesión. Inténtalo de nuevo.'; paint(); }
    } else if (e.target.closest('[data-cloud-out]')) {
      await be.signOut(); try { localStorage.removeItem(FLAG); } catch { /* nada */ }
    }
  });

  try {
    be = DEMO ? demoBackend() : await realBackend();
    be.onAuth((u) => { me = u; if (u) sync(); else { state = 'ok'; paint(); } });
  } catch (e) { state = 'ok'; msg = 'No se pudo cargar el servicio de cuentas.'; paint(); }
}
// Firebase solo se descarga si hay un lugar donde mostrar el botón o si la persona ya había iniciado sesión.
if (box || flagged || DEMO) boot();
