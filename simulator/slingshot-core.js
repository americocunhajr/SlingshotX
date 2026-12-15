/*
 * SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
 * Author: Americo Cunha Jr <americo@lncc.br>
 *         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
 * Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
 * https://github.com/americocunhajr/SlingshotX
 */
/*
 * SlingshotX web core: linearised striker-receiver harvester with unilateral contact.
 *
 *   M q'' + C q' + K q - theta v = -s a(t),   C_p v' + v/R + theta.q' = 0,
 *   a(t) = A cos(Omega t),   delta = g.q - Delta0 <= 0,
 *   impact: q'+ = q'- - J M^{-1} g,  J = (1+e) m_* delta'-,  1/m_* = g.M^{-1}g.
 *
 * State z = [q, q', v].  Between impacts the motion is integrated exactly
 * (harmonic particular solution + matrix exponential), impacts are located by
 * bisection on the exact solution, and persistent contact (after chattering) is
 * integrated with the constrained flow.  The closed-form period-one orbit
 * follows Cunha Jr., "Impulse saturation and a restitution law ..." (Letter,
 * Eqs. 2-6) and mirrors slingshot.linear.period_one_orbits in the Python code.
 *
 * Plain script: defines window.SlingshotCore in a browser and module.exports in Node.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.SlingshotCore = api;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // ------------------------------------------------------------------ dense real algebra
  const zeros = (n, m) => Array.from({ length: n }, () => new Float64Array(m));
  const eye = (n) => { const I = zeros(n, n); for (let i = 0; i < n; i++) I[i][i] = 1; return I; };
  const copy = (A) => A.map((r) => Float64Array.from(r));

  function matmul(A, B) {
    const n = A.length, m = B[0].length, p = B.length;
    const C = zeros(n, m);
    for (let i = 0; i < n; i++) {
      const Ci = C[i], Ai = A[i];
      for (let k = 0; k < p; k++) {
        const a = Ai[k];
        if (a === 0) continue;
        const Bk = B[k];
        for (let j = 0; j < m; j++) Ci[j] += a * Bk[j];
      }
    }
    return C;
  }
  function matvec(A, x) {
    const n = A.length, y = new Float64Array(n);
    for (let i = 0; i < n; i++) { let s = 0; const Ai = A[i]; for (let j = 0; j < x.length; j++) s += Ai[j] * x[j]; y[i] = s; }
    return y;
  }
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  const axpy = (a, x, y) => { const r = new Float64Array(y.length); for (let i = 0; i < y.length; i++) r[i] = y[i] + a * x[i]; return r; };
  const sub = (x, y) => { const r = new Float64Array(x.length); for (let i = 0; i < x.length; i++) r[i] = x[i] - y[i]; return r; };
  const addv = (x, y) => { const r = new Float64Array(x.length); for (let i = 0; i < x.length; i++) r[i] = x[i] + y[i]; return r; };
  function norm1(A) {
    let best = 0;
    for (let j = 0; j < A[0].length; j++) { let s = 0; for (let i = 0; i < A.length; i++) s += Math.abs(A[i][j]); best = Math.max(best, s); }
    return best;
  }

  /** Solve A X = B (B matrix or vector) by Gaussian elimination with partial pivoting. */
  function solve(Ain, Bin) {
    const n = Ain.length, A = copy(Ain);
    const vec = !(Bin[0] && Bin[0].length !== undefined);
    const B = vec ? Array.from(Bin, (v) => Float64Array.of(v)) : copy(Bin);
    const m = B[0].length;
    for (let k = 0; k < n; k++) {
      let p = k, best = Math.abs(A[k][k]);
      for (let i = k + 1; i < n; i++) if (Math.abs(A[i][k]) > best) { best = Math.abs(A[i][k]); p = i; }
      if (best === 0) throw new Error('singular matrix');
      if (p !== k) { [A[k], A[p]] = [A[p], A[k]]; [B[k], B[p]] = [B[p], B[k]]; }
      for (let i = k + 1; i < n; i++) {
        const f = A[i][k] / A[k][k];
        if (f === 0) continue;
        for (let j = k; j < n; j++) A[i][j] -= f * A[k][j];
        for (let j = 0; j < m; j++) B[i][j] -= f * B[k][j];
      }
    }
    for (let k = n - 1; k >= 0; k--) {
      for (let j = 0; j < m; j++) {
        let s = B[k][j];
        for (let i = k + 1; i < n; i++) s -= A[k][i] * B[i][j];
        B[k][j] = s / A[k][k];
      }
    }
    return vec ? Float64Array.from(B, (r) => r[0]) : B;
  }

  /** Diagonal balancing (powers of 2): returns d with D^{-1} A D balanced. */
  function balanceVector(A) {
    const n = A.length, d = new Float64Array(n).fill(1), B = copy(A);
    for (let sweep = 0; sweep < 30; sweep++) {
      let done = true;
      for (let i = 0; i < n; i++) {
        let c = 0, r = 0;
        for (let j = 0; j < n; j++) if (j !== i) { c += Math.abs(B[j][i]); r += Math.abs(B[i][j]); }
        if (c === 0 || r === 0) continue;
        let f = 1; const s = c + r;
        while (c < r / 2) { c *= 2; r /= 2; f *= 2; }
        while (c >= r * 2) { c /= 2; r *= 2; f /= 2; }
        if ((c + r) < 0.95 * s) {
          done = false; d[i] *= f;
          for (let j = 0; j < n; j++) { B[i][j] /= f; B[j][i] *= f; }
        }
      }
      if (done) break;
    }
    return d;
  }

  /** Balanced form of A for repeated exponentials expm(A tau): {B = D^-1 A D, d, nrm}. */
  function balanced(A) {
    const n = A.length, d = balanceVector(A), B = zeros(n, n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) B[i][j] = A[i][j] * d[j] / d[i];
    return { B, d, nrm: norm1(B) };
  }
  const PADE = (() => { const q = 6, c = [1]; for (let k = 1; k <= q; k++) c.push(c[k - 1] * (q - k + 1) / (k * (2 * q - k + 1))); return c; })();
  /** expm(A tau) from the balanced form: scaling and squaring with the diagonal Pade (6,6) approximant. */
  function expmTau(bal, tau) {
    const n = bal.B.length, nrm = bal.nrm * Math.abs(tau);
    const s = nrm > 0.5 ? Math.max(0, Math.ceil(Math.log2(nrm / 0.5))) : 0;
    const f = tau / 2 ** s;
    const X = bal.B.map((r) => r.map((v) => v * f));
    let P = eye(n);
    const N = eye(n), D = eye(n);
    for (let k = 1; k <= 6; k++) {
      P = matmul(P, X);
      const sg = k % 2 ? -1 : 1;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { N[i][j] += PADE[k] * P[i][j]; D[i][j] += sg * PADE[k] * P[i][j]; }
    }
    let F = solve(D, N);
    for (let k = 0; k < s; k++) F = matmul(F, F);
    const d = bal.d;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) F[i][j] *= d[i] / d[j];
    return F;
  }
  /** Matrix exponential: balancing, scaling and squaring, diagonal Pade (6,6). */
  const expm = (A) => expmTau(balanced(A), 1);

  // ------------------------------------------------------------------ eigenvalues (complex QR)
  /** Eigenvalues of a real square matrix: Hessenberg reduction + shifted complex QR. */
  function eigvals(Ain) {
    const n = Ain.length;
    const d = balanceVector(Ain);
    const A = zeros(n, n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) A[i][j] = Ain[i][j] * d[j] / d[i];
    // Householder reduction to upper Hessenberg form
    for (let k = 0; k < n - 2; k++) {
      let alpha = 0;
      for (let i = k + 1; i < n; i++) alpha += A[i][k] * A[i][k];
      alpha = Math.sqrt(alpha);
      if (alpha === 0) continue;
      if (A[k + 1][k] > 0) alpha = -alpha;
      const v = new Float64Array(n);
      v[k + 1] = A[k + 1][k] - alpha;
      for (let i = k + 2; i < n; i++) v[i] = A[i][k];
      const vv = dot(v, v);
      if (vv === 0) continue;
      for (let j = 0; j < n; j++) { // H A
        let s = 0; for (let i = k + 1; i < n; i++) s += v[i] * A[i][j];
        s = 2 * s / vv; for (let i = k + 1; i < n; i++) A[i][j] -= s * v[i];
      }
      for (let i = 0; i < n; i++) { // A H
        let s = 0; for (let j = k + 1; j < n; j++) s += A[i][j] * v[j];
        s = 2 * s / vv; for (let j = k + 1; j < n; j++) A[i][j] -= s * v[j];
      }
      for (let i = k + 2; i < n; i++) A[i][k] = 0;
    }
    const Hr = copy(A), Hi = zeros(n, n);
    const out = [];
    let hi = n - 1, iter = 0, total = 0;
    const eps = 2.2e-16;
    while (hi >= 0) {
      if (hi === 0) { out.push([Hr[0][0], Hi[0][0]]); hi--; continue; }
      // find small subdiagonal
      let l = hi;
      while (l > 0) {
        const s = Math.hypot(Hr[l - 1][l - 1], Hi[l - 1][l - 1]) + Math.hypot(Hr[l][l], Hi[l][l]);
        if (Math.hypot(Hr[l][l - 1], Hi[l][l - 1]) <= eps * (s || 1)) { Hr[l][l - 1] = 0; Hi[l][l - 1] = 0; break; }
        l--;
      }
      if (l === hi) { out.push([Hr[hi][hi], Hi[hi][hi]]); hi--; iter = 0; continue; }
      if (++total > 3000) throw new Error('eigvals: no convergence');
      iter++;
      // Wilkinson shift from trailing 2x2 block
      const ar = Hr[hi - 1][hi - 1], ai = Hi[hi - 1][hi - 1], br = Hr[hi - 1][hi], bi = Hi[hi - 1][hi];
      const cr = Hr[hi][hi - 1], ci = Hi[hi][hi - 1], dr = Hr[hi][hi], di = Hi[hi][hi];
      let mur, mui;
      if (iter % 11 === 10) { // exceptional shift
        mur = dr + Math.abs(cr) * 0.75; mui = di;
      } else {
        const tr = (ar + dr) / 2, ti = (ai + di) / 2; // half trace
        const hr = (ar - dr) / 2, hI = (ai - di) / 2;
        // disc = h^2 + b c
        const dsr = hr * hr - hI * hI + (br * cr - bi * ci), dsi = 2 * hr * hI + (br * ci + bi * cr);
        const mod = Math.hypot(dsr, dsi);
        let sr = Math.sqrt((mod + dsr) / 2), si = Math.sqrt(Math.max(0, (mod - dsr) / 2));
        if (dsi < 0) si = -si;
        const m1r = tr + sr, m1i = ti + si, m2r = tr - sr, m2i = ti - si;
        mur = Math.hypot(m1r - dr, m1i - di) < Math.hypot(m2r - dr, m2i - di) ? m1r : m2r;
        mui = Math.hypot(m1r - dr, m1i - di) < Math.hypot(m2r - dr, m2i - di) ? m1i : m2i;
      }
      for (let k = l; k <= hi; k++) { Hr[k][k] -= mur; Hi[k][k] -= mui; }
      const rot = [];
      for (let k = l; k < hi; k++) {
        const xr = Hr[k][k], xi = Hi[k][k], yr = Hr[k + 1][k], yi = Hi[k + 1][k];
        const ax = Math.hypot(xr, xi), r = Math.hypot(ax, Math.hypot(yr, yi));
        let c, sr, si;
        if (r === 0) { c = 1; sr = 0; si = 0; } else if (ax === 0) { c = 0; sr = 1; si = 0; } else {
          c = ax / r;
          // s = (x/|x|) conj(y) / r
          const ur = xr / ax, ui = xi / ax;
          sr = (ur * yr + ui * yi) / r; si = (ui * yr - ur * yi) / r;
        }
        rot.push([c, sr, si]);
        for (let j = k; j <= hi; j++) { // rows k, k+1: [c s; -conj(s) c]
          const pr = Hr[k][j], pi = Hi[k][j], qr = Hr[k + 1][j], qi = Hi[k + 1][j];
          Hr[k][j] = c * pr + (sr * qr - si * qi); Hi[k][j] = c * pi + (sr * qi + si * qr);
          Hr[k + 1][j] = -(sr * pr + si * pi) + c * qr; Hi[k + 1][j] = -(sr * pi - si * pr) + c * qi;
        }
      }
      for (let k = l; k < hi; k++) { // columns k, k+1 times G^H = [c -s; conj(s) c]
        const [c, sr, si] = rot[k - l];
        const top = Math.min(k + 2, hi);
        for (let i = l; i <= top; i++) {
          const pr = Hr[i][k], pi = Hi[i][k], qr = Hr[i][k + 1], qi = Hi[i][k + 1];
          Hr[i][k] = c * pr + (sr * qr + si * qi); Hi[i][k] = c * pi + (sr * qi - si * qr);
          Hr[i][k + 1] = -(sr * pr - si * pi) + c * qr; Hi[i][k + 1] = -(sr * pi + si * pr) + c * qi;
        }
      }
      for (let k = l; k <= hi; k++) { Hr[k][k] += mur; Hi[k][k] += mui; }
    }
    return out;
  }
  const spectralRadius = (A) => Math.max(...eigvals(A).map(([r, i]) => Math.hypot(r, i)));


  // ------------------------------------------------------------------ modal form for cheap free flight
  /** Complex modal decomposition A = V diag(lam) W (W = V^-1) by inverse iteration; null if unreliable. */
  function modal(A, check) {
    const n = A.length, bal = balanced(A), B = bal.B, d = bal.d;
    const lam = eigvals(A);
    const Vr = zeros(n, n), Vi = zeros(n, n);
    for (let j = 0; j < n; j++) {
      const [lr, li] = lam[j];
      const mr = lr + 1e-9 * Math.max(1, Math.hypot(lr, li)), mi = li;
      const S = zeros(2 * n, 2 * n);
      for (let a = 0; a < n; a++) {
        for (let b = 0; b < n; b++) { S[a][b] = B[a][b]; S[n + a][n + b] = B[a][b]; }
        S[a][a] -= mr; S[n + a][n + a] -= mr; S[a][n + a] = mi; S[n + a][a] = -mi;
      }
      let v = new Float64Array(2 * n);
      for (let a = 0; a < 2 * n; a++) v[a] = 1 + 0.37 * Math.sin(1.7 * a + j);
      try {
        for (let it = 0; it < 3; it++) {
          v = solve(S, v);
          let nv = 0; for (const x of v) nv += x * x; nv = Math.sqrt(nv);
          for (let a = 0; a < 2 * n; a++) v[a] /= nv;
        }
      } catch (err) { return null; }
      for (let a = 0; a < n; a++) { Vr[a][j] = v[a] * d[a]; Vi[a][j] = v[n + a] * d[a]; }
    }
    // W = V^-1 through the real embedding [[Vr, -Vi], [Vi, Vr]]
    const E = zeros(2 * n, 2 * n);
    for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) {
      E[a][b] = Vr[a][b]; E[a][n + b] = -Vi[a][b]; E[n + a][b] = Vi[a][b]; E[n + a][n + b] = Vr[a][b];
    }
    let Ei;
    try { Ei = solve(E, eye(2 * n)); } catch (err) { return null; }
    const Wr = zeros(n, n), Wi = zeros(n, n);
    for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) { Wr[a][b] = Ei[a][b]; Wi[a][b] = Ei[n + a][b]; }
    const md = { n, lam, Vr, Vi, Wr, Wi };
    if (check) { // compare with a reference exponential, column by column
      const [tau, Eref] = check;
      let err = 0, ref = 0;
      for (let b = 0; b < n; b++) {
        const e = new Float64Array(n); e[b] = 1;
        const y = modalProp(md, e, tau);
        for (let a = 0; a < n; a++) {
          const sc = d[a] / d[b];
          err = Math.max(err, Math.abs(y[a] - Eref[a][b]) / sc); ref = Math.max(ref, Math.abs(Eref[a][b]) / sc);
        }
      }
      if (!(err <= 1e-9 * ref)) return null;
    }
    return md;
  }
  /** y(tau) = expm(A tau) y0 from the modal form. */
  function modalProp(md, y0, tau) {
    const n = md.n, cr = new Float64Array(n), ci = new Float64Array(n);
    for (let j = 0; j < n; j++) {
      let sr = 0, si = 0; const Wr = md.Wr[j], Wi = md.Wi[j];
      for (let b = 0; b < n; b++) { sr += Wr[b] * y0[b]; si += Wi[b] * y0[b]; }
      const [lr, li] = md.lam[j], ex = Math.exp(lr * tau), c = ex * Math.cos(li * tau), s = ex * Math.sin(li * tau);
      cr[j] = sr * c - si * s; ci[j] = sr * s + si * c;
    }
    const y = new Float64Array(n);
    for (let a = 0; a < n; a++) {
      let r = 0; const Vr = md.Vr[a], Vi = md.Vi[a];
      for (let j = 0; j < n; j++) r += Vr[j] * cr[j] - Vi[j] * ci[j];
      y[a] = r;
    }
    return y;
  }

  // ------------------------------------------------------------------ the linear system
  /**
   * Assemble the state-space model.  variant: entry of model.json "variants";
   * opts: {gap, restitution, R}.
   */
  function buildSystem(variant, opts) {
    const nd = variant.ndof, n = 2 * nd + 1;
    const M = variant.M.map((r) => Float64Array.from(r));
    const Minv = solve(M, eye(nd));
    const Kst = variant.K, C = variant.C;
    const R = opts.R ?? variant.R, Cp = variant.Cp;
    const th = Float64Array.from(variant.theta), s = Float64Array.from(variant.s), g = Float64Array.from(variant.g);
    const A = zeros(n, n);
    for (let i = 0; i < nd; i++) A[i][nd + i] = 1;
    const MK = matmul(Minv, Kst.map((r) => Float64Array.from(r)));
    const MC = matmul(Minv, C.map((r) => Float64Array.from(r)));
    const Mth = matvec(Minv, th), Ms = matvec(Minv, s), Mg = matvec(Minv, g);
    for (let i = 0; i < nd; i++) {
      for (let j = 0; j < nd; j++) { A[nd + i][j] = -MK[i][j]; A[nd + i][nd + j] = -MC[i][j]; }
      A[nd + i][2 * nd] = Mth[i];
      A[2 * nd][nd + i] = -th[i] / Cp;
    }
    A[2 * nd][2 * nd] = -1 / (R * Cp);
    const Bf = new Float64Array(n), b = new Float64Array(n), cpos = new Float64Array(n), cvel = new Float64Array(n);
    for (let i = 0; i < nd; i++) { Bf[nd + i] = -Ms[i]; b[nd + i] = Mg[i]; cpos[i] = g[i]; cvel[nd + i] = g[i]; }
    const meff = 1 / dot(g, Mg);
    // constrained flow (persistent contact): z' = Pc (A z + Bf a),  Pc = I - m_* b cvel^T
    const Pc = eye(n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) Pc[i][j] -= meff * b[i] * cvel[j];
    const Ac = matmul(Pc, A), Bc = matvec(Pc, Bf);
    return { nd, n, A, Bf, b, cpos, cvel, meff, M, Minv, s, g, R, Cp, Ac, Bc,
      gap: opts.gap, e: opts.restitution };
  }

  /** Complex amplitude Z (re, im) of the response to a = amp cos(omega t): (i omega - A) Z = B amp. */
  function harmonic(A, B, amp, omega) {
    const n = A.length, S = zeros(2 * n, 2 * n), rhs = new Float64Array(2 * n);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) { S[i][j] = -A[i][j]; S[n + i][n + j] = -A[i][j]; }
      S[i][n + i] = -omega; S[n + i][i] = omega;
      rhs[i] = B[i] * amp;
    }
    const x = solve(S, rhs);
    return { re: x.slice(0, n), im: x.slice(n) };
  }
  const reAt = (Z, omega, t) => {
    const c = Math.cos(omega * t), s = Math.sin(omega * t), r = new Float64Array(Z.re.length);
    for (let i = 0; i < r.length; i++) r[i] = Z.re[i] * c - Z.im[i] * s;
    return r;
  };

  // ------------------------------------------------------------------ closed-form period-one theory
  /** Memory and envelope quantities of Letter Eqs. (2)-(5). */
  function structure(sys, amp, omega) {
    const T = 2 * Math.PI / omega, n = sys.n;
    const Phi = expm(sys.A.map((r) => r.map((v) => v * T)));
    const IP = eye(n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) IP[i][j] -= Phi[i][j];
    const w = solve(IP, matvec(Phi, sys.b));
    const G = dot(sys.cpos, w), H = dot(sys.cvel, w);
    const Z = harmonic(sys.A, sys.Bf, amp, omega);
    const Dr = dot(sys.cpos, Z.re), Di = dot(sys.cpos, Z.im);
    const absD = Math.hypot(Dr, Di), chi = Math.atan2(Di, Dr);
    const e = sys.e, m = sys.meff;
    const Lambda = 0.5 + m * H, bfac = Lambda + (1 - e) / (2 * (1 + e));
    const K = m * omega * G / bfac, r = sys.gap / absD, Jenv = m * omega * absD / bfac;
    const disc = 1 + K * K - r * r;
    const jU = disc >= 0 ? (-K * r + Math.sqrt(disc)) / (1 + K * K) : NaN;
    const jL = disc >= 0 ? (-K * r - Math.sqrt(disc)) / (1 + K * K) : NaN;
    const npos = (jU > 0) + (jL > 0);
    const regime = Math.abs(r - 1) < 1e-12 ? 'grazing' : (npos === 2 ? 'two' : npos === 1 ? 'unique' : 'none');
    const V = { re: Z.re[2 * sys.nd], im: Z.im[2 * sys.nd] };
    const Pfree = (V.re * V.re + V.im * V.im) / (2 * sys.R);
    return { T, Phi, w, G, H, Z, absD, chi, Lambda, b: bfac, K, r, Jenv, jU, jL, regime, Pfree,
      maxFreeGap: absD - sys.gap };
  }

  /** All period-one impacting orbits at the forcing (mirrors the Python solver). */
  function periodOne(sys, amp, omega, nCheck = 1000, st = null) {
    st = st || structure(sys, amp, omega);
    const { T, Phi, w, G, H, Z, absD, chi } = st;
    const n = sys.n, nd = sys.nd, e = sys.e, m = sys.meff;
    const denom = 1 + (1 + e) * m * H, Kp = (1 + e) * m * omega * G / denom;
    const beta = Math.atan2(Kp, 1), ampl = absD * Math.sqrt(1 + Kp * Kp);
    const orbits = [];
    if (ampl < Math.abs(sys.gap) || ampl === 0) return { st, orbits };
    const rho = sys.gap / ampl;
    const h = T / nCheck;
    const Eh = expm(sys.A.map((r) => r.map((v) => v * h)));
    const Rj = eye(n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) Rj[i][j] -= (1 + e) * m * sys.b[i] * sys.cvel[j];
    for (const sgn of [1, -1]) {
      const vt = beta + sgn * Math.acos(Math.max(-1, Math.min(1, rho)));
      const Vh = -omega * absD * Math.sin(vt);
      const J = (1 + e) * m * Vh / denom;
      if (!(J > 0)) continue;
      const ti = (((vt - chi) / omega) % T + T) % T;
      const zh = reAt(Z, omega, ti);
      const zm = axpy(-J, w, zh), zp = axpy(-J, sys.b, zm);
      let zf = sub(zp, zh);
      const zf0 = zf;
      const gaps = new Float64Array(nCheck + 1), vs = new Float64Array(nCheck + 1);
      const xs = new Float64Array(nCheck + 1);
      let vmax = 0;
      for (let k = 0; k <= nCheck; k++) {
        const z = addv(reAt(Z, omega, ti + k * h), zf);
        gaps[k] = dot(sys.cpos, z) - sys.gap; vs[k] = z[2 * nd]; xs[k] = z[1];
        vmax = Math.max(vmax, Math.abs(dot(sys.cvel, z)));
        zf = matvec(Eh, zf);
      }
      const tol = 1e-9 * Math.max(absD, Math.abs(sys.gap), 1e-12);
      let interiorMax = -Infinity;
      for (let k = 1; k < nCheck; k++) interiorMax = Math.max(interiorMax, gaps[k]);
      const refined = refineGapMax(sys, Z, omega, ti, zf0, h, gaps, 2 * vmax * h);
      const admissible = interiorMax <= tol && refined <= tol;
      // monodromy: saltation at impact times Phi
      const ai = amp * Math.cos(omega * ti);
      const fm = addv(matvec(sys.A, zm), sys.Bf.map((v) => v * ai));
      const fp = addv(matvec(sys.A, zp), sys.Bf.map((v) => v * ai));
      const nf = dot(sys.cpos, fm);
      const corr = sub(fp, matvec(Rj, fm));
      const S = copy(Rj);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) S[i][j] += corr[i] * sys.cpos[j] / nf;
      const mult = eigvals(matmul(S, Phi));
      let pm = 0.5 * (vs[0] * vs[0] + vs[nCheck] * vs[nCheck]);
      for (let k = 1; k < nCheck; k++) pm += vs[k] * vs[k];
      const P = pm / nCheck / sys.R;
      let xmax = 0; for (const x of xs) xmax = Math.max(xmax, Math.abs(x));
      const jj = J / st.Jenv;
      const branch = (isFinite(st.jU) && Math.abs(jj - st.jU) <= Math.abs(jj - st.jL)) ? 'upper' : 'lower';
      orbits.push({ J, ti, zm, zp, admissible, mult, rho: Math.max(...mult.map(([a, c]) => Math.hypot(a, c))),
        P, approach: dot(sys.cvel, zm), xmax, branch, maxGap: Math.max(interiorMax, refined),
        get stable() { return this.rho < 1; }, get valid() { return this.admissible && this.rho < 1; } });
    }
    return { st, orbits };
  }

  /** Bounded golden-section refinement of the interior maxima of the exact gap function. */
  function refineGapMax(sys, Z, omega, ti, zf0, h, gaps, margin = Infinity) {
    const N = gaps.length, Tn = h * (N - 1);
    const gap = (tau) => {
      const E = expm(sys.A.map((r) => r.map((v) => v * tau)));
      return dot(sys.cpos, addv(reAt(Z, omega, ti + tau), matvec(E, zf0))) - sys.gap;
    };
    const cand = new Set([1, N - 2]);
    for (let k = 1; k < N - 1; k++) if (gaps[k] >= gaps[k - 1] && gaps[k] >= gaps[k + 1]) cand.add(k);
    let best = -Infinity;
    const gr = (Math.sqrt(5) - 1) / 2;
    for (const k of cand) {
      if (gaps[k] + margin < 0) { best = Math.max(best, gaps[k]); continue; } // cannot reach zero between samples
      let lo = Math.max((k - 1) * h, 1e-9 * Tn), hi = Math.min((k + 1) * h, Tn * (1 - 1e-9));
      if (hi <= lo) continue;
      let x1 = hi - gr * (hi - lo), x2 = lo + gr * (hi - lo), f1 = gap(x1), f2 = gap(x2);
      for (let it = 0; it < 40 && hi - lo > 1e-12 * Tn; it++) {
        if (f1 > f2) { hi = x2; x2 = x1; f2 = f1; x1 = hi - gr * (hi - lo); f1 = gap(x1); }
        else { lo = x1; x1 = x2; f1 = f2; x2 = lo + gr * (hi - lo); f2 = gap(x2); }
      }
      best = Math.max(best, f1, f2, gaps[k]);
    }
    return best;
  }

  /** Frequency sweep of the closed-form quantities for plotting. */
  function sweep(sys, amp, f0, f1, nf, nCheck = 240) {
    const rows = [];
    for (let k = 0; k < nf; k++) {
      const f = f0 + (f1 - f0) * k / (nf - 1), om = 2 * Math.PI * f;
      const { st, orbits } = periodOne(sys, amp, om, nCheck);
      const row = { f, Jenv: st.Jenv, K: st.K, r: st.r, Pfree: st.Pfree, freeOK: st.r > 1,
        upper: null, lower: null };
      for (const o of orbits) row[o.branch] = { J: o.J, P: o.P, admissible: o.admissible, stable: o.rho < 1, xmax: o.xmax };
      rows.push(row);
    }
    return rows;
  }

  // ------------------------------------------------------------------ event-driven simulation
  class Simulator {
    constructor(sys, amp, omega, opts = {}) {
      this.sys = sys; this.amp = amp; this.omega = omega;
      this.T = 2 * Math.PI / omega;
      this.N = opts.stepsPerPeriod || 256;
      this.h = this.T / this.N;
      this.Z = harmonic(sys.A, sys.Bf, amp, omega);
      this.Zc = harmonic(sys.Ac, sys.Bc, amp, omega);
      this.balA = balanced(sys.A); this.balAc = balanced(sys.Ac);
      this.Eh = expmTau(this.balA, this.h);
      this.Ech = expmTau(this.balAc, this.h);
      this.modalA = opts.modal === false ? null : modal(sys.A, [this.h, this.Eh]);
      const D = Math.hypot(dot(sys.cpos, this.Z.re), dot(sys.cpos, this.Z.im));
      this.vref = omega * Math.max(D, sys.gap, 1e-9);
      this.reset(opts.z0);
    }
    reset(z0) {
      this.z = z0 ? Float64Array.from(z0) : new Float64Array(this.sys.n);
      this.k = 0; this.t = 0; this.contact = false; this.chatter = 0;
      this.impacts = []; this.strobe = []; this.energy = []; this.periodE = 0;
      this.periodImpacts = 0; this.impactCounts = []; this.periodXmax = 0; this.xmaxHist = [];
      this.skipFirst = false;
    }
    /** Place the state on a closed-form orbit: z+ at its impact time, carried to the next grid point. */
    startOnOrbit(orbit) {
      this.reset();
      const kk = Math.ceil(orbit.ti / this.h - 1e-9);
      this.z = this.prop(Float64Array.from(orbit.zp), orbit.ti, kk * this.h - orbit.ti);
      this.k = kk; this.t = kk * this.h;
      this.skipFirst = kk % this.N !== 0; // the first, partial cycle is not counted
    }
    a(t) { return this.amp * Math.cos(this.omega * t); }
    delta(z) { return dot(this.sys.cpos, z) - this.sys.gap; }
    deltaDot(z) { return dot(this.sys.cvel, z); }
    lambda(z, t) { // contact force multiplier (compressive > 0)
      const f = addv(matvec(this.sys.A, z), this.sys.Bf.map((v) => v * this.a(t)));
      return this.sys.meff * dot(this.sys.cvel, f);
    }
    relAcc(z, t) {
      const f = addv(matvec(this.sys.A, z), this.sys.Bf.map((v) => v * this.a(t)));
      return dot(this.sys.cvel, f);
    }
    /** Propagate z from t by tau in the current mode (exact). */
    prop(z, t, tau) {
      const contact = this.contact;
      const Z = contact ? this.Zc : this.Z;
      const y0 = sub(z, reAt(Z, this.omega, t));
      let y;
      if (Math.abs(tau - this.h) <= 1e-12 * this.h) y = matvec(contact ? this.Ech : this.Eh, y0);
      else if (!contact && this.modalA) y = modalProp(this.modalA, y0, tau);
      else y = matvec(expmTau(contact ? this.balAc : this.balA, tau), y0);
      return addv(reAt(Z, this.omega, t + tau), y);
    }
    /** Root of fun in (lo, hi], fun(lo) has the sign of flo and fun(hi) the other: Illinois regula falsi
     *  with bisection safeguard; returns the end of the final bracket on the far side. */
    bisect(fun, lo, hi, flo) {
      let fl = flo, fh = fun(hi), side = 0;
      if ((fh >= 0) === (fl >= 0)) return hi;
      const tol = 1e-13 * this.T;
      for (let it = 0; it < 80 && hi - lo > tol; it++) {
        let x = hi - fh * (hi - lo) / (fh - fl);
        if (!(x > lo + 0.01 * (hi - lo) && x < hi - 0.01 * (hi - lo)) || it % 6 === 5) x = 0.5 * (lo + hi);
        const fx = fun(x);
        if ((fx >= 0) === (fl >= 0)) { lo = x; fl = fx; if (side === -1) fh *= 0.5; side = -1; }
        else { hi = x; fh = fx; if (side === 1) fl *= 0.5; side = 1; }
        if (fx === 0) return x;
      }
      return hi;
    }
    /** Advance one grid interval [k h, (k+1) h], handling all events inside it. */
    stepGrid() {
      const t0 = this.k * this.h, t1 = t0 + this.h;
      let t = t0, z = this.z, guard = 0;
      while (t1 - t > 1e-15 * this.T && guard++ < 2000) {
        const tau = t1 - t;
        const zn = this.prop(z, t, tau);
        if (this.contact) {
          const l1 = this.lambda(zn, t1);
          if (l1 >= 0) { z = zn; t = t1; break; }
          const l0 = this.lambda(z, t);
          const ts = this.bisect((s) => this.lambda(this.prop(z, t, s), t + s), 0, tau, l0 > 0 ? l0 : 1e-300);
          z = this.prop(z, t, ts); t += ts; this.contact = false; this.chatter = 0;
          continue;
        }
        const d0 = this.delta(z), d1 = this.delta(zn), dd0 = this.deltaDot(z), dd1 = this.deltaDot(zn);
        let hit = -1;
        const f = (s) => this.delta(this.prop(z, t, s));
        if (d1 >= 0) {
          hit = this.bisect(f, 0, tau, -1);
        } else if (Math.abs(d0) <= 1e-12 * this.sys.gap && dd0 <= 0) {
          // just after an impact: possible quick return (chattering)
          const acc = this.relAcc(z, t);
          if (acc > 0) {
            const tg = 2 * Math.abs(dd0) / acc;
            if (tg < tau) {
              const s1 = Math.min(1.5 * tg + 1e-12 * this.T, tau);
              if (f(s1) >= 0) hit = this.bisect(f, 0, s1, -1);
            }
          }
        } else if (dd0 > 0 && dd1 < 0) {
          const sm = this.bisect((s) => this.deltaDot(this.prop(z, t, s)), 0, tau, dd0);
          if (f(sm) >= 0) hit = this.bisect(f, 0, sm, -1);
        }
        if (hit < 0) { z = zn; t = t1; break; }
        z = this.prop(z, t, hit); t += hit;
        this.impact(z, t);
        z = this.z;
      }
      this.z = z; this.k += 1; this.t = this.k * this.h;
      return z;
    }
    impact(z, t) {
      const sys = this.sys, ddm = this.deltaDot(z);
      if (ddm <= 0) { // tangential touch
        this.z = z;
        if (this.relAcc(z, t) > 0 && this.lambda(z, t) > 0) { this.contact = true; this.chatter = 0; }
        return;
      }
      const sticky = ddm < 1e-5 * this.vref || this.chatter > 400;
      const e = sticky ? 0 : sys.e;
      const J = (1 + e) * sys.meff * ddm;
      let zp = axpy(-J, sys.b, z);
      // pin the contact coordinate exactly on the boundary
      const dz = this.delta(zp);
      if (dz !== 0) zp = axpy(-dz / dot(sys.cpos, sys.cpos), sys.cpos, zp);
      this.z = zp;
      const last = this.impacts.length ? this.impacts[this.impacts.length - 1].t : -Infinity;
      this.chatter = (t - last < 1e-3 * this.T) ? this.chatter + 1 : 0;
      this.impacts.push({ t, J, ddm });
      if (this.impacts.length > 4000) this.impacts.splice(0, 2000);
      this.periodImpacts += 1;
      if (sticky && this.lambda(zp, t) > 0) { this.contact = true; this.chatter = 0; }
    }
    /** Advance n grid steps; record per-period diagnostics. */
    run(nSteps, onStep) {
      const nd = this.sys.nd, R = this.sys.R;
      for (let i = 0; i < nSteps; i++) {
        const v0 = this.z[2 * nd];
        this.stepGrid();
        const v1 = this.z[2 * nd];
        this.periodE += 0.5 * (v0 * v0 + v1 * v1) * this.h / R;
        this.periodXmax = Math.max(this.periodXmax, Math.abs(this.z[1]));
        if (onStep) onStep(this);
        if (this.k % this.N === 0 && this.skipFirst) {
          this.skipFirst = false; this.periodE = 0; this.periodImpacts = 0; this.periodXmax = 0;
        } else if (this.k % this.N === 0) {
          this.energy.push(this.periodE); this.periodE = 0;
          this.impactCounts.push(this.periodImpacts); this.periodImpacts = 0;
          this.xmaxHist.push(this.periodXmax); this.periodXmax = 0;
          this.strobe.push(Float64Array.from(this.z));
          for (const arr of [this.energy, this.impactCounts, this.xmaxHist, this.strobe]) if (arr.length > 600) arr.shift();
        }
      }
    }
    meanPower(nPer = 20) {
      const E = this.energy.slice(-nPer);
      return E.length ? E.reduce((a, b) => a + b, 0) / (E.length * this.T) : NaN;
    }
    /** Smallest m <= mMax with z(kT) = z((k-m)T) over the last checks; 0 if none. */
    periodicity(mMax = 8, tol = 1e-6) {
      const S = this.strobe, n = S.length;
      if (n < 2 * mMax + 2) return 0;
      const scale = (z) => [this.delta(z) / this.sys.gap, this.deltaDot(z) / this.vref];
      for (let m = 1; m <= mMax; m++) {
        let ok = true;
        for (let j = 0; j < m + 1 && ok; j++) {
          const a = scale(S[n - 1 - j]), b = scale(S[n - 1 - j - m]);
          if (Math.hypot(a[0] - b[0], a[1] - b[1]) > tol) ok = false;
        }
        if (ok) return m;
      }
      return 0;
    }
  }

  /** Initial state on a period-one orbit (just after its impact), and the time of that impact. */
  function orbitInitialState(orbit) { return { z: Float64Array.from(orbit.zp), t: orbit.ti }; }

  return { expm, expmTau, balanced, modal, modalProp, eigvals, spectralRadius, solve, matmul, matvec, buildSystem, harmonic, structure,
    periodOne, sweep, Simulator, orbitInitialState, reAt, dot };
});
