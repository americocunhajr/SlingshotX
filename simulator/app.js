/*
 * SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
 * Author: Americo Cunha Jr <americo@lncc.br>
 *         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
 * Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
 * https://github.com/americocunhajr/SlingshotX
 */
/* SlingshotX simulator: user interface, animation and analysis panels. */
(function () {
  'use strict';
  document.getElementById('controls').addEventListener('submit', event => event.preventDefault());
  const core = window.SlingshotCore;
  const MODEL = window.SLINGSHOT_MODEL;
  const GEOM = MODEL.geometry;
  const C = {
    ink: '#e6ebf1', graphite: '#9aa6b2', rule: '#2c3743', grid: '#222b35', panel: '#161d26',
    plot: '#10161d', cobalt: '#6a8ef5', orange: '#e07e2b', green: '#24a878', pzt: '#f2a65a',
    pztd: '#c96f1e', flash: '#e3a008', steel: '#8e9aa6', steeld: '#7b8896', frame: '#5c6874',
    base: '#c9ced4', shim: '#9aa3ad', pad: '#0b0f13', white: '#ffffff', neutral: '#7f8b98',
  };
  const SANS = '"Archivo", system-ui, sans-serif';
  const SERIF = '"Source Serif 4", Georgia, serif';
  const TWO_PI = 2 * Math.PI;
  const reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ------------------------------------------------------------------ parameters
  const A_MIN = 0.02, A_MAX = 3, R_MIN = 1e4, R_MAX = 1e8;
  const logMap = (u, lo, hi) => lo * Math.pow(hi / lo, u / 1000);
  const logInv = (v, lo, hi) => Math.round(1000 * Math.log(v / lo) / Math.log(hi / lo));
  const state = {
    variant: 'frozen', f: 2.1, A: 0.1, e: 0.8, gapmm: 1.0, R: MODEL.variants.frozen.R,
    playing: !reduced, speed: 0.5,
  };
  const $ = (id) => document.getElementById(id);
  const el = {
    f: $('f'), A: $('A'), e: $('e'), gap: $('gap'), R: $('R'),
    fOut: $('f-out'), AOut: $('A-out'), eOut: $('e-out'), gapOut: $('gap-out'), ROut: $('R-out'),
    play: $('play'), restart: $('restart'), onOrbit: $('on-orbit'), skip: $('skip'), speed: $('speed'),
    simSweep: $('sim-sweep'), sweepProgress: $('sweep-progress'), tip: $('sweep-tip'),
    caption: $('device-caption'), status: $('status'),
  };
  el.A.value = logInv(state.A, A_MIN, A_MAX);
  el.R.value = logInv(state.R, R_MIN, R_MAX);

  // ------------------------------------------------------------------ formatting
  const sig = (v, n = 3) => {
    if (!isFinite(v)) return '–';
    if (v === 0) return '0';
    const d = Math.max(0, n - 1 - Math.floor(Math.log10(Math.abs(v))));
    return v.toFixed(Math.min(d, 6));
  };
  const minus = (s) => String(s).replace(/^-/, '−');
  const fmtJ = (J) => `${sig(J * 1e3, 4)} mN s`;
  const fmtP = (P) => (P < 1e-6 ? `${sig(P * 1e9, 3)} nW` : `${sig(P * 1e6, 4)} µW`);
  const fmtR = (R) => (R >= 1e6 ? `${sig(R / 1e6, 3)} MΩ` : `${sig(R / 1e3, 3)} kΩ`);
  const pct = (x) => `${Math.round(100 * x)} %`;

  // ------------------------------------------------------------------ model state
  let sys, theory, sim, sweepRows = [], sweepJob = null, simSweep = null, simSweepJob = null;
  let magU = 280; // drawing units per metre of displacement
  const HIST = 256 * 7;
  const hist = { t: new Float64Array(HIST), d: new Float64Array(HIST), dd: new Float64Array(HIST),
    v: new Float64Array(HIST), n: 0, i: 0 };
  let flashes = [];
  let lastImpactSeen = -Infinity;
  let simStartCycle = 0;

  function rebuildSystem() {
    sys = core.buildSystem(MODEL.variants[state.variant],
      { gap: state.gapmm * 1e-3, restitution: state.e, R: state.R });
  }
  function recomputeTheory() {
    theory = core.periodOne(sys, state.A, TWO_PI * state.f, 1500);
    const ok = theory.orbits.some((o) => o.admissible);
    el.onOrbit.disabled = !ok;
  }
  function clearHistory() { hist.n = 0; hist.i = 0; lastImpactSeen = -Infinity; flashes = []; }
  function newSimulator(keep) {
    const z0 = keep && sim && sim.sys.n === sys.n ? Float64Array.from(sim.z) : null;
    sim = new core.Simulator(sys, state.A, TWO_PI * state.f, { stepsPerPeriod: 256, z0 });
    if (z0 && sim.delta(sim.z) > 0) sim.reset();
    clearHistory();
    simStartCycle = 0;
  }
  function resetMagnification() { magU = 0.28 / (state.gapmm * 1e-3); }
  function record(s) {
    const z = s.z, k = hist.i;
    hist.t[k] = s.t; hist.d[k] = s.delta(z); hist.dd[k] = s.deltaDot(z); hist.v[k] = z[2 * s.sys.nd];
    hist.i = (k + 1) % HIST; hist.n = Math.min(hist.n + 1, HIST);
  }
  function histAt(j) { // j = 0 oldest .. n-1 newest
    return (hist.i - hist.n + j + HIST) % HIST;
  }

  // ------------------------------------------------------------------ canvases
  function setupCanvas(id) {
    const cv = $(id), ctx = cv.getContext('2d');
    const obj = { cv, ctx, w: 0, h: 0, dirty: true };
    const resize = () => {
      const r = cv.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      obj.w = r.width; obj.h = r.height;
      cv.width = Math.max(1, Math.round(r.width * dpr)); cv.height = Math.max(1, Math.round(r.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      obj.dirty = true;
    };
    new ResizeObserver(resize).observe(cv);
    resize();
    return obj;
  }
  const cDevice = setupCanvas('device'), cSeries = setupCanvas('series'), cCircle = setupCanvas('circle');
  {
    const box = cCircle.cv.parentElement;
    new ResizeObserver(() => {
      const w = box.clientWidth, hh = Math.round(Math.min(w * 1.1, (w - 32) / 2.7 * 2.5 + 32 + 26 + 50));
      if (Math.abs(box.clientHeight - hh) > 2) box.style.height = `${hh}px`;
    }).observe(box);
  }
  const cSweep = setupCanvas('sweep'), cStrobe = setupCanvas('strobe'), cFloquet = setupCanvas('floquet');

  function niceTicks(lo, hi, n = 5) {
    if (!(hi > lo)) return [lo];
    const raw = (hi - lo) / n, p = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw) || 10 * p;
    const out = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9 * step; v += step) out.push(Math.abs(v) < 1e-12 * step ? 0 : v);
    return out;
  }
  const tickFmt = (v, step) => {
    const d = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
    return minus(v.toFixed(Math.min(d + (String(step).includes('5') && step < 1 ? 1 : 0), 4)));
  };
  /** Axes in rect {x, y, w, h} with data ranges; returns mapping helpers. */
  function axes(ctx, rect, xr, yr, o = {}) {
    const X = (x) => rect.x + (x - xr[0]) / (xr[1] - xr[0]) * rect.w;
    const Y = (y) => rect.y + rect.h - (y - yr[0]) / (yr[1] - yr[0]) * rect.h;
    ctx.save();
    ctx.fillStyle = C.plot; ctx.fillRect(rect.x, rect.y, rect.w, rect.h);
    ctx.font = `11.5px ${SANS}`; ctx.fillStyle = C.graphite; ctx.strokeStyle = C.grid; ctx.lineWidth = 1;
    const yt = o.yticks || niceTicks(yr[0], yr[1], o.ny || 4);
    const ys = yt.length > 1 ? yt[1] - yt[0] : 1;
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    for (const v of yt) {
      const py = Math.round(Y(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(rect.x, py); ctx.lineTo(rect.x + rect.w, py); ctx.stroke();
      ctx.fillText(o.yfmt ? o.yfmt(v) : tickFmt(v, ys), rect.x - 6, py);
    }
    if (!o.noX) {
      const xt = o.xticks || niceTicks(xr[0], xr[1], o.nx || 6);
      const xs = xt.length > 1 ? xt[1] - xt[0] : 1;
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      for (const v of xt) {
        const px = Math.round(X(v)) + 0.5;
        ctx.beginPath(); ctx.moveTo(px, rect.y); ctx.lineTo(px, rect.y + rect.h); ctx.stroke();
        if (!o.noXLabels) ctx.fillText(o.xfmt ? o.xfmt(v) : tickFmt(v, xs), px, rect.y + rect.h + 5);
      }
    }
    ctx.strokeStyle = C.rule; ctx.strokeRect(rect.x + 0.5, rect.y + 0.5, rect.w - 1, rect.h - 1);
    ctx.fillStyle = C.ink; ctx.font = `12px ${SANS}`;
    if (o.ylabel) {
      ctx.save(); ctx.translate(rect.x - (o.ylabelOffset || 42), rect.y + rect.h / 2); ctx.rotate(-Math.PI / 2);
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(o.ylabel, 0, 0); ctx.restore();
    }
    if (o.xlabel) { ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillText(o.xlabel, rect.x + rect.w / 2, rect.y + rect.h + 22); }
    ctx.restore();
    return { X, Y, rect };
  }
  function clip(ctx, rect) { ctx.save(); ctx.beginPath(); ctx.rect(rect.x, rect.y, rect.w, rect.h); ctx.clip(); }

  // ------------------------------------------------------------------ device drawing
  function drawDevice(now) {
    const { ctx, w, h } = cDevice;
    ctx.clearRect(0, 0, w, h);
    const x0 = -0.3, x1 = 7.5, y0 = -1.25, y1 = 6.95;
    const s = Math.min(w / (x1 - x0), h / (y1 - y0));
    const ox = (w - s * (x1 - x0)) / 2, oy = (h - s * (y1 - y0)) / 2;
    const X = (x) => ox + (x - x0) * s, Y = (y) => oy + (y1 - y) * s, L = (l) => l * s;
    const z = sim.z, nd = sys.nd, om = TWO_PI * state.f, t = sim.t;
    const xb = -(state.A / (om * om)) * Math.cos(om * t);
    const bu = Math.min(magU, 0.45 / Math.max(state.A / (om * om), 1e-12));
    const B = xb * bu;
    const theta = z[0], xTip = z[1], phi = nd === 3 ? z[2] : 0, v = z[2 * nd];
    const XT = xTip * magU;
    ctx.lineJoin = 'round'; ctx.lineCap = 'round';

    // ground and rollers
    ctx.save();
    ctx.beginPath(); ctx.rect(X(0.05), Y(-0.40), L(7.1), L(0.22)); ctx.clip();
    ctx.strokeStyle = 'rgba(154,166,178,0.45)'; ctx.lineWidth = 1;
    for (let gx = 0.05 - 0.3; gx < 7.2; gx += 0.12) { ctx.beginPath(); ctx.moveTo(X(gx), Y(-0.62)); ctx.lineTo(X(gx + 0.22), Y(-0.40)); ctx.stroke(); }
    ctx.restore();
    ctx.strokeStyle = C.graphite; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(X(0.05), Y(-0.40)); ctx.lineTo(X(7.15), Y(-0.40)); ctx.stroke();
    for (const rx of [0.5, 1.6, 5.6, 6.7]) {
      const cx = rx + B / 2, ang = -(B / 2) / 0.13;
      ctx.fillStyle = C.base; ctx.strokeStyle = C.graphite; ctx.lineWidth = 0.8;
      ctx.beginPath(); ctx.arc(X(cx), Y(-0.27), L(0.13), 0, TWO_PI); ctx.fill(); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(X(cx), Y(-0.27)); ctx.lineTo(X(cx + 0.12 * Math.cos(ang)), Y(-0.27 + 0.12 * Math.sin(ang))); ctx.stroke();
    }
    // base plate
    const grad = ctx.createLinearGradient(0, Y(0.14), 0, Y(-0.14));
    grad.addColorStop(0, '#e2e5e9'); grad.addColorStop(1, '#b4bac1');
    ctx.fillStyle = grad; ctx.strokeStyle = C.graphite; ctx.lineWidth = 0.8;
    roundRect(ctx, X(0 + B), Y(0.14), L(7.2), L(0.28), 2); ctx.fill(); ctx.stroke();
    // base acceleration arrow
    const acc = Math.cos(om * t);
    ctx.strokeStyle = C.ink; ctx.fillStyle = C.ink; ctx.lineWidth = 1.6;
    arrow(ctx, X(3.35), Y(-0.92), X(3.35 + 0.9 * acc), Y(-0.92), 7);
    ctx.font = `italic ${Math.max(11, L(0.17))}px ${SERIF}`; ctx.textBaseline = 'middle';
    ctx.textAlign = 'left'; ctx.fillStyle = C.graphite;
    ctx.fillText('a(t) = A cos Ωt', X(4.40), Y(-0.92));

    // frame
    ctx.fillStyle = C.frame;
    ctx.fillRect(X(6.45 + B), Y(6.80), L(0.30), L(6.66));
    ctx.fillRect(X(3.55 + B), Y(6.80), L(3.20), L(0.25));
    ctx.fillRect(X(3.80 + B), Y(6.55), L(0.14), L(0.27));

    // load resistor with glow proportional to instantaneous power
    const vmax = recentVmax();
    const glow = vmax > 0 ? Math.min(1, (v * v) / (vmax * vmax)) : 0;
    const rx = 1.05 + B, ry0 = 0.9, ry1 = 2.35;
    if (glow > 0.01) {
      const g = ctx.createRadialGradient(X(rx), Y((ry0 + ry1) / 2), 1, X(rx), Y((ry0 + ry1) / 2), L(0.75));
      g.addColorStop(0, `rgba(227,160,8,${0.55 * glow})`); g.addColorStop(1, 'rgba(227,160,8,0)');
      ctx.fillStyle = g; ctx.fillRect(X(rx - 0.8), Y(ry1 + 0.3), L(1.6), L(ry1 - ry0 + 0.6));
    }
    ctx.strokeStyle = C.ink; ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(X(2.80 + B), Y(0.62)); ctx.lineTo(X(rx), Y(0.62)); ctx.lineTo(X(rx), Y(ry0));
    const zz = 7, zh = (ry1 - ry0 - 0.5) / zz;
    ctx.lineTo(X(rx), Y(ry0 + 0.25));
    for (let k = 0; k < zz; k++) ctx.lineTo(X(rx + (k % 2 ? -0.11 : 0.11)), Y(ry0 + 0.25 + (k + 0.5) * zh));
    ctx.lineTo(X(rx), Y(ry1 - 0.25)); ctx.lineTo(X(rx), Y(ry1)); ctx.lineTo(X(2.0 + B), Y(ry1));
    ctx.lineTo(X(2.0 + B), Y(0.45)); ctx.lineTo(X(2.80 + B), Y(0.45));
    ctx.stroke();
    ctx.font = `italic ${Math.max(11, L(0.2))}px ${SERIF}`; ctx.fillStyle = C.ink; ctx.textAlign = 'right';
    ctx.fillText('R', X(rx - 0.2), Y((ry0 + ry1) / 2));
    ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.font = `${Math.max(12, L(0.17))}px ${SANS}`; ctx.fillStyle = C.ink;
    ctx.fillText(`load voltage ${minus(v.toFixed(Math.abs(v) < 1 ? 3 : 2))} V`, X(-0.12), Y(6.82));
    ctx.fillStyle = C.graphite;
    ctx.fillText(`${(sim.t / sim.T).toFixed(1)} cycles`, X(-0.12), Y(6.82) + Math.max(17, L(0.25)));
    ctx.textBaseline = 'middle';

    // clamp and bimorph
    ctx.fillStyle = C.steeld; ctx.fillRect(X(2.50 + B), Y(0.78), L(0.80), L(0.64));
    const N = 24, Lb = 3.58, yb0 = 0.78, xb0 = 2.89 + B;
    const pts = [];
    for (let k = 0; k <= N; k++) { const sg = k / N; pts.push([xb0 + XT * (3 * sg * sg - sg * sg * sg) / 2, yb0 + Lb * sg]); }
    const strokeBeam = (width, color) => {
      ctx.strokeStyle = color; ctx.lineWidth = L(width); ctx.lineCap = 'butt';
      ctx.beginPath(); pts.forEach(([px, py], k) => (k ? ctx.lineTo(X(px), Y(py)) : ctx.moveTo(X(px), Y(py)))); ctx.stroke();
    };
    strokeBeam(0.21, C.pztd); strokeBeam(0.18, C.pzt); strokeBeam(0.06, C.shim);
    ctx.lineCap = 'round';

    // internal pendulum (behind the tip mass)
    if (state.variant !== 'none') {
      ctx.fillStyle = C.steeld; ctx.fillRect(X(1.74 + B + XT), Y(4.66), L(0.90), L(0.08));
      const pvx = 1.80 + B + XT, pvy = 4.62, l2d = 1.30;
      const dx2 = state.variant === 'free' ? Math.max(-1.1, Math.min(1.1, GEOM.l2 * phi * magU)) : 0;
      const bx2 = pvx + dx2, by2 = pvy - Math.sqrt(l2d * l2d - dx2 * dx2);
      if (state.variant === 'frozen') { // rigid brace to the tip mass
        ctx.strokeStyle = C.steeld; ctx.lineWidth = L(0.05);
        ctx.beginPath(); ctx.moveTo(X(bx2), Y(by2)); ctx.lineTo(X(2.62 + B + XT), Y(4.38)); ctx.stroke();
      }
      ctx.strokeStyle = C.steeld; ctx.lineWidth = L(0.07);
      ctx.beginPath(); ctx.moveTo(X(pvx), Y(pvy)); ctx.lineTo(X(bx2), Y(by2)); ctx.stroke();
      ball(ctx, X(bx2), Y(by2), L(0.36), '#7f97c9', '#3f5584');
      pivot(ctx, X(pvx), Y(pvy), L(0.05));
      label(ctx, 'm₂', X(bx2 - 0.6), Y(by2 + 0.1), L);
    }

    // tip mass and pad
    const tx = 2.60 + B + XT;
    const g2 = ctx.createLinearGradient(0, Y(4.88), 0, Y(4.36));
    g2.addColorStop(0, '#c3cbd3'); g2.addColorStop(1, '#8e9aa6');
    ctx.fillStyle = g2; ctx.strokeStyle = C.steeld; ctx.lineWidth = 0.8;
    roundRect(ctx, X(tx), Y(4.88), L(0.58), L(0.52), 2); ctx.fill(); ctx.stroke();
    label(ctx, 'm', X(tx + 0.29), Y(4.62), L, 'center');
    ctx.fillStyle = C.pad; ctx.fillRect(X(tx + 0.58), Y(4.79), L(0.08), L(0.34));

    // striker pendulum
    const pv1x = 3.87 + B, pv1y = 6.22, l1d = 1.6;
    const dx1 = Math.max(-1.4, Math.min(1.4, GEOM.d1 * theta * magU));
    const bx1 = pv1x + dx1, by1 = pv1y - Math.sqrt(l1d * l1d - dx1 * dx1);
    ctx.strokeStyle = C.steeld; ctx.lineWidth = L(0.075);
    ctx.beginPath(); ctx.moveTo(X(pv1x), Y(pv1y)); ctx.lineTo(X(bx1), Y(by1)); ctx.stroke();
    ball(ctx, X(bx1), Y(by1), L(0.33), '#c6cdd4', '#59636e');
    pivot(ctx, X(pv1x), Y(pv1y), L(0.055));
    label(ctx, 'm₁', X(bx1 + 0.55), Y(by1 - 0.05), L);
    label(ctx, 'θ', X(pv1x - 0.28), Y(pv1y - 0.62), L);

    // tip-deflection arrow
    ctx.strokeStyle = C.ink; ctx.fillStyle = C.ink; ctx.lineWidth = 1.2;
    arrow(ctx, X(2.30 + B), Y(5.12), X(2.88 + B), Y(5.12), 6);
    label(ctx, 'x', X(2.58 + B), Y(5.34), L, 'center');

    // gap dimension
    const padR = tx + 0.66, bobL = bx1 - 0.33;
    const gapNow = -sim.delta(z) * 1e3;
    ctx.strokeStyle = 'rgba(170,180,192,0.8)'; ctx.lineWidth = 0.8;
    ctx.beginPath(); ctx.moveTo(X(padR), Y(4.43)); ctx.lineTo(X(padR), Y(3.92)); ctx.moveTo(X(bobL), Y(4.40)); ctx.lineTo(X(bobL), Y(3.92)); ctx.stroke();
    if (bobL - padR > 0.05) { ctx.lineWidth = 1; dimArrow(ctx, X(padR), X(bobL), Y(4.0)); }
    ctx.font = `${Math.max(11, L(0.155))}px ${SANS}`; ctx.fillStyle = C.ink; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
    ctx.fillText(gapNow < 5e-4 ? 'contact' : `gap ${gapNow.toFixed(2)} mm`, X(Math.max(padR, 3.05 + B)), Y(3.85));

    // impact flashes
    const tNow = now / 1000;
    flashes = flashes.filter((f) => tNow - f.t0 < 0.22);
    for (const f of flashes) {
      const a = 1 - (tNow - f.t0) / 0.22, cx = X(padR), cy = Y(4.62);
      ctx.strokeStyle = `rgba(227,160,8,${a})`; ctx.lineWidth = 2;
      for (let k = 0; k < 8; k++) {
        const an = k * Math.PI / 4 + 0.39, r0 = L(0.1), r1 = L(0.1 + 0.28 * f.size);
        ctx.beginPath(); ctx.moveTo(cx + r0 * Math.cos(an), cy + r0 * Math.sin(an)); ctx.lineTo(cx + r1 * Math.cos(an), cy + r1 * Math.sin(an)); ctx.stroke();
      }
    }
  }
  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }
  function ball(ctx, x, y, r, light, dark) {
    const g = ctx.createRadialGradient(x - r * 0.35, y - r * 0.35, r * 0.1, x, y, r);
    g.addColorStop(0, '#ffffff'); g.addColorStop(0.35, light); g.addColorStop(1, dark);
    ctx.fillStyle = g; ctx.beginPath(); ctx.arc(x, y, r, 0, TWO_PI); ctx.fill();
    ctx.strokeStyle = dark; ctx.lineWidth = 0.8; ctx.stroke();
  }
  function pivot(ctx, x, y, r) {
    ctx.fillStyle = C.ink; ctx.beginPath(); ctx.arc(x, y, r, 0, TWO_PI); ctx.fill();
    ctx.fillStyle = C.white; ctx.beginPath(); ctx.arc(x, y, r * 0.4, 0, TWO_PI); ctx.fill();
  }
  function label(ctx, text, x, y, L, align = 'center') {
    ctx.font = `italic ${Math.max(12, L(0.21))}px ${SERIF}`; ctx.fillStyle = C.ink;
    ctx.textAlign = align; ctx.textBaseline = 'middle'; ctx.fillText(text, x, y);
  }
  function smallLabel(ctx, text, x, y, L) {
    ctx.font = `${Math.max(10.5, L(0.14))}px ${SANS}`; ctx.fillStyle = C.graphite;
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(text, x, y);
  }
  function arrow(ctx, xa, ya, xb, yb, head) {
    const len = Math.hypot(xb - xa, yb - ya);
    ctx.beginPath(); ctx.moveTo(xa, ya); ctx.lineTo(xb, yb); ctx.stroke();
    if (len < 2) return;
    const ux = (xb - xa) / len, uy = (yb - ya) / len, hl = Math.min(head, len * 0.6);
    ctx.beginPath(); ctx.moveTo(xb, yb); ctx.lineTo(xb - hl * ux - hl * 0.55 * uy, yb - hl * uy + hl * 0.55 * ux);
    ctx.lineTo(xb - hl * ux + hl * 0.55 * uy, yb - hl * uy - hl * 0.55 * ux); ctx.closePath(); ctx.fill();
  }
  function dimArrow(ctx, xa, xb, y) {
    ctx.fillStyle = 'rgba(170,180,192,0.9)'; ctx.strokeStyle = 'rgba(170,180,192,0.9)';
    arrow(ctx, (xa + xb) / 2, y, xa, y, 5); arrow(ctx, (xa + xb) / 2, y, xb, y, 5);
  }
  function recentVmax() {
    let m = 0; for (let j = 0; j < hist.n; j++) m = Math.max(m, Math.abs(hist.v[j])); return m;
  }

  // ------------------------------------------------------------------ time series
  function drawSeries() {
    const { ctx, w, h } = cSeries;
    ctx.clearRect(0, 0, w, h);
    if (hist.n < 2) return;
    const T = sim.T, tEnd = hist.t[histAt(hist.n - 1)], tStart = tEnd - 6 * T;
    const ml = 58, mr = 14, mt = 14, mb = 40, gapv = 22;
    const ph = (h - mt - mb - gapv) / 2;
    const r1 = { x: ml, y: mt, w: w - ml - mr, h: ph }, r2 = { x: ml, y: mt + ph + gapv, w: w - ml - mr, h: ph };
    let dmin = 0, vmax = 0;
    for (let j = 0; j < hist.n; j++) { const k = histAt(j); if (hist.t[k] < tStart) continue; dmin = Math.min(dmin, hist.d[k]); vmax = Math.max(vmax, Math.abs(hist.v[k])); }
    const gmm = state.gapmm;
    const lo = Math.min(-gmm * 1.05, dmin * 1e3 * 1.05), hi = 0.08 * (0 - lo);
    const xr = [-6, 0];
    const a1 = axes(ctx, r1, xr, [lo, hi], { ylabel: 'δ (mm)', noXLabels: true, ny: 4 });
    const vm = Math.max(vmax * 1.1, 1e-3);
    const a2 = axes(ctx, r2, xr, [-vm, vm], { ylabel: 'v (V)', xlabel: 'time before now (forcing cycles)', ny: 4,
      xfmt: (v) => (v === 0 ? 'now' : minus(String(v))) });
    // contact line
    ctx.strokeStyle = C.ink; ctx.lineWidth = 1; ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(r1.x, a1.Y(0)); ctx.lineTo(r1.x + r1.w, a1.Y(0)); ctx.stroke(); ctx.setLineDash([]);
    ctx.font = `11.5px ${SANS}`; ctx.fillStyle = C.graphite; ctx.textAlign = 'right'; ctx.textBaseline = 'bottom';
    ctx.fillText('contact', r1.x + r1.w - 6, a1.Y(0) - 3);
    const line = (a, rect, arr, scale, color) => {
      clip(ctx, rect);
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
      let first = true;
      for (let j = 0; j < hist.n; j++) {
        const k = histAt(j); if (hist.t[k] < tStart - T / 256) continue;
        const px = a.X((hist.t[k] - tEnd) / T), py = a.Y(arr[k] * scale);
        if (first) { ctx.moveTo(px, py); first = false; } else ctx.lineTo(px, py);
      }
      ctx.stroke(); ctx.restore();
    };
    line(a1, r1, hist.d, 1e3, C.cobalt);
    line(a2, r2, hist.v, 1, C.green);
    // impact ticks
    ctx.strokeStyle = C.ink; ctx.lineWidth = 1.5;
    for (let k = sim.impacts.length - 1; k >= 0; k--) {
      const ti = sim.impacts[k].t; if (ti < tStart) break;
      const px = a1.X((ti - tEnd) / T);
      ctx.beginPath(); ctx.moveTo(px, a1.Y(0) - 6); ctx.lineTo(px, a1.Y(0) + 6); ctx.stroke();
    }
  }

  // ------------------------------------------------------------------ line-circle geometry
  function drawCircle() {
    const { ctx, w, h } = cCircle;
    ctx.clearRect(0, 0, w, h);
    const st = theory.st, K = st.K, r = st.r;
    const xmin = -1.3, xmax = Math.max(1.4, Math.min(r + 0.35, 3.5)), ymin = -1.25, ymax = 1.25;
    const side = false;              // legend below the plot
    const legendW = side ? 150 : 0, legendH = side ? 0 : 48;
    const m = 16;
    const sc = Math.min((w - 2 * m - legendW) / (xmax - xmin), (h - 2 * m - 26 - legendH) / (ymax - ymin));
    const cx0 = m + 8, cy0 = m;
    const X = (x) => cx0 + (x - xmin) * sc, Y = (y) => cy0 + (ymax - y) * sc;
    const rect = { x: X(xmin), y: Y(ymax), w: (xmax - xmin) * sc, h: (ymax - ymin) * sc };
    ctx.fillStyle = C.plot; ctx.fillRect(rect.x, rect.y, rect.w, rect.h);
    ctx.strokeStyle = C.rule; ctx.strokeRect(rect.x + 0.5, rect.y + 0.5, rect.w - 1, rect.h - 1);
    clip(ctx, rect);
    ctx.strokeStyle = C.grid; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(X(xmin), Y(0)); ctx.lineTo(X(xmax), Y(0)); ctx.moveTo(X(0), Y(ymin)); ctx.lineTo(X(0), Y(ymax)); ctx.stroke();
    ctx.strokeStyle = C.graphite; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(X(0), Y(0), sc, 0, TWO_PI); ctx.stroke();
    // shade j <= 0 (no approach, no impact)
    ctx.fillStyle = 'rgba(154,166,178,0.06)'; ctx.fillRect(rect.x, Y(0), rect.w, Y(ymin) - Y(0));
    ctx.strokeStyle = C.ink; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(X(r + K * ymin), Y(ymin)); ctx.lineTo(X(r + K * ymax), Y(ymax)); ctx.stroke();
    if (isFinite(st.Jenv) && st.Jenv > 0) {
      ctx.fillStyle = 'rgba(154,166,178,0.6)';
      for (const im of sim.impacts.slice(-16)) { const j = im.J / st.Jenv; ctx.beginPath(); ctx.arc(X(r + K * j), Y(j), 4.5, 0, TWO_PI); ctx.fill(); }
    }
    const pt = (j, color) => {
      if (!isFinite(j)) return;
      ctx.setLineDash([3, 3]); ctx.strokeStyle = color; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(X(0), Y(j)); ctx.lineTo(X(r + K * j), Y(j)); ctx.stroke(); ctx.setLineDash([]);
      ctx.beginPath(); ctx.arc(X(r + K * j), Y(j), 6, 0, TWO_PI);
      if (j > 0) { ctx.fillStyle = color; ctx.strokeStyle = C.plot; ctx.lineWidth = 2; ctx.fill(); ctx.stroke(); }
      else { ctx.fillStyle = C.plot; ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.fill(); ctx.stroke(); }
    };
    pt(st.jL, C.orange); pt(st.jU, C.cobalt);
    ctx.fillStyle = C.ink; ctx.beginPath(); ctx.arc(X(r), Y(0), 4, 0, TWO_PI); ctx.fill();
    ctx.restore();
    ctx.font = `12px ${SANS}`; ctx.fillStyle = C.ink; ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    ctx.fillText('r', X(r) + 9, Y(0) + 4);
    ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.fillStyle = C.graphite;
    const regimeText = { unique: 'one impacting orbit', two: 'two impacting orbits', none: 'no impacting orbit', grazing: 'grazing' }[st.regime];
    ctx.fillText(`K = ${minus(sig(K, 3))}    r = ${sig(r, 3)}    ${regimeText}`, rect.x, rect.y + rect.h + 18);
    let lx = side ? rect.x + rect.w + 16 : rect.x, ly = side ? rect.y + 14 : rect.y + rect.h + 40;
    const key = (draw, text) => {
      draw(lx + 5, ly - 4); ctx.fillStyle = C.ink; ctx.fillText(text, lx + 16, ly);
      if (side) ly += 18; else lx += 16 + ctx.measureText(text).width + 16;
    };
    const dotk = (color, hollow) => (x, y) => {
      ctx.beginPath(); ctx.arc(x, y, 5, 0, TWO_PI);
      if (hollow) { ctx.fillStyle = C.plot; ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.fill(); ctx.stroke(); } else { ctx.fillStyle = color; ctx.fill(); }
    };
    ctx.font = `11.5px ${SANS}`;
    if (isFinite(st.jU)) key(dotk(C.cobalt, !(st.jU > 0)), `j₊ = ${minus(sig(st.jU, 3))}`);
    if (isFinite(st.jL)) key(dotk(C.orange, !(st.jL > 0)), `j₋ = ${minus(sig(st.jL, 3))}`);
    key(dotk('rgba(154,166,178,0.6)', false), 'simulated');
    if ((isFinite(st.jU) && st.jU <= 0) || (isFinite(st.jL) && st.jL <= 0)) {
      if (!side) { lx = rect.x; ly += 18; }
      ctx.fillStyle = C.graphite; ctx.fillText('hollow: j ≤ 0, not an impact', lx, ly);
    }
  }

  // ------------------------------------------------------------------ stroboscopic section
  function drawStrobe() {
    const { ctx, w, h } = cStrobe;
    ctx.clearRect(0, 0, w, h);
    const S = sim.strobe.slice(-300);
    const T = sim.T;
    let dmin = -state.gapmm, ddmin = 0, ddmax = 0;
    const tEnd = hist.n ? hist.t[histAt(hist.n - 1)] : 0;
    const pts = [];
    for (let j = 0; j < hist.n; j++) { const k = histAt(j); if (hist.t[k] >= tEnd - T) pts.push([hist.d[k] * 1e3, hist.dd[k] * 1e3]); }
    for (const [a, b] of pts) { dmin = Math.min(dmin, a); ddmin = Math.min(ddmin, b); ddmax = Math.max(ddmax, b); }
    const sp = S.map((z) => [sim.delta(z) * 1e3, sim.deltaDot(z) * 1e3]);
    for (const [a, b] of sp) { dmin = Math.min(dmin, a); ddmin = Math.min(ddmin, b); ddmax = Math.max(ddmax, b); }
    const pad = 0.08 * (ddmax - ddmin || 1);
    const rect = { x: 62, y: 14, w: w - 62 - 14, h: h - 14 - 42 };
    const a = axes(ctx, rect, [dmin * 1.06, -0.06 * dmin], [ddmin - pad, ddmax + pad], { xlabel: 'δ (mm)', ylabel: 'dδ/dt (mm/s)', ny: 5, nx: 5, ylabelOffset: 46 });
    clip(ctx, rect);
    ctx.strokeStyle = C.ink; ctx.setLineDash([4, 3]); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(a.X(0), rect.y); ctx.lineTo(a.X(0), rect.y + rect.h); ctx.stroke(); ctx.setLineDash([]);
    ctx.strokeStyle = 'rgba(106,142,245,0.45)'; ctx.lineWidth = 1.5; ctx.beginPath();
    pts.forEach(([x, y], k) => (k ? ctx.lineTo(a.X(x), a.Y(y)) : ctx.moveTo(a.X(x), a.Y(y)))); ctx.stroke();
    sp.forEach(([x, y], k) => {
      const al = 0.15 + 0.85 * (k + 1) / sp.length;
      ctx.fillStyle = `rgba(230,235,241,${al})`; ctx.beginPath(); ctx.arc(a.X(x), a.Y(y), k === sp.length - 1 ? 4.5 : 3, 0, TWO_PI); ctx.fill();
    });
    ctx.restore();
  }

  // ------------------------------------------------------------------ Floquet multipliers
  function drawFloquet() {
    const { ctx, w, h } = cFloquet;
    ctx.clearRect(0, 0, w, h);
    const orbs = theory.orbits;
    let R = 1.3;
    for (const o of orbs) for (const [re, im] of o.mult) R = Math.max(R, 1.12 * Math.hypot(re, im));
    R = Math.min(R, 6);
    const side = Math.min(w - 60, h - 50);
    const rect = { x: (w - side) / 2 + 10, y: 12, w: side, h: side };
    const a = axes(ctx, rect, [-R, R], [-R, R], { xlabel: 'Re μ', ylabel: 'Im μ', nx: 4, ny: 4, ylabelOffset: 40 });
    clip(ctx, rect);
    ctx.strokeStyle = C.graphite; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(a.X(0), a.Y(0), a.X(1) - a.X(0), 0, TWO_PI); ctx.stroke();
    for (const o of orbs) {
      const col = o.branch === 'upper' ? C.cobalt : C.orange;
      for (const [re, im] of o.mult) {
        ctx.fillStyle = col; ctx.strokeStyle = C.plot; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(a.X(re), a.Y(im), 5.5, 0, TWO_PI); ctx.fill(); ctx.stroke();
      }
    }
    ctx.restore();
    ctx.font = `11.5px ${SANS}`; ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
    let ly = rect.y + 18;
    if (!orbs.length) {
      ctx.fillStyle = C.graphite; ctx.fillText('No period-one impacting orbit here.', rect.x + 10, ly);
    }
    for (const o of orbs) {
      const col = o.branch === 'upper' ? C.cobalt : C.orange;
      ctx.fillStyle = col; ctx.beginPath(); ctx.arc(rect.x + 15, ly - 4, 5, 0, TWO_PI); ctx.fill();
      ctx.fillStyle = C.ink;
      ctx.fillText(`${o.branch} branch, max |μ| = ${sig(o.rho, 4)}`, rect.x + 25, ly); ly += 17;
    }
  }

  // ------------------------------------------------------------------ frequency sweep
  const F0 = 1.0, F1 = 4.5, NF = 281;
  let sweepHover = null;
  function startSweep() {
    if (sweepJob) cancelAnimationFrame(sweepJob);
    sweepRows = new Array(NF).fill(null);
    const s = sys, A = state.A;
    let k = 0;
    const chunk = () => {
      const t0 = performance.now();
      while (k < NF && performance.now() - t0 < 12) {
        const f = F0 + (F1 - F0) * k / (NF - 1);
        const { st, orbits } = core.periodOne(s, A, TWO_PI * f, 240);
        const row = { f, Jenv: st.Jenv, K: st.K, r: st.r, Pfree: st.Pfree, upper: null, lower: null };
        for (const o of orbits) row[o.branch] = { J: o.J, P: o.P, admissible: o.admissible, stable: o.rho < 1 };
        sweepRows[k++] = row;
      }
      cSweep.dirty = true;
      sweepJob = k < NF ? requestAnimationFrame(chunk) : null;
    };
    sweepJob = requestAnimationFrame(chunk);
  }
  function runSimSweep() {
    if (simSweepJob) { clearTimeout(simSweepJob); simSweepJob = null; }
    const nf = 141, s = sys, A = state.A;
    const sig0 = paramSignature();
    simSweep = { sig: sig0, pts: [] };
    let k = 0;
    el.simSweep.disabled = true;
    const one = () => {
      if (!simSweep || simSweep.sig !== sig0) { el.simSweep.disabled = false; return; }
      const f = F0 + (F1 - F0) * k / (nf - 1), om = TWO_PI * f;
      const sm = new core.Simulator(s, A, om, { stepsPerPeriod: 128 });
      sm.run(150 * sm.N);
      const tEnd = sm.t, J = sm.impacts.filter((im) => im.t > tEnd - 10 * sm.T).map((im) => im.J);
      simSweep.pts.push({ f, J, P: sm.meanPower(10), m: sm.periodicity(8, 1e-4) });
      k++;
      el.sweepProgress.textContent = k < nf ? `Simulating ${k} of ${nf} frequencies` : `Done: ${nf} frequencies, 150 cycles each from rest`;
      cSweep.dirty = true;
      if (k < nf) simSweepJob = setTimeout(one, 0); else { simSweepJob = null; el.simSweep.disabled = false; }
    };
    one();
  }
  const paramSignature = () => [state.variant, state.A, state.e, state.gapmm, state.R].join('|');

  function drawSweep() {
    const { ctx, w, h } = cSweep;
    ctx.clearRect(0, 0, w, h);
    const rows = sweepRows.filter(Boolean);
    const ml = 66, mr = 16, mt = w < 640 ? 66 : 34, mb = 44, gapv = 26;
    const ph = (h - mt - mb - gapv) / 2;
    const r1 = { x: ml, y: mt, w: w - ml - mr, h: ph }, r2 = { x: ml, y: mt + ph + gapv, w: w - ml - mr, h: ph };
    const ss = simSweep && simSweep.sig === paramSignature() ? simSweep.pts : [];
    let Jmax = 0, Pmax = 0;
    for (const r of rows) {
      if (r.upper && r.upper.admissible) { Jmax = Math.max(Jmax, r.upper.J); Pmax = Math.max(Pmax, r.upper.P); }
      if (r.lower && r.lower.admissible) Jmax = Math.max(Jmax, r.lower.J);
    }
    for (const p of ss) { for (const J of p.J) Jmax = Math.max(Jmax, J); if (isFinite(p.P)) Pmax = Math.max(Pmax, p.P); }
    if (!(Jmax > 0)) for (const r of rows) Jmax = Math.max(Jmax, Math.min(r.Jenv, 1));
    if (!(Pmax > 0)) for (const r of rows) if (r.r > 1) Pmax = Math.max(Pmax, r.Pfree);
    Jmax = (Jmax || 1e-3) * 1.15 * 1e3; Pmax = (Pmax || 1e-6) * 1.15 * 1e6;
    const xr = [F0, F1];
    const a1 = axes(ctx, r1, xr, [0, Jmax], { ylabel: 'J (mN s)', noXLabels: true, ny: 4, ylabelOffset: 50 });
    const a2 = axes(ctx, r2, xr, [0, Pmax], { ylabel: 'P (µW)', xlabel: 'forcing frequency (Hz)', ny: 4, ylabelOffset: 50 });
    const status = (b) => (!b ? null : !b.admissible ? 'inadm' : b.stable ? 'valid' : 'unstable');
    const styleFor = (stt) => (stt === 'valid' ? [2, []] : stt === 'unstable' ? [1.6, [6, 4]] : [1.4, [1.5, 3.5]]);
    const branchLine = (a, rect, key, val, color) => {
      clip(ctx, rect);
      for (let k = 1; k < rows.length; k++) {
        const p = rows[k - 1][key], q = rows[k][key];
        if (!p || !q) continue;
        const sp = status(p), sq = status(q);
        const stt = sp === sq ? sp : (sp === 'inadm' || sq === 'inadm') ? 'inadm' : 'unstable';
        const [lw, dash] = styleFor(stt);
        ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.setLineDash(dash); ctx.globalAlpha = stt === 'inadm' ? 0.7 : 1;
        ctx.beginPath(); ctx.moveTo(a.X(rows[k - 1].f), a.Y(val(p))); ctx.lineTo(a.X(rows[k].f), a.Y(val(q))); ctx.stroke();
      }
      ctx.setLineDash([]); ctx.globalAlpha = 1; ctx.restore();
    };
    // envelope
    clip(ctx, r1);
    ctx.strokeStyle = C.neutral; ctx.lineWidth = 1.5; ctx.beginPath();
    rows.forEach((r, k) => (k ? ctx.lineTo(a1.X(r.f), a1.Y(r.Jenv * 1e3)) : ctx.moveTo(a1.X(r.f), a1.Y(r.Jenv * 1e3)))); ctx.stroke();
    ctx.restore();
    // simulated sweep
    clip(ctx, r1);
    ctx.fillStyle = 'rgba(154,166,178,0.8)';
    for (const p of ss) for (const J of p.J) { ctx.beginPath(); ctx.arc(a1.X(p.f), a1.Y(J * 1e3), 2.2, 0, TWO_PI); ctx.fill(); }
    ctx.restore();
    clip(ctx, r2);
    for (const p of ss) {
      if (!isFinite(p.P)) continue;
      ctx.beginPath(); ctx.arc(a2.X(p.f), a2.Y(p.P * 1e6), 3.2, 0, TWO_PI);
      if (p.m === 1) { ctx.fillStyle = C.graphite; ctx.fill(); } else { ctx.strokeStyle = C.graphite; ctx.lineWidth = 1.2; ctx.stroke(); }
    }
    ctx.restore();
    branchLine(a1, r1, 'lower', (b) => b.J * 1e3, C.orange);
    branchLine(a1, r1, 'upper', (b) => b.J * 1e3, C.cobalt);
    // saturation markers K = -r on the upper branch
    clip(ctx, r1);
    for (let k = 1; k < rows.length; k++) {
      const p = rows[k - 1], q = rows[k];
      const sp = p.K + p.r, sq = q.K + q.r;
      if (!p.upper || !q.upper || !(sp * sq < 0)) continue;
      const u = sp / (sp - sq), f = p.f + u * (q.f - p.f), J = (p.Jenv + u * (q.Jenv - p.Jenv)) * 1e3;
      diamond(ctx, a1.X(f), a1.Y(J), 5.5);
    }
    ctx.restore();
    // impact-free power where it exists (r > 1)
    clip(ctx, r2);
    ctx.strokeStyle = C.neutral; ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]);
    let on = false; ctx.beginPath();
    for (const r of rows) {
      if (r.r > 1) { const px = a2.X(r.f), py = a2.Y(r.Pfree * 1e6); if (on) ctx.lineTo(px, py); else ctx.moveTo(px, py); on = true; } else on = false;
    }
    ctx.stroke(); ctx.setLineDash([]); ctx.restore();
    branchLine(a2, r2, 'lower', (b) => b.P * 1e6, C.orange);
    branchLine(a2, r2, 'upper', (b) => b.P * 1e6, C.cobalt);
    // current frequency
    for (const [a, rect] of [[a1, r1], [a2, r2]]) {
      ctx.strokeStyle = C.ink; ctx.lineWidth = 1; ctx.setLineDash([2, 3]);
      ctx.beginPath(); ctx.moveTo(a.X(state.f) + 0.5, rect.y); ctx.lineTo(a.X(state.f) + 0.5, rect.y + rect.h); ctx.stroke(); ctx.setLineDash([]);
    }
    // legend (top)
    ctx.font = `11.5px ${SANS}`; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
    let lx = r1.x, ly = 14;
    const item = (draw, text) => {
      const wd = 24 + ctx.measureText(text).width + 18;
      if (lx + wd - 18 > w - 4 && lx > r1.x) { lx = r1.x; ly += 16; }
      draw(lx, ly); ctx.fillStyle = C.ink; ctx.fillText(text, lx + 24, ly); lx += wd;
    };
    const seg = (color, dash, lw = 2) => (x, y) => { ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + 18, y); ctx.stroke(); ctx.setLineDash([]); };
    item(seg(C.cobalt, []), 'upper branch');
    item(seg(C.orange, []), 'lower branch');
    item(seg(C.neutral, [], 1.5), 'envelope J_env');
    item(seg(C.neutral, [5, 4], 1.5), 'impact-free power');
    item((x, y) => diamond(ctx, x + 9, y, 5), 'saturation');
    if (ss.length) {
      item((x, y) => { ctx.fillStyle = C.graphite; ctx.beginPath(); ctx.arc(x + 9, y, 3.2, 0, TWO_PI); ctx.fill(); }, 'from rest: settled period one');
      item((x, y) => { ctx.strokeStyle = C.graphite; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(x + 9, y, 3.2, 0, TWO_PI); ctx.stroke(); }, 'other motion');
    }
    // hover
    if (sweepHover && rows.length) {
      const f = F0 + (sweepHover.x - r1.x) / r1.w * (F1 - F0);
      if (f >= F0 && f <= F1) {
        ctx.strokeStyle = 'rgba(230,235,241,0.35)'; ctx.lineWidth = 1;
        for (const rect of [r1, r2]) { ctx.beginPath(); ctx.moveTo(sweepHover.x + 0.5, rect.y); ctx.lineTo(sweepHover.x + 0.5, rect.y + rect.h); ctx.stroke(); }
        const row = rows.reduce((b, r) => (Math.abs(r.f - f) < Math.abs(b.f - f) ? r : b), rows[0]);
        const lines = [`<b>${row.f.toFixed(3)} Hz</b>`];
        const bl = (b, name, color) => {
          if (!b) return;
          const stt = status(b);
          lines.push(`<span class="sw" style="border-color:${color}"></span>${name}: J ${fmtJ(b.J)}, P ${fmtP(b.P)}, ${stt === 'valid' ? 'stable' : stt === 'unstable' ? 'unstable' : 'gap violated'}`);
        };
        bl(row.upper, 'upper', C.cobalt); bl(row.lower, 'lower', C.orange);
        lines.push(`J_env ${fmtJ(row.Jenv)}, K ${minus(sig(row.K, 3))}, r ${sig(row.r, 3)}`);
        if (row.r > 1) lines.push(`impact-free power ${fmtP(row.Pfree)}`);
        el.tip.innerHTML = lines.join('<br>');
        el.tip.style.display = 'block';
        const tw = el.tip.offsetWidth;
        el.tip.style.left = `${Math.min(Math.max(sweepHover.x + 12, 4), w - tw - 4)}px`;
        el.tip.style.top = `${sweepHover.y > h / 2 ? 40 : h / 2 + 10}px`;
        if (sweepHover.x + 12 + tw > w) el.tip.style.left = `${Math.max(4, sweepHover.x - tw - 12)}px`;
      } else el.tip.style.display = 'none';
    } else el.tip.style.display = 'none';
    cSweep.layout = r1;
  }
  function diamond(ctx, x, y, r) {
    ctx.fillStyle = C.ink; ctx.strokeStyle = C.plot; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y); ctx.closePath(); ctx.fill(); ctx.stroke();
  }
  cSweep.cv.addEventListener('pointermove', (ev) => {
    const b = cSweep.cv.getBoundingClientRect(); sweepHover = { x: ev.clientX - b.left, y: ev.clientY - b.top }; cSweep.dirty = true;
  });
  cSweep.cv.addEventListener('pointerleave', () => { sweepHover = null; cSweep.dirty = true; });
  cSweep.cv.addEventListener('click', (ev) => {
    const r1 = cSweep.layout; if (!r1) return;
    const b = cSweep.cv.getBoundingClientRect();
    const f = F0 + (ev.clientX - b.left - r1.x) / r1.w * (F1 - F0);
    if (f < F0 || f > F1) return;
    el.f.value = (Math.round(f / 0.005) * 0.005).toFixed(3);
    onParam('f');
  });

  // ------------------------------------------------------------------ readout
  function updateReadout() {
    const xl = GEOM.x_lim;
    const nImp = sim.impactCounts.slice(-20);
    const cycles = sim.energy.length;
    const settled = cycles >= 20;
    const valid = theory.orbits.filter((o) => o.valid);
    const best = valid[0] || null;
    const per = sim.periodicity();
    const set = (id, html) => { const e = $(id); if (e.innerHTML !== html) e.innerHTML = html; };
    if (nImp.length) {
      const lo = Math.min(...nImp), hi = Math.max(...nImp);
      set('r-n-sim', lo === hi ? String(lo) : `${lo} to ${hi}`);
    } else set('r-n-sim', '–');
    set('r-n-th', best ? '1' : theory.orbits.length ? '1 (not realisable)' : '–');
    // impulses of the last cycle
    const lastJ = sim.impacts.filter((im) => im.t > sim.t - sim.T).map((im) => im.J);
    set('r-J-sim', lastJ.length ? lastJ.slice(0, 3).map(fmtJ).join(', ') + (lastJ.length > 3 ? ', …' : '') : 'no impact in the last cycle');
    const orbTxt = (o) => `${fmtJ(o.J)} (${o.branch})`;
    set('r-J-th', theory.orbits.length ? theory.orbits.map(orbTxt).join('<br>') : 'no impacting orbit');
    set('r-P-sim', cycles ? fmtP(sim.meanPower(20)) : '–');
    set('r-P-th', best ? fmtP(best.P) : theory.orbits.length ? theory.orbits.map((o) => fmtP(o.P)).join(', ') + ' (not realisable)' : `${fmtP(theory.st.Pfree)} (impact-free)`);
    const xs = sim.xmaxHist.slice(-20);
    const xsim = xs.length ? Math.max(...xs) / xl : NaN;
    const flag = (r) => (r > 1 ? `<span class="flag-warn">${pct(r)}, beyond the limit</span>` : pct(r));
    set('r-x-sim', isFinite(xsim) ? flag(xsim) : '–');
    set('r-x-th', best ? flag(best.xmax / xl) : '–');
    let mot = !settled ? `settling (${cycles} cycles)` : per ? `period ${per}` : 'not periodic (yet)';
    if (sim.contact) mot += ', in contact';
    set('r-mot-sim', mot);
    const desc = (o) => `${o.branch}: ${o.admissible ? 'gap respected' : 'gap violated'}, ${o.rho < 1 ? 'stable' : 'unstable'}`;
    set('r-mot-th', theory.orbits.length ? theory.orbits.map(desc).join('<br>') : '–');
    const st = theory.st;
    const regime = { unique: 'One period-one impacting orbit exists, because the impact-free motion would cross the gap (r < 1).',
      two: 'Two period-one impacting orbits coexist (r > 1, beyond the fold); the impact-free motion is also possible.',
      none: 'No period-one impacting orbit exists; the impact-free motion stays clear of the gap or the line misses the circle.',
      grazing: 'The impact-free motion just grazes the striker (r = 1).' }[st.regime];
    const satDist = st.K + st.r;
    const html = `<p>${regime}</p>` +
      `<p class="theory-line">Λ = ${sig(st.Lambda, 3)}, b = ${sig(st.b, 3)}, K = ${minus(sig(st.K, 3))}, r = ${sig(st.r, 3)}, J<sub>env</sub> = ${fmtJ(st.Jenv)}</p>` +
      `<p class="theory-line">Distance from saturation K + r = ${minus(sig(satDist, 3))}${Math.abs(satDist) < 0.05 ? ' (close to saturation)' : ''}</p>` +
      `<p class="theory-line">Elapsed ${cycles} cycles since the last restart or parameter change.</p>`;
    if (el.status.innerHTML !== html) el.status.innerHTML = html;
    el.caption.innerHTML = `<b>(a)</b> The device in the moving frame. Displacements are magnified ${Math.round(magU / 39.9)} times; the dimension line shows the current gap between pad and striker, and the resistor glows with the instantaneous power.`;
    // keep the drawing inside its frame
    let amp = 0;
    const nd = sys.nd;
    amp = Math.max(Math.abs(sim.z[1]), GEOM.d1 * Math.abs(sim.z[0]), nd === 3 ? GEOM.l2 * Math.abs(sim.z[2]) : 0);
    if (amp * magU > 1.25) magU = 1.0 / amp;
  }

  // ------------------------------------------------------------------ controls
  function syncOutputs() {
    el.fOut.textContent = `${state.f.toFixed(3)} Hz`;
    el.AOut.textContent = `${sig(state.A, 3)} m/s²`;
    el.eOut.textContent = state.e.toFixed(2);
    el.gapOut.textContent = `${state.gapmm.toFixed(2)} mm`;
    el.ROut.textContent = fmtR(state.R);
  }
  let theoryTimer = null;
  function onParam(which) {
    state.f = parseFloat(el.f.value);
    state.A = logMap(+el.A.value, A_MIN, A_MAX);
    state.e = parseFloat(el.e.value);
    state.gapmm = parseFloat(el.gap.value);
    state.R = logMap(+el.R.value, R_MIN, R_MAX);
    syncOutputs();
    if (which !== 'f') rebuildSystem();
    recomputeTheory();
    newSimulator(true);
    if (which === 'gap') resetMagnification();
    drawFloquet();
    clearTimeout(theoryTimer);
    if (which !== 'f') theoryTimer = setTimeout(startSweep, 120);
    cSweep.dirty = true;
  }
  for (const id of ['f', 'A', 'e', 'gap', 'R']) el[id].addEventListener('input', () => onParam(id));
  document.querySelectorAll('input[name=variant]').forEach((r) => r.addEventListener('change', () => {
    state.variant = r.value; rebuildSystem(); recomputeTheory(); newSimulator(false); resetMagnification(); drawFloquet(); startSweep();
  }));
  el.play.addEventListener('click', () => { state.playing = !state.playing; el.play.textContent = state.playing ? 'Pause' : 'Play'; });
  el.restart.addEventListener('click', () => { newSimulator(false); resetMagnification(); });
  el.onOrbit.addEventListener('click', () => {
    const o = theory.orbits.find((x) => x.valid) || theory.orbits.find((x) => x.admissible);
    if (!o) return;
    newSimulator(false); sim.startOnOrbit(o); resetMagnification();
  });
  el.skip.addEventListener('click', () => {
    const n = 200 * sim.N, keep = 6 * sim.N;
    sim.run(n - keep); sim.run(keep, record); lastImpactSeen = sim.t;
  });
  el.speed.addEventListener('change', () => { state.speed = parseFloat(el.speed.value); });
  el.simSweep.addEventListener('click', runSimSweep);

  // ------------------------------------------------------------------ main loop
  let lastTs = null, stepAcc = 0, lastReadout = 0;
  function frame(ts) {
    if (lastTs === null) lastTs = ts;
    const dt = Math.min(0.05, (ts - lastTs) / 1000); lastTs = ts;
    if (state.playing) {
      stepAcc += dt * state.speed / sim.h;
      let n = Math.floor(stepAcc); stepAcc -= n;
      n = Math.min(n, 3000);
      if (n > 0) {
        sim.run(n, record);
        for (let k = sim.impacts.length - 1; k >= 0 && sim.impacts[k].t > lastImpactSeen; k--) {
          if (flashes.length < 6) flashes.push({ t0: ts / 1000, size: Math.min(1.4, 0.5 + sim.impacts[k].J / Math.max(theory.st.Jenv, 1e-9)) });
        }
        if (sim.impacts.length) lastImpactSeen = sim.impacts[sim.impacts.length - 1].t;
      }
    }
    drawDevice(ts); drawSeries(); drawCircle(); drawStrobe();
    if (cSweep.dirty) { drawSweep(); cSweep.dirty = false; }
    if (cFloquet.dirty) { drawFloquet(); cFloquet.dirty = false; }
    if (ts - lastReadout > 250) { updateReadout(); lastReadout = ts; }
    requestAnimationFrame(frame);
  }

  // ------------------------------------------------------------------ start
  document.getElementById('v-frozen').checked = true;
  el.play.textContent = state.playing ? 'Pause' : 'Play';
  syncOutputs();
  rebuildSystem(); recomputeTheory(); newSimulator(false); resetMagnification();
  startSweep();
  updateReadout();
  const start = () => requestAnimationFrame(frame);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(start); else start();
  window.SlingshotApp = { state, get sim() { return sim; }, get theory() { return theory; }, runSimSweep };
})();
