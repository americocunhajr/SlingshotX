/*
 * SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer
 * Author: Americo Cunha Jr <americo@lncc.br>
 *         LNCC (Petropolis) and UERJ (Rio de Janeiro), Brazil
 * Copyright (c) 2026 Americo Cunha Jr. Released under the MIT License (see LICENSE).
 * https://github.com/americocunhajr/SlingshotX
 */
// Node tests of the web core against the Python reference (run: node simulator/test/run-tests.js)
const path = require('path');
const fs = require('fs');
const core = require(path.join(__dirname, '..', 'slingshot-core.js'));
global.window = {};
require(path.join(__dirname, '..', 'model-data.js'));
const MODEL = global.window.SLINGSHOT_MODEL;
let fails = 0;
const check = (cond, msg) => { if (!cond) { fails++; console.log('FAIL', msg); } };
const rel = (a, b) => Math.abs(a - b) / Math.max(Math.abs(b), 1e-300);

// linear algebra
for (const c of JSON.parse(fs.readFileSync(path.join(__dirname, 'linalg.json')))) {
  const E = core.expm(c.A.map((r) => r.map((v) => v * 0.3)));
  let err = 0, nrm = 0;
  E.forEach((r, i) => r.forEach((v, j) => { err = Math.max(err, Math.abs(v - c.expm[i][j])); nrm = Math.max(nrm, Math.abs(c.expm[i][j])); }));
  check(err / nrm < 1e-9, `expm n=${c.A.length} err ${err / nrm}`);
  const ev = core.eigvals(c.A).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const scale = Math.max(...c.eig.map(([a, b]) => Math.hypot(a, b)));
  // match each reference eigenvalue to its nearest computed one
  let eerr = 0;
  for (const [a, b] of c.eig) eerr = Math.max(eerr, Math.min(...ev.map(([x, y]) => Math.hypot(x - a, y - b))));
  check(eerr / scale < 1e-8, `eig n=${c.A.length} err ${eerr / scale}`);
}

// closed-form period-one orbits vs Python
const ref = JSON.parse(fs.readFileSync(path.join(__dirname, 'reference.json')));
for (const c of ref) {
  const sys = core.buildSystem(MODEL.variants[c.variant], { gap: c.gap, restitution: c.e });
  const om = 2 * Math.PI * c.f;
  const { st, orbits } = core.periodOne(sys, c.A, om, 2000);
  const tag = `${c.variant} ${c.f} Hz`;
  check(rel(st.G, c.G) < 1e-7 && rel(st.H, c.H) < 1e-7, `${tag} G,H ${st.G} ${c.G} ${st.H} ${c.H}`);
  check(rel(st.K, c.K) < 1e-7 && rel(st.r, c.r) < 1e-9 && rel(st.Jenv, c.J_env) < 1e-7, `${tag} K r Jenv`);
  check(st.regime === c.regime, `${tag} regime ${st.regime} vs ${c.regime}`);
  check(orbits.length === c.orbits.length, `${tag} number of orbits ${orbits.length} vs ${c.orbits.length}`);
  orbits.forEach((o, i) => {
    const r = c.orbits[i];
    if (!r) return;
    check(rel(o.J, r.J) < 1e-7, `${tag} J ${o.J} vs ${r.J}`);
    check(rel(o.P, r.P) < 1e-6, `${tag} P ${o.P} vs ${r.P}`);
    check(o.admissible === r.admissible, `${tag} admissible ${o.admissible} vs ${r.admissible}`);
    check(Math.abs(o.rho - r.rho) < 1e-6, `${tag} rho ${o.rho} vs ${r.rho}`);
  });
  console.log(tag, 'K', st.K.toFixed(4), 'r', st.r.toFixed(4), orbits.map((o) => `J=${(o.J * 1e3).toFixed(5)} mN s P=${(o.P * 1e6).toFixed(3)} uW rho=${o.rho.toFixed(5)} ${o.branch}`).join(' | '));
}

// simulation: from rest converges to the stable period-one orbit (frozen, 2.10 Hz)
{
  const sys = core.buildSystem(MODEL.variants.frozen, { gap: 1e-3, restitution: 0.8 });
  const om = 2 * Math.PI * 2.10;
  const { orbits } = core.periodOne(sys, 0.1, om, 2000);
  const sim = new core.Simulator(sys, 0.1, om);
  const t0 = Date.now();
  sim.run(sim.N * 400);
  const ms = Date.now() - t0;
  const last = sim.impacts.slice(-5);
  const per = sim.periodicity();
  console.log('sim frozen 2.10 Hz:', `${ms} ms for 400 periods, periodicity ${per}, impacts/period ${sim.impactCounts.slice(-1)}`,
    `J=${(last[4].J * 1e3).toFixed(6)} vs ${(orbits[0].J * 1e3).toFixed(6)}, P=${(sim.meanPower() * 1e6).toFixed(4)} vs ${(orbits[0].P * 1e6).toFixed(4)} uW`);
  check(per === 1, 'sim periodicity');
  check(rel(last[4].J, orbits[0].J) < 1e-5, 'sim J vs theory');
  check(rel(sim.meanPower(), orbits[0].P) < 1e-4, 'sim P vs theory');
  // started on the orbit it stays there
  const sim2 = new core.Simulator(sys, 0.1, om);
  sim2.startOnOrbit(orbits[0]);
  sim2.run(sim2.N * 30);
  check(rel(sim2.impacts.slice(-1)[0].J, orbits[0].J) < 1e-6, 'orbit start J');
  check(rel(sim2.meanPower(), orbits[0].P) < 1e-5, `orbit start P ${sim2.meanPower()} ${orbits[0].P}`);
}
// unstable lower branch drifts away; strong case with chattering and contact runs without NaN
for (const [variant, f, A, e] of [['none', 3.22, 0.1, 0.8], ['free', 1.82, 0.1, 0.8], ['frozen', 1.6, 0.3, 0.9], ['none', 2.3, 3, 0.3], ['free', 2.04, 1.0, 0.6]]) {
  const sys = core.buildSystem(MODEL.variants[variant], { gap: 1e-3, restitution: e });
  const om = 2 * Math.PI * f;
  const sim = new core.Simulator(sys, A, om);
  const t0 = Date.now();
  sim.run(sim.N * 200);
  const finite = sim.z.every(Number.isFinite);
  let maxPen = 0;
  const sim3 = new core.Simulator(sys, A, om);
  sim3.run(sim3.N * 60, (s) => { maxPen = Math.max(maxPen, s.delta(s.z)); });
  check(finite, `${variant} ${f} finite`);
  check(maxPen < 1e-9 * sys.gap + 1e-15, `${variant} ${f} penetration ${maxPen}`);
  console.log(`sim ${variant} ${f} Hz A=${A}: ${Date.now() - t0} ms, periodicity ${sim.periodicity()}, impacts last 6 periods ${sim.impactCounts.slice(-6)}, P=${(sim.meanPower() * 1e6).toFixed(2)} uW, contact=${sim.contact}, max penetration ${maxPen.toExponential(2)}`);
}
console.log(fails ? `${fails} FAILURES` : 'all tests passed');
process.exit(fails ? 1 : 0);
