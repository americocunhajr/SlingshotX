# SlingshotX-1.0

Author: Americo Cunha Jr (americo@lncc.br), LNCC and UERJ, Brazil. MIT License.

Reference implementation of the model and theory behind **SlingshotX**: a driven
hammer pendulum strikes the tip of an upright, gravity-loaded piezoelectric
bimorph, and a second pendulum hangs from that tip. The code supports a theory of
impact-mediated energy transfer from a driven striker into a multi-mode
electromechanical receiver (closed-form and multi-impact periodic orbits, the
geometry and branches of the impulse, restitution law and its geometric and
dissipative factors, energy and power identities, conversion bound, impact
resonances), with robustness, accessibility and convergence checks. The Python
package is
imported as `slingshot`.

```
src/slingshot/
  params.py       physical components, derived quantities, dimensionless groups, baseline design
  excitation.py   prescribed base accelerations (horizontal and vertical)
  model.py        equations of motion, per-subsystem energy ledger, Newton impact law, friction
  simulate.py     event-driven integrator (impacts, persistent contact, chattering)
  linear.py       linearisation, closed-form period-one orbits, impulse branches and
                  restitution elasticity, energy and power decompositions, conversion
                  factor, primary-resonance limit, multi-impact periodic orbits, impact
                  resonances (short-circuit and load-corrected), capture bound
  compliant.py    Hunt-Crossley (Flores) Hertz contact and its event-driven integrator
  fe.py           finite-element receiver (Hermite beam, geometric stiffness, Rayleigh
                  damping, optional modal truncation) as a LinearSystem
  diagnostics.py  impact statistics, theory curves, validity checks
tests/            99 verification tests (pytest)
scripts/run_baseline.py   baseline run of the three variants + figures (writes results/)
scripts/export_web_model.py  linearised model and reference orbits for the web simulator
studies/          s1 frequency sweep, s2 restitution, s3 gating decomposition, s4 figures,
                  s5 bifurcations of the free variant, s6 resonance shift (load, amplitude),
                  s7/s7b robustness (contact, FE beam, friction) and its mechanisms,
                  s7c higher beam modes at small gap ratio,
                  s8/s8b/s8c generality over random designs and the restitution law,
                  s9 impulse, received energy and power along the period-one branch,
                  s10/s10b one-to-one matching of resonances and impulse maxima and its
                  realisation, s11 numerical checks (accounting, admissibility, adaptive
                  steady state, basins, tolerance, Floquet multipliers, strain feasibility)
                  s12 fold-induced amplification, conversion factor, saturation vs backbone
studies/out/      saved outputs of every study (JSON data, PDF and PNG figures)
figures/          make_figures.py (Figs. 2-3 of the Letter, Fig. S4, and the orbit data of
                  Fig. 1 from studies/out) and fig1_device.tex (Fig. 1, TikZ/pgfplots)
```

## Model

Coordinates relative to the frame: striker angle θ, tip deflection x
(positive towards the striker), internal angle φ; voltage v.

* **Beam**: one Ritz mode with the static cantilever shape ψ(ξ) = ξ²(3−ξ)/2.
  The tip follows (x, −ζx²/2), ζ = 6/(5L_b), so gravity softens the beam,
  k = k_b − k_g with k_g = g cos α (ζ(m+m₂) + 3m_b/8); α is an out-of-plane
  tilt and λ_g = k_g/k_b is the distance to buckling.
* **Lagrangian** (exact kinetic energy of the tip masses, so the mass matrix is
  positive definite for every state):

  T = ½J₁θ̇² + ½M_xx ẋ² + M_xφ ẋφ̇ + ½J₂φ̇²,
  M_xx = M + m₂ + (m+m₂)ζ²x², M_xφ = m₂l₂(cos φ − ζx sin φ),
  V = ½k_b x² + g_eff S_v(q), S_v = −m₁l₁cos θ − ½(ζ(m+m₂) + 3m_b/8)x² − m₂l₂cos φ.

  Base accelerations enter as −a_h ∇S_h − a_v ∇S_v. The axial-load coupling
  (the m₂ → beam parametric channel, amplified as 1/(1−λ_g)) comes out of this
  Lagrangian; it is not added by hand.
* **Piezo**: C_p v̇ + v/R + ϑẋ = 0, and a force ϑv on the beam.
* **Contact**: gap δ = x − d₁ sin θ − Δ₀, vertical frictionless pad.
  Newton's law δ̇⁺ = −eδ̇⁻ with the impulse along M⁻¹∇δ, i.e. the effective mass
  1/m_eff = d₁²cos²θ/J₁ + (M_R⁻¹)_xx. At θ = x = 0 this reduces to
  M₁ = J₁/d₁² and M₂(φ) = M + m₂(1 − ρ₂cos²φ), ρ₂ = m₂l₂²/J₂.

Variants: `internal="free"` (the model), `"frozen"` (φ locked, same masses and
static loads; the control that isolates the internal DOF), `"none"` (m₂ removed).

### Assumptions

Required: planar motion (out-of-plane gravity under tilt carried by the
supports); rigid frame and pendulums; small strain and linear piezoelectricity.

Simplifications to revisit: single beam mode; point tip mass with tip rotation
neglected (the pad stays vertical); beam vertical inertia and curvature
nonlinearity neglected (O((x/L_b)²)); viscous pivot damping; frictionless
impulsive contact. `diagnostics.validity_report` checks |x|/L_b, PZT strain,
pad misalignment and ledger closure for every run.

## Numerics

* Smooth phases: DOP853 (rtol 1e-10, per-component atol from characteristic
  scales), max step one tenth of the shortest natural period.
* Impacts: terminal events on δ = 0, located by root finding on the dense
  output. After an impact that leaves the bodies pressed together, the next
  segment is limited to twice the predicted bounce time, so short bounces are
  not stepped over.
* Chattering (Zeno): when the approach speed drops below 1e-6 d₁ω₁ the impact
  is made plastic and, if the multiplier is compressive, the system switches to
  persistent contact (Baumgarte-stabilised constraint) until the multiplier
  crosses zero.
* Energy ledger: input work, viscous and electrical dissipation and contact
  work are integrated with the state; impact losses are summed. The residual
  E − E₀ − (W_in − D_mech − D_elec + W_c) + ΣΔE_imp is a correctness check
  for every run.

## Verification (tests/)

| Test | What it checks |
|---|---|
| shape integrals | 33/140, 3/8, 3, 6/5, 3/8 by quadrature |
| bimorph | homogeneous-section limit of EI; series/parallel relations |
| EOM vs SymPy | accelerations against an independent Lagrangian derivation from body kinematics, all variants, with tilt, base forcing, voltage and contact force (25 random states each) |
| linear spectrum | eigenvalues of the numerical Jacobian vs. closed-form frequencies |
| energy conservation | undamped, open circuit, no impacts: drift < 1e-9 over 8 s |
| energy ledger | forcing (horizontal + vertical), tilt, damping, impacts: residual < 1e-9 |
| impact law | δ̇⁺ = −eδ̇⁻, impulse direction, loss formula, continuity, closed-form M₁, M₂(φ), delivery and striker-loss formulas |
| convergence | final state and impact times converge with tolerance |
| chattering | preloaded bounce sequence resolved impact by impact, then persistent contact with δ ≈ 0, P > 0 |
| linear theory | A equals the Jacobian of the full model; capture bound vs brute force; orbit conditions; undamped admittances vs closed form; closed-form orbits vs full simulations |
| multi-impact orbits | n = m = 1 reduces to the closed form; two-impact orbit vs full model at 1.6 Hz |
| load-corrected modes | reduce to short circuit without coupling; large-amplitude impulse peak at the loaded resonance |
| scale invariance | time rescaling s = 1.7 with consistent parameter scaling reproduces the trajectory |
| FE receiver | low modes vs Ritz (0.5%); full modal truncation exact; Rayleigh default; first-order mesh convergence of m_eff |
| compliant contact, friction | Hertz contact recovers Newton power off resonance (0.5%), sub-ms contacts, ledger closes with friction |

Run: `pip install -e ".[dev]" && pytest` (≈ 30 s). Studies, from this folder:
`python studies/s1_frequency_sweep.py` (≈ 3 min on 2 cores), `s2_restitution.py`,
`s3_gating.py`, `s4_figures.py`; then `s5_bifurcation.py`, `s6_resonance_shift.py`,
`s7_robustness.py` (≈ 5 min) followed by `s7b_mechanisms.py`, `s8_generality.py`
(≈ 25 min), `s8b_restitution_collapse.py`, `s8c_restitution_law.py`. Outputs go to
`studies/out/`. `s7` and `s8` accept `--plot-only`.

## Baseline design (`design_baseline`)

Targets: μ₁ = J₁/(d₁²M) = 1.5, μ₂ = m₂/M = 2, λ_g = 0.5 upright. Steel spheres
on rods (d₁ = 40 mm, l₂ = 25 mm), PZT-5A bimorph on 0.1 mm steel (10 mm wide,
2 × 0.127 mm), length solved for λ_g, load matched to the beam (α_e = 1),
e = 0.8, ζ_b = 0.01, ζ_pivots = 0.005, gap 1 mm. Result: L_b ≈ 90 mm,
M ≈ 12.4 g, m₂ ≈ 24.8 g, m₁ = 19 g; f₁ ≈ 2.48 Hz, f₂ ≈ 3.08 Hz, f_b ≈ 3.16 Hz;
κ² ≈ 0.17; matched angle φ* ≈ 27°.

Note the two matching conditions for e < 1: the receiver gains the most energy
at μ = M₁/M₂ = 1 (fraction (1+e)²/4), whereas the striker stops dead at μ = e.
They coincide only for e = 1. φ* uses μ = 1.

## Usage

```python
from slingshot import design_baseline, HarmonicExcitation, Model, simulate
from slingshot.diagnostics import validity_report

device = design_baseline()
model = Model(device, HarmonicExcitation(amplitude=0.3, frequency=2.4), internal="free")
res = simulate(model, t_end=50.0)
print(res.mean_power(t_from=25.0), validity_report(res, 25.0))
```

`python scripts/run_baseline.py` writes `results/` (summary JSON with parameters,
solver settings and library versions; raw records as .npz; figures).

## Figures of the article

`python figures/make_figures.py` regenerates Figs. 2–3 of the Letter and Fig. S4 from the saved
study outputs (it needs a LaTeX installation with the cm-super fonts for the
matplotlib text). It also writes `figures/data/fig1_orbit.dat`, the computed orbit of Fig. 1(c); Fig. 1 is `figures/fig1_device.tex` (TikZ/pgfplots/circuitikz), compiled with `pdflatex` in the `figures/` folder.
