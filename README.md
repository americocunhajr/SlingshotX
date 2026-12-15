## Slingshot eXploration of Impact-Driven Energy Transfer

**SlingshotX: Slingshot eXploration of Impact-Driven Energy Transfer** is an open-source Python code for the nonlinear dynamics of a pendulum-driven piezoelectric energy harvester, in which a driven hammer pendulum repeatedly strikes the tip of a gravity-loaded piezoelectric bimorph that carries a second pendulum. It combines an event-driven simulator of the full nonlinear model with a closed-form theory of periodic impacting motion, impact resonances and the restitution law of energy transfer by repeated collisions.


<p align="center">
<img src="logo/SlingshotX-Cover.png" width="90%">
</p>

### Table of Contents
- [Overview](#overview)
- [Interactive simulator](#interactive-simulator)
- [Features](#features)
- [Usage](#usage)
- [Documentation](#documentation)
- [Reproducibility](#reproducibility)
- [Authors](#authors)
- [Citing SlingshotX](#citing-slingshotx)
- [License](#license)
- [Institutional support](#institutional-support)
- [Funding](#funding)
- [Contact](#contact)

### Overview
**SlingshotX** was developed to study how a driven striker transfers energy, through repeated collisions, into a compliant multi-mode receiver, with emphasis on:
- Closed-form periodic impacting orbits of linear striker–receiver pairs, and the geometry of their impulse (a line meeting the unit circle): branches, folds, grazing and saturation
- An impact-damping number that is non-negative for every passive structure
- A branch-dependent restitution law whose sensitivity separates into a geometric factor and the dissipative share of restitution
- Exact identities linking the impulse to the energy received by the struck body and to the harvested power, a passivity bound on the conversion of absorbed energy, and the role of interference in fold-induced amplification
- Impact resonances, the zeros of the conservative periodic Green's function of the contact, the damped behavior near its poles, and the gap between spectral and dynamically realizable resonances
- Event-driven simulation of non-smooth dynamics with exact energy accounting, accessibility and convergence checks
- Robustness to contact compliance, higher beam modes and pivot friction

The code is designed to bridge theory and computation: every closed-form prediction is checked against simulations of the full nonlinear model, and every simulation carries an energy ledger that certifies its accuracy.

This repository accompanies the developments presented in:
- *A. Cunha Jr*, Impulse saturation and a restitution law for energy transfer by repeated collisions, manuscript, 2026. [Letter](Publications/Manuscript-PRE-2026-SlingshotX-Letter.pdf) and [Supplemental Material](Publications/Manuscript-PRE-2026-SlingshotX-SM.pdf).

### Interactive simulator
The [SlingshotX simulator](https://americocunhajr.github.io/SlingshotX/simulator/) runs in the browser and needs no installation. It animates the device, integrates the linearised equations of motion exactly between impacts and compares the motion, as it happens, with the closed-form period-one orbit: impulse, power, the line–circle construction, Floquet multipliers and frequency sweeps, with a brute-force sweep from rest for comparison. Its source is in [`simulator/`](simulator/); `node simulator/test/run-tests.js` checks the JavaScript results against the Python implementation.

### Features
- Full nonlinear model: Lagrangian with a gravity-softened single-mode PZT bimorph, a hammer pendulum, an internal pendulum and a resistive load
- Newton impact law with configuration-dependent effective mass; chattering resolved into persistent contact
- Per-subsystem energy ledger with residuals below 10⁻⁹
- Closed-form period-one impacting orbits: impact phase, both impulse branches, existence, admissibility (with analytical gap maxima), Floquet stability and harvested power
- Decompositions of the received energy and of the load power into forced and impact-induced parts
- Semi-analytical periodic orbits with several impacts per period
- Impact compliance, load-corrected modes and impact resonances
- Hertzian contact model, finite-element receiver and Coulomb pivot friction for robustness studies
- 99 verification tests, including an independent symbolic derivation of the equations of motion
- Study scripts that reproduce every number and figure of the accompanying article, including one-to-one resonance matching over random designs, basins of attraction, adaptive steady states and finite-difference Floquet multipliers of the full model

### Usage
To get started with **SlingshotX**, follow these steps:
1. Clone the repository:
   ```bash
   git clone https://github.com/americocunhajr/SlingshotX.git
   ```
2. Navigate to the package directory:
   ```bash
   cd SlingshotX/SlingshotX-1.0
   ```
3. Install the package and run the tests:
   ```bash
   pip install -e ".[dev]"
   pytest
   ```
4. Run the studies (outputs are written to `studies/out/`):
   ```bash
   python studies/s1_frequency_sweep.py
   ```

The code includes the following studies:
- `s1` frequency sweep of the three variants (theory against simulation)
- `s2` restitution signature at and away from impact resonances
- `s3` impact-by-impact decomposition of inertia and phase effects
- `s4` impact compliance and its zeros
- `s5` bifurcations and multi-impact orbits of the free variant
- `s6` location of the impact resonances (load correction, forcing amplitude)
- `s7`, `s7b` robustness to Hertzian contact, finite-element beam and friction
- `s8`, `s8b`, `s8c` generality over 200 random designs and the restitution law

### Documentation
The routines in **SlingshotX** are commented to explain their purpose, inputs and outputs. The file `SlingshotX-1.0/README.md` describes the model, the numerical methods, the verification tests and the baseline design. The derivations are detailed, step by step, in the [Supplemental Material](Publications/Manuscript-PRE-2026-SlingshotX-SM.pdf) of the accompanying article.

### Reproducibility
Random draws use fixed seeds, the outputs of every study are stored in `SlingshotX-1.0/studies/out/` (JSON data and figures), and the figures of the article are regenerated from these outputs with `python figures/make_figures.py`. The test suite runs in about 30 s; the longest study takes about 25 min on two CPU cores.

### Authors
- Americo Cunha Jr

### Citing SlingshotX
If you use **SlingshotX** in your research, please cite the following publication:
> *A. Cunha Jr*, Impulse saturation and a restitution law for energy transfer by repeated collisions, manuscript, 2026. [PDF](Publications/Manuscript-PRE-2026-SlingshotX-Letter.pdf)

```bibtex
@unpublished{SlingshotX2026,
  author = {A. Cunha Jr},
  title  = {Impulse saturation and a restitution law for energy transfer by repeated collisions},
  note   = {Manuscript},
  year   = {2026},
  url    = {https://github.com/americocunhajr/SlingshotX},
}
```

### License

**SlingshotX** is released under the MIT license. See the LICENSE file for details. All new contributions must be made under the MIT license.

<img src="logo/mit_license_red.png" width="10%"> 

### Institutional support

<img src="logo/logo_lncc.png" width="25%"> &nbsp; &nbsp; <img src="logo/logo_uerj.png" width="13%">

### Funding

<img src="logo/faperj.png" width="20%"> &nbsp; &nbsp; <img src="logo/cnpq.png" width="20%"> &nbsp; &nbsp; <img src="logo/capes.png" width="10%"> &nbsp; &nbsp; <img src="logo/logo_inct-eie.png" width="10%">

### Contact
For any questions or further information, please contact the author at:

- Americo Cunha Jr: americo@lncc.br
