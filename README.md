# eos — equations of state for dense nuclear and quark matter

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A Python library for the equation of state (EoS) of dense matter at zero and
finite temperature: hadronic models with nucleons, hyperons and Delta isobars,
quark models with and without colour superconductivity, first-order phase
transitions between them, and the stellar-structure code that turns any of them
into a mass–radius curve.

Every model is used through the same three functions:

| function | returns |
|---|---|
| `eos_point` | the thermodynamic state at one density and temperature |
| `eos_table` | a table over density, temperature (or entropy) and composition |
| `eos_response` | sound speeds, heat capacities, adiabatic indices, susceptibilities |

**Author:** Mirco Guerrini (University of Ferrara) · mirco.guerrini@unife.it ·
[INSPIRE](https://inspirehep.net/authors/2775420)

## Install

```bash
pip install git+https://github.com/guerrinimirco/eos.git
```

To read or change the code, clone it and install in place:

```bash
git clone https://github.com/guerrinimirco/eos.git
cd eos
pip install -e ".[test]"
```

Python 3.11 or later. NumPy, SciPy, Matplotlib, Numba and h5py are installed
automatically. The neutron-star crust tables and the observational constraints
are part of the package, so nothing else has to be downloaded. The first call of
a model compiles its Numba kernels and takes a few seconds longer.

## First example: a point, a table, a star

Every code block below runs as it is, in this order (`test/test_readme.py`
runs them).

```python
import numpy as np
from eos import dd2

par = dd2.Parameters.default()                      # the published DD2 set

# one point: n_B in fm^-3, T in MeV
result = dd2.eos_point(par, "beta_eq_neutrinoless", n_B=0.32, T=10.0)
if result.ok:                                       # a failed solve is a status,
    print(result.point.P, result.point.eps)         # not an exception. MeV/fm^3
else:
    print(result.message)

# a table: one dictionary per point
rows = dd2.eos_table(par, "beta_eq_neutrinoless",
                     axes={"nB": np.geomspace(0.05, 1.2, 100), "T": [0.0]},
                     rows=True)
print(rows[0]["n_B"], rows[0]["P"], rows[0]["eps"], rows[0]["Y_p"])
```

Save it, as HDF5 or as text, and read it back:

```python
from eos import save_table, load_table, export_csv

save_table(rows, "dd2_beta.h5", meta={"model": "dd2", "parameters": par})
export_csv(rows, "dd2_beta.csv")
columns, meta, _ = load_table("dd2_beta.h5")        # columns["P"] is an array
```

Solve for the stars it describes, with a BPS crust attached:

```python
from eos import EOSTable_for_TOV
from eos.astro.tov import compute_tov_sequence, find_mmax_precise

core = EOSTable_for_TOV.from_rows(rows)
stars = compute_tov_sequence(core, np.geomspace(250.0, 2000.0, 40),
                             add_crust_table="BPS", n_transition=0.08,
                             backend="fast", verbose=False)
i, _, M_max = find_mmax_precise(stars)              # M_max = 2.42 M_sun
M, R = stars[:i + 1, 3], stars[:i + 1, 4]           # M_sun, km
```

And draw them over the observations:

```python
import matplotlib.pyplot as plt
from eos.general.constraints import overlay
from eos.general.figure_style import set_paper_style, apply_style, save_figure

set_paper_style()
fig, ax = plt.subplots(figsize=(3.4, 3.0))
overlay(ax, "M-R")                                  # also "M-Lambda", "P-n", ...
ax.plot(R, M, "k-", lw=1.6, label="DD2")
ax.set(xlabel=r"$R$ [km]", ylabel=r"$M$ [$M_\odot$]", xlim=(9, 16), ylim=(0.5, 2.6))
apply_style(ax)
save_figure(fig, "dd2_MR")                          # dd2_MR.png and dd2_MR.pdf
```

![DD2 mass–radius curve against the NICER and mass measurements](docs/figures/dd2_MR.png)

## The models

| package | matter | what it is |
|---|---|---|
| `dd2` | nucleons, hyperons, Deltas | relativistic mean field with density-dependent couplings (DD2, DD2Y) |
| `sfho` | nucleons, hyperons, Deltas | nonlinear relativistic mean field (SFHo and its hyperonic sets) |
| `did` | nucleons, hyperons, Deltas | mean field whose couplings also depend on the isospin asymmetry |
| `zl` | nucleons | the Zhao–Lattimer density functional, set by six nuclear-matter parameters |
| `vmit` | u, d, s | MIT bag with a repulsive vector interaction |
| `alphabag` | u, d, s | MIT bag with the leading perturbative QCD correction; unpaired and CFL |
| `abpr` | u, d, s | colour-flavour-locked matter at T = 0 in closed form |
| `njl` | u, d, s | Nambu–Jona-Lasinio with colour superconductivity; the pairing pattern is an outcome |
| `ccdm` | u, d, s | chiral colour-dielectric model: confinement and chiral breaking together |
| `css` | — | constant speed of sound, T = 0 |
| `mixed` | hadrons + quarks | first-order transitions between the models above |

`eos/<model>/<model>.md` (and `.tex`) writes out every equation a model solves
and the paper each parameter set comes from. `zlvmit` is the first version of
the hybrid code, kept for the results published with it.

Changing model changes one word:

```python
from eos import sfho, zl, did

for model in (dd2, sfho, zl, did):
    p = model.eos_point(model.Parameters.default(), "beta_eq_neutrinoless",
                        n_B=0.32, T=0.0).point
    print(model.__name__, p.P)
```

## Equilibrium modes

The second argument says which quantities are fixed. Each fraction a mode fixes
is an argument of `eos_point` and an axis of `eos_table`.

| mode | fixed | meaning |
|---|---|---|
| `beta_eq_neutrinoless` | n_B, T | beta equilibrium, neutral, neutrinos escape |
| `beta_eq_neutrino_trapped` | n_B, Y_Le, T | beta equilibrium with trapped neutrinos (`Y_Lmu` optional) |
| `fixed_YC` | n_B, Y_C, T | fixed charge fraction: the mode of simulation tables |
| `fixed_YC_YS` | n_B, Y_C, Y_S, T | fixed charge and strangeness; `Y_C=0.5, Y_S=0` is symmetric nuclear matter |
| `cfl` | n_B, T | colour-flavour-locked quark matter (`alphabag`, `abpr`) |

In the two `fixed_` modes `leptons=True` adds the electrons that make matter
neutral; by default the result is the strongly interacting matter alone.
The entropy per baryon can replace the temperature: `SnB=` in `eos_point`, an
`"SnB"` axis in `eos_table`.

```python
snm = dd2.eos_point(par, "fixed_YC_YS", n_B=0.16, T=0.0, Y_C=0.5, Y_S=0.0)
hot = dd2.eos_point(par, "beta_eq_neutrinoless", n_B=0.32, SnB=1.0)
pns = dd2.eos_point(par, "beta_eq_neutrino_trapped",
                    dd2.SpeciesFlags(neutrinos=True), n_B=0.32, T=20.0, Y_Le=0.3)
```

## Particles

Nucleons (or quarks) and electrons are always there. Everything else is off
until asked for, with the same names in every model: `hyperons`, `deltas`,
`muons`, `thermal_mesons`, `thermal_neutrinos`, `photons`.

```python
parY = dd2.Parameters.named("DD2Y")                 # the set with hyperons
flags = dd2.SpeciesFlags(hyperons=True, muons=True)
p = dd2.eos_point(parY, "beta_eq_neutrinoless", flags, n_B=0.6, T=0.0).point
```

A request the model cannot answer — a particle it has no couplings for, a mode
it does not have — raises an error that says so. It is never ignored.

## Parameters

A parameter set is an ordinary frozen object passed as the first argument, so
several can be used side by side. Change one number with `dataclasses.replace`:

```python
import dataclasses
from eos import vmit

bag = vmit.Parameters.default()
stiffer = dataclasses.replace(bag, a=0.3)           # vector coupling [fm^2]
p = vmit.eos_point(stiffer, "beta_eq_neutrinoless", n_B=0.9, T=0.0).point
```

`dd2`, `sfho`, `did` and `zl` can also be built from nuclear-matter parameters:

```python
from eos.sfho.nmp import invert_nmp

mine, status = invert_nmp(n_sat=0.158, E_sat=-16.0, m_eff_ratio=0.75,
                          K_sat=245.0, E_sym=32.0, L_sym=50.0)
if status.ok:
    p = sfho.eos_point(mine, "beta_eq_neutrinoless", n_B=0.32, T=0.0).point
```

## Hybrid matter

A phase is a model with its parameters; a pair of phases is the first argument
of the same functions, in `eos.mixed`. `eta` sets how charge neutrality is
reached: 1 in each phase (Maxwell construction), 0 in the mixture as a whole
(Gibbs), or anything between.

```python
from eos import mixed
from eos.mixed.adapters import sfho_phase, vmit_phase

phases = (sfho_phase(sfho.Parameters.default(), sfho.SpeciesFlags()),
          vmit_phase(vmit.Parameters.default()))
hybrid = mixed.hybrid_table(phases, "beta_eq_neutrinoless",
                            n_B_grid=np.linspace(0.1, 1.4, 60), eta=1.0)
if hybrid.ok:
    core = hybrid.table.to_tov()                    # ready for compute_tov_sequence
```

`mixed.eos_table` gives the same over temperature and composition, with the
density window of the transition.

## Tables for simulations

A table over density, temperature and charge fraction, with electrons and
photons, arranged on its grid:

```python
from eos import matrix_from_rows

axes = {"nB": np.geomspace(0.1, 0.8, 8), "T": [1.0, 10.0, 30.0],
        "Y_C": [0.1, 0.3]}
rows = dd2.eos_table(par, "fixed_YC", dd2.SpeciesFlags(photons=True), axes,
                     leptons=True, rows=True, verbose=True)
grid, _ = matrix_from_rows([r for r in rows if np.isclose(r["Y_C"], 0.3)])
print(grid["P"].shape)                              # (temperatures, densities)
```

These are tables of uniform matter: nuclei at low density are not included.
`eos/general/stellarcollapse.py` writes the HDF5 format that core-collapse and
merger codes read.

## Units and signs

- n in fm⁻³; T and μ in MeV; ε and P in MeV fm⁻³; the entropy density `s` in
  fm⁻³ and the entropy per baryon `S_per_B` in units of k_B.
- `Y_X = n_X / n_B` for every X.
- `Y_C` is the charge of baryons, quarks and mesons only, **without leptons**.
- `S = +1` for each strange quark, so Λ has `S = +1`: the opposite of the PDG.
- `mu_C = mu_p - mu_n`, so beta equilibrium is `mu_C + mu_e = 0`.

## Documentation

- [`docs/API.md`](docs/API.md): every argument and every returned field.
- [`notebooks/`](notebooks): worked examples with figures. Start from
  `hadronic_eos`, `quark_eos` and `hybrid_eos`.
- [`docs/STRUCTURE.md`](docs/STRUCTURE.md): where each quantity is computed.
- [`docs/DEFERRED.md`](docs/DEFERRED.md): what each model does not do yet.

## Tests

```bash
python -m pytest test -q -m "not slow"              # from the cloned folder
python eos/dd2/verify/run_full_check.py             # the physics checks of one model
```

The reference values in `test/baseline/` are compared at a relative 1e-10 and
were made with Python 3.14, NumPy 2.3.5 and SciPy 1.17.0. With other versions a
few of them can differ in the last digits.

## Cite

If you use this code, please cite the paper of the model you use (listed in its
`.md` file) and, for the phase transitions, Constantinou, Guerrini, Zhao, Han &
Prakash, PRD 112, 094014 (2025). A complete description is in M. Guerrini, PhD
thesis, University of Ferrara (2026), chapter 2.

This library is primarily an improved 2026 rewrite, developed with the help of 
Claude Code, of code I originally wrote in Mathematica and Python during my 
Master's thesis and throughout my PhD.

If you need any help using it, feel free to contact me.

## License

[MIT](LICENSE)
