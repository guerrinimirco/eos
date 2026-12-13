"""Regression snapshot of `eos.njl`, frozen before the fixed-potential rewrite.

Three parts, each written to `test/njl/snapshot/<part>_<backend>.json`:

  points   `thermo_from_mu` at fixed (mu_B, mu_C, mu_S = 0, T), started cold,
           for every pattern `eos.general.pairing.PATTERNS` declared when the
           snapshot was taken x T in {0, 10, 50} MeV x mu_C in {-240, -60, 0,
           60} MeV x mu_B in {1200, 1500, 1800} MeV, at four parameter points:
           the constant and the gluon-exchange vector forms, each with the
           RG-consistent (lambda_UV = 10) and the sharp (lambda_UV = 1) cutoff.
           The gluon_* records were frozen with the two-flavour
           k_F = (pi^2 n_q/2)^(1/3); `eos.njl` now uses the three-flavour
           (pi^2 n_q/3)^(1/3) of Song et al. Eq. (23), so a `compare`
           reports those records outside the gate by construction.
  lines    the benchmark line of the fixed-potential rewrite: `rg_njl1`,
           mu_C = -60 MeV, mu_S = 0, mu_B from 1800 down to 1200 MeV in 20 MeV
           steps, each point warm-started from the previous converged one, for
           2SC and CFL at T = 0, 10, 50 MeV. Records the residual-call count
           and the clocks per point beside the state.
  api      `eos_point` in all four modes at n_B in {0.6, 1.2} fm^-3 and
           T in {0, 20} MeV (csc on, default enumeration), and one
           `eos_table` slice (beta_eq_neutrinoless, T = 0, six densities).

Every record carries P, eps, s, n_B, n_C, n_S (fm-based), M, Delta, mu_3,
mu_8, Sigma_V (MeV), the realised pattern, the gapless flag, the converged
flag, the scaled residual and the unknown vector.

    python test/njl/snapshot/freeze_njl.py generate points reference
    python test/njl/snapshot/freeze_njl.py compare points reference

`compare` re-runs a part and reports, per record, the largest deviation
against the frozen one. The tolerances are the rewrite's acceptance gate:
1e-9 relative in P, eps, s, n_B, n_C, n_S and 1e-6 MeV in M, Delta, mu_3,
mu_8, Sigma_V, with the same realised pattern and converged flag. A relative
error is taken against max(|frozen value|, scale), the scale being the point's
own eps for P and eps and its own n_B for s and the densities, so that a
quantity passing through zero (n_S of an unstrange state, P near the vacuum)
is judged against the size of the state rather than against zero. A point
that did not converge is compared on its flag only: its iterate is the path
the root finder took, not a state.
"""
import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

import scipy                                                     # noqa: E402

from eos.general.pairing import realised_pattern                 # noqa: E402
from eos.general.physics_constants import hc3                    # noqa: E402
import eos.njl.thermodynamics as njl_thermo                      # noqa: E402
from eos.njl import Parameters, SpeciesFlags                     # noqa: E402
from eos.njl.api import eos_point, eos_table                     # noqa: E402
from eos.njl.thermodynamics import thermo_from_mu, vacuum_solution  # noqa: E402

#: The patterns that existed when the snapshot was taken.
PATTERNS = ("unpaired", "2SC", "uSC", "dSC", "CFL", "free")
TEMPERATURES = (0.0, 10.0, 50.0)
MU_C = (-240.0, -60.0, 0.0, 60.0)
MU_B = (1200.0, 1500.0, 1800.0)


def configs():
    """The four parameter points: two vector forms x two regularizations."""
    rg = Parameters.named("rg_njl1")
    gluon = replace(rg, vector_form="gluon_exchange", G_V0_over_GS=0.7,
                    M_g=500.0)
    return {"constant_rg": rg,
            "constant_sharp": replace(rg, lambda_UV=1.0),
            "gluon_rg": gluon,
            "gluon_sharp": replace(gluon, lambda_UV=1.0)}


def _f(value):
    return float(value)


def state_record(st, ok, err, x):
    """The fields every fixed-potential record carries."""
    Delta = [_f(d) for d in st.Delta]
    return dict(
        converged=bool(ok), error=_f(err),
        P=_f(st.P), eps=_f(st.eps), s=_f(st.s),
        n_B=_f(st.n_B), n_C=_f(st.n_C), n_S=_f(st.n_S),
        n_u=_f(st.n_flavour[0] / hc3), n_d=_f(st.n_flavour[1] / hc3),
        n_s=_f(st.n_flavour[2] / hc3),
        M=[_f(m) for m in st.M], Delta=Delta,
        mu_3=_f(st.mu_3), mu_8=_f(st.mu_8), Sigma_V=_f(st.Sigma_V),
        realised=realised_pattern(Delta), gapless=bool(st.gapless),
        euler=_f(st.euler_residual()),
        x=[_f(v) for v in x])


def point_record(point):
    """An `EoSPoint` flattened: every public scalar and tuple field."""
    out = {}
    for column in fields(point):
        name = column.name
        if name.startswith("_") or name == "x":
            continue
        value = getattr(point, name)
        if isinstance(value, (bool, str)):
            out[name] = value
        elif isinstance(value, (tuple, list, np.ndarray)):
            out[name] = [_f(v) for v in value]
        else:
            out[name] = _f(value)
    st = point._state
    out.update(Sigma_V=_f(st.Sigma_V), n_C=_f(st.n_C), n_S=_f(st.n_S),
               realised=out["pattern_realised"],
               x=[_f(v) for v in point.x])
    return out


class ResidualCounter:
    """Counts `internal_residual` calls while installed (current layout only)."""

    def __init__(self):
        self.calls = 0
        self.original = getattr(njl_thermo, "internal_residual", None)

    def __enter__(self):
        if self.original is not None:
            def counted(*args, **kwargs):
                self.calls += 1
                return self.original(*args, **kwargs)
            njl_thermo.internal_residual = counted
        return self

    def __exit__(self, *exc):
        if self.original is not None:
            njl_thermo.internal_residual = self.original


# =============================================================================
# THE PARTS
# =============================================================================
def part_points(backend):
    out = {}
    for name, par in configs().items():
        vac = vacuum_solution(par)
        for pattern in PATTERNS:
            for T in TEMPERATURES:
                for mu_C in MU_C:
                    for mu_B in MU_B:
                        key = f"{name}|{pattern}|T{T:g}|muC{mu_C:g}|muB{mu_B:g}"
                        try:
                            st, ok, err, x = thermo_from_mu(
                                par, mu_B, mu_C, 0.0, T, pattern=pattern,
                                vac=vac, return_state=True, backend=backend)
                            out[key] = state_record(st, ok, err, x)
                        except Exception as exc:          # recorded, not hidden
                            out[key] = {"raised": f"{type(exc).__name__}: {exc}"}
                print(f"  {name} {pattern} done", flush=True)
    return out


def benchmark_line(par, pattern, T, backend, vac, mu_C=-60.0):
    """One benchmark line, swept down, warm-started from the last converged x."""
    records = []
    x0 = None
    for mu_B in np.arange(1800.0, 1199.0, -20.0):
        wall, cpu = time.perf_counter(), time.process_time()
        with ResidualCounter() as counter:
            st, ok, err, x = thermo_from_mu(
                par, float(mu_B), mu_C, 0.0, T, pattern=pattern, x0=x0,
                vac=vac, return_state=True, backend=backend)
        rec = state_record(st, ok, err, x)
        rec.update(mu_B=float(mu_B), warm=x0 is not None,
                   residual_calls=counter.calls,
                   wall_s=time.perf_counter() - wall,
                   cpu_s=time.process_time() - cpu)
        records.append(rec)
        x0 = np.array(x) if ok else None
    return records


def part_lines(backend):
    par = Parameters.named("rg_njl1")
    vac = vacuum_solution(par)
    # one throwaway call so the first timed point does not carry numba's load
    thermo_from_mu(par, 1500.0, -60.0, 0.0, 10.0, pattern="2SC", vac=vac,
                   backend=backend)
    out = {}
    for pattern in ("2SC", "CFL"):
        for T in TEMPERATURES:
            out[f"rg_njl1|{pattern}|T{T:g}|muC-60"] = benchmark_line(
                par, pattern, T, backend, vac)
            print(f"  line {pattern} T={T:g} done", flush=True)
    return out


API_CASES = (
    ("beta_eq_neutrinoless", {}, None),
    ("beta_eq_neutrino_trapped", {"Y_Le": 0.3}, None),
    ("fixed_YC", {"Y_C": 0.1}, True),
    ("fixed_YC_YS", {"Y_C": 0.3, "Y_S": 0.2}, False),
)


def part_api(backend):
    par = Parameters.named("rg_njl1")
    flags = SpeciesFlags(csc=True)
    out = {}
    for mode, fracs, leptons in API_CASES:
        for n_B in (0.6, 1.2):
            for T in (0.0, 20.0):
                key = f"eos_point|{mode}|nB{n_B:g}|T{T:g}"
                result = eos_point(par, mode, flags, n_B=n_B, T=T,
                                   leptons=leptons, backend=backend, **fracs)
                rec = point_record(result.point)
                rec["ok"] = bool(result.ok)
                out[key] = rec
                print(f"  {key} ok={result.ok}", flush=True)
    table = eos_table(par, "beta_eq_neutrinoless", flags,
                      axes={"nB": np.linspace(0.5, 1.5, 6), "T": [0.0]},
                      backend=backend)
    for line in table.points:
        for point in line:
            out[f"eos_table|beta_eq_neutrinoless|T0|nB{point.n_B:.6f}"] = (
                point_record(point))
    print("  eos_table done", flush=True)
    return out


PARTS = {"points": part_points, "lines": part_lines, "api": part_api}


# =============================================================================
# FREEZE AND COMPARE
# =============================================================================
def environment():
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "eos/njl",
                            "eos/general/pairing.py"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    return dict(python=sys.executable, version=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, head=head,
                njl_dirty=dirty, when=time.strftime("%Y-%m-%dT%H:%M:%S"))


def path_for(part, backend):
    return HERE / f"{part}_{backend}.json"


def generate(part, backend):
    started = time.perf_counter()
    records = PARTS[part](backend)
    payload = dict(environment=environment(), part=part, backend=backend,
                   elapsed_s=time.perf_counter() - started, records=records)
    path_for(part, backend).write_text(json.dumps(payload, indent=1))
    print(f"wrote {path_for(part, backend)} ({len(records)} records, "
          f"{payload['elapsed_s']:.0f} s)")


RELATIVE = {"P": "eps", "eps": "eps", "s": "n_B", "n_B": "n_B",
            "n_C": "n_B", "n_S": "n_B"}
ABSOLUTE = ("M", "Delta", "mu_3", "mu_8", "Sigma_V")
REL_TOL, ABS_TOL = 1.0e-9, 1.0e-6


def deviations(new, old):
    """(worst relative, worst absolute [MeV], list of flag mismatches)."""
    flags = []
    if "raised" in old or "raised" in new:
        if old.get("raised") != new.get("raised"):
            flags.append(f"raised: {old.get('raised')} -> {new.get('raised')}")
        return 0.0, 0.0, flags
    if old["converged"] != new["converged"]:
        flags.append(f"converged {old['converged']} -> {new['converged']}")
    if not old["converged"]:
        return 0.0, 0.0, flags
    for name in ("realised", "gapless"):
        if old[name] != new[name]:
            flags.append(f"{name} {old[name]} -> {new[name]}")
    if len(old["x"]) != len(new["x"]):
        flags.append(f"len(x) {len(old['x'])} -> {len(new['x'])}")
    rel = 0.0
    for name, scale_name in RELATIVE.items():
        scale = max(abs(old[name]), abs(old[scale_name]), 1.0e-300)
        rel = max(rel, abs(new[name] - old[name]) / scale)
    ab = 0.0
    for name in ABSOLUTE:
        a, b = np.atleast_1d(new[name]), np.atleast_1d(old[name])
        ab = max(ab, float(np.max(np.abs(a - b))))
    return rel, ab, flags


def compare(part, backend):
    old = json.loads(path_for(part, backend).read_text())["records"]
    new = PARTS[part](backend)
    worst_rel, worst_abs, bad = 0.0, 0.0, []
    for key, frozen in old.items():
        if part == "lines":
            pairs = list(zip(new[key], frozen))
        else:
            pairs = [(new[key], frozen)]
        for i, (a, b) in enumerate(pairs):
            rel, ab, flags = deviations(a, b)
            label = f"{key}#{i}" if part == "lines" else key
            if rel > worst_rel:
                worst_rel, where_rel = rel, label
            if ab > worst_abs:
                worst_abs, where_abs = ab, label
            if flags or rel > REL_TOL or ab > ABS_TOL:
                bad.append((label, rel, ab, flags))
    print(f"{part}/{backend}: {len(old)} records; worst relative "
          f"{worst_rel:.2e}, worst absolute {worst_abs:.2e} MeV; "
          f"{len(bad)} outside the gate")
    for label, rel, ab, flags in bad:
        print(f"  {label}: rel {rel:.2e} abs {ab:.2e} {flags}")
    return not bad


if __name__ == "__main__":
    action, part, backend = sys.argv[1:4]
    if action == "generate":
        generate(part, backend)
    elif action == "compare":
        sys.exit(0 if compare(part, backend) else 1)
    else:
        raise SystemExit(f"unknown action {action!r}")
