"""The SFHo analytic Jacobian against the finite-difference reference.

CLAUDE.md section 9: `eos/sfho/backends/` is the fast flavour and the plain
NumPy path is the reference. Two things have to hold, and they are different
claims — the derivative is the same derivative, and the two paths land on the
same root.
"""
import numpy as np
import pytest

from eos.general import modes
from eos.sfho.parameters import Parameters
from eos.sfho.species import SpeciesFlags
from eos.sfho.solver import _system, solve, warm_start, residual
from eos.sfho.backends.jacobian import residual_jacobian

NUC = Parameters.default()
HYP = Parameters.named("SFHoY_Fortin")

CASES = [
    ("beta T=0", NUC, SpeciesFlags(), modes.beta_eq_neutrinoless(), 0.16, 0.0),
    ("beta T=10", NUC, SpeciesFlags(), modes.beta_eq_neutrinoless(), 0.16, 10.0),
    ("beta hyperons", HYP, SpeciesFlags(hyperons=True),
     modes.beta_eq_neutrinoless(), 0.5, 10.0),
    ("fixed Y_C", NUC, SpeciesFlags(), modes.fixed_YC(0.3), 0.16, 10.0),
    ("fixed Y_C Y_S", HYP, SpeciesFlags(hyperons=True),
     modes.fixed_YC_YS(0.3, 0.1), 0.5, 10.0),
    ("trapped", NUC, SpeciesFlags(),
     modes.beta_eq_neutrino_trapped(0.4), 0.16, 30.0),
    ("mesons T=50", NUC, SpeciesFlags(thermal_mesons=True),
     modes.fixed_YC(0.3), 0.3, 50.0),
]


def _fd_jacobian(x, sys):
    x = np.asarray(x, dtype=float)
    J = np.zeros((len(residual(x, sys)), len(x)))
    for k in range(len(x)):
        h = max(1e-5, 1e-6 * abs(x[k]))
        up, lo = x.copy(), x.copy()
        up[k] += h
        lo[k] -= h
        J[:, k] = (np.asarray(residual(up, sys))
                   - np.asarray(residual(lo, sys))) / (2.0 * h)
    return J


@pytest.mark.parametrize("tag,par,flags,spec,n_B,T", CASES,
                         ids=[c[0] for c in CASES])
def test_jacobian_matches_finite_difference(tag, par, flags, spec, n_B, T):
    """Every entry of dR/dx, compared against the largest entry of its row.

    Row-relative because a Jacobian row spans many orders of magnitude: a field
    equation's diagonal is m^2 and its coupling to a distant potential is
    nearly nothing, so an absolute or entry-relative comparison would test
    round-off rather than the derivative.
    """
    sys = _system(par, flags, spec, n_B, T=T)
    point = solve(sys)
    assert point.converged, f"{tag}: no converged state to differentiate at"
    x = warm_start(point, spec)
    J_a = residual_jacobian(x, sys)
    J_f = _fd_jacobian(x, sys)
    scale = np.maximum(np.abs(J_f).max(axis=1, keepdims=True), 1e-300)
    assert np.max(np.abs(J_a - J_f) / scale) < 1e-6


@pytest.mark.parametrize("tag,par,flags,spec,n_B,T", CASES,
                         ids=[c[0] for c in CASES])
def test_both_backends_find_the_same_state(tag, par, flags, spec, n_B, T):
    """Deleting `backends/` must change no number, only the speed.

    Same equations, different derivative path, so the two roots differ only by
    where each iteration stopped — well inside the 1e-6 residual gate `solve`
    judges convergence on.
    """
    base = _system(par, flags, spec, n_B, T=T)
    ref = solve(base._replace(analytic_jac=False))
    fast = solve(base._replace(analytic_jac=True))
    assert ref.converged and fast.converged
    pairs = [(ref.eps, fast.eps), (ref.P, fast.P), (ref.s, fast.s),
             (ref.matter.mu_B, fast.matter.mu_B),
             (ref.matter.mu_C, fast.matter.mu_C)]
    for f in ("sigma", "omega", "rho"):
        pairs.append((ref.matter.fields[f], fast.matter.fields[f]))
    for a, b in pairs:
        if abs(a) > 1e-9:
            assert abs(b / a - 1.0) < 1e-6


def test_isentropic_takes_the_reference_path():
    """The entropy row is not differentiated analytically, so it must not be
    handed to MINPACK as if it were: `_jacobian` returns None there."""
    from eos.sfho.solver import _jacobian
    sys = _system(NUC, SpeciesFlags(), modes.beta_eq_neutrinoless(), 0.16,
                  SnB=1.0)
    assert _jacobian(sys._replace(analytic_jac=True)) is None
