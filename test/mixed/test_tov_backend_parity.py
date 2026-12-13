"""
The two TOV backends must agree on a hybrid equation of state.

`mass_radius_mixed` defaults to the Numba backend, so this pins that default to
the readable scipy reference it is validated against. Both eta = 0 (a Gibbs
mixed phase, pressure rising through the window) and eta = 1 (a Maxwell
plateau with a genuine density jump) are checked: the plateau is the case where
the fast backend has to apply the Takatsy & Kovacs tidal correction across the
discontinuity explicitly, so it is the one that could plausibly break.
"""
import numpy as np
import pytest

from eos.dd2 import Parameters, SpeciesFlags
from eos.mixed import (
    beta_eq_neutrinoless, build_hybrid_table, mass_radius_mixed,
)
from eos.mixed.adapters import default_pair
from eos.vmit.parameters import Parameters as VMITParameters


@pytest.fixture(scope="module")
def setup():
    par = Parameters.default()
    flags = SpeciesFlags(hyperons=False, muons=False)
    # 440 points, not 220. Comparing two integrators across a Maxwell plateau
    # only means something once the plateau itself is resolved: at 220 points
    # the backends differed by 6.3% in Lambda at eta = 1 against 1.8% at
    # eta = 0, and doubling the grid brings them to 2.2% and 2.1%. That the
    # discontinuous case stops standing out is the evidence the difference is
    # the integrators' generic discretization error and not the jump — the
    # comparison at 220 points was measuring how the plateau edges happened to
    # fall between grid points.
    grid = np.linspace(0.1 * par.n_sat, 12.0 * par.n_sat, 440)
    return default_pair(par, flags, VMITParameters.default()), grid


# Per-eta M_max tolerance [Msun]. These are the MEASURED differences on the
# grid above, not round numbers: eta = 0 agrees to 3.5e-5, eta = 1 to 3.7e-4,
# each kept with about a factor 3 of headroom. Both are flat in the
# central-density resolution (unchanged from n_ec = 100 to 400), so what is
# left is the integrators themselves. The eta = 0 bound stays the tighter of
# the two deliberately: letting the smooth case inherit the plateau's
# tolerance would stop it detecting anything.
MMAX_TOL = {0.0: 1e-4, 1.0: 1e-3}


@pytest.mark.parametrize("eta", [0.0, 1.0])
def test_fast_matches_scipy(setup, eta):
    pair, grid = setup
    spec = beta_eq_neutrinoless()
    # Build the core EoS once; both backends must integrate the SAME table, or
    # the comparison would fold in solver noise that has nothing to do with the
    # integrator.
    core = build_hybrid_table(pair, grid, eta, spec, T=0.0)
    assert core.has_transition, "no transition: nothing to compare"

    kw = dict(T=0.0, table=core, n_ec=100, crust="No")
    fast = mass_radius_mixed(pair, grid, eta, spec, backend="fast", **kw)
    ref = mass_radius_mixed(pair, grid, eta, spec, backend="scipy", **kw)

    assert fast["M_max"] == pytest.approx(ref["M_max"], abs=MMAX_TOL[eta])
    assert fast["R_Mmax"] == pytest.approx(ref["R_Mmax"], abs=0.01)
    if np.isfinite(ref["R_1p4"]):
        assert fast["R_1p4"] == pytest.approx(ref["R_1p4"], abs=0.01)

    # Tidal deformability over the whole stable branch. Lambda spans orders of
    # magnitude, so it is compared relatively and only where both are positive.
    lam_f, lam_r = fast["results"][:, -1], ref["results"][:, -1]
    n = min(lam_f.size, lam_r.size)
    good = np.isfinite(lam_f[:n]) & np.isfinite(lam_r[:n]) & (lam_r[:n] > 0)
    assert good.any()
    rel = np.abs(lam_f[:n][good] - lam_r[:n][good]) / lam_r[:n][good]
    assert rel.max() < 0.05, f"Lambda differs by {rel.max():.1%}"


def test_default_backend_is_fast(setup):
    """The default must be the fast path — that is the point of the flip."""
    pair, grid = setup
    core = build_hybrid_table(pair, grid, 0.0, beta_eq_neutrinoless(), T=0.0)
    default = mass_radius_mixed(pair, grid, 0.0, beta_eq_neutrinoless(),
                                T=0.0, table=core, n_ec=60, crust="No")
    explicit = mass_radius_mixed(pair, grid, 0.0, beta_eq_neutrinoless(),
                                 T=0.0, table=core, n_ec=60, crust="No",
                                 backend="fast")
    assert default["M_max"] == pytest.approx(explicit["M_max"], rel=1e-12)
