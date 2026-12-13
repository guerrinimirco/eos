"""SFHo's inverse nuclear-matter-parameter map.

The one thing worth asserting about an inverse map is that it inverts: run
`compute_nmp` forward on what `invert_nmp` returned and get the targets back.
Everything else here is about how failure is reported, which CLAUDE.md section
6 makes a return value rather than an exception at every public boundary.
"""
import pickle

import pytest

from eos.sfho.nmp import (
    CROSS_COUPLING_LIMIT, compute_nmp, from_nmp, invert_nmp,
)
from eos.sfho.parameters import Parameters

KEYS = ("n_sat", "E_sat", "m_eff_ratio", "K_sat", "E_sym", "L_sym")

#: Targets spanning the useful corners: the SFHo neighbourhood, a soft/stiff
#: pair, and an L_sym well above anything the published set reaches.
TARGETS = [
    dict(n_sat=0.160, E_sat=-16.00, m_eff_ratio=0.75, K_sat=240.0,
         E_sym=32.0, L_sym=60.0),
    dict(n_sat=0.155, E_sat=-15.80, m_eff_ratio=0.70, K_sat=260.0,
         E_sym=30.0, L_sym=40.0),
    dict(n_sat=0.165, E_sat=-16.50, m_eff_ratio=0.80, K_sat=220.0,
         E_sym=34.0, L_sym=90.0),
    dict(n_sat=0.158, E_sat=-16.20, m_eff_ratio=0.76, K_sat=245.0,
         E_sym=31.5, L_sym=120.0),
]


def test_published_set_is_its_own_fixed_point():
    """Inverting SFHo's own forward map returns SFHo's own couplings.

    The seed is the answer here, so this is a statement about the EQUATIONS
    rather than about the search: if any condition were written wrongly, the
    published couplings would not be a root of it.
    """
    base = Parameters.default()
    forward = compute_nmp(base)
    par, status = invert_nmp(**{k: forward[k] for k in KEYS})
    assert status.ok, status.message
    for name in ("g_sigma_N", "g_omega_N", "g2", "g3", "g_rho_N"):
        assert getattr(par, name) == pytest.approx(getattr(base, name),
                                                   rel=1e-10)
    assert par.b_coeffs[1] == pytest.approx(base.b_coeffs[1], rel=1e-10)


@pytest.mark.parametrize("target", TARGETS,
                         ids=[f"L{t['L_sym']:.0f}" for t in TARGETS])
def test_forward_map_recovers_the_targets(target):
    par, status = invert_nmp(**target)
    assert status.ok, status.message
    forward = compute_nmp(par)
    for key in KEYS:
        assert forward[key] == pytest.approx(target[key], rel=1e-5), key


@pytest.mark.parametrize("target", TARGETS[:2],
                         ids=[f"L{t['L_sym']:.0f}" for t in TARGETS[:2]])
def test_predictions_are_the_forward_maps_own_numbers(target):
    """Q_sat and K_sym are imposed by nothing, so they are reported as
    predictions — and must be the same numbers the forward map computes from
    the recovered couplings, not a separately-stencilled estimate."""
    par, status = invert_nmp(**target)
    forward = compute_nmp(par)
    assert status.predictions["Q_sat"] == pytest.approx(forward["Q_sat"])
    assert status.predictions["K_sym"] == pytest.approx(forward["K_sym"])


def test_runaway_cross_coupling_is_a_return_value():
    """A target reachable only on the runaway branch comes back ok=False.

    E_sym's potential term is n g_rho^2 / [8 (m_rho^2 + 2A)] with A = g_rho^2
    f, so it SATURATES as g_rho grows and a runaway root can reproduce targets
    the physical branch also reproduces. This target (low m*/m, low L_sym) has
    only the runaway root: it fits every NMP exactly at 2A/m_rho^2 = +109,
    against +0.37 for published SFHo. It is refused rather than returned,
    because a fit that reproduces the inputs by an unphysical rho sector is
    worse than no fit.
    """
    par, status = invert_nmp(n_sat=0.150, E_sat=-16.0, m_eff_ratio=0.60,
                             K_sat=280.0, E_sym=28.0, L_sym=20.0)
    assert not status.ok
    assert par is None
    assert "runaway" in status.message


def test_unphysical_effective_mass_raises():
    """m*/m outside the physical window is a malformed REQUEST, not a solve
    that failed, so it raises before any solve happens."""
    with pytest.raises(ValueError, match="infeasible"):
        invert_nmp(n_sat=0.16, E_sat=-16.0, m_eff_ratio=0.20, K_sat=240.0,
                   E_sym=32.0, L_sym=60.0)


def test_missing_target_raises():
    with pytest.raises(ValueError, match="missing"):
        invert_nmp(n_sat=0.16, E_sat=-16.0, m_eff_ratio=0.75, K_sat=240.0)


def test_from_nmp_raises_where_invert_nmp_reports():
    """`from_nmp` returns parameters alone, so it has nowhere to put a
    failure and must raise; `invert_nmp` is what a sampler calls."""
    with pytest.raises(RuntimeError, match="inversion failed"):
        from_nmp(n_sat=0.150, E_sat=-16.0, m_eff_ratio=0.60, K_sat=280.0,
                 E_sym=28.0, L_sym=20.0)


def test_inversion_is_deterministic_and_picklable():
    """Same inputs, same outputs, and the result survives a process boundary
    — both required for multiprocessing inference (CLAUDE.md section 6)."""
    target = TARGETS[0]
    first, _ = invert_nmp(**target)
    second, _ = invert_nmp(**target)
    assert first.g_sigma_N == second.g_sigma_N
    assert first.g_rho_N == second.g_rho_N
    assert first.b_coeffs[1] == second.b_coeffs[1]
    revived = pickle.loads(pickle.dumps(first))
    assert revived.g_rho_N == first.g_rho_N


def test_accepted_fits_stay_on_the_physical_branch():
    from eos.sfho.nmp import _snm
    for target in TARGETS:
        par, status = invert_nmp(**target)
        assert status.ok
        at = _snm(par, target["n_sat"])
        cross = 2.0 * par.compute_A(at.matter.fields["sigma"], at.matter.fields["omega"]) / par.m_rho ** 2
        assert abs(cross) < CROSS_COUPLING_LIMIT


def test_no_exception_escapes_at_an_awkward_saturation_density():
    """A target n_sat near the edge of the forward map's own bracket must not
    throw out of a public boundary.

    `compute_nmp` locates saturation by bisection in [0.12, 0.20] fm^-3 and
    raises if the recovered couplings saturate outside it — which is only used
    here to report Q_sat and K_sym. The couplings are still the answer, so the
    predictions are dropped and the inversion reports; a sampler drawing an
    awkward n_sat must be able to score the point and move on (CLAUDE.md
    section 6).
    """
    par, status = invert_nmp(n_sat=0.115, E_sat=-16.0, m_eff_ratio=0.75,
                             K_sat=240.0, E_sym=32.0, L_sym=60.0)
    assert status.ok
    assert par is not None
    assert status.predictions == {}
