"""K_sym as an imposed nuclear-matter parameter.

DD2's rho coupling is a single exponential, f_rho = exp[-a(x-1)], so its
curvature at saturation is f''(1) = f'(1)^2: once E_sym and L_sym fix
Gamma_rho and a_rho, K_sym is fixed with them, and over the empirical box it
stays between about -114 and -16 MeV. `couplings.rho_f` adds two shape terms,
b_rho (falls faster than the exponential) and f_rho_inf (levels off), each
covering one side of the exponential's curvature, and
`invert_nmp(..., impose_K_sym=True)` reads f'(1) and f''(1) off L_sym and
K_sym and picks the term in closed form.

What is pinned here: the defaults ARE DD2; both branches and the seam round
trip; a shape with no bounded realisation is a status, not a raise; and the
selector is the argument, never the presence of a "K_sym" key.
"""
import numpy as np
import pytest

from eos import dd2
from eos.dd2 import nmp as dd2_nmp
from eos.dd2.couplings import rho_f, rho_df, rho_d2f
from eos.dd2.parameters import Parameters
from eos.general.physics_constants import hc3


NMP = dict(n_sat=0.153, E_sat=-16.0, m_eff_ratio=0.65, K_sat=230.0,
           E_sym=32.0, L_sym=50.0)
KEYS_WITH_K = tuple(NMP) + ("K_sym",)


def _worst_miss(par, target):
    back = dd2_nmp.compute_nmp(par)
    return max(abs(back[k] - v) / max(abs(v), 1.0) for k, v in target.items())


def test_defaults_are_the_published_exponential():
    par = Parameters.default()
    assert par.b_rho == 0.0 and par.f_rho_inf == 0.0
    for n_B in (0.02, 0.1490, 0.3, 0.9):
        x = n_B / par.n_sat
        _, _, Gr, _, _, dGr = par.couplings_at(n_B)
        assert Gr == pytest.approx(par.gamma_rho * np.exp(-par.a_rho * (x - 1.0)),
                                   rel=1e-15)
        assert dGr == pytest.approx(-par.a_rho * Gr / (par.n_sat * hc3), rel=1e-15)


def test_rho_shape_derivatives_match_differences():
    for shape in ((0.6, 0.3, 0.0), (1.2, 0.0, 0.4), (0.5, 0.2, 0.3)):
        for x in (0.3, 1.0, 2.5):
            # h = 1e-4: the second difference's roundoff grows as eps/h^2, so
            # a smaller step measures the float, not the function.
            h = 1e-4
            fd1 = (rho_f(x + h, *shape) - rho_f(x - h, *shape)) / (2 * h)
            fd2 = (rho_f(x + h, *shape) - 2 * rho_f(x, *shape)
                   + rho_f(x - h, *shape)) / h ** 2
            assert rho_df(x, *shape) == pytest.approx(fd1, rel=1e-7)
            assert rho_d2f(x, *shape) == pytest.approx(fd2, rel=1e-6)


@pytest.mark.parametrize("impose_Q_sat", [False, True])
@pytest.mark.parametrize("K_sym", [-350.0, -150.0, -60.0, 0.0, 80.0])
def test_round_trip_both_branches(K_sym, impose_Q_sat):
    target = dict(NMP, K_sym=K_sym)
    if impose_Q_sat:
        target["Q_sat"] = 300.0
    par, status = dd2_nmp.invert_nmp(target, impose_Q_sat=impose_Q_sat,
                                     impose_K_sym=True)
    assert status.ok, status.message
    assert _worst_miss(par, target) < 1e-9
    assert par.b_rho == 0.0 or par.f_rho_inf == 0.0       # never both on


def test_branches_meet_at_the_exponential():
    """At the exponential's own K_sym the shape terms vanish, from either side."""
    exp_par, _ = dd2_nmp.invert_nmp(NMP)
    K_exp = dd2_nmp.compute_nmp(exp_par)["K_sym"]
    par, status = dd2_nmp.invert_nmp(dict(NMP, K_sym=K_exp), impose_K_sym=True)
    assert status.ok
    assert par.b_rho < 1e-9 and par.f_rho_inf < 1e-9
    assert par.a_rho == pytest.approx(exp_par.a_rho, rel=1e-9)
    below, _ = dd2_nmp.invert_nmp(dict(NMP, K_sym=K_exp - 1.0), impose_K_sym=True)
    above, _ = dd2_nmp.invert_nmp(dict(NMP, K_sym=K_exp + 1.0), impose_K_sym=True)
    assert below.b_rho > 0.0 and below.f_rho_inf == 0.0
    assert above.f_rho_inf > 0.0 and above.b_rho == 0.0


def test_exponential_alone_ties_K_sym_to_L():
    """Why the closure exists: without it, K_sym moves only with L_sym."""
    seen = []
    for L in (30.0, 50.0, 70.0):
        par, _ = dd2_nmp.invert_nmp(dict(NMP, L_sym=L))
        seen.append(dd2_nmp.compute_nmp(par)["K_sym"])
    assert -130.0 < min(seen) and max(seen) < 0.0


def test_unbounded_shape_is_a_status():
    """L_sym high enough that Gamma_rho RISES at saturation, and K_sym asking it
    to keep curving up: no bounded coupling does that."""
    target = dict(NMP, L_sym=130.0, K_sym=400.0)
    par, status = dd2_nmp.invert_nmp(target, impose_K_sym=True)
    assert par is None and not status.ok
    assert "bounded" in status.message


def test_selector_is_the_argument():
    full = dict(NMP, K_sym=-200.0)
    par, status = dd2_nmp.invert_nmp(full)          # K_sym present, not imposed
    assert status.ok and par.b_rho == 0.0 and par.f_rho_inf == 0.0
    with pytest.raises(ValueError, match="no K_sym"):
        dd2_nmp.invert_nmp(NMP, impose_K_sym=True)


def test_build_parametrization_threads_the_selector():
    sample = dict(NMP, K_sym=-200.0)
    par, stage, msg = dd2_nmp.build_parametrization(
        sample, dd2.SpeciesFlags(), impose_K_sym=True)
    assert stage == "ok", msg
    assert dd2_nmp.compute_nmp(par)["K_sym"] == pytest.approx(-200.0, abs=1e-8)


@pytest.mark.parametrize("bad", [dict(b_rho=-0.1), dict(f_rho_inf=1.0),
                                 dict(f_rho_inf=-0.2)])
def test_shape_terms_are_validated(bad):
    from dataclasses import replace
    with pytest.raises(ValueError):
        replace(Parameters.default(), **bad)
