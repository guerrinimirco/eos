"""The shape coefficients the NMP closure holds rather than fits.

DD2's default isoscalar closure imposes {P(n_sat)=0, E_sat, m*/m, K_sat} and
pins `nmp.PINNED_DEFAULT` -- c_sigma and c_omega -- at the published values,
because only P and K_sat carry shape information among those rows. Which
values they are pinned AT is therefore a choice, and these tests are about
that choice being the caller's and being consequential.

WHY c_sigma AND NOT b_sigma. The closure holds the ratio r = f''(1)/f'(1) of
each isoscalar coupling, and r is a function of c alone (`nmp.r_of_c`), so
pinning c IS pinning r -- the coordinate in which the saturation conditions
are polynomial and single-valued. b_sigma is FITTED here, and recovers the
published value at DD2's own NMPs rather than being held there. The count of
held coefficients, and the physics argument below, are unchanged.

The sharp fact is that the six nuclear-matter parameters come back to round-off
whatever the held pair is: the shape acts above saturation and the imposed
rows do not. A likelihood built on NMPs alone cannot see this direction at
all, which is exactly why leaving it pinned silently is a decision worth
making explicitly.
"""
import numpy as np
import pytest

from eos import dd2
from eos.dd2 import nmp as dd2_nmp


NMP = dict(n_sat=0.153, E_sat=-16.0, m_eff_ratio=0.70, K_sat=222.0,
           E_sym=30.0, L_sym=45.0)
NUCLEONIC = dd2.SpeciesFlags()


def _worst_nmp_miss(par):
    got = dd2_nmp.forward_maps(par)
    return max(abs(got[key] - want) / abs(want) for key, want in NMP.items())


def test_default_is_the_published_pair():
    par, status = dd2_nmp.invert_nmp(NMP)
    published = dd2.Parameters.default()
    assert status.ok
    assert par.c_sigma == published.c_sigma
    assert par.c_omega == published.c_omega


@pytest.mark.parametrize("pinned", [
    {"c_sigma": 1.0},
    {"c_omega": 1.0631},
    {"c_sigma": 2.5, "c_omega": 0.5724},
])
def test_the_nmps_are_reproduced_whatever_the_shape_is(pinned):
    """The point of the whole file: the imposed rows do not constrain these.

    If this ever fails the other way -- a shape coefficient changing the
    recovered NMPs -- then pinning them would be a fit choice rather than a
    free direction, and the argument for exposing them changes.
    """
    par, status = dd2_nmp.invert_nmp(NMP, pinned=pinned)
    assert status.ok
    for name, value in pinned.items():
        assert getattr(par, name) == value
    assert _worst_nmp_miss(par) < 1e-9


def test_c_sigma_moves_a_prediction_even_though_it_moves_no_target():
    """Q_sat is not imposed, so it is where the held shape shows up.

    Measured: c_sigma 1.0 -> Q_sat -417.8 MeV, c_sigma 2.5 -> -216.9, on NMPs
    that both reproduce to better than 5e-12. That 200 MeV is the direction an
    NMP likelihood cannot see and a stellar one can.
    """
    low, _ = dd2_nmp.invert_nmp(NMP, pinned={"c_sigma": 1.0})
    high, _ = dd2_nmp.invert_nmp(NMP, pinned={"c_sigma": 2.5})
    assert dd2_nmp.compute_nmp(low)["Q_sat"] < dd2_nmp.compute_nmp(high)["Q_sat"] - 100.0


def test_the_sample_carries_them_like_any_other_coupling_knob():
    par, stage, message = dd2_nmp.build_parametrization(
        dict(NMP, c_sigma=2.5, c_omega=1.0631), NUCLEONIC)
    assert stage == "ok", message
    assert (par.c_sigma, par.c_omega) == (2.5, 1.0631)
    assert _worst_nmp_miss(par) < 1e-9


def test_the_pinned_argument_does_the_same_job():
    par, stage, message = dd2_nmp.build_parametrization(
        NMP, NUCLEONIC, pinned=dict(c_sigma=2.5, c_omega=1.0631))
    assert stage == "ok", message
    assert (par.c_sigma, par.c_omega) == (2.5, 1.0631)
    assert _worst_nmp_miss(par) < 1e-9


def test_the_sample_wins_KEY_BY_KEY_over_the_argument():
    """The precedence `hyperon_potentials` follows, applied here.

    Overriding dict-by-dict instead would silently drop c_omega back to the
    published value the moment a sampler put c_sigma alone on an axis, which
    is exactly when nobody would look.
    """
    par, stage, _ = dd2_nmp.build_parametrization(
        dict(NMP, c_sigma=1.0), NUCLEONIC,
        pinned=dict(c_sigma=2.5, c_omega=1.0631))
    assert stage == "ok"
    assert par.c_sigma == 1.0               # the sample
    assert par.c_omega == 1.0631            # still the argument


def test_pinning_what_the_closure_fits_raises():
    """Both closures FIT b_sigma, so pinning it is two requests at once.

    Under impose_Q_sat, c_sigma is fitted too -- that closure holds c_omega
    alone, exactly as the iterative one did.
    """
    with pytest.raises(ValueError, match="fits 'b_sigma'"):
        dd2_nmp.invert_nmp(dict(NMP, Q_sat=-497.0), impose_Q_sat=True,
                           pinned={"b_sigma": 0.8})
    with pytest.raises(ValueError, match="fits 'c_sigma'"):
        dd2_nmp.invert_nmp(dict(NMP, Q_sat=-497.0), impose_Q_sat=True,
                           pinned={"c_sigma": 1.5})
    with pytest.raises(ValueError, match="fits 'b_sigma'"):
        dd2_nmp.invert_nmp(NMP, pinned={"b_sigma": 0.8})
    # c_omega is still held under that closure, so it is still settable
    par, status = dd2_nmp.invert_nmp(dict(NMP, Q_sat=-497.0),
                                     impose_Q_sat=True,
                                     pinned={"c_omega": 0.9})
    assert status.ok and par.c_omega == 0.9


def test_a_name_that_is_no_shape_coefficient_raises():
    with pytest.raises(ValueError, match="does not carry 'gamma_sigma'"):
        dd2_nmp.invert_nmp(NMP, pinned={"gamma_sigma": 9.0})
