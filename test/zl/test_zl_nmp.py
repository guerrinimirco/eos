"""
The ZL nuclear-matter-parameter map, forward only.

The five published values of Constantinou et al. are quoted in
`eos/zl/parameters.py` and in `zl.tex`. Until `nmp.py` existed nothing in the
repository reproduced them, so they were provenance rather than a check. Every
one is a PREDICTION: ZL imposes no saturation condition, so even n_sat is found
from P = 0 rather than declared.

The inverse map is closed form -- no seed, no basin, no restart count -- and is
checked here by round trip: couplings -> NMPs -> couplings, back to the forward
map's own stencil. Two conventions decide whether that round trip means
anything, and both are pinned below rather than left to a reader: the rest-mass
bookkeeping in Eb = E_sat - E_sat_K, and WHICH E_sym (this repository uses the
quadratic coefficient; Constantinou et al. use the full PNM - SNM step).
"""
import pytest

from eos.zl import Parameters, compute_nmp, invert_nmp, from_nmp
from eos.zl.nmp import (saturation_density, pressure, symmetry_energy,
                        energy_per_baryon)


#: Constantinou et al., as quoted in parameters.py. Tolerances are the
#: published precision, not a fudge: these carry 4-5 significant figures.
PUBLISHED = {"n_sat": (0.15951, 5e-5), "E_sat": (-16.00, 5e-3),
             "K_sat": (250.2, 5e-2), "E_sym": (30.85, 5e-3),
             "L_sym": (41.26, 2e-2)}


@pytest.fixture(scope="module")
def nmp():
    return compute_nmp(Parameters.default())


@pytest.mark.parametrize("name", sorted(PUBLISHED))
def test_published_value_reproduces(nmp, name):
    target, tol = PUBLISHED[name]
    assert abs(nmp[name] - target) <= tol, (
        f"{name} = {nmp[name]:.5f} vs published {target}")


def test_saturation_is_where_the_pressure_vanishes(nmp):
    """n_sat is defined by P = 0, so P must actually vanish there."""
    par = Parameters.default()
    assert abs(pressure(par, nmp["n_sat"], 0.0)) < 1e-9


def test_predictions_beyond_the_published_set_are_returned(nmp):
    """Q_sat and K_sym are reported, not imposed -- section 5 wants them as
    predictions. Their values are not pinned; only their presence is."""
    assert "Q_sat" in nmp and "K_sym" in nmp


def test_symmetry_energy_is_step_independent():
    """The beta -> 0 curvature must not depend on the difference step.

    ZL's E/A is smooth enough to take the definition directly, which is why
    this model uses the curvature where eos.did.nmp needs a full step to pure
    neutron matter. If that ever stops holding, this fails before the published
    comparison drifts.
    """
    par = Parameters.default()
    n_sat = saturation_density(par)
    coarse = symmetry_energy(par, n_sat, d=1e-2)
    fine = symmetry_energy(par, n_sat, d=1e-3)
    assert coarse == pytest.approx(fine, abs=1e-4)


# =============================================================================
# THE INVERSE MAP
# =============================================================================

#: A target away from the shipped set, so the round trip cannot pass by
#: accidentally returning the parameters it started from.
TARGET = {"n_sat": 0.16, "E_sat": -16.0, "K_sat": 250.0,
          "E_sym": 31.6, "L_sym": 43.0}

#: The couplings that target inverts to, captured from the closed form and
#: independently reproduced from the algebra of `zl.tex` section 7. Five
#: digits: the inversion is exact, so these are not a tolerance question.
EXPECTED = {"a0": -96.6555, "b0": 58.8619, "gamma": 1.39854,
            "a1": -25.1985, "b1": 7.1850}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_inversion_returns_the_closed_form(name):
    par, status = invert_nmp(TARGET, gamma1=2.45)
    assert status.ok, status.message
    assert getattr(par, name) == pytest.approx(EXPECTED[name], abs=5e-5)


@pytest.mark.parametrize("key", sorted(TARGET))
def test_round_trip_to_the_forward_map_stencil(key):
    """couplings -> NMPs -> couplings reproduces the target.

    n_sat, E_sat and E_sym return to machine precision: the inversion imposes
    them exactly. K_sat and L_sym return to about 1e-2 MeV, which is the
    stencil `compute_nmp` differentiates with -- the inversion supplies the
    interaction curvature analytically while the forward map re-measures it by
    finite difference. Tightening this asserts below the forward map's own
    noise floor; see `eos/dd2/nmp.py` for the same distinction drawn there.
    """
    stencil = {"n_sat": 1e-12, "E_sat": 1e-10, "E_sym": 1e-5,
               "K_sat": 5e-2, "L_sym": 5e-2}
    par = from_nmp(TARGET, gamma1=2.45)
    assert compute_nmp(par)[key] == pytest.approx(TARGET[key],
                                                  abs=stencil[key])


def test_gamma1_must_be_named_and_cannot_be_named_twice():
    """The isovector sector has ONE free choice; the caller names it once.

    Six couplings against five NMPs leaves a one-parameter family, so a
    default gamma1 would pick the functional's high-density isovector
    behaviour on the caller's behalf -- there is deliberately none.
    """
    with pytest.raises(ValueError):
        invert_nmp(TARGET)
    with pytest.raises(ValueError):
        invert_nmp(dict(TARGET, K_sym=-90.0), gamma1=2.45)


def test_K_sym_closes_the_isovector_sector_instead_of_gamma1():
    """ZL is the one model here that can impose K_sym: three isovector knobs
    (a1, b1, gamma1) against three isovector data (E_sym, L_sym, K_sym)."""
    par, status = invert_nmp(dict(TARGET, K_sym=-90.0))
    assert status.ok, status.message
    got = compute_nmp(par)
    assert got["K_sym"] == pytest.approx(-90.0, abs=5e-2)
    assert got["E_sym"] == pytest.approx(TARGET["E_sym"], abs=1e-5)


def test_Q_sat_is_rigid_in_ZL():
    """Q_sat is NOT free: the interaction carries one power-law term, so
    Q_sat_pot = 3 (gamma - 2) K_sat_pot exactly, and {n_sat, E_sat, K_sat}
    already fix gamma and b0. A prior over (K_sat, Q_sat) in ZL therefore
    lives on a curve, not in a plane.

    Asserted where the identity is exact: Q_sat must not move when the
    ISOVECTOR inputs move, since nothing isovector reaches gamma or b0. Doing
    it this way needs no tolerance at all -- the two numbers are bit-equal --
    where comparing the third-derivative stencil against 3(gamma - 2) K_sat
    could only be checked to its own truncation error, 4e-4 relative at
    h = 0.02.
    """
    _, iso = invert_nmp(TARGET, gamma1=2.45)
    _, moved = invert_nmp(dict(TARGET, E_sym=28.0, L_sym=70.0), gamma1=3.1)
    assert iso.predictions["Q_sat"] == moved.predictions["Q_sat"]


def test_the_two_E_sym_conventions_are_pinned():
    """The trap that makes a round trip fail for the wrong reason.

    `symmetry_energy` is the quadratic coefficient; Constantinou et al. quote
    the full PNM - SNM step. One functional, two numbers -- and the familiar
    {31.6, 43} is the SHIPPED set stated in the second convention, which is
    why inverting it gives a1 = -25.20 against the shipped -26.06.
    """
    par = Parameters.default()
    n_sat = saturation_density(par)
    quadratic = symmetry_energy(par, n_sat)
    full_step = (energy_per_baryon(par, n_sat, -1.0)
                 - energy_per_baryon(par, n_sat, 0.0))
    assert quadratic == pytest.approx(30.848, abs=5e-3)
    assert full_step == pytest.approx(31.561, abs=5e-3)


def test_E_sat_is_a_binding_energy_on_both_sides():
    """The rest-mass convention, pinned where it bites.

    Eb = E_sat - E_sat_K is the interaction piece only when both sides carry
    the rest mass or neither does. Neither does here, so the E_sat handed to
    the inversion is a BINDING energy: feed -16 and the recovered functional
    binds at -16, not at m - 16. A derivation carrying an explicit "+ m_H"
    reads the same symbol the other way and lands 939 MeV away, which this
    catches outright rather than as a tolerance.
    """
    par = from_nmp(TARGET, gamma1=2.45)
    n_sat = saturation_density(par)
    assert energy_per_baryon(par, n_sat, 0.0) == pytest.approx(-16.0, abs=1e-9)


def test_an_unrealisable_target_is_a_return_value_not_a_raise():
    """CLAUDE.md section 6: a sampler must be able to score a bad point and
    move on. A target whose recovered functional saturates outside
    N_SAT_BRACKET fails through `status`, not through an exception."""
    beyond = dict(TARGET, n_sat=0.30)          # outside N_SAT_BRACKET
    par, status = invert_nmp(beyond, gamma1=2.45)
    assert not status.ok
    assert "saturate" in status.message
    with pytest.raises(RuntimeError):
        from_nmp(beyond, gamma1=2.45)
