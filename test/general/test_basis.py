"""The conserved-charge basis maps.

These pin the conventions CLAUDE.md fixes -- S = +1 per s quark, C excluding
leptons, mu_C = mu_p - mu_n -- and check that the maps agree bit-for-bit with
the hand-written copies still living in the models, so rerouting a model
through `basis` is provably a no-op rather than hopefully one.
"""
import numpy as np
import pytest

from eos.general.basis import (
    charges_of, charges_from_densities, quark_charges, quark_potentials,
    charge_potentials_from_quarks, species_potential, baryon_potentials,
)
from eos.general.particles import (
    Strange, Proton, Neutron, Lambda, XiM, Electron, SigmaP,
)


# --- the conventions ------------------------------------------------------

def test_strangeness_is_plus_one_per_s_quark():
    """The OPPOSITE of the PDG sign, used consistently throughout."""
    assert charges_of(Strange)[2] == +1.0
    assert charges_of(Lambda)[2] == +1.0
    assert charges_of(XiM)[2] == +2.0


def test_mu_C_is_mu_p_minus_mu_n():
    """The definition that makes beta equilibrium read mu_C + mu_e = 0."""
    mu_B, mu_C = 1000.0, -123.456
    mu_p = species_potential(Proton, mu_B, mu_C)
    mu_n = species_potential(Neutron, mu_B, mu_C)
    assert mu_p - mu_n == pytest.approx(mu_C, rel=1e-15)


def test_neutron_potential_is_the_baryon_potential():
    assert species_potential(Neutron, 942.0, -100.0, 55.0) == pytest.approx(942.0)


def test_leptons_are_excluded_from_the_charge_sums():
    """C is the charge of strongly-interacting matter only."""
    without = charges_from_densities({"p": 0.02, "n": 0.14})
    with_electrons = charges_from_densities({"p": 0.02, "n": 0.14, "e-": 0.02})
    assert with_electrons == without
    assert charges_of(Electron)[1] == -1.0     # the electron still HAS a charge


def test_unknown_species_is_an_error_not_a_zero():
    with pytest.raises(KeyError):
        charges_from_densities({"gluino": 0.1})


# --- the maps -------------------------------------------------------------

def test_quark_charges_match_the_textbook_combination():
    n_u, n_d, n_s = 0.7, 0.9, 0.4
    n_B, n_C, n_S = quark_charges(n_u, n_d, n_s)
    assert n_C == pytest.approx((2.0 * n_u - n_d - n_s) / 3.0, rel=1e-15)
    assert n_S == pytest.approx(n_s, rel=1e-15)
    assert n_B == pytest.approx((n_u + n_d + n_s) / 3.0, rel=1e-14)


def test_symmetric_quark_matter_is_uncharged_and_strange():
    """Equal flavours: charge cancels, strangeness does not."""
    n_B, n_C, n_S = quark_charges(0.5, 0.5, 0.5)
    assert n_C == pytest.approx(0.0, abs=1e-15)
    assert n_S == pytest.approx(0.5)
    assert n_B == pytest.approx(0.5)


def test_quark_potential_round_trip():
    rng = np.random.default_rng(11)
    for _ in range(500):
        mu = tuple(rng.uniform(-2000.0, 2000.0, 3))
        back = charge_potentials_from_quarks(*quark_potentials(*mu))
        assert back == pytest.approx(mu, rel=1e-12, abs=1e-9)


def test_mu_S_enters_the_s_quark_with_a_plus_sign():
    """Under the PDG convention this would be a minus -- the likeliest place
    for a sign to be lost."""
    mu_u, mu_d, mu_s = quark_potentials(mu_B=1000.0, mu_C=0.0, mu_S=80.0)
    assert mu_s - mu_d == pytest.approx(80.0)
    assert mu_u == pytest.approx(1000.0 / 3.0)


def test_baryon_potentials_cover_the_octet():
    mu_B, mu_C, mu_S = 1100.0, -90.0, 40.0
    mus = baryon_potentials(mu_B=mu_B, mu_C=mu_C, mu_S=mu_S)
    assert mus["n"] == pytest.approx(mu_B)                       # B=1, C=0, S=0
    assert mus["p"] == pytest.approx(mu_B + mu_C)                # C=+1
    assert mus["Lambda"] == pytest.approx(mu_B + mu_S)           # S=+1
    # Xi- carries C = -1, so a NEGATIVE mu_C raises its potential rather than
    # lowering it; and S = +2.
    assert mus["Xi-"] == pytest.approx(mu_B - mu_C + 2 * mu_S)
    assert mus["Xi-"] > mu_B
    assert mus["Sigma+"] == pytest.approx(
        species_potential(SigmaP, mu_B, mu_C, mu_S))


# --- agreement with the copies still in the models ------------------------

def test_matches_the_hardcoded_quark_charge_in_the_models():
    """alphabag, vmit and zlvmit each spell this out; all must agree exactly.

    Bit-for-bit, not approximately: the coefficients in `basis` come from the
    particle table, and if that table ever stops producing exactly 2/3 and
    -1/3 the models would silently disagree with it.
    """
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(5000):
        n_u, n_d, n_s = rng.uniform(0.0, 2.0, 3)
        hardcoded = (2.0 / 3.0) * n_u - (1.0 / 3.0) * n_d - (1.0 / 3.0) * n_s
        worst = max(worst, abs(quark_charges(n_u, n_d, n_s)[1] - hardcoded))
    assert worst == 0.0, f"differs by {worst:.3e}"


def test_matches_the_mixed_engine_copy():
    from eos.mixed.charges import quark_charges as mixed_version

    rng = np.random.default_rng(5)
    for _ in range(2000):
        n = tuple(rng.uniform(0.0, 2.0, 3))
        assert mixed_version(*n) == quark_charges(*n)


def test_matches_the_sfho_hadronic_decomposition():
    """sfho builds mu_i inline as B mu_B + C mu_C + S mu_S."""
    rng = np.random.default_rng(7)
    for _ in range(2000):
        mu_B, mu_C, mu_S = rng.uniform(-2000.0, 2000.0, 3)
        for p in (Proton, Neutron, Lambda, XiM):
            inline = p.baryon_no * mu_B + p.charge * mu_C + p.strangeness * mu_S
            assert inline == species_potential(p, mu_B, mu_C, mu_S)


def test_n_B_summed_form_agrees_with_the_divided_form_to_rounding():
    """sum_i B_i n_i and (n_u+n_d+n_s)/3 differ by a few ulp.

    Multiplying three times by the float nearest 1/3 and adding is not the
    same operation as adding and dividing once. `basis` uses the summed form
    because it generalises to any species set; the difference is ~1e-16
    relative, six orders below the regression tolerance, but it is why
    rerouting a model here is not expected to be bit-identical.
    """
    rng = np.random.default_rng(13)
    worst = 0.0
    for _ in range(5000):
        n_u, n_d, n_s = rng.uniform(0.0, 2.0, 3)
        divided = (n_u + n_d + n_s) / 3.0
        worst = max(worst, abs(quark_charges(n_u, n_d, n_s)[0] - divided))
    assert worst < 1e-15
