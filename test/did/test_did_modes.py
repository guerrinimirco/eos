"""The DID modes: what each one closes, and what the model refuses.

The closures themselves are asserted numerically by
`eos.did.verify.run_full_check`. What this file pins is the contract around
them -- which mode takes which conditions, which requests raise rather than
being quietly accepted, and what the flags actually change -- because that is
where a silent acceptance does its damage: a mode that ignores a condition
still returns a number, and a number that answered the wrong question is worse
than an exception.
"""
import math

import numpy as np
import pytest

from eos.did.couplings import su3_vector_ratios
from eos.did import (
    MODE_FRACTIONS, Parameters, SpeciesFlags, eos_point, eos_response,
    eos_table, solve_beta_eq_neutrino_trapped, solve_beta_eq_neutrinoless,
    solve_fixed_yc, solve_fixed_yc_ys,
)


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


@pytest.fixture(scope="module")
def octet():
    return SpeciesFlags(hyperons=True, muons=True)


# ---------------------------------------------------------------------------
# What each mode closes
# ---------------------------------------------------------------------------
def test_beta_equilibrium_is_neutral_and_beta_equilibrated(par, octet):
    point = solve_beta_eq_neutrinoless(par, 0.4, octet, T=10.0)
    assert point.converged
    assert point.n_C == pytest.approx(point.n_e + point.n_mu, rel=1e-10)
    assert point.mu_C + point.mu_e == pytest.approx(0.0, abs=1e-8)
    assert point.mu_S == 0.0 and point.mu_nue == 0.0


def test_trapped_mode_holds_the_lepton_fraction(par, octet):
    point = solve_beta_eq_neutrino_trapped(par, 0.4, 0.4, octet, T=20.0)
    assert point.converged
    assert point.Y_Le == pytest.approx(0.4, rel=1e-10)
    assert point.mu_nue > 0.0
    assert point.mu_C + point.mu_e == pytest.approx(point.mu_nue, abs=1e-8)


@pytest.mark.parametrize("leptons", [False, True])
def test_fixed_yc_holds_the_total_non_leptonic_charge(par, octet, leptons):
    """Y_C is the charge of strongly-interacting matter, leptons excluded.
    With leptons=True the electrons and muons neutralize it, so the total is
    neutral AND Y_C is held; with leptons=False the matter is charged, which
    is what a mixed-phase construction needs per pure phase."""
    point = solve_fixed_yc(par, 0.4, 0.3, octet, T=10.0, leptons=leptons)
    assert point.converged
    assert point.Y_C == pytest.approx(0.3, rel=1e-10)
    if leptons:
        assert point.n_C == pytest.approx(point.n_e + point.n_mu, rel=1e-9)
    else:
        assert point.n_e == 0.0 and point.n_mu == 0.0


def test_fixed_yc_ys_holds_both(par, octet):
    point = solve_fixed_yc_ys(par, 0.5, 0.3, 0.05, octet, T=20.0)
    assert point.converged
    assert point.Y_C == pytest.approx(0.3, rel=1e-10)
    assert point.Y_S == pytest.approx(0.05, rel=1e-10)
    assert point.mu_S != 0.0


def test_fixed_yc_ys_refuses_matter_with_no_strangeness(par):
    """With nucleons only, n_S = 0 identically: the row is satisfied at
    Y_S = 0 for any mu_S and unsatisfiable otherwise, so the potential
    returned would be wherever the solver's path happened to end."""
    with pytest.raises(ValueError, match="strange"):
        solve_fixed_yc_ys(par, 0.4, 0.3, 0.0, SpeciesFlags(), T=10.0)


# ---------------------------------------------------------------------------
# The entropy axis
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode,conditions", [
    ("beta_eq_neutrinoless", {}),
    ("beta_eq_neutrino_trapped", {"Y_Le": 0.4}),
    ("fixed_YC", {"Y_C": 0.3, "leptons": False}),
    ("fixed_YC", {"Y_C": 0.3, "leptons": True}),
    ("fixed_YC_YS", {"Y_C": 0.3, "Y_S": 0.05}),
])
def test_entropy_per_baryon_stands_in_for_temperature(par, octet, mode,
                                                      conditions):
    """CLAUDE.md section 3: an entropy per baryon is accepted anywhere a
    temperature is. The leptons=True case is the one that is easy to get
    wrong -- the neutralizing leptons enter no field equation but do carry
    entropy, so the row that fixes T has to see them."""
    result = eos_point(par, mode, octet, n_B=0.3, SnB=2.0, **conditions)
    assert result.ok
    assert result.point.entropy_per_baryon == pytest.approx(2.0, rel=1e-8)
    assert result.point.T > 0.0


# ---------------------------------------------------------------------------
# What the API refuses
# ---------------------------------------------------------------------------
def test_unknown_mode_raises(par, octet):
    with pytest.raises(ValueError, match="unknown mode"):
        eos_point(par, "maxwell", octet, n_B=0.3, T=0.0)


def test_missing_and_extra_conditions_raise(par, octet):
    with pytest.raises(ValueError, match="needs"):
        eos_point(par, "fixed_YC", octet, n_B=0.3, T=0.0)
    with pytest.raises(ValueError, match="does not take"):
        eos_point(par, "beta_eq_neutrinoless", octet, n_B=0.3, T=0.0, Y_C=0.3)


def test_muon_lepton_family_raises_rather_than_being_ignored(par, octet):
    """The muon SPECIES is wired; the muon lepton NUMBER as a conserved charge
    is not, and an unwired condition must never become a silent no-op."""
    with pytest.raises(NotImplementedError, match="muon lepton family"):
        eos_point(par, "beta_eq_neutrino_trapped", octet, n_B=0.3, T=10.0,
                  Y_Le=0.4, Y_Lmu=0.05)


def test_both_or_neither_temperature_axis_raises(par, octet):
    with pytest.raises(ValueError, match="exactly one"):
        eos_point(par, "beta_eq_neutrinoless", octet, n_B=0.3)
    with pytest.raises(ValueError, match="exactly one"):
        eos_point(par, "beta_eq_neutrinoless", octet, n_B=0.3, T=0.0, SnB=1.0)


def test_phi_sector_has_no_off_switch(par):
    """DID carries the phi sector structurally: no flag, and -- unlike DD2Y or
    SFHo -- no coupling that removes it either. g_omega and g_phi are derived
    from (g~_omegaN, z) by Eq. 52, and the per-multiplet ratios
    g_phi/g_8 = -tan(theta) - c_i(z, alpha) have no common zero, so there is
    no parameter set that turns it off. CLAUDE.md section 4."""
    assert not hasattr(SpeciesFlags(), "phi_field")
    for z, tan_theta in ((par.z, par.tan_theta),          # published
                         (1.0 / math.sqrt(6.0), par.tan_theta),  # SU(6): N only
                         (par.z, 0.0),                    # no mixing: Lam/Sig only
                         (0.0, par.tan_theta)):
        ratios = su3_vector_ratios(z, par.alpha, tan_theta)
        g_phi = [abs(g) for _, g in ratios.values()]
        assert max(g_phi) > 1e-3, (
            f"(z={z}, tan_theta={tan_theta}) zeroes every phi coupling; DID's "
            f"phi sector was believed structural")


def test_unimplemented_freeze_raises(par, octet):
    with pytest.raises(NotImplementedError, match="not wired"):
        eos_response(par, "beta_eq_neutrinoless", octet, frozen="fast",
                     n_B=0.3, T=10.0)


# ---------------------------------------------------------------------------
# Non-convergence is a return value
# ---------------------------------------------------------------------------
def test_non_convergence_is_reported_not_raised(par, octet):
    """A sampler walks into unphysical corners constantly; every public entry
    point has to score the point and move on."""
    result = eos_point(par, "fixed_YC", octet, n_B=1e-6, T=0.0, Y_C=0.5)
    assert isinstance(result.ok, bool)          # a status, not an exception
    if not result.ok:
        assert result.point is not None         # what the solve reached


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def test_table_sweeps_every_line_and_reports_progress(par, octet):
    seen = []
    result = eos_table(par, "fixed_YC", octet,
                       axes={"nB": np.linspace(0.1, 0.8, 12),
                             "T": [0.0, 20.0], "Y_C": [0.1, 0.5]},
                       leptons=True, progress=seen.append)
    assert len(result.points) == 4 == len(seen)
    assert all(len(line) == 12 for line in result.points)
    for info in seen:
        assert set(info) == {"mode", "line", "n_lines", "temp_key", "temp",
                             "fracs", "n_solved", "n_requested", "elapsed_s"}
        assert info["n_solved"] == info["n_requested"] == 12


def test_table_rows_carry_the_solved_fractions(par, octet):
    rows = eos_table(par, "beta_eq_neutrinoless", octet,
                     axes={"nB": [0.2, 0.4, 0.6], "T": [10.0]}, rows=True)
    assert len(rows) == 3
    for row in rows:
        assert row["phase"] == "H" and row["chi"] == 0.0
        assert row["Y_C"] == pytest.approx(row["Y_e"] + row["Y_mu-"], rel=1e-8)
        assert "beta" in row and "Sigma_t" in row


def test_mode_fractions_lists_every_mode():
    assert set(MODE_FRACTIONS) == {
        "beta_eq_neutrinoless", "beta_eq_neutrino_trapped", "fixed_YC",
        "fixed_YC_YS"}
