"""The uniform model API on a composite engine: eos_point / eos_table /
eos_response.

Two things are being checked, and they pull in opposite directions.

The first is that the spec surface is a *wrapper*, not a second engine: it must
return exactly what `solve` and `build_table` return, to the last
digit. A wrapper that quietly re-solves, re-seeds or rounds would make the two
paths disagree somewhere no test looks.

The second is what a composite engine adds to the three entry points and a
single-phase model does not: the transition itself. `eta` selects the
construction, the table returns its phase boundaries alongside its rows, and
the response functions can freeze the quark volume fraction chi. Those are the
parts of CLAUDE.md section 5 that only a mixed phase can exercise.

Nucleons and electrons only, on the DD2 defaults, whose coexistence window
with the published vMIT parameters lies around n_B = 0.44 - 0.85 fm^-3.
"""
import numpy as np
import pytest

from eos.dd2 import Parameters, SpeciesFlags
from eos.mixed import (
    TableSpec, RESPONSE_FREEZES, beta_eq_neutrinoless,
    build_table, eos_point, eos_response, eos_table, solve,
)
from eos.mixed.adapters import default_pair
from eos.mixed.species import SpeciesFlags as MixedFlags

#: The ENGINE's own section-4 flags (CLAUDE.md §4): every sector off, which
#: is what the DD2 `flags` fixture below declares on the hadronic side too.
SPECIES = MixedFlags()

#: Inside the coexistence window at both eta = 0 and eta = 1.
N_MIX = 0.75

#: Below the onset of the eta = 1 window, but close enough to it that the mixed
#: system still has its (unphysical, chi < 0) continuation root there — which
#: is what makes it a test of how a pure phase is REPORTED rather than of how
#: far the solver reaches. At eta = 0 this same density is inside the window.
N_PURE = 0.60


@pytest.fixture(scope="module")
def par():
    return Parameters.default()


@pytest.fixture(scope="module")
def flags():
    return SpeciesFlags(hyperons=False, muons=False)
@pytest.fixture(scope="module")
def pair(par, flags):
    """The DD2 + vMIT pairing — the engine's parameter argument (§5)."""
    return default_pair(par, flags)


# ---------------------------------------------------------------- eos_point --
@pytest.mark.parametrize("eta", [0.0, 0.5, 1.0])
def test_the_wrapper_returns_the_engine_s_own_answer(pair, eta):
    """Bit-for-bit, not merely close: eos_point adds no solve of its own."""
    direct = solve(pair, N_MIX, eta, beta_eq_neutrinoless(), T=0.0)
    result = eos_point(pair, "beta_eq_neutrinoless", SPECIES, n_B=N_MIX, T=0.0, eta=eta)
    assert result.ok
    assert result.point.chi == direct.chi
    assert result.point.P == direct.P
    assert result.point.eps == direct.eps
    assert result.point.mu_B == direct.mu_B


def test_a_pure_phase_is_a_converged_result_not_a_failure(pair):
    """chi outside [0, 1] classifies the density; it does not condemn it.

    The engine reports which side of the transition a point is on through the
    sign of chi, so a caller sweeping density has to be able to tell "no mixed
    phase here" from "the solver failed" — and only the second is not ok.
    """
    result = eos_point(pair, "beta_eq_neutrinoless", SPECIES, n_B=N_PURE, T=0.0,
                       eta=1.0)
    assert result.ok
    assert result.point.phase == "H"
    assert result.point.chi < 0.0


def test_non_convergence_is_a_return_value(pair):
    """CLAUDE.md section 6: a sampler must be able to score a bad point and
    move on, so a solve that does not reach the residual gate comes back as a
    status rather than as an exception. Far below the onset there is no quark
    phase for the Maxwell construction to balance against."""
    result = eos_point(pair, "beta_eq_neutrinoless", SPECIES, n_B=1.0e-4, T=0.0,
                       eta=1.0)
    assert result.ok is False
    assert result.point is None
    assert result.message


@pytest.mark.parametrize("kwargs, fragment", [
    (dict(mode="nonsense", n_B=0.6, T=0.0), "unknown mode"),
    (dict(mode="fixed_YC", n_B=0.6, T=0.0), "needs ['Y_C']"),
    (dict(mode="beta_eq_neutrinoless", n_B=0.6, T=0.0, Y_C=0.3),
     "does not take ['Y_C']"),
    (dict(mode="beta_eq_neutrinoless", n_B=0.6), "one of T / SnB"),
    (dict(mode="beta_eq_neutrinoless", n_B=0.6, T=0.0, SnB=1.0),
     "one of T / SnB"),
    (dict(mode="beta_eq_neutrinoless", n_B=-0.1, T=0.0), "must be positive"),
    (dict(mode="beta_eq_neutrinoless", n_B=0.6, T=0.0, eta=1.5), "eta must"),
])
def test_a_malformed_call_raises_before_any_solve(pair, kwargs, fragment):
    """A programming error must be loud. Returning it as a status would let it
    repeat a million times inside a sampler in silence."""
    mode = kwargs.pop("mode")
    with pytest.raises(ValueError, match=fragment.replace("[", r"\[")):
        eos_point(pair, mode, SPECIES, **kwargs)


def test_the_lepton_fraction_has_exactly_one_name(pair):
    """CLAUDE.md section 5 names the conditions Y_C, Y_S, Y_Le, and the engine
    now uses that name all the way down -- there is no second spelling and no
    translation layer left to keep in step. `Y_L` was the old internal name;
    it is a plain unknown condition now, which is what a misspelling should
    be. The name matters because Y_Le is only unambiguous beside Y_Lmu."""
    ok = eos_point(pair, "beta_eq_neutrino_trapped", SPECIES, n_B=N_MIX, T=10.0,
                   eta=0.0, Y_Le=0.3)
    assert ok.ok

    # The old internal spelling is now just an unknown condition: the mode
    # reports the name it needs rather than honouring a second one.
    with pytest.raises(ValueError, match=r"needs \['Y_Le'\]"):
        eos_point(pair, "beta_eq_neutrino_trapped", SPECIES, n_B=N_MIX, T=10.0,
                  eta=0.0, Y_L=0.3)

    # ... and a surplus condition beside the right one is refused too.
    with pytest.raises(ValueError, match=r"does not take \['Y_S'\]"):
        eos_point(pair, "beta_eq_neutrino_trapped", SPECIES, n_B=N_MIX, T=10.0,
                  eta=0.0, Y_Le=0.3, Y_S=0.1)


def test_the_muon_family_is_refused_rather_than_ignored(pair):
    """CLAUDE.md section 3: an unimplemented request raises with a message
    saying which — it is never quietly dropped."""
    with pytest.raises(NotImplementedError, match="Y_Le"):
        eos_point(pair, "beta_eq_neutrino_trapped", SPECIES, n_B=N_MIX, T=10.0,
                  Y_Le=0.3, Y_Lmu=0.05)


def test_the_entropy_axis_reaches_the_entropy_it_was_asked_for(pair):
    """Wherever a temperature is accepted, entropy per baryon is accepted in
    its place (CLAUDE.md section 3) — through an outer 1-D solve for T."""
    target = 1.0
    result = eos_point(pair, "beta_eq_neutrinoless", SPECIES, n_B=N_MIX, SnB=target,
                       eta=0.0)
    assert result.ok
    assert result.point.s / N_MIX == pytest.approx(target, rel=1e-3)
    assert result.point.T > 0.0


# ---------------------------------------------------------------- eos_table --
def test_the_table_wrapper_matches_the_spec_object_path(pair):
    nB = np.arange(0.45, 0.86, 0.10)
    axes = {"nB": nB, "T": [0.0]}
    direct_rows, direct_windows = build_table(
        TableSpec(phases=pair, mode="beta_eq_neutrinoless",
                       axes=axes, eta=0.0))
    rows, windows = eos_table(pair, "beta_eq_neutrinoless", SPECIES, axes=axes, eta=0.0)

    assert len(rows) == len(direct_rows) > 0
    for row, direct in zip(rows, direct_rows):
        assert row["P"] == direct["P"]
        assert row["chi"] == direct["chi"]
    assert list(windows) == list(direct_windows)


def test_the_windows_are_part_of_the_result(pair):
    """A mixed table is rows PLUS windows (CLAUDE.md section 5): the phase
    boundaries are returned, not recovered afterwards by scanning the rows for
    where chi crosses 0 and 1."""
    nB = np.arange(0.45, 0.86, 0.05)
    rows, windows = eos_table(pair, "beta_eq_neutrinoless", SPECIES,
                              axes={"nB": nB, "T": [0.0, 10.0]}, eta=0.0)
    assert set(windows) == {(0.0,), (10.0,)}
    for key, window in windows.items():
        assert window.exists
        assert 0.0 < window.n_onset < window.n_offset
        inside = [r["n_B"] for r in rows if r["T"] == key[0]]
        assert min(inside) >= window.n_onset
        assert max(inside) <= window.n_offset


def test_the_window_keys_do_not_depend_on_how_the_axes_were_written(pair):
    """The (temperature, fractions) tuple is the key the windows are stored and
    saved under, so two tables of the same physics must key alike whichever
    order the caller happened to write the axes dict in — otherwise a reloaded
    table's phase boundaries cannot be looked up."""
    nB = np.arange(0.45, 0.86, 0.10)
    canonical = eos_table(pair, "fixed_YC_YS", SPECIES, eta=0.0,
                          axes={"nB": nB, "T": [0.0],
                                "Y_C": [0.1], "Y_S": [0.0]})[1]
    shuffled = eos_table(pair, "fixed_YC_YS", SPECIES, eta=0.0,
                         axes={"Y_S": [0.0], "nB": nB,
                               "Y_C": [0.1], "T": [0.0]})[1]
    assert list(canonical) == list(shuffled) == [(0.0, 0.1, 0.0)]


def test_progress_reports_the_shape_every_table_builder_reports(pair):
    """One dict shape across all models, so one printer serves them all — plus
    the two a mixed table has and a single-phase one does not."""
    shared = {"mode", "line", "n_lines", "temp_key", "temp", "fracs",
              "n_solved", "n_requested", "elapsed_s"}
    seen = []
    eos_table(pair, "beta_eq_neutrinoless", SPECIES,
              axes={"nB": np.arange(0.45, 0.86, 0.10), "T": [0.0, 10.0]}, eta=0.0,
              progress=seen.append)

    assert len(seen) == 2
    for i, info in enumerate(seen, start=1):
        assert shared <= set(info)
        assert {"eta", "window"} <= set(info)
        assert info["mode"] == "beta_eq_neutrinoless"
        assert (info["line"], info["n_lines"]) == (i, 2)
        assert info["temp_key"] == "T"
        assert info["fracs"] == {}
        assert 0 < info["n_solved"] <= info["n_requested"]
        assert info["elapsed_s"] > 0.0


def test_progress_reports_the_fixed_fractions_too(pair):
    """A line is identified by every fraction it was solved at, and whether a
    fraction was swept as an axis or pinned in `fixed` is a property of the
    call, not of the state — so both appear."""
    seen = []
    eos_table(pair, "fixed_YC", SPECIES,
              axes={"nB": np.arange(0.45, 0.86, 0.10), "T": [0.0]}, fixed={"Y_C": 0.1},
              eta=0.0, progress=seen.append)
    assert [info["fracs"] for info in seen] == [{"Y_C": 0.1}]


def test_verbose_prints_one_line_per_line_of_the_table(pair, capsys):
    """`verbose=True` installs the shared printer; deep solver code never
    prints on its own."""
    eos_table(pair, "beta_eq_neutrinoless", SPECIES,
              axes={"nB": np.arange(0.45, 0.86, 0.10), "T": [0.0]}, eta=0.0,
              verbose=True)
    printed = capsys.readouterr().out.strip().splitlines()
    assert len(printed) == 1
    assert "beta_eq_neutrinoless" in printed[0]
    assert "T=0" in printed[0]


# ------------------------------------------------------------- eos_response --
def test_the_maxwell_plateau_has_no_equilibrium_sound_speed(pair):
    """eta = 1 holds the pressure constant across the window, so dP/deps
    vanishes there — the defining property of a Maxwell construction, and the
    reason a hybrid star built on one has an unstable branch."""
    out = eos_response(pair, "beta_eq_neutrinoless", SPECIES, n_B=N_MIX, T=0.0,
                       eta=1.0, frozen="equilibrium")
    assert out["phase"] == "mix"
    assert out["cs2_eq"] == pytest.approx(0.0, abs=1e-6)


def test_gibbs_keeps_a_finite_equilibrium_sound_speed(pair):
    out = eos_response(pair, "beta_eq_neutrinoless", SPECIES, n_B=N_MIX, T=0.0,
                       eta=0.0, frozen="equilibrium")
    assert out["phase"] == "mix"
    assert 0.0 < out["cs2_eq"] < 1.0


@pytest.mark.parametrize("eta", [0.0, 1.0])
def test_freezing_chi_stiffens_the_mixture(pair, eta):
    """The two sound speeds of a first-order transition. Compressed faster than
    the phases can convert, the mixture cannot answer by converting hadrons
    into quarks, so the pressure has to rise: c_ad > c_eq inside the window,
    for either construction."""
    eq = eos_response(pair, "beta_eq_neutrinoless", SPECIES, n_B=N_MIX, T=0.0, eta=eta,
                      frozen="equilibrium")
    frozen = eos_response(pair, "beta_eq_neutrinoless", SPECIES, n_B=N_MIX, T=0.0,
                          eta=eta, frozen="chi")
    assert eq["phase"] == frozen["phase"] == "mix"
    assert 0.0 < frozen["cs2_frozen"] < 1.0
    assert frozen["cs2_frozen"] > eq["cs2_eq"]


def test_outside_the_window_the_equilibrium_freeze_says_nan(pair):
    """The mixed system still has a root outside the window, but it is an
    analytic continuation, not the state: at eta = 1 it sits on the pressure
    plateau at every density, so differentiating it would report a vanishing
    sound speed for pure hadronic matter. Saying nan is the honest answer;
    the pure phase's own eos_response is where that number comes from."""
    out = eos_response(pair, "beta_eq_neutrinoless", SPECIES, n_B=N_PURE, T=0.0,
                       eta=1.0, frozen="equilibrium")
    assert out["phase"] == "H"
    assert np.isnan(out["cs2_eq"])

    # The frozen freeze IS defined there: chi is clipped to the wing.
    frozen = eos_response(pair, "beta_eq_neutrinoless", SPECIES, n_B=N_PURE, T=0.0,
                          eta=1.0, frozen="chi")
    assert 0.0 < frozen["cs2_frozen"] < 1.0


def test_the_heat_capacity_appears_only_where_it_is_defined(pair):
    cold = eos_response(pair, "beta_eq_neutrinoless", SPECIES, n_B=N_MIX, T=0.0,
                        eta=0.0)
    warm = eos_response(pair, "beta_eq_neutrinoless", SPECIES, n_B=N_MIX, T=20.0,
                        eta=0.0)
    assert "C_V" not in cold
    assert warm["C_V"] > 0.0


def test_an_unwired_freeze_names_itself(pair):
    """CLAUDE.md section 5: the freezes a function implements are named, and a
    freeze it does not implement raises rather than silently answering with a
    different one."""
    with pytest.raises(NotImplementedError, match="composition"):
        eos_response(pair, "beta_eq_neutrinoless", SPECIES, n_B=N_MIX, T=0.0,
                     frozen="composition")
    assert RESPONSE_FREEZES == ("equilibrium", "chi")
