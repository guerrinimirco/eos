"""What this model refuses, and the uniform API it exposes for the one mode
it has.

Flavour locking fixes the composition, so the four equilibrium modes of this
repository have no state here. Each must RAISE naming the physics -- silently
returning something, or reporting "not implemented" where the honest word is
"meaningless", is what these tests exist to prevent.
"""
import numpy as np
import pytest

from eos.abpr import (
    MODE_FRACTIONS, MODE_REFUSALS, Parameters, SpeciesFlags, eos_point,
    eos_response, eos_table, solve_cfl,
)

PAR = Parameters.default()
EQUILIBRIUM_MODES = ["beta_eq_neutrinoless", "beta_eq_neutrino_trapped",
                     "fixed_YC", "fixed_YC_YS"]


def test_the_only_mode_is_the_phase():
    assert list(MODE_FRACTIONS) == ["cfl"]
    assert MODE_FRACTIONS["cfl"] == ()
    assert sorted(MODE_REFUSALS) == sorted(EQUILIBRIUM_MODES)


@pytest.mark.parametrize("mode", EQUILIBRIUM_MODES)
def test_equilibrium_modes_raise_naming_the_physics(mode):
    """The message must say why, not that nobody has written it yet."""
    with pytest.raises(NotImplementedError) as excinfo:
        eos_point(PAR, mode, n_B=0.5)
    message = str(excinfo.value)
    assert mode in message
    assert "not implemented" not in message.lower()
    assert any(word in message for word in
               ("locking", "locked", "Y_C", "leptons", "mu_C"))


def test_unknown_mode_is_a_different_error():
    """A typo is a ValueError; a mode the physics refuses is NotImplemented."""
    with pytest.raises(ValueError):
        eos_point(PAR, "beta_equilibrium", n_B=0.5)


@pytest.mark.parametrize("T", [1e-6, 1.0, 30.0])
def test_finite_temperature_raises_and_points_at_alphabag(T):
    with pytest.raises(NotImplementedError) as excinfo:
        eos_point(PAR, "cfl", n_B=0.5, T=T)
    assert "alphabag" in str(excinfo.value)
    with pytest.raises(NotImplementedError):
        solve_cfl(PAR, 0.5, T=T)


def test_entropy_axis_only_admits_zero():
    assert eos_point(PAR, "cfl", n_B=0.5, T=None, SnB=0.0).ok
    with pytest.raises(NotImplementedError):
        eos_point(PAR, "cfl", n_B=0.5, T=None, SnB=1.0)


@pytest.mark.parametrize("flag", ["photons", "gluons", "thermal_neutrinos",
                                  "muons", "hyperons", "deltas",
                                  "thermal_mesons"])
def test_every_species_flag_raises_when_set(flag):
    """A sector that is off must be off because its flag says so."""
    with pytest.raises(NotImplementedError) as excinfo:
        SpeciesFlags(**{flag: True})
    assert flag in str(excinfo.value)


def test_the_default_species_flags_are_all_off():
    flags = SpeciesFlags()
    assert not any(getattr(flags, f) for f in
                   ("photons", "gluons", "thermal_neutrinos", "muons",
                    "hyperons", "deltas", "thermal_mesons"))


def test_conditions_the_mode_does_not_take_raise():
    """The gap is a parameter here, not a per-call condition."""
    with pytest.raises(ValueError) as excinfo:
        eos_point(PAR, "cfl", n_B=0.5, Delta0=100.0)
    assert "Delta0" in str(excinfo.value)
    with pytest.raises(ValueError):
        eos_point(PAR, "cfl", n_B=0.5, Y_C=0.0)


def test_eos_point_returns_a_testable_status():
    result = eos_point(PAR, "cfl", n_B=0.5)
    assert result.ok and result.point.converged
    assert result.point.P == pytest.approx(100.098136849, rel=1e-9)
    with pytest.raises(ValueError):
        eos_point(PAR, "cfl", n_B=-1.0)
    with pytest.raises(ValueError):
        eos_point(PAR, "cfl")


def test_eos_table_shape_and_rows():
    grid = np.linspace(0.3, 1.5, 13)
    table = eos_table(PAR, "cfl", axes={"nB": grid})
    assert table.nB.shape == grid.shape
    assert table.lines == [{"T": 0.0}]
    assert len(table.points) == 1 and len(table.points[0]) == len(grid)
    assert all(p.converged for p in table.points[0])

    rows = eos_table(PAR, "cfl", axes={"nB": grid, "T": [0.0]}, rows=True)
    assert len(rows) == len(grid)
    assert rows[0]["phase"] == "Q" and rows[0]["chi"] == 1.0
    assert rows[0]["Y_S"] == pytest.approx(1.0)
    assert rows[0]["Delta0"] == PAR.Delta0


def test_eos_table_reports_progress_once_per_line():
    seen = []
    eos_table(PAR, "cfl", axes={"nB": [0.4, 0.8]}, progress=seen.append)
    assert len(seen) == 1
    info = seen[0]
    assert set(info) == {"mode", "line", "n_lines", "temp_key", "temp",
                         "fracs", "n_solved", "n_requested", "elapsed_s"}
    assert info["n_solved"] == info["n_requested"] == 2
    assert info["temp_key"] == "T" and info["fracs"] == {}


def test_eos_table_refuses_a_temperature_axis_it_cannot_sweep():
    with pytest.raises(NotImplementedError):
        eos_table(PAR, "cfl", axes={"nB": [0.5], "T": [0.0, 10.0]})
    with pytest.raises(ValueError):
        eos_table(PAR, "cfl", axes={"nB": [0.5], "Y_C": [0.0]})


def test_eos_response_returns_the_one_second_derivative_that_exists():
    out = eos_response(PAR, "cfl", n_B=0.8)
    # `converged` and `reason` are the section 6 status, not second
    # derivatives: what this asserts is that c_s^2 is the only one of the
    # CompOSE quantities a T = 0 locked phase can carry.
    assert set(out) - {"converged", "reason"} == {"cs2_isothermal"}
    assert out["converged"] is True
    assert 0.0 < out["cs2_isothermal"] < 1.0
    with pytest.raises(NotImplementedError):
        eos_response(PAR, "cfl", n_B=0.8, frozen="fast")


def test_parameters_are_arguments_and_pickle():
    """Inference varies these across millions of calls, in worker processes."""
    import pickle

    other = Parameters(name="other", m_s=90.0, Delta0=120.0, a4=0.85, B4=150.0)
    assert solve_cfl(PAR, 0.8).P != solve_cfl(other, 0.8).P
    assert pickle.loads(pickle.dumps(other)) == other
    assert pickle.loads(pickle.dumps(solve_cfl(other, 0.8))).P == \
        solve_cfl(other, 0.8).P


def test_alpha_and_B_are_derived_not_stored():
    """a4 and alpha_s are one knob; B and B4 cannot disagree."""
    par = Parameters(a4=1.0)
    assert par.alpha == 0.0
    assert Parameters(a4=0.7).alpha == pytest.approx(np.pi / 2 * 0.3)
    assert Parameters(B4=165.0).B == pytest.approx(165.0**4)
