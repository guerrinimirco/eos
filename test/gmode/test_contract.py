"""The g-mode contract: `eos.general.sound_speeds.EOSTable_for_gmode`.

The table is what lets `eos.astro.gmode` consume a model's two sound speeds
without importing the model (CLAUDE.md section 1). These check the surface
itself; that the DD2 numbers coming through it are right is `test_sound_speeds`
and the `verify/` suite.
"""
import numpy as np
import pytest

from eos.general.state import EOSTable_for_TOV
from eos.general.sound_speeds import (
    EOSTable_for_gmode, sound_speed_eq, sound_speed_frozen,
)
from eos.astro.gmode.background import build_background, with_crust


def _table(n=40, cs2_frozen=None):
    eps = np.linspace(50.0, 900.0, n)
    P = 2.0e-4 * eps**2
    if cs2_frozen is None:
        cs2_frozen = sound_speed_eq(P, eps) + 0.02
    return EOSTable_for_gmode.from_columns(P, eps, eps / 939.0, cs2_frozen)


def test_it_is_a_tov_table_too():
    """A g-mode table IS a structure table, so both layers take one object."""
    t = _table()
    assert isinstance(t, EOSTable_for_TOV)
    assert t.P.size == t.cs2_equilibrium.size == t.cs2_frozen.size


def test_equilibrium_speed_defaults_to_the_table_derivative():
    t = _table()
    assert t.cs2_equilibrium == pytest.approx(sound_speed_eq(t.P, t.epsilon))


def test_a_misaligned_column_is_refused():
    """A length mismatch is a silent misalignment, not a physics statement."""
    with pytest.raises(ValueError, match="equal length"):
        EOSTable_for_gmode(P=np.zeros(4), epsilon=np.zeros(4), nB=np.zeros(4),
                           cs2_equilibrium=np.zeros(4), cs2_frozen=np.zeros(3))


def test_frozen_derivative_matches_an_analytic_compression():
    """P = A eps^2 compressed at frozen composition gives dP/deps = 2 A eps."""
    A, eps0 = 2.0e-4, 400.0

    def compressed_state(scale):
        eps = eps0 * scale
        return A * eps**2, eps

    assert sound_speed_frozen(compressed_state) == pytest.approx(
        2.0 * A * eps0, rel=1e-9)


def test_frozen_derivative_returns_nan_on_a_degenerate_step():
    """One bad density leaves a gap in a curve rather than destroying it."""
    assert np.isnan(sound_speed_frozen(lambda scale: (1.0, 7.0)))


def test_build_background_reads_both_speeds_off_the_table():
    """The contract form and the three-argument form agree exactly."""
    t = _table(n=400)
    one = build_background(t, e_c=600.0, n_points=200)
    three = build_background(EOSTable_for_TOV(P=t.P, epsilon=t.epsilon, nB=t.nB),
                             t.cs2_equilibrium, t.cs2_frozen,
                             e_c=600.0, n_points=200)
    assert one.M == three.M and one.R == three.R
    assert np.array_equal(one.N2, three.N2)
    assert np.any(one.N2 > 0.0), "two differing speeds must give buoyancy"


def test_passing_speeds_alongside_a_contract_table_is_refused():
    """Two sources for one number is a mistake, not a convenience."""
    t = _table()
    with pytest.raises(ValueError, match="already carries"):
        with_crust(t, t.cs2_equilibrium, t.cs2_frozen, crust="No")


def test_a_plain_table_still_needs_both_speeds():
    plain = EOSTable_for_TOV(P=np.zeros(3), epsilon=np.zeros(3), nB=np.zeros(3))
    with pytest.raises(ValueError, match="needs cs2_eq and cs2_ad"):
        with_crust(plain, crust="No")
    with pytest.raises(ValueError, match="needs both sound speeds"):
        build_background(plain, e_c=1.0)


def test_no_crust_returns_the_same_kind_it_was_given():
    t = _table()
    assert isinstance(with_crust(t, crust="No"), EOSTable_for_gmode)
    plain = EOSTable_for_TOV(P=t.P, epsilon=t.epsilon, nB=t.nB)
    out = with_crust(plain, t.cs2_equilibrium, t.cs2_frozen, crust="No")
    assert isinstance(out, tuple) and len(out) == 3
