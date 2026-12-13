"""The hybrid table is at ONE equilibrium: the mode the spec declares holds in
the wings and the window alike.

The regression these tests pin: `build_hybrid_table` used to hardcode
beta-equilibrium wings whatever the spec said, so a fixed-Y_C spec produced a
fixed-Y_C window bolted onto beta-equilibrium wings — thermodynamically
inconsistent at both boundaries, and silent. Now the wings are the pure
models' own per-mode solves, dispatched from the spec's regimes.

The strongest check is exactness, not continuity: a wing row must equal the
pure model's own solve at the same conditions to round-off, because it IS that
solve. Continuity across the boundaries then follows from the physics (Gibbs,
eta = 0) rather than from interpolation.
"""
import numpy as np
import pytest

from eos.dd2 import Parameters, SpeciesFlags
# Both phases now carry the section 3 mode names, so each is imported under
# the phase it belongs to: this file compares a hadronic wing row against dd2
# and a quark wing row against vMIT, in the same assertion.
from eos.dd2.solver import (
    solve_fixed_yc as dd2_fixed_yc,
    solve_beta_eq_neutrino_trapped as dd2_trapped,
)
from eos.vmit.solver import (
    solve_fixed_yc as vmit_fixed_yc,
    solve_beta_eq_neutrino_trapped as vmit_trapped,
)
from eos.general.thermodynamics_leptons import photon_thermo
from eos.mixed import build_hybrid_table, fixed_YC, hybrid_table
from eos.mixed.adapters import default_pair
from eos.vmit.parameters import Parameters as VMITParameters
from eos.vmit.species import SpeciesFlags as VMITFlags

#: What `vmit_phase` solves its wing with. A wing follows the CALLER's photons
#: (`eos.mixed.species`), and `FLAGS` below carries them off, so this is that
#: flag read back — not a hardcoded matter-only object, which is what it was
#: before the quark adapters took a `flags` argument.
VMIT_WING = VMITFlags(photons=False)

PAR = Parameters.default()
FLAGS = SpeciesFlags(muons=False)
PAIR = default_pair(PAR, FLAGS)
GRID = np.linspace(0.08, 1.5, 40)


@pytest.fixture(scope="module")
def yc_table():
    result = hybrid_table(PAIR, "fixed_YC", FLAGS, n_B_grid=GRID, eta=0.0,
                          T=0.0, Y_C=0.3, leptons=True)
    assert result.ok, result.message
    return result.table


def test_fixed_yc_hybrid_has_all_three_segments(yc_table):
    for ph in ("H", "mix", "Q"):
        assert (yc_table.phase == ph).any(), f"no {ph} segment"
    assert yc_table.has_transition


def test_hadronic_wing_is_the_fixed_yc_solve(yc_table):
    """A hadronic-wing row equals dd2's own fixed-Y_C solve at that density."""
    i = int(np.argmax(yc_table.phase == "H"))          # first hadronic row
    n = float(yc_table.n_B[i])
    p = dd2_fixed_yc(PAR, n, 0.3, FLAGS, T=0.0, leptons=True)
    assert yc_table.P[i] == pytest.approx(p.P, rel=1e-12)
    assert yc_table.eps[i] == pytest.approx(p.eps, rel=1e-12)


def test_quark_wing_is_the_fixed_yc_solve(yc_table):
    """A quark-wing row equals vmit's own fixed-Y_C solve at that density."""
    idx = np.where(yc_table.phase == "Q")[0]
    assert idx.size, "no quark wing on this grid"
    i = int(idx[-1])                                   # last quark row
    n = float(yc_table.n_B[i])
    q = vmit_fixed_yc(VMITParameters.default(), n, 0.3, 0.0, VMIT_WING,
                      leptons=True)
    assert q.converged
    assert yc_table.P[i] == pytest.approx(q.P, rel=1e-12)
    assert yc_table.eps[i] == pytest.approx(q.eps, rel=1e-12)
    assert q.Y_C == pytest.approx(0.3, abs=1e-10)


def test_gibbs_fixed_yc_pressure_continuous_at_boundaries(yc_table):
    """At eta = 0 the pressure is continuous through both boundaries: the jump
    between the last wing row and the first window row is of the same order as
    a neighbouring grid step, not a discontinuity."""
    P, phase = yc_table.P, yc_table.phase
    dP = np.abs(np.diff(P))
    step = np.median(dP[dP > 0])
    for a, b in (("H", "mix"), ("mix", "Q")):
        j = int(np.argmax(phase == b))                 # first row of segment b
        assert phase[j - 1] == a
        assert dP[j - 1] < 10.0 * step, (
            f"P jumps by {dP[j-1]:.3g} across {a}->{b} "
            f"(median step {step:.3g}): the wings are not at the window's "
            f"equilibrium")


def test_trapped_hybrid_wings_trap_the_neutrinos():
    """beta_eq_neutrino_trapped: both wings solve at the same fixed Y_Le."""
    # The neutrino population is a sector of the HADRONIC PHASE, so it goes
    # into that phase's own flags — i.e. into the pairing — not into the
    # engine's `species`, which carries only the phase-common sectors.
    flags = SpeciesFlags(muons=False, neutrinos=True)
    pair = default_pair(PAR, flags)
    grid = np.linspace(0.1, 1.5, 30)
    result = hybrid_table(pair, "beta_eq_neutrino_trapped",
                          n_B_grid=grid, eta=0.0, T=0.0, Y_Le=0.4)
    assert result.ok, result.message
    t = result.table
    i = int(np.argmax(t.phase == "H"))
    p = dd2_trapped(PAR, float(t.n_B[i]), 0.4, flags, T=0.0)
    assert t.P[i] == pytest.approx(p.P, rel=1e-12)
    idx = np.where(t.phase == "Q")[0]
    if idx.size:                       # the transition may end above the grid
        i = int(idx[-1])
        q = vmit_trapped(VMITParameters.default(), float(t.n_B[i]), 0.4,
                         0.0, VMIT_WING)
        assert q.converged
        assert t.P[i] == pytest.approx(q.P, rel=1e-12)


def test_trapped_hybrid_without_neutrino_flag_raises():
    """The wing needs the neutrino population; a missing flag is a loud error
    before any solve, never a silently beta-equilibrium wing."""
    with pytest.raises(ValueError, match="neutrinos=True"):
        hybrid_table(PAIR, "beta_eq_neutrino_trapped",
                     n_B_grid=GRID, eta=0.0, T=0.0, Y_Le=0.4)
    with pytest.raises(ValueError, match="neutrinos=True"):
        from eos.mixed.charges import beta_eq_neutrino_trapped
        build_hybrid_table(PAIR, GRID, 0.0, beta_eq_neutrino_trapped(0.4))


def test_hybrid_table_validates_the_call():
    """Malformed calls raise; only solve outcomes are statuses."""
    with pytest.raises(ValueError):
        hybrid_table(PAIR, "no_such_mode", FLAGS, n_B_grid=GRID)
    with pytest.raises(ValueError):                    # surplus fraction
        hybrid_table(PAIR, "beta_eq_neutrinoless", FLAGS, n_B_grid=GRID, Y_C=0.3)
    with pytest.raises(ValueError):                    # missing fraction
        hybrid_table(PAIR, "fixed_YC", FLAGS, n_B_grid=GRID)


def test_leptonless_fixed_yc_hybrid_is_a_charged_slice():
    """leptons=False: every segment is strongly-interacting matter only."""
    result = hybrid_table(PAIR, "fixed_YC", FLAGS, n_B_grid=GRID, eta=0.0,
                          T=0.0, Y_C=0.3, leptons=False)
    assert result.ok, result.message
    t = result.table
    i = int(np.argmax(t.phase == "H"))
    p = dd2_fixed_yc(PAR, float(t.n_B[i]), 0.3, FLAGS, T=0.0,
                             leptons=False)
    assert t.P[i] == pytest.approx(p.P, rel=1e-12)
    idx = np.where(t.phase == "Q")[0]
    if idx.size:
        i = int(idx[-1])
        q = vmit_fixed_yc(VMITParameters.default(), float(t.n_B[i]), 0.3,
                          0.0, VMIT_WING, leptons=False)
        assert q.converged
        assert t.P[i] == pytest.approx(q.P, rel=1e-12)


# =============================================================================
# WINGS AND WINDOW AGREE ABOUT THE RADIATION
# =============================================================================
# The photon gas is phase-common and belongs to neither phase, so the mixture
# counts it once and no adapter's `thermo` adds one. A `wing_sweep` is the
# other path: its rows are stitched into the table as they stand, with no
# mixture layer above them, so a wing carries the CALLER's own photons.
#
# The two paths meet at n_offset, where chi = 1 and the last window row and
# the first wing row describe the same matter. Everything above is at T = 0,
# where the gas vanishes and the question cannot be asked; these are at
# T = 30 MeV, where it is 0.0231 MeV/fm^3.

PHOTON_T = 30.0


@pytest.fixture(scope="module")
def yc_tables_hot():
    """The same fixed-Y_C hybrid at T = 30, photons off and then on.

    One flags object per table, through the documented front door: into
    `default_pair` for both phases and into `hybrid_table` for the mixture.
    """
    tables = {}
    for photons in (False, True):
        flags = SpeciesFlags(muons=False, photons=photons)
        result = hybrid_table(default_pair(PAR, flags), "fixed_YC", flags,
                              n_B_grid=GRID, eta=0.0, T=PHOTON_T, Y_C=0.3,
                              leptons=True)
        assert result.ok, result.message
        tables[photons] = result.table
    return tables


def test_photons_move_every_segment_by_exactly_one_gas(yc_tables_hot):
    """Turning `photons` on adds one gas to EVERY row, whatever its segment.

    The regression: `vmit_phase` took no flags, so its wing hardcoded photons
    off while the dd2 wing and the mixed window followed the caller. Turning
    the flag on then moved the H and mix rows and left the Q rows exactly
    where they were, putting a step of one photon gas at n_offset — in a
    table CLAUDE.md section 8 requires be monotone before it reaches TOV.
    """
    off, on = yc_tables_hot[False], yc_tables_hot[True]
    assert np.array_equal(off.n_B, on.n_B)
    assert np.array_equal(off.phase, on.phase), "the flag moved a boundary"

    gas = photon_thermo(PHOTON_T)
    for segment in ("H", "mix", "Q"):
        rows = off.phase == segment
        assert rows.any(), f"no {segment} segment to check"
        assert (on.P[rows] - off.P[rows]) == pytest.approx(gas.P, rel=1e-9)
        assert (on.eps[rows] - off.eps[rows]) == pytest.approx(gas.e, rel=1e-9)


def test_hot_quark_wing_carries_the_callers_photons(yc_tables_hot):
    """A hot quark-wing row equals vMIT's own solve WITH the photon gas."""
    t = yc_tables_hot[True]
    i = int(np.where(t.phase == "Q")[0][-1])
    q = vmit_fixed_yc(VMITParameters.default(), float(t.n_B[i]), 0.3,
                      PHOTON_T, VMITFlags(photons=True), leptons=True)
    assert q.converged
    assert t.P[i] == pytest.approx(q.P, rel=1e-12)


def test_a_wing_only_sector_raises_rather_than_becoming_a_gas():
    """A sector the wing could solve and the mixture cannot match is refused.

    Honouring it in the wing alone is the same defect as the photon step,
    wearing another name; CLAUDE.md section 4 forbids the silent no-op.
    """
    from eos.mixed.adapters import alphabag_phase, vmit_phase
    from eos.alphabag.species import SpeciesFlags as ABFlags

    for flags in (ABFlags(gluons=True), ABFlags(thermal_neutrinos=True),
                  ABFlags(two_flavour=True)):
        with pytest.raises(NotImplementedError):
            alphabag_phase(flags=flags)
    with pytest.raises(NotImplementedError):
        vmit_phase(flags=VMITFlags(two_flavour=True))
