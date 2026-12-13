"""Regression net: every model must still compute exactly what it computed
before the refactor began.

Each test re-runs the cases in `generate_baseline.py` and compares against the
stored `<model>.npz` at rtol = 1e-10. That tolerance is not a physics
statement — it is the assertion that a refactor is a NO-OP. A move, a rename,
a re-layering or a de-duplication must not shift the tenth significant digit
of anything.

A failure here means one of two things:

  1. The refactor changed physics by accident. Fix the code.
  2. The change was intentional (a bug fix, a tightened convergence gate).
     Then regenerate ONLY the affected model,

         python test/baseline/generate_baseline.py <model>

     in its own commit, and quote the before/after delta in the commit body.
     Never regenerate everything to make a red suite go green.

If the .npz files are missing, the test skips rather than fails: they are
gitignored along with the rest of test/, so a fresh clone legitimately has
none. See the module docstring of generate_baseline.py for how to rebuild.

The baseline is recorded with Numba enabled, the shipped configuration, and
has been checked to reproduce with a cold cache as well as a warm one. Running
under NUMBA_DISABLE_JIT=1 is a DIFFERENT code path -- the pure-Python fallback
in general/fermi_integrals.py and general/bose_integrals.py -- and agrees with
the compiled kernels only to about 1e-7 relative, because those kernels are
built with fastmath and the compiler may reassociate. That divergence is
expected and is not a regression; do not chase it here, and do not relax these
tolerances to accommodate it.
"""
import pathlib
import sys

import numpy as np
import pytest

# `generate_baseline` sits beside this file. pytest's default import mode
# happens to put that directory on sys.path, but saying so explicitly keeps
# the import working under `--import-mode=importlib` and from a plain
# `python -m pytest` in any directory.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from eos.general.basis import undetermined_potential  # noqa: E402
from generate_baseline import CASES, flatten, path_for  # noqa: E402

RTOL = 1e-10

# A relative tolerance is undefined for a quantity whose value is zero, and
# several are: mu_e where no electrons are present, rho in symmetric matter,
# phi with no strangeness, the density of a species below its threshold. Those
# come out as round-off (1e-16 MeV, 1e-33 fm^-3) whose sign and last digits
# shift whenever the Numba integral kernels are recompiled -- they are built
# with fastmath, so the compiler is free to reassociate. Without an absolute
# floor the suite fails on any machine with a cold Numba cache, and the
# tempting response (regenerate the baseline) would silently re-bless whatever
# the code computed that day.
#
# The floor is set by the largest such round-off actually observed across a
# cold-cache, warm-cache and JIT-disabled run: mu_e at Y_C = 0 reaches 8e-11
# MeV. 1e-10 clears it.
#
# What this costs: for energy densities and potentials, O(100-1000), the floor
# is a relative 1e-13 and RTOL binds three orders of magnitude sooner, so
# nothing is given up. For densities, O(0.1-1) in fm^-3, it corresponds to a
# relative 1e-9, so on those RTOL no longer binds first -- a density drift
# below 1e-10 fm^-3 would pass unnoticed. That is a deliberate trade: such a
# density is far below anything the physics distinguishes, and the alternative
# is a suite that cries regression every time the Numba cache is cold.
ATOL = 1e-10

#: Keys gated at a MEASURED reproducibility floor instead of at RTOL, because
#: the quantity is not reproducible to ten digits by any implementation --
#: including the one that wrote the baseline.
#:
#: Two families, measured two ways.
#:
#: 1. NUCLEAR-MATTER PARAMETERS OF SECOND OR THIRD DERIVATIVE ORDER.
#:
#: A nuclear-matter parameter of second or third derivative order used to be
#: irreproducible to ten digits by any implementation, including the one that
#: wrote the baseline: it inherited the truncation/round-off excursion of the
#: stencil `nmp.compute_nmp` evaluated it with. Sweeping the step h over
#: [5e-5, 3e-3] and referring the shipped h = 1e-4 to the [2e-4, 1e-3] plateau
#: mean measured that excursion directly, and it split the NMP block cleanly
#: in two: n_sat, E_sat, m_eff_ratio and E_sym came out BIT-IDENTICAL across
#: the whole sweep, so RTOL was honest on them; K_sat, L_sym, K_sym and Q_sat
#: did not.
#:
#:     K_sat   3.1e-6      L_sym   3.0e-6
#:     K_sym   7.7e-6      Q_sat   1.5e-3
#:
#: The gates below are those floors rounded up one figure. This was not a
#: loosening to accommodate a change: at RTOL these four keys asserted BELOW
#: the noise of their own definition, so they failed on any refactor that
#: touched a dd2 kernel -- and passed or failed for reasons that were not
#: physics. A 1e-5 gate still catches a genuine K_sat regression with four
#: orders to spare.
#:
#: Two independent witnesses of the same floor, both on Q_sat: moving the
#: interpreter from anaconda 3.9 to python.org 3.14 shifted it 0.351 MeV, and
#: routing dd2's T = 0 gas through `general.fermi_integrals` shifted it
#: 0.061 MeV -- against a 0.25 MeV stencil excursion at the shipped h.
#:
#: THE FLOOR IS GONE FROM THE CODE AND SURVIVES ONLY IN THIS FILE. Ticket 111
#: made all four analytic, and the correction moved them one last time --
#: K_sat 242.724055 -> 242.724015, Q_sat 168.713524 -> 168.786877, L_sym
#: 55.033672 -> 55.033667, K_sym -93.224031 -> -93.224009, the largest being
#: 4.4e-4 relative on Q_sat. These gates hold that correction against a
#: baseline written with the stencil, which is exactly what they were sized
#: for. THEY DROP TO RTOL THE NEXT TIME `dd2.npz` IS REGENERATED: the
#: irreproducibility they exist for is a property of the frozen file now, not
#: of the forward map. DROPPED 2026-10-21, when `dd2.npz` was regenerated to
#: carry the new analytic `nmp.Z_sat`: against the stencil-era file every key
#: still passed its gate, so the regeneration moved nothing but those four.
#:
#: 2. TOV SEQUENCES. A stellar sequence is an ODE integration with adaptive
#: stepping over an interpolated table, so a change in the table's last bits
#: moves where the steps land. Perturbing the EoS table by a relative 1e-15 --
#: below any physics, and below the 5.9e-15 an EoS refactor moves it -- shifts
#: the sequence 1.2e-07 and M_max 2.9e-09; at 1e-12 it is 1.3e-07 and 8.0e-10.
#: The floor is a PLATEAU, already saturated at 1e-15 rather than growing with
#: the perturbation, which is what identifies it as step placement rather than
#: propagated error. M_max moving 6e-09 M_sun is ten digits below anything an
#: observation distinguishes.
MEASURED_RTOL = {
    # TOV sequences, floor 1.2e-6 / 2.9e-9 (vmit's are listed although they do
    # not move today: vmit's EoS is untouched by a dd2 change, and a key that
    # passes by luck of magnitude is armed for the next refactor).
    "dd2.sequence": 1e-6,
    "dd2.M_max": 1e-8,
    "vmit.sequence": 1e-6,
    "vmit.M_max": 1e-8,
    "mixed.sequence": 1e-6,
    "mixed.M_max": 1e-8,
}



#: The two families of key that carry a species potential, which is the
#: conserved-charge projection mu_i = B_i mu_B + C_i mu_C + S_i mu_S and
#: therefore shows an undetermined potential as an EXACT ratio of quantum
#: numbers. Everything else named `mu_*` is a potential too -- a quark model
#: carries mu_3 and mu_8 rather than a species dict -- but its coefficient is
#: not a quantum number, so those are read the weaker way below.
_SPECIES_FAMILIES = ("mu_i", "mu_eff_i")


def _point_of(key):
    """(point, family, leaf) for one baseline key.

    A species potential is keyed `<point>.mu_i.<species>`, so its point is the
    key minus TWO components; everything else is keyed `<point>.<name>`.
    """
    parts = key.split(".")
    if len(parts) >= 3 and parts[-2] in _SPECIES_FAMILIES:
        return ".".join(parts[:-2]), parts[-2], parts[-1]
    return ".".join(parts[:-1]), None, parts[-1]


def classify_drift(stored, fresh):
    """Name what moved between two runs: an undetermined potential, or physics.

    This is the DIFFERENTIAL half of the screen, and it lives here because
    here is where a second run exists by construction -- the stored `.npz` IS
    a run of the same case, taken on another day, another stack or another
    build of the Numba kernels, and comparing the two is what this file
    already does. The per-point identity cannot stand in for it: a potential
    the equations never pinned satisfies mu_i = B_i mu_B + C_i mu_C + S_i mu_S
    at every point and still lands somewhere else on the next run, so only a
    comparison of two runs can see it. That identity, and the null-column
    screen that catches the same thing before a solve, are in
    `eos.general.verify`.

    Why the stored run rather than a second backend, stack or seed. It is the
    only second run that exists for every model and every key without solving
    anything twice; a backend pair exists for two models, a second stack needs
    a second interpreter, and a perturbed seed answers a different question
    (whether the solve is seed-stable) at the cost of re-running every grid.
    The circularity the ticket worried about does not bite, because this does
    not judge whether the baseline is right: it runs only on an ALREADY red
    comparison, and says which of two readings the red is.

    Two readings, in decreasing strength, one line per point that moved:

    1. **A species family with an exact charge ratio.** Xi moved twice what
       Lambda moved because S_Xi = 2 S_Lambda, and no nucleon moved. That is
       one undetermined mu_S, derived rather than observed, and it is ticket
       56's `did` case.
    2. **Only potentials moved, and nothing else at the point did.** A quark
       model carries mu_3 and mu_8 rather than a species dict, so there is no
       quantum number to divide by; what can still be said is that every
       determined quantity is bit-identical and the potentials moved together,
       and the observed ratios are printed as the evidence. This is ticket
       62's `ccdm` and `njl` case, where mu_8 carried exactly half of mu_3 in
       two independently written models.

    Anything else -- a density, a mass, P or eps moving beside the potentials
    -- is reported as a physics change, such as a solve landing on another
    branch.
    """
    moved, present = {}, {}
    for key in stored.files:
        want, got = np.asarray(stored[key]), np.asarray(fresh.get(key))
        if want.shape != () or got.shape != ():
            continue
        point, family, leaf = _point_of(key)
        shift = float(got) - float(want)
        present.setdefault((point, family), {})[leaf] = shift
        if shift:
            moved.setdefault(point, []).append((family, leaf, shift))

    lines = []
    for point in sorted(moved):
        entries = moved[point]
        others = [leaf for family, leaf, _ in entries
                  if family is None and not leaf.startswith("mu")]
        if others:
            lines.append(f"{point}: a physics change -- "
                         f"{', '.join(sorted(others)[:6])} moved beside the "
                         f"potentials")
            continue

        verdict, rejections = None, []
        for family in _SPECIES_FAMILIES:
            shifts = present.get((point, family))
            if not shifts or not any(shifts.values()):
                continue
            for charge in ("S", "C"):
                delta, reason = undetermined_potential(shifts, charge)
                if delta:
                    verdict = (f"one undetermined mu_{charge}, d = "
                               f"{delta:.3e} MeV, read off {family} through "
                               f"the charge itself -- not a regression")
                    break
                rejections.append(f"not mu_{charge} ({reason})" if reason
                                  else f"not mu_{charge} (nothing moved)")
            if verdict:
                break
        if verdict:
            lines.append(f"{point}: {verdict}")
            continue
        if rejections:
            # A species family DID move and no charge's proportion explains
            # it. The quantum numbers are known here, so this is the strong
            # negative, not the weak reading below: a physics change.
            lines.append(f"{point}: a physics change -- the species "
                         f"potentials moved in no charge's proportion; "
                         f"{'; '.join(rejections)}")
            continue

        # Only potentials moved. No quantum number to divide by, so the ratios
        # are reported rather than derived -- the weaker of the two readings,
        # and it is labelled as such.
        scale = max(abs(shift) for _, _, shift in entries)
        ratios = ", ".join(
            f"{leaf}={shift / scale:+.3f}"
            for _, leaf, shift in sorted(entries, key=lambda e: e[1])[:8])
        lines.append(
            f"{point}: only potentials moved, every other quantity here is "
            f"bit-identical -- one undetermined direction of size {scale:.3e}, "
            f"carried as {ratios}")
    return lines


@pytest.mark.parametrize("model", sorted(CASES))
def test_baseline(model):
    stored_path = path_for(model)
    if not stored_path.exists():
        pytest.skip(f"no stored baseline at {stored_path}; "
                    f"run generate_baseline.py {model}")

    stored = np.load(stored_path)
    fresh = CASES[model]()

    missing = sorted(set(stored.files) - set(fresh))
    added = sorted(set(fresh) - set(stored.files))
    assert not missing, (
        f"{model}: {len(missing)} baseline quantities are no longer produced, "
        f"e.g. {missing[:5]}")
    assert not added, (
        f"{model}: {len(added)} quantities are new, e.g. {added[:5]}. "
        f"If the extra output is wanted, regenerate the baseline.")

    mismatched = []
    for key in stored.files:
        want = stored[key]
        got = np.asarray(fresh[key], dtype=float)
        if got.shape != want.shape:
            mismatched.append(f"{key}: shape {got.shape} != {want.shape}")
            continue
        rtol = MEASURED_RTOL.get(key, RTOL)
        if not np.allclose(got, want, rtol=rtol, atol=ATOL, equal_nan=True):
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = np.nanmax(np.abs((got - want) / np.where(want == 0,
                                                               np.nan, want)))
            absolute = np.nanmax(np.abs(got - want))
            mismatched.append(
                f"{key}: max rel. change {rel:.3e}, abs {absolute:.3e}")

    # A red comparison is read, not just reported: a potential no populated
    # species carries is undetermined, moves between runs, and is NOT a
    # regression -- see `classify_drift`.
    drift = classify_drift(stored, fresh) if mismatched else []
    assert not mismatched, (
        f"{model}: {len(mismatched)} quantities changed "
        f"(rtol={RTOL:g}, atol={ATOL:g}; "
        f"the keys of MEASURED_RTOL at their own measured floors)\n  "
        + "\n  ".join(mismatched[:20])
        + ("\n\nprojected potentials, read against the charge they carry:\n  "
           + "\n  ".join(drift[:20]) if drift else ""))


def test_flatten_keeps_convergence_flags():
    """A silently-unconverged point must not slip through as 'no change'.

    The solvers return `converged` as a numpy bool, which subclasses neither
    `bool` nor `np.number`; an isinstance check that misses that type drops
    every convergence flag, and a refactor could then mark every point
    unconverged with the baseline still green. Both spellings are pinned.
    Strings are skipped on purpose — an `error` *message* is prose and may
    legitimately be reworded.
    """
    class FakeResult:
        def __init__(self):
            self.converged = np.bool_(True)
            self.also_converged = True
            self.message = "some prose that may drift"
            self.error = 3.2e-15          # residual norm, not physics
            self.n_B = 0.16
            self.composition = {"n": 0.14, "p": 0.02}

    flat = flatten(FakeResult())
    assert flat["converged"] == 1.0
    assert flat["also_converged"] == 1.0
    assert "message" not in flat
    assert "error" not in flat, "the residual norm must not be frozen"
    assert flat["composition.p"] == 0.02


def test_zero_valued_quantities_survive_recompilation_noise():
    """Quantities that are physically zero must not trip the comparison.

    mu_e with no electrons, rho in symmetric matter and the density of a
    species below threshold all come back as round-off. Their sign and last
    digits change when the Numba kernels are recompiled, and a pure relative
    tolerance would call that a regression on every cold cache. ATOL absorbs
    it; a change large enough to matter still fails.
    """
    want = np.array([1.39e-16, -7.09e-24, 152.774325])
    noise = np.array([-4.7e-16, 2.5e-14, 152.774325])
    assert np.allclose(noise, want, rtol=RTOL, atol=ATOL)

    real = want.copy()
    real[2] *= 1 + 1e-9
    assert not np.allclose(real, want, rtol=RTOL, atol=ATOL)


def test_stored_baselines_carry_convergence_flags():
    """Every model whose solvers report convergence has those flags frozen."""
    reporting = {"vmit", "zl", "alphabag", "sfho", "mixed", "zlvmit"}
    for model in sorted(reporting):
        path = path_for(model)
        if not path.exists():
            pytest.skip(f"no stored baseline for {model}")
        keys = np.load(path).files
        flags = [k for k in keys if k.split(".")[-1] == "converged"]
        assert flags, f"{model}: no convergence flags were captured"


def test_classify_drift_reads_an_undetermined_potential():
    """An exact S_i-proportional drift is named, not reported as a regression.

    This is the `did` case ticket 56 spent a session on by hand: the six
    hyperon `mu_eff_i` of a Y_S = 0 line moved together, delta/|S_i| constant
    to six digits, and no nucleon touched. Xi carries twice what Lambda does
    because S_Xi = 2 S_Lambda, and that ratio is the whole signature.
    """
    delta = 7.3e-4
    stored = {"pt.matter.mu_i.n": 1000.0, "pt.matter.mu_i.p": 930.0,
              "pt.matter.mu_i.Lambda": 1100.0, "pt.matter.mu_i.Xi-": 1200.0}
    fresh = dict(stored)
    fresh["pt.matter.mu_i.Lambda"] += delta          # S = 1
    fresh["pt.matter.mu_i.Xi-"] += 2.0 * delta       # S = 2

    lines = classify_drift(_AsNpz(stored), fresh)
    assert len(lines) == 1, lines
    assert "one undetermined mu_S" in lines[0]
    assert f"{delta:.3e}" in lines[0]


def test_classify_drift_refuses_to_call_a_physics_change_undetermined():
    """The same six quantities moving in the WRONG proportion must not pass.

    Two ways it can be physics, and both have to be caught: a ratio that is
    not the charge's, and a species carrying none of the charge that moved
    anyway. The second is the one a ratio test alone cannot see -- it is
    a branch flip, where masses and densities move with the potentials.
    """
    delta = 7.3e-4
    stored = {"pt.matter.mu_i.n": 1000.0, "pt.matter.mu_i.Lambda": 1100.0,
              "pt.matter.mu_i.Xi-": 1200.0}

    wrong_ratio = dict(stored)
    wrong_ratio["pt.matter.mu_i.Lambda"] += delta
    wrong_ratio["pt.matter.mu_i.Xi-"] += 1.5 * delta      # not 2 S_Lambda
    lines = classify_drift(_AsNpz(stored), wrong_ratio)
    assert len(lines) == 1 and "a physics change" in lines[0], lines

    nucleon_moved = dict(stored)
    nucleon_moved["pt.matter.mu_i.Lambda"] += delta
    nucleon_moved["pt.matter.mu_i.Xi-"] += 2.0 * delta
    nucleon_moved["pt.matter.mu_i.n"] += 1e-9             # S = 0, C = 0
    lines = classify_drift(_AsNpz(stored), nucleon_moved)
    assert len(lines) == 1 and "a physics change" in lines[0], lines
    assert "still moved" in lines[0], lines


def test_classify_drift_reads_the_cfl_pattern_with_no_quantum_number_to_use():
    """The quark models' shape: mu_3, mu_C and mu_8 with no species dict.

    This is ticket 62's finding, and the reason the species-ratio reading
    cannot be the only one: `ccdm` and `njl` carry mu_3 and mu_8 rather than a
    per-species potential, so there is no quantum number to divide by. What
    can still be said -- and what ticket 62 said by hand, over 53,763 keys --
    is that every determined quantity is bit-identical while the potentials
    moved together, with mu_8 carrying exactly half of mu_3 in two
    independently written models. The ratios are printed as the evidence.
    """
    delta = 5.572e-05
    stored = {"pattern.CFL.n1.5.T0.mu_3": 100.0,
              "pattern.CFL.n1.5.T0.mu_8": 50.0,
              "pattern.CFL.n1.5.T0.mu_C": 100.0,
              "pattern.CFL.n1.5.T0.M_u": 4.2,
              "pattern.CFL.n1.5.T0.P": 173.9}
    fresh = dict(stored)
    for leaf, coefficient in (("mu_3", 1.0), ("mu_C", 1.0), ("mu_8", 0.5)):
        fresh[f"pattern.CFL.n1.5.T0.{leaf}"] += delta * coefficient

    lines = classify_drift(_AsNpz(stored), fresh)
    assert len(lines) == 1, lines
    assert "one undetermined direction" in lines[0]
    assert "mu_8=+0.500" in lines[0], lines[0]

    # The mass moving with them is the other reading, and must win.
    physics = dict(fresh)
    physics["pattern.CFL.n1.5.T0.M_u"] *= 1.2
    lines = classify_drift(_AsNpz(stored), physics)
    assert len(lines) == 1 and "a physics change" in lines[0], lines
    assert "M_u" in lines[0], lines[0]


def test_classify_drift_says_nothing_when_nothing_moved():
    """It annotates a red comparison; it must not invent one."""
    stored = {"pt.matter.mu_i.n": 1000.0, "pt.matter.mu_i.Lambda": 1100.0}
    assert classify_drift(_AsNpz(stored), dict(stored)) == []


class _AsNpz(dict):
    """The two attributes `classify_drift` uses of an `np.load` handle."""
    @property
    def files(self):
        return list(self)
