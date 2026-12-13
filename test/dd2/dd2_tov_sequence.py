"""The DD2 M(R) sequence: the model's core table through the TOV solver.

This lives in `test/` rather than in `eos/dd2/verify/` because running a
stellar-structure sequence is `eos.astro`'s job, and CLAUDE.md section 1 says
a model does not import `astro/`. The model's own side of the contract --
`build_core_table`, which returns the `EOSTable_for_TOV` of
`eos.general.state` -- stays in `eos.dd2.table`, where it imports nothing from
astro at all.
"""
import numpy as np

from eos.astro.tov.crust import have_crust
from eos.astro.tov.solver import (
    compute_tov_sequence, find_mmax_precise, generate_ec_logspace,
)
from eos.dd2.table import N_TRANSITION, build_core_table


def mass_radius(par, flags, crust="BPS", n_ec=180,
                e_c_min=150.0, e_c_max=3000.0):
    """
    Run the TOV sequence and return a summary dict:
        M_max [M_sun], R_Mmax [km], R_1.4 [km], e_c_max, and the raw results.

    crust: 'BPS' (default, if the file is present) or 'No'.
    """
    core = build_core_table(par, flags)
    if crust != "No" and not have_crust(crust):
        # NOT a silent fallback to crust="No". The published values this
        # sequence is compared against include a crust, so dropping it does not
        # produce an error -- it produces a star most of a kilometre too small,
        # which reads as a physics regression in the model. Skip instead, and
        # say where the table goes.
        import pytest
        pytest.skip(
            f"crust table {crust!r} not found, so a crusted sequence cannot be "
            f"computed and the published comparison would be meaningless. The "
            f"tables ship in eos/astro/tov/data/; set $EOS_CRUST_DIR to "
            f"override.")
    e_c_vec = generate_ec_logspace(e_c_min, e_c_max, n_ec)
    results = compute_tov_sequence(
        core, e_c_vec, add_crust_table=crust, add_crust_mode="attach",
        n_transition=(N_TRANSITION if crust != "No" else None),
        compute_baryonic_mass=False, compute_tidal=False,
        verbose=False, backend="scipy",
    )
    idx_max, e_c_max, M_max = find_mmax_precise(results)

    # Stable branch = up to M_max; interpolate R at M = 1.4 there.
    M = results[:idx_max + 1, 4]
    R = results[:idx_max + 1, 3]
    R_14 = float(np.interp(1.4, M, R)) if M[-1] >= 1.4 > M[0] else float("nan")
    R_Mmax = float(results[idx_max, 3])
    return dict(M_max=float(M_max), R_Mmax=R_Mmax, R_1p4=R_14,
                e_c_max=float(e_c_max), results=results)
