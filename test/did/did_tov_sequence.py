"""The DID M(R) sequence: the model's core table through the TOV solver.

Table VIII of arXiv:2511.15646 reports M_max = 2.245 M_sun for DID and 2.196
for DIDY, with R_1.4 = 11.99 km for both. Those numbers were computed with the
paper's own HS (nuclear-statistical-equilibrium) crust, which this repository
does not carry; the BPS crust used here differs from it below 0.08 fm^-3, and
that difference moves R_1.4 by a few hundredths of a km and M_max by a few
thousandths. The gates in the test are set accordingly -- loose, and loose for
a reason that is stated rather than because the model disagrees.

This lives in `test/` rather than in `eos/did/verify/` because running a
stellar-structure sequence is `eos.astro`'s job, and CLAUDE.md section 1 says
a model does not import `astro/`. The model's own side of the contract --
`build_core_table`, returning the `EOSTable_for_TOV` of `eos.general.state` --
stays in `eos.did.table`.
"""
import numpy as np

from eos.astro.tov.crust import have_crust
from eos.astro.tov.solver import (
    compute_tov_sequence, find_mmax_precise, generate_ec_logspace,
)
from eos.did.table import N_TRANSITION, build_core_table


def mass_radius(par, flags, crust="BPS", n_ec=180, e_c_min=150.0,
                e_c_max=3000.0):
    """The TOV sequence, as {M_max, R_Mmax, R_1p4, e_c_max, results}."""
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
    results = compute_tov_sequence(
        core, generate_ec_logspace(e_c_min, e_c_max, n_ec),
        add_crust_table=crust, add_crust_mode="attach",
        n_transition=(N_TRANSITION if crust != "No" else None),
        compute_baryonic_mass=False, compute_tidal=False,
        verbose=False, backend="scipy")
    idx_max, e_c_star, M_max = find_mmax_precise(results)

    M = results[:idx_max + 1, 4]           # the stable branch
    R = results[:idx_max + 1, 3]
    R_14 = float(np.interp(1.4, M, R)) if M[-1] >= 1.4 > M[0] else float("nan")
    return dict(M_max=float(M_max), R_Mmax=float(results[idx_max, 3]),
                R_1p4=R_14, e_c_max=float(e_c_star), results=results,
                crust=crust)
