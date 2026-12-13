"""DID against Table VIII of arXiv:2511.15646: M_max and R_1.4.

This was `eos.did.verify.check_tov`. It moved here because running a TOV
sequence means importing `eos.astro`, which CLAUDE.md section 1 does not allow
a model to do.

The gates are loose for a stated reason: the published numbers use the paper's
own nuclear-statistical-equilibrium crust, which this repository does not
carry, and the BPS crust attached here differs from it below 0.08 fm^-3. That
moves R_1.4 by around a tenth of a km and M_max by a few thousandths -- a
crust difference, not a core disagreement.
"""
import pytest

from eos.did import Parameters, SpeciesFlags

from did_tov_sequence import mass_radius

#: Table VIII: (M_max [M_sun], R_1.4 [km]).
PUBLISHED = {"DID": (2.245, 11.99), "DIDY": (2.196, 11.99)}

TOL_MASS = 0.02        # M_sun
TOL_RADIUS = 0.25      # km


@pytest.mark.slow
@pytest.mark.parametrize("label,flags", [
    ("DID", SpeciesFlags(muons=False)),
    ("DIDY", SpeciesFlags(hyperons=True, muons=False)),
])
def test_mass_radius_matches_the_paper(label, flags):
    out = mass_radius(Parameters.default(), flags)
    M_pub, R_pub = PUBLISHED[label]
    assert abs(out["M_max"] - M_pub) <= TOL_MASS, (
        f"{label}: M_max = {out['M_max']:.3f} vs published {M_pub}")
    assert abs(out["R_1p4"] - R_pub) <= TOL_RADIUS, (
        f"{label}: R_1.4 = {out['R_1p4']:.2f} vs published {R_pub}")
