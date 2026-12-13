"""`invert_fermi_density`: the bracket expansion is bounded, and says so.

CLAUDE.md section 6 -- every solver has a bounded iteration count, and
non-convergence is a RETURN VALUE, never a hang. Both brackets expand
geometrically, so no physical target comes near the cap; what the cap buys is
that a target no expansion can bracket returns NaN instead of spinning.
"""
import numpy as np
import pytest

from eos.general import fermi_integrals as fi


@pytest.mark.parametrize("T", [0.0, 10.0])
def test_inversion_round_trips(T):
    mu = fi.invert_fermi_density(0.16, T, 939.0, 2.0)
    n = fi.solve_fermi_jel(mu, T, 939.0, 2.0)[0]
    assert n == pytest.approx(0.16, rel=1e-8)


def test_the_cap_does_not_cost_the_slow_case():
    # n = 0 at finite T shrinks the lower bracket far before it exits, and it
    # DOES exit: the cap is a ceiling on a spin, not a shorter leash.
    assert fi.invert_fermi_density(0.0, 10.0, 939.0, 2.0) == pytest.approx(0.0, abs=1e-10)


def test_an_unbracketable_target_returns_nan(monkeypatch):
    # The LOWER bracket is the one a target can outrun: with no expansion
    # steps allowed, n = 0 at finite T is unreachable and the answer is a
    # status, not a raise. The upper bracket has no such test because it needs
    # none -- it opens at twice the T = 0 estimate, so it already overshoots
    # any finite target by a factor of eight in n, and its own guard is there
    # for a target that is not finite.
    monkeypatch.setattr(fi, "_MAX_BRACKET_STEPS", 0)
    assert np.isnan(fi.invert_fermi_density(0.0, 10.0, 939.0, 2.0))


def test_gl_reports_its_domain_instead_of_a_wrong_number():
    """`solve_fermi_gl` at T = 0.5 MeV, on both sides of GL_MIN_DEGENERACY.

    The 30-node Gauss-Laguerre rule resolves the Fermi step only while the gas
    is not strongly degenerate, so the SAME temperature is in the domain or out
    of it depending on mu - m. In the domain it must reproduce JEL at JEL's own
    accuracy; outside it the answer used to be a density three orders of
    magnitude wrong and must now be NaN (CLAUDE.md section 6 -- a boundary is
    reported, never silently crossed).
    """
    m, g, T = 939.0, 2.0, 0.5

    mu_in = m + T / fi.GL_MIN_DEGENERACY
    got = fi.solve_fermi_gl(mu_in, T, m, g)
    ref = fi.solve_fermi_jel(mu_in, T, m, g)
    for a, b in zip(got, ref):
        assert a == pytest.approx(b, rel=2e-3)

    mu_out = m + 500.0
    assert np.all(np.isnan(fi.solve_fermi_gl(mu_out, T, m, g)))

    # mu below the mass is the non-degenerate gas the rule is best at: the
    # guard is on the degeneracy, not on the temperature, so this stays in.
    assert np.all(np.isfinite(fi.solve_fermi_gl(m - 39.0, T, m, g)))
