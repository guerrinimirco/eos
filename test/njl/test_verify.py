"""The model's own invariant suite, run by pytest.

`eos/njl/verify/run_full_check.py` holds twenty-one physics invariants -- the
RKH vacuum against its published values, Euler and the free energy at every
solved state, colour neutrality, the pairing limit, backend parity, RG
consistency, causality -- and until this file existed none of them ran under
pytest. It was reachable only as `python -m eos.njl.verify.run_full_check`, so
a change that broke an invariant went red only if somebody remembered to type
that. Every other model this repository ships is checked the same way
(`test/zl/test_zl_modes.py` names `eos.zl.verify.run_full_check`); njl was the
gap.

The whole suite is about nine seconds, which is why it is one test and not a
parametrisation: the checks share the solved states they are built from, and
splitting them would re-solve those states once per check.
"""
from eos.njl.verify.run_full_check import run_all


def test_every_physics_invariant_holds():
    """Every check in the model's own suite passes, and the report says which."""
    report = run_all()
    failed = [r for r in report.results if not r.passed]
    assert not failed, "\n" + str(report)


def test_the_suite_actually_ran_its_checks():
    """A suite that silently ran nothing would pass the test above.

    `run_all` gates two groups behind flags, so the count is a floor rather
    than an equality: what this rules out is an empty or truncated report.
    """
    report = run_all()
    assert len(report.results) >= 20, str(report)
    names = {r.name for r in report.results}
    for owed in ("RKH vacuum", "Euler", "backend parity", "pattern labels"):
        assert owed in names, f"{owed!r} missing from {sorted(names)}"
