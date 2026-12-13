"""The shared state record: what it derives, what it refuses to lose.

Three properties are being pinned, and each of them is a defect the record
exists to make impossible.

  - The conserved-charge densities and the species potentials are DERIVED,
    from `eos.general.basis`, so no model can carry its own copy of those
    algebraic maps and quietly disagree about what n_C means (CLAUDE.md §2).
  - A thermal meson gas counted in `densities` therefore lands in n_C and n_S
    automatically. That is the whole point: Y_C is the TOTAL non-leptonic
    fraction, never baryons-only, and getting it wrong is worth 10-20 percent
    at T = 40 MeV.
  - Every species is an entry. A neutron is not privileged over a Lambda, and
    mu_eff_i and m_eff_i survive in the record because they cannot be
    reconstructed from it without the fields and the per-species couplings.
"""
import pickle

import pytest

from eos.general.state import EoSPoint, LeptonThermo, PhaseThermo

#: A hyperonic state with a thermal meson gas, so the checks below have
#: something to distinguish. Numbers are illustrative, not a solved point.
DENSITIES = {"n": 0.30, "p": 0.05, "Lambda": 0.04, "Xi-": 0.01, "pi+": 0.02}
MU_B, MU_C, MU_S = 1200.0, -180.0, 90.0


def build(densities=None, mu_dot_n=0.0):
    densities = DENSITIES if densities is None else densities
    return PhaseThermo.assemble(
        T=30.0, mu_B=MU_B, mu_C=MU_C, mu_S=MU_S,
        fields={"sigma": 120.0, "omega0": 90.0, "rho0": -5.0, "phi0": 0.0},
        densities=densities,
        mu_eff_i={name: 500.0 for name in densities},
        m_eff_i={name: 700.0 for name in densities},
        P=60.0, eps=420.0, s=1.2, mu_dot_n=mu_dot_n)


# ------------------------------------------------------- derived quantities --
def test_the_charge_densities_are_derived_not_supplied():
    """`assemble` takes no n_B, n_C or n_S: they come from the species table,
    which is what stops two models disagreeing about the sums."""
    st = build()
    assert st.n_B == pytest.approx(0.30 + 0.05 + 0.04 + 0.01)   # pi+ has B = 0
    #  n_C = +1 p, -1 Xi-, +1 pi+
    assert st.n_C == pytest.approx(0.05 - 0.01 + 0.02)
    #  S = +1 per s quark: Lambda +1, Xi- +2, pi+ 0
    assert st.n_S == pytest.approx(0.04 + 2 * 0.01)


def test_the_meson_gas_counts_toward_Y_C_and_Y_S():
    """CLAUDE.md §2: Y_C and Y_S are the TOTAL non-leptonic fractions,
    including the thermal gas -- never baryons-only. Dropping the gas from
    `densities` is the only way to get the baryon fractions, and it visibly
    changes the answer."""
    with_gas = build()
    baryons_only = build({k: v for k, v in DENSITIES.items() if k != "pi+"})

    assert with_gas.n_C > baryons_only.n_C
    assert with_gas.Y_C != pytest.approx(baryons_only.Y_C)
    # the pi+ carries charge but no baryon number, so n_B is untouched
    assert with_gas.n_B == pytest.approx(baryons_only.n_B)


def test_species_potentials_are_projections_of_the_conserved_ones():
    """mu_i = B_i mu_B + C_i mu_C + S_i mu_S, never independent unknowns."""
    st = build()
    assert st.mu_i["n"] == pytest.approx(MU_B)
    assert st.mu_i["p"] == pytest.approx(MU_B + MU_C)
    assert st.mu_i["Lambda"] == pytest.approx(MU_B + MU_S)
    assert st.mu_i["Xi-"] == pytest.approx(MU_B - MU_C + 2 * MU_S)
    assert st.mu_i["pi+"] == pytest.approx(MU_C)


def test_the_euler_residual_is_a_number_to_test_not_an_assertion():
    """CLAUDE.md §8 wants eps + P = T s + sum_i mu_i n_i checked, and §6 wants
    failures reported rather than raised, so the identity is exposed as a
    residual the verify suites gate on."""
    st = build(mu_dot_n=0.0)
    assert st.euler_residual() == pytest.approx(
        (st.eps + st.P - st.T * st.s) / st.eps)

    exact = build(mu_dot_n=st.eps + st.P - st.T * st.s)
    assert exact.euler_residual() == pytest.approx(0.0, abs=1e-15)


# ------------------------------------------------------- no privileged species --
def test_no_species_is_privileged():
    """The defect this record replaces: dd2 stored n_n, n_p, mu_n, mu_p,
    mu_eff_n, mu_eff_p and a single m_eff, so hyperons had no potentials and
    no effective mass at all."""
    st = build()
    for name in DENSITIES:
        assert st.Y(name) == pytest.approx(DENSITIES[name] / st.n_B)
        assert name in st.mu_i
        assert name in st.mu_eff_i
        assert name in st.m_eff_i
    assert st.Y("Sigma-") == 0.0            # absent species, not an error


def test_the_effective_quantities_are_carried_because_they_cannot_be_rederived():
    """mu_eff_i and m_eff_i depend on the fields and on each species' coupling
    ratios, neither of which a consumer of the record has."""
    st = build()
    st_other_fields = build()
    assert st.mu_eff_i["Lambda"] == st_other_fields.mu_eff_i["Lambda"]
    # they are genuinely stored, not computed from mu_i
    assert st.mu_eff_i["n"] != pytest.approx(st.mu_i["n"])


# ------------------------------------------------------------- immutability --
def test_the_record_is_genuinely_frozen():
    """A frozen dataclass freezes the field binding, not the dict behind it."""
    st = build()
    with pytest.raises(TypeError):
        st.densities["n"] = 99.0
    with pytest.raises(TypeError):
        st.fields["sigma"] = 0.0
    with pytest.raises(Exception):
        st.n_B = 1.0


def test_it_survives_a_worker_process():
    """CLAUDE.md §6: model objects are picklable so multiprocessing works --
    and the immutability has to survive the trip, or one worker's state could
    silently change another's."""
    st = build()
    back = pickle.loads(pickle.dumps(st))
    assert dict(back.densities) == dict(st.densities)
    assert dict(back.mu_i) == dict(st.mu_i)
    assert dict(back.fields) == dict(st.fields)
    assert (back.n_B, back.n_C, back.n_S) == (st.n_B, st.n_C, st.n_S)
    with pytest.raises(TypeError):
        back.densities["n"] = 99.0


# ------------------------------------------------------------ the other two --
def test_leptons_are_not_part_of_a_phase():
    """They feel no strong field, carry no B or S, and are excluded from C, so
    they are a separate record -- and in a mixed phase they may be distributed
    differently from the matter."""
    lep = LeptonThermo(mu_e=180.0, mu_mu=180.0,
                       densities={"e-": 0.04, "mu-": 0.01, "nu_e": 0.0},
                       P=2.0, eps=8.0, s=0.1)
    assert lep.n_charged == pytest.approx(0.05)     # neutrinos excluded
    assert lep.mu_nue == 0.0 and lep.mu_numu == 0.0  # transparent, explicitly


def test_a_point_carries_its_conditions_and_totals():
    """A mode result is the independent variables it was asked for plus the
    state, with P/eps/s the TOTALS a structure solver integrates."""
    matter = build()
    lep = LeptonThermo(mu_e=180.0, densities={"e-": 0.06}, P=2.0, eps=8.0,
                       s=0.1)
    pt = EoSPoint(mode="fixed_YC", n_B=matter.n_B, T=matter.T,
                  conditions={"Y_C": 0.15}, matter=matter, leptons=lep,
                  P=matter.P + lep.P, eps=matter.eps + lep.eps,
                  s=matter.s + lep.s)
    assert pt.P > matter.P and pt.eps > matter.eps
    assert pt.entropy_per_baryon == pytest.approx(pt.s / pt.n_B)
    assert pt.conditions["Y_C"] == 0.15
    assert pt.converged is True
    with pytest.raises(TypeError):
        pt.conditions["Y_C"] = 0.3
