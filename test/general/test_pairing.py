"""The colour-pairing machinery of `eos.general.pairing`.

Structural properties of the gap matrix and the Bogoliubov-de Gennes problem,
and the four derivative identities the pairing block has to satisfy. These are
model-independent -- nothing here knows what NJL or the colour-dielectric
model is -- which is why they live with the other `eos.general` tests rather
than in a model's verify suite.

Reference values are those of docs/njl_csc_implementation.md sections 5.1-5.8,
each of which was produced independently of this implementation.
"""
import numpy as np
import pytest

from eos.general.pairing import (
    B_ETA, FLAVOUR_OF_MODE, MODES, N_MODES, SPECTRUM_BLOCKS,
    colour_densities, delta_omega_pair, gap_matrix, gap_residuals, gap_roots,
    mode_potentials, pair_block, pair_nodes, spectrum_energies,
    spectrum_matrix,
)

LAMBDA = 602.3


# --------------------------------------------------------------------------
# The gap matrix
# --------------------------------------------------------------------------
def test_mode_order_is_flavour_major():
    assert MODES[0] == ("u", "r") and MODES[3] == ("d", "r")
    assert N_MODES == 9
    assert list(FLAVOUR_OF_MODE) == [0, 0, 0, 1, 1, 1, 2, 2, 2]


def test_gap_matrix_is_symmetric_with_zero_diagonal():
    """A gap mixes particles with holes; it does not shift an energy."""
    G = gap_matrix([10.0, 30.0, 60.0])
    assert np.allclose(G, G.T, atol=0.0)
    assert np.allclose(np.diag(G), 0.0, atol=0.0)


@pytest.mark.parametrize("pattern,Delta,expected", [
    ("unpaired", (0, 0, 0), [0.0] * 9),
    ("2SC", (0, 0, 60), [-60, -60, 0, 0, 0, 0, 0, 60, 60]),
    ("CFL", (60, 60, 60), [-60] * 5 + [60] * 3 + [120]),
    ("uSC", (0, 60, 60), [-84.8528, -60, -60, 0, 0, 0, 60, 60, 84.8528]),
    ("dSC", (60, 0, 60), [-84.8528, -60, -60, 0, 0, 0, 60, 60, 84.8528]),
])
def test_gap_matrix_multiplicities(pattern, Delta, expected):
    """The eigenvalue multiplicities are DERIVED, never assigned by hand."""
    got = np.sort(np.linalg.eigvalsh(gap_matrix(Delta)))
    assert np.allclose(got, sorted(expected), atol=1e-4)


def test_uSC_eigenvalue_generalises_to_the_quadrature_sum():
    """The +-sqrt(2) Delta of equal gaps becomes +-sqrt(Delta_2^2 + Delta_3^2)."""
    got = np.sort(np.linalg.eigvalsh(gap_matrix((0.0, 40.0, 70.0))))
    assert got[-1] == pytest.approx(np.hypot(40.0, 70.0), abs=1e-4)
    assert got[-1] == pytest.approx(80.6226, abs=1e-4)


def test_basis_matrices_reconstruct_the_gap_matrix():
    Delta = np.array([13.0, -7.0, 41.0])
    assert np.allclose(gap_matrix(Delta), np.einsum("e,eij->ij", Delta, B_ETA))


# --------------------------------------------------------------------------
# The BdG problem
# --------------------------------------------------------------------------
def _random_state(rng):
    M = rng.uniform(5.0, 500.0, 3)
    mu = rng.uniform(300.0, 600.0, N_MODES)
    k = rng.uniform(0.0, 700.0)
    return M, mu, np.sqrt(k ** 2 + M[FLAVOUR_OF_MODE] ** 2) - mu


def test_spectrum_structure_identities():
    """A traceless, particle-hole symmetric 36-state spectrum."""
    rng = np.random.default_rng(0)
    M, mu, _ = _random_state(rng)
    k = np.array(320.0)
    w = np.sort(np.concatenate(
        [np.linalg.eigvalsh(spectrum_matrix(b, M, mu, [10.0, 30.0, 60.0], k))
         for b in SPECTRUM_BLOCKS]))
    assert w.size == 36
    scale = np.max(np.abs(w))
    assert abs(np.sum(w)) / scale < 1e-13
    assert np.max(np.abs(w + w[::-1])) / scale < 1e-13


def test_spectrum_energies_are_the_non_negative_half():
    rng = np.random.default_rng(1)
    M, mu, _ = _random_state(rng)
    E = spectrum_energies(M, mu, [0.0, 0.0, 60.0], np.array(320.0))
    assert E.shape == (18,)
    assert np.all(E >= 0.0)
    assert np.all(np.diff(E) >= -1e-9)


def test_spectrum_reduces_to_the_unpaired_one_at_zero_gap():
    """|E_j -+ mu_j| over the nine modes, to machine precision."""
    rng = np.random.default_rng(3)
    M, mu, _ = _random_state(rng)
    k = 320.0
    E = np.sqrt(k ** 2 + M[FLAVOUR_OF_MODE] ** 2)
    unpaired = np.sort(np.concatenate([np.abs(E - mu), np.abs(E + mu)]))
    got = spectrum_energies(M, mu, [0.0, 0.0, 0.0], np.array(k))
    assert np.max(np.abs(got - unpaired)) < 1e-9


def test_commutator_obstruction():
    """[G, M] vanishes at equal masses and does not at unequal ones.

    This is why there is no closed-form dispersion for a general pattern: a
    mass matrix is always simultaneously diagonalisable with the kinetic term,
    a gap matrix is not.
    """
    G = gap_matrix([10.0, 30.0, 60.0])

    def commutator(M):
        D = np.diag(np.asarray(M, dtype=float)[FLAVOUR_OF_MODE])
        return np.linalg.norm(G @ D - D @ G)

    assert commutator([300.0, 300.0, 300.0]) == 0.0
    assert commutator([40.0, 45.0, 480.0]) > 1e4


def test_the_on_shell_reduction_is_exact_only_at_equal_paired_masses():
    """The textbook dispersion against the exact Dirac-basis spectrum.

        E^+- = sqrt((Ebar - mubar)^2 + Delta^2) +- [(E_d - E_u)/2 - dmu]

    is what one gets by solving the free Dirac problem FIRST and pairing the
    on-shell modes. What it drops is the particle-antiparticle mixing the gap
    induces, and that is controlled by the MASS MISMATCH of the pair: exact to
    1e-13 MeV when the two paired quarks have the same mass, whatever that
    mass is, and wrong by MeV when they do not. It is why 2SC (u with d) is
    unaffected and CFL (both with s) is not.
    """
    k, Delta = 320.0, 80.0
    mu = np.full(N_MODES, 450.0)

    def worst(M):
        M = np.asarray(M, dtype=float)
        E = np.sqrt(k ** 2 + M[FLAVOUR_OF_MODE] ** 2)
        exact = spectrum_energies(M, mu, [0.0, 0.0, Delta], np.array(k))
        closed = []
        for j_u, j_d in ((0, 4), (1, 3)):        # (u,r)-(d,g), (u,g)-(d,r)
            for sign in (-1.0, +1.0):            # particles, antiparticles
                base = np.sqrt((0.5 * (E[j_u] + E[j_d])
                                + sign * 0.5 * (mu[j_u] + mu[j_d])) ** 2
                               + Delta ** 2)
                shift = (0.5 * (E[j_d] - E[j_u])
                         + sign * 0.5 * (mu[j_d] - mu[j_u]))
                closed += [abs(base + shift), abs(base - shift)]
        free = (2, 5, 6, 7, 8)
        closed += [abs(E[j] - mu[j]) for j in free]
        closed += [E[j] + mu[j] for j in free]
        return np.max(np.abs(np.sort(closed) - exact))

    assert worst([5.5, 5.5, 140.7]) < 1e-9      # the 2SC pair, light
    assert worst([300.0, 300.0, 300.0]) < 1e-9  # the 2SC pair, heavy
    assert worst([5.5, 300.0, 140.7]) > 1.0     # the pair mismatched


# --------------------------------------------------------------------------
# The pairing block
# --------------------------------------------------------------------------
def test_delta_omega_vanishes_identically_at_zero_gap():
    """Exactly 0.0, not merely small: the correction form makes the unpaired
    phase a clean limit of the same code."""
    M = np.array([40.0, 45.0, 480.0])
    mu = np.full(N_MODES, 450.0)
    for T in (0.0, 20.0):
        assert delta_omega_pair(M, mu, (0.0, 0.0, 0.0), T, LAMBDA) == 0.0
    block = pair_block(M, mu, (0.0, 0.0, 0.0), 20.0, LAMBDA)
    assert block.delta_s == 0.0
    assert np.all(block.delta_n == 0.0)
    assert np.all(block.delta_rho_s == 0.0)
    assert np.all(block.gap_kernel == 0.0)


def test_bcs_logarithm_scaling():
    """-delta_omega / [mu^2 Delta^2 (ln(2 Lambda/Delta) - 1/2)] -> 2/pi^2."""
    M = np.full(3, 1.0e-3)
    mu = np.full(N_MODES, 450.0)
    ratios = []
    for Delta in (2.0, 5.0, 10.0, 20.0):
        omega = delta_omega_pair(M, mu, (0.0, 0.0, Delta), 0.0, LAMBDA,
                                 nodes_per_panel=64)
        ratios.append(-omega / (450.0 ** 2 * Delta ** 2
                                * (np.log(2 * LAMBDA / Delta) - 0.5))
                      * np.pi ** 2)
    assert all(abs(r - 2.0) < 0.01 for r in ratios)
    # approached from below as the gap falls
    assert ratios[0] > ratios[-1]


def test_antiparticle_branches_are_not_negligible():
    """They are 9% of the particle piece at Lambda = 600 MeV and grow with it."""
    M, mu, Delta = np.full(3, 60.0), np.full(N_MODES, 450.0), (0, 0, 60.0)
    small = delta_omega_pair(M, mu, Delta, 0.0, 600.0)
    large = delta_omega_pair(M, mu, Delta, 0.0, 1000.0)
    assert abs(large) > 1.05 * abs(small)


def test_gap_kernel_matches_finite_differences_in_the_gapless_window():
    """The Delta/|E| form is wrong by a factor 12 here; Hellmann-Feynman is not.

    mu_u = 400, mu_d = 500 MeV is inside the BCS blocking region, where one
    quasiparticle branch has gone negative and the two branches cancel.
    """
    M = np.array([5.5, 5.5, 140.7])
    mu = np.concatenate([np.full(3, 400.0), np.full(3, 500.0),
                         np.full(3, 450.0)])
    for Delta in (40.0, 60.0, 80.0):
        h = 1e-3 * Delta
        fd = (delta_omega_pair(M, mu, (0, 0, Delta + h), 0.0, LAMBDA,
                               nodes_per_panel=48)
              - delta_omega_pair(M, mu, (0, 0, Delta - h), 0.0, LAMBDA,
                                 nodes_per_panel=48)) / (2.0 * h)
        block = pair_block(M, mu, (0, 0, Delta), 0.0, LAMBDA,
                           nodes_per_panel=48)
        assert -block.gap_kernel[2] == pytest.approx(fd, rel=1e-5)


@pytest.mark.parametrize("T", [0.5, 5.0, 20.0])
def test_hellmann_feynman_derivatives(T):
    """delta_n, delta_rho_s and delta_s against finite differences of Omega.

    These are the quantities that must NOT be taken from the unpaired Fermi
    integrals: at a 2SC point the unpaired density formula is out by 21% on
    the paired u modes, and the unpaired entropy by four orders of magnitude.
    """
    M, mu, Delta = np.full(3, 60.0), np.full(N_MODES, 450.0), (0, 0, 60.0)
    kw = dict(nodes_per_panel=48)
    block = pair_block(M, mu, Delta, T, LAMBDA, **kw)

    h = 0.05
    up, down = mu.copy(), mu.copy()
    up[0] += h
    down[0] -= h
    dn = -(delta_omega_pair(M, up, Delta, T, LAMBDA, **kw)
           - delta_omega_pair(M, down, Delta, T, LAMBDA, **kw)) / (2.0 * h)
    assert block.delta_n[0] == pytest.approx(dn, rel=1e-5)

    M_up, M_down = M.copy(), M.copy()
    M_up[0] += h
    M_down[0] -= h
    drho = (delta_omega_pair(M_up, mu, Delta, T, LAMBDA, **kw)
            - delta_omega_pair(M_down, mu, Delta, T, LAMBDA, **kw)) / (2.0 * h)
    assert block.delta_rho_s[0] == pytest.approx(drho, rel=1e-5)

    hT = 1e-3 * T
    ds = -(delta_omega_pair(M, mu, Delta, T + hT, LAMBDA, **kw)
           - delta_omega_pair(M, mu, Delta, T - hT, LAMBDA, **kw)) / (2.0 * hT)
    assert block.delta_s == pytest.approx(ds, rel=1e-5)


def test_pairing_suppresses_the_entropy_by_orders_of_magnitude():
    """delta_s is negative and nearly cancels the unpaired entropy at low T."""
    M, mu = np.full(3, 60.0), np.full(N_MODES, 450.0)
    cold = pair_block(M, mu, (0, 0, 60.0), 5.0, LAMBDA)
    hot = pair_block(M, mu, (0, 0, 60.0), 50.0, LAMBDA)
    assert cold.delta_s < 0.0 and hot.delta_s < 0.0
    # the suppression weakens as T approaches the gap
    assert abs(hot.delta_s) / 50.0 ** 3 < abs(cold.delta_s) / 5.0 ** 3


# --------------------------------------------------------------------------
# Roots, and the Clogston limit
# --------------------------------------------------------------------------
def _twosc_residual(Delta, dmu, G_D):
    M = np.full(3, 5.5)
    mu = np.concatenate([np.full(3, 450.0 - dmu), np.full(3, 450.0 + dmu),
                         np.full(3, 450.0)])
    block = pair_block(M, mu, (0, 0, Delta), 0.0, LAMBDA, nodes_per_panel=48)
    return float(gap_residuals((0, 0, Delta), G_D, block)[2]), block


def test_the_gap_equation_has_three_roots_under_mismatch():
    """Zero, a barrier maximum and the BCS root -- so scan, never bracket."""
    G_D = 0.75 * 1.835 / LAMBDA ** 2
    clean = gap_roots(lambda d: _twosc_residual(d, 0.0, G_D)[0], 150.0,
                      n_scan=60)
    assert len(clean) == 1
    assert clean[0] == pytest.approx(92.71, abs=0.05)

    for dmu, barrier in ((50.0, 32.4), (60.0, 52.5)):
        roots = gap_roots(lambda d: _twosc_residual(d, dmu, G_D)[0], 150.0,
                          n_scan=60)
        assert len(roots) == 2
        assert roots[0] == pytest.approx(barrier, abs=0.5)
        assert roots[1] == pytest.approx(92.71, abs=0.05)


def test_clogston_chandrasekhar_limit():
    """The free-energy crossover sits at 0.97 of Delta_0/sqrt(2).

    The 3% deficit is the finite cutoff: the analytic result is a
    weak-coupling statement.
    """
    from scipy.optimize import brentq
    G_D = 0.75 * 1.835 / LAMBDA ** 2

    def free_energy(dmu):
        root = gap_roots(lambda d: _twosc_residual(d, dmu, G_D)[0], 150.0,
                         n_scan=60)[-1]
        _, block = _twosc_residual(root, dmu, G_D)
        return block.delta_omega + root ** 2 / (4.0 * G_D)

    critical = brentq(free_energy, 60.0, 66.0, xtol=1e-3)
    assert critical / (92.708 / np.sqrt(2)) == pytest.approx(0.970, abs=0.005)


# --------------------------------------------------------------------------
# Bookkeeping
# --------------------------------------------------------------------------
def test_mode_potentials_carry_the_declared_generators():
    """mu_(f,a) = mu_B/3 + q_f mu_C + s_f mu_S + (T_3)_a mu_3 + (T_8)_a mu_8."""
    mu = mode_potentials(1500.0, -60.0, 20.0, 4.0, -9.0)
    assert mu[0] == pytest.approx(500.0 + (2 / 3) * (-60.0) + 0.5 * 4.0
                                  + (1 / 3) * (-9.0))
    assert mu[8] == pytest.approx(500.0 - (1 / 3) * (-60.0) + 20.0
                                  + 0.0 - (2 / 3) * (-9.0))
    # colour-blind at mu_3 = mu_8 = 0: the three colours of a flavour agree
    plain = mode_potentials(1500.0, -60.0, 20.0)
    assert plain[0] == plain[1] == plain[2]


def test_colour_densities_vanish_for_a_colour_blind_state():
    n = np.tile([1.0, 2.0, 3.0], 3).reshape(3, 3).T.ravel()  # equal per colour
    n_3, n_8 = colour_densities(np.repeat([1.0, 2.0, 3.0], 3))
    assert n_3 == pytest.approx(0.0)
    assert n_8 == pytest.approx(0.0)


def test_panels_split_at_every_fermi_momentum_and_stop_at_the_cutoff():
    M = np.array([5.0, 5.0, 300.0])
    mu = np.array([400.0, 420.0, 440.0, 460.0, 480.0, 500.0,
                   520.0, 540.0, 560.0])
    k, w = pair_nodes(M, mu, 10.0, LAMBDA)
    assert k.min() >= 0.0 and k.max() <= LAMBDA
    assert w.sum() == pytest.approx(LAMBDA)
    # more panels than the single one a naive rule would build
    assert len(k) > 5 * 24
