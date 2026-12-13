"""Colour pairing: the gap matrix, the quasiparticle spectrum, and what a
diquark condensate does to Omega, the densities, the entropy and itself.

Two models in this repository condense diquarks -- the three-flavour NJL of
`eos.njl` and the chiral colour-dielectric model of `eos.ccdm` -- and the
pairing sector of both is the SAME sector. Same nine colour-flavour modes,
same 9x9 gap matrix, same 36-state mean-field spectrum, same correction form
for the pairing piece of the thermodynamic potential, same Hellmann-Feynman
kernels for the gap equations. So it is written once here
(CLAUDE.md section 7), as pure functions of

    (M_star[3], mu_star[9], Delta[3], T, k_max)

with no model knowledge in them at all: each model feeds its own effective
masses -- gap-equation masses in NJL, dielectric-dressed medium masses in
CCDM -- its own effective potentials, its own diquark coupling and its own
cutoff, and reads back the same block.

Conventions
-----------
Nine modes j = (f, a), flavour-major, j = 3 i_f + i_a, with f in (u, d, s) and
colour a in (r, g, b). The three gaps Delta_eta, eta = 1, 2, 3, pair the two
flavours and the two colours that eta is NOT: Delta_1 pairs d with s,
Delta_2 pairs u with s, Delta_3 pairs u with d (the 2SC gap). Colour
generators are

    (T_3)_(r,g,b) = (+1/2, -1/2, 0)      (T_8)_(r,g,b) = (+1/3, +1/3, -2/3)

so T_8 = lambda_8/sqrt(3). THREE normalisations of T_8 are in circulation and
mixing them corrupts mu_8 by factors of 1.15 to 1.7:

  * the halved Gell-Mann diag(1/2, 1/2, -1), for which
    mu_8^theirs = (2/sqrt(3)) mu_8^ours -- Ruester et al.,
    Pagliara-Schaffner-Bielich, and Kunkel et al.'s Eq. (7) as WRITTEN;
  * the full lambda_8, for which mu_8^ours = sqrt(3) mu_8^theirs -- Buballa,
    Steiner-Reddy-Prakash, Gholami et al. (arXiv:2411.04064 Eq. 3, which uses
    lambda_3 and lambda_8 by name), and the MUSES NJL module those two papers
    are computed with, whose paired potentials read
    mu_bar_ur_dg = mu~ + mu_Q/6 + mu_8/sqrt(3);
  * this module's own diag(1, 1, -2)/3.

The RG-consistent line of papers therefore SPLITS: Kunkel et al. print the
halved convention and compute in the full one, because their published module
is Gholami et al.'s. A comparison against either paper's CODE or against
Gholami's equations uses sqrt(3); only a comparison against the symbols
printed in Kunkel et al. uses 2/sqrt(3). Every mu_8 this module produces or
consumes is in the diag(1,1,-2)/3 normalisation.

**mu_3 needs a conversion of its own, and it is a different number.** T_3
above is the HALVED Gell-Mann lambda_3/2, while T_8 is lambda_8/sqrt(3): the
two generators here are not in a common normalisation, so knowing the mu_8
factor tells you nothing about mu_3. Against the full lambda_3 -- Gholami et
al. and the MUSES module again -- mu_3^ours = 2 mu_3^theirs. This stayed
invisible for a long time because mu_3 VANISHES in every state that had been
compared: it is zero by symmetry in the chiral and CFL phases, and the MUSES
gapsolver pins it to zero in 2SC outright. The state that finally exercised it
is 2SC_ds, d paired with s and nothing else, where mu_3 = 2.42 MeV against their
1.21; carrying their number across unconverted moves the pressure by 1e-3
relative and leaves the state visibly colour-CHARGED, n_3 = -9e-3 fm^-3.

Units are natural throughout: momenta, masses and potentials in MeV,
densities in MeV^3, Omega in MeV^4. Nothing here converts to fm; the models'
own boundaries do that.

What is easy to get wrong
-------------------------
Four things, each of which returns a plausible-looking wrong answer:

  * the pairing potential is written as a CORRECTION, a difference from the
    unpaired spectrum, so that it vanishes identically -- not merely to
    quadrature accuracy -- when Delta = 0. `pair_block` asserts that;

  * the gap kernel is NOT Delta/|E|. That form is wrong by a factor 12 in the
    gapless window, where one quasiparticle branch has gone negative and the
    two branches cancel. `pair_block` differentiates the eigenvalues by
    Hellmann-Feynman instead, which carries the branch sign automatically
    because what enters Omega is |lambda| and its derivative therefore IS
    sign(lambda) dlambda/dDelta;

  * the spectrum is the one of the FULL DIRAC basis, not the on-shell
    Bogoliubov problem obtained by fixing E = sqrt(k^2 + M^2) first. The two
    agree exactly when the two paired quarks have equal masses and part
    company as those masses differ, so the reduction is harmless for 2SC and
    is a 6-16% error in the CFL pressure. See THE QUASIPARTICLE SPECTRUM;

  * paired-mode densities and entropies are NOT the unpaired Fermi integrals.
    At a 2SC point with Delta = 80 MeV the unpaired density formula is wrong
    by -21% on the paired u modes and +12% on the paired d modes, and at
    T = 5 MeV the unpaired entropy is four orders of magnitude too large;

  * the |xi_j| subtraction kinks at each of the nine Fermi momenta, and one
    quadrature panel cannot resolve nine kinks. `pair_nodes` splits there.

Antiparticle branches are not optional either: at T = 0 they contribute 8.8%
of the pairing potential at Lambda = 600 MeV and 17.1% at Lambda = 1000 MeV.

Reading order: the mode bookkeeping, the gap matrix, the quasiparticle
spectrum and the blocks it decomposes into, the quadrature, the unpaired
reference, the one pass that computes everything (twice: batched LAPACK and a
compiled twin), the gap-root scan, the RG-consistent counterterm that
regularizes a paired medium at Lambda_UV, and the named patterns.

References
----------
Alford, Schmitt, Rajagopal, Schaefer, Rev. Mod. Phys. 80, 1455 (2008)
    [arXiv:0709.4635] -- the review; the gap matrix and the patterns.
Ruester, Werth, Buballa, Shovkovy, Rischke, Phys. Rev. D 72, 034004 (2005)
    [arXiv:hep-ph/0503184] -- the neutral three-flavour phase diagram, and
    Appendix A, which is the spectrum this module diagonalises.
Steiner, Reddy, Prakash, Phys. Rev. D 66, 094007 (2002)
    [arXiv:hep-ph/0205201] -- colour neutrality and mu_8.
Buballa, Phys. Rept. 407, 205 (2005) [arXiv:hep-ph/0402234].
"""
from dataclasses import dataclass
import math

import numpy as np

from eos.general.fermi_integrals import NODES_PER_PANEL, panel_nodes

# The compiled flavour of `pair_block` below follows the precedent of
# `eos.general.fermi_integrals`: the jitted twin lives beside the reference in
# the sector's one home, guarded so the module imports without numba. Without
# numba, backend='fast' falls back to the blocked-numpy diagonalisation, which
# is the same spectrum a little slower -- never a silent wrong answer.
try:
    from numba import njit
    _NUMBA_OK = True
except ImportError:                       # pragma: no cover - numba optional
    _NUMBA_OK = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]

        def deco(f):
            return f
        return deco

#: The three light flavours and the three colours, in the order every array
#: here is indexed by.
FLAVOURS = ("u", "d", "s")
COLOURS = ("r", "g", "b")

#: Nine colour-flavour modes, flavour-major: j = 3 i_f + i_a.
MODES = tuple((f, a) for f in FLAVOURS for a in COLOURS)
N_MODES = len(MODES)

#: The flavour index of each mode, for expanding a per-flavour quantity
#: (a mass, a scalar density) over the nine modes.
FLAVOUR_OF_MODE = np.array([FLAVOURS.index(f) for f, _ in MODES])
COLOUR_OF_MODE = np.array([COLOURS.index(a) for _, a in MODES])

#: Electric charge and strangeness per flavour. S = +1 per s quark, the
#: OPPOSITE of the PDG sign, used consistently throughout this repository
#: (CLAUDE.md section 2).
CHARGE = np.array([2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0])
STRANGENESS = np.array([0.0, 0.0, 1.0])

#: The two diagonal Gell-Mann matrices in FLAVOUR space, per flavour (u, d,
#: s), in the full normalisation Tr(lambda_a lambda_b) = 2 delta_ab. They are
#: the octet part of the flavour-diagonal charges: q^dagger lambda_3 q is
#: n_u - n_d and q^dagger lambda_8 q is (n_u + n_d - 2 n_s)/sqrt(3). With
#: the identity they span the same space as (B, C, S):
#: C = lambda_3/2 + lambda_8/(2 sqrt 3) and S = 1/3 - lambda_8/sqrt(3).
FLAVOUR_LAMBDA_3 = np.array([1.0, -1.0, 0.0])
FLAVOUR_LAMBDA_8 = np.array([1.0, 1.0, -2.0]) / np.sqrt(3.0)

#: Colour generators in the diag(1, 1, -2)/3 normalisation of the module
#: docstring, per colour (r, g, b).
T3 = np.array([0.5, -0.5, 0.0])
T8 = np.array([1.0 / 3.0, 1.0 / 3.0, -2.0 / 3.0])


def mode_potentials(mu_B, mu_C=0.0, mu_S=0.0, mu_3=0.0, mu_8=0.0):
    """The nine mode potentials mu_(f,a) [MeV], in MODES order.

        mu_(f,a) = mu_B/3 + q_f mu_C + s_f mu_S + (T_3)_a mu_3 + (T_8)_a mu_8

    The flavour part is `eos.general.basis.quark_potentials` written over the
    nine modes; the colour part exists only where pairing does, which is why
    it lives here. Both colour potentials are ZERO in an unpaired region:
    n_3 and n_8 vanish there identically at mu_3 = mu_8 = 0 and the solver
    must be told so rather than left to hunt for them.
    """
    flavour = (mu_B / 3.0 + CHARGE * mu_C + STRANGENESS * mu_S)[FLAVOUR_OF_MODE]
    colour = (T3 * mu_3 + T8 * mu_8)[COLOUR_OF_MODE]
    return flavour + colour


def colour_densities(n_modes):
    """(n_3, n_8) from the nine mode densities, as the neutrality rows use them.

        n_3 = sum_f (n_(f,r) - n_(f,g))
        n_8 = sum_f (n_(f,r) + n_(f,g) - 2 n_(f,b))

    These are the generator densities up to the constant factors 1/2 and 1/3
    of T_3 and T_8; a row that must vanish does not care about its own
    normalisation, and this is the form the literature states.
    """
    n = np.asarray(n_modes, dtype=float).reshape(3, 3)
    n_3 = float(np.sum(n[:, 0] - n[:, 1]))
    n_8 = float(np.sum(n[:, 0] + n[:, 1] - 2.0 * n[:, 2]))
    return n_3, n_8


# =============================================================================
# THE GAP MATRIX
# =============================================================================
def _levi_civita():
    eps = np.zeros((3, 3, 3))
    eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
    eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0
    return eps


def _basis_matrices():
    """The three 9x9 matrices B_eta with G = sum_eta Delta_eta B_eta.

        (B_eta)_((f a), (g b)) = eps^(a b eta) eps_(f g eta)

    Assembled once at import: they are three constant matrices and rebuilding
    them inside a quadrature loop is the sort of cost that hides.
    """
    eps = _levi_civita()
    B = np.zeros((3, N_MODES, N_MODES))
    for eta in range(3):
        for j, (f, a) in enumerate(MODES):
            for k, (g, b) in enumerate(MODES):
                B[eta, j, k] = (eps[COLOURS.index(a), COLOURS.index(b), eta]
                                * eps[FLAVOURS.index(f), FLAVOURS.index(g), eta])
    return B


#: B_eta, eta = 1, 2, 3, in the module's mode order.
B_ETA = _basis_matrices()




def gap_matrix(Delta):
    """The 9x9 gap matrix G = sum_eta Delta_eta B_eta [MeV].

    Its eigenvalue multiplicities are a DERIVED property of the pattern and
    must never be assigned by hand. At Delta_0 = 60 MeV they come out as

        unpaired (0,0,0)   0 (x9)
        2SC      (0,0,D)   -60 (x2), 0 (x5), +60 (x2)
        CFL      (D,D,D)   -60 (x5), +60 (x3), +120 (x1)
        uSC      (0,D,D)   +-84.85 (x1 each), +-60 (x2 each), 0 (x3)
        dSC      (D,0,D)   the same spectrum as uSC

    and with independent gaps the +-sqrt(2) Delta eigenvalue of uSC/dSC
    generalises to +-sqrt(Delta_2^2 + Delta_3^2). The matrix is symmetric with
    identically zero diagonal: a gap mixes particles with holes, it does not
    shift a quasiparticle energy the way a mass does.
    """
    Delta = np.asarray(Delta, dtype=float)
    return np.einsum("e,eij->ij", Delta, B_ETA)


# =============================================================================
# THE QUASIPARTICLE SPECTRUM
# =============================================================================
# The mean-field inverse propagator in the FULL DIRAC basis: four components
# per colour-flavour mode -- two particle, two antiparticle -- so 36 states at
# each momentum, with the gap mixing them. This is Ruester, Werth, Buballa,
# Shovkovy and Rischke, Phys. Rev. D 72, 034004 (2005), Appendix A.
#
# The familiar alternative solves the free Dirac problem FIRST, takes
# E = sqrt(k^2 + M^2), and pairs the resulting ON-SHELL modes in an 18x18
# Bogoliubov problem. It drops the particle-antiparticle mixing the gap
# induces, and WHAT CONTROLS THAT IS THE MASS MISMATCH OF THE PAIR: with the
# two paired quarks at equal masses the two spectra agree to 1e-13 MeV
# whatever the mass is, and they part company as the masses differ -- 3.4 MeV
# at M = (5.5, 300) MeV, Delta = 80 MeV, k = 320 MeV.
#
# So the reduction is harmless for 2SC, which pairs u with d, and it is not
# harmless for CFL, which pairs both of them with s. In CFL at Gholami et
# al.'s parameter set 1 the s quark pairs at M_s ~ 290 MeV against light
# partners near 20 MeV: the quasiparticle branches move by up to 11 MeV, the
# pressure by 6-16 %, and the whole 2SC -> CFL transition density by 9 %,
# which is how the discrepancy against the published module was found. The
# exact spectrum is therefore what this module carries, and the on-shell
# reduction is not offered as an option.
#
# The 36 states block-diagonalise: six 4x4 blocks for the six modes that pair
# pairwise, and one 12x12 for the (u_r, d_g, s_b) triple all three gaps couple.

#: Which two modes each gap pairs. eta = 1 pairs d with s, eta = 2 pairs u
#: with s, eta = 3 pairs u with d -- the same statement `B_ETA` makes, read
#: off it by `_check_blocks_against_B_ETA` below rather than asserted twice.
_PAIRED_MODES = {3: (("d", "r"), ("u", "g")),
                 2: (("s", "r"), ("u", "b")),
                 1: (("s", "g"), ("d", "b"))}

#: The triple every gap couples, which is what makes CFL one 12x12 block.
_TRIPLE_MODES = (("u", "r"), ("d", "g"), ("s", "b"))


def _spectrum_blocks(active=(True, True, True)):
    """The blocks a given set of NONZERO gaps splits the 36 states into.

    Each block is (rows, momentum, gaps) with

        rows      [(mode, s_mu, s_M), ...]   the diagonal, entry i being
                                             s_mu mu_mode + s_M M_flavour
        momentum  [(i, j), ...]              where the momentum k sits
        gaps      [(i, j, sign, eta), ...]   where Delta_eta sits

    all symmetric, and the second return is the modes those blocks cover.

    A mode NO nonzero gap touches is left out, and this is not an
    optimisation. Its four Dirac components are then exactly the unpaired ones
    the correction subtracts, so it contributes zero -- but computed as a
    difference it is zero MINUS AN ILL-CONDITIONED NUMBER: an ungapped branch
    crosses zero at its own Fermi surface, its partner at -0 sits in the same
    block, and a divide-and-conquer eigensolver mixes the two arbitrarily.
    The cancellation then fails at 1e-8, which is above `RESIDUAL_TOL` and
    stalls the solve. Leaving the mode out makes the zero exact.

    Two modes coupled by ONE gap split into two 4x4 blocks; the (u_r, d_g,
    s_b) triple, when two or three gaps connect it, is one 12x12.
    """
    index = {m: j for j, m in enumerate(MODES)}
    blocks = []
    covered = []

    for eta, (mode_a, mode_b) in _PAIRED_MODES.items():
        if not active[eta - 1]:
            continue
        a, b = index[mode_a], index[mode_b]
        covered += [a, b]
        for s in (+1.0, -1.0):
            rows = [(a, -s, +s), (a, -s, -s), (b, +s, +s), (b, +s, -s)]
            gaps = [(0, 3, -1.0, eta), (1, 2, +1.0, eta)]
            blocks.append((rows, [(0, 1), (2, 3)], gaps))

    # The triple, under whichever gaps are on: eta = 3 joins slots 0 and 1,
    # eta = 2 joins 0 and 2, eta = 1 joins 1 and 2.
    edges = [(eta, pair) for eta, pair in ((3, (0, 1)), (2, (0, 2)), (1, (1, 2)))
             if active[eta - 1]]
    for group in _connected_slots(edges):
        modes = [index[_TRIPLE_MODES[slot]] for slot in group]
        covered += modes
        inside = [(eta, (group.index(a), group.index(b)))
                  for eta, (a, b) in edges if a in group and b in group]
        if len(group) == 2:
            # one gap, two modes: the same 4x4 split the pairs above use
            eta = inside[0][0]
            a, b = modes
            for s in (+1.0, -1.0):
                rows = [(a, -s, +s), (a, -s, -s), (b, +s, +s), (b, +s, -s)]
                gaps = [(0, 3, -1.0, eta), (1, 2, +1.0, eta)]
                blocks.append((rows, [(0, 1), (2, 3)], gaps))
            continue
        rows, momentum, gaps = [], [], []
        for slot, mode in enumerate(modes):
            base = 4 * slot
            rows += [(mode, -1.0, -1.0), (mode, -1.0, +1.0),
                     (mode, +1.0, -1.0), (mode, +1.0, +1.0)]
            momentum += [(base, base + 1), (base + 2, base + 3)]
        for eta, (slot_a, slot_b) in inside:
            A, B = 4 * slot_a, 4 * slot_b
            gaps += [(A + 0, B + 3, -1.0, eta), (A + 1, B + 2, +1.0, eta),
                     (A + 2, B + 1, +1.0, eta), (A + 3, B + 0, -1.0, eta)]
        blocks.append((rows, momentum, gaps))
    return blocks, np.array(sorted(covered), dtype=np.int64)


def _connected_slots(edges):
    """The connected groups of the triple's three slots, under `edges`.

    A slot no edge reaches is a group of one, which `_spectrum_blocks` drops.
    """
    groups = []
    seen = set()
    for start in range(3):
        if start in seen:
            continue
        group, stack = [], [start]
        while stack:
            slot = stack.pop()
            if slot in seen:
                continue
            seen.add(slot)
            group.append(slot)
            for _, (a, b) in edges:
                if a == slot and b not in seen:
                    stack.append(b)
                if b == slot and a not in seen:
                    stack.append(a)
        if len(group) > 1:
            groups.append(sorted(group))
    return groups


def _block_tables(blocks):
    """`_spectrum_blocks` padded into the fixed-shape arrays numba can take."""
    n_blocks = len(blocks)
    width = max(len(rows) for rows, _, _ in blocks)
    n_mom = max(len(mom) for _, mom, _ in blocks)
    n_gap = max(len(gaps) for _, _, gaps in blocks)

    size = np.array([len(rows) for rows, _, _ in blocks], dtype=np.int64)
    row_mode = np.full((n_blocks, width), -1, dtype=np.int64)
    row_s_mu = np.zeros((n_blocks, width))
    row_s_M = np.zeros((n_blocks, width))
    mom_n = np.array([len(mom) for _, mom, _ in blocks], dtype=np.int64)
    mom_i = np.zeros((n_blocks, n_mom), dtype=np.int64)
    mom_j = np.zeros((n_blocks, n_mom), dtype=np.int64)
    gap_n = np.array([len(g) for _, _, g in blocks], dtype=np.int64)
    gap_i = np.zeros((n_blocks, n_gap), dtype=np.int64)
    gap_j = np.zeros((n_blocks, n_gap), dtype=np.int64)
    gap_s = np.zeros((n_blocks, n_gap))
    gap_eta = np.zeros((n_blocks, n_gap), dtype=np.int64)

    for b, (rows, mom, gaps) in enumerate(blocks):
        for i, (mode, s_mu, s_M) in enumerate(rows):
            row_mode[b, i], row_s_mu[b, i], row_s_M[b, i] = mode, s_mu, s_M
        for m, (i, j) in enumerate(mom):
            mom_i[b, m], mom_j[b, m] = i, j
        for g, (i, j, sign, eta) in enumerate(gaps):
            gap_i[b, g], gap_j[b, g] = i, j
            gap_s[b, g], gap_eta[b, g] = sign, eta - 1
    row_flavour = np.where(row_mode >= 0, FLAVOUR_OF_MODE[row_mode], 0)
    return (size, row_mode, row_s_mu, row_s_M, row_flavour,
            mom_n, mom_i, mom_j, gap_n, gap_i, gap_j, gap_s, gap_eta)


#: The blocks and their tables for each of the eight gap patterns, assembled
#: once at import: which gaps are nonzero decides the decomposition, and there
#: are only eight answers.
_BY_PATTERN = {}
for _mask in ((False, False, False), (True, False, False), (False, True, False),
              (False, False, True), (True, True, False), (True, False, True),
              (False, True, True), (True, True, True)):
    _blocks, _covered = _spectrum_blocks(_mask)
    _BY_PATTERN[_mask] = (_blocks, _covered,
                          _block_tables(_blocks) if _blocks else None)

#: The all-gaps-on decomposition, which is what `spectrum_matrix` and
#: `spectrum_energies` show a caller asking about the spectrum itself.
SPECTRUM_BLOCKS = _BY_PATTERN[(True, True, True)][0]


def spectrum_matrix(block, M_star, mu_star, Delta, k):
    """H(k) of one block, shape (..., n, n) over the momenta in `k` [MeV]."""
    rows, momentum, gaps = block
    k = np.asarray(k, dtype=float)
    n = len(rows)
    H = np.zeros(k.shape + (n, n))
    for i, (mode, s_mu, s_M) in enumerate(rows):
        H[..., i, i] = (s_mu * mu_star[mode]
                        + s_M * M_star[FLAVOUR_OF_MODE[mode]])
    for i, j in momentum:
        H[..., i, j] += k
        H[..., j, i] += k
    for i, j, sign, eta in gaps:
        H[..., i, j] += sign * Delta[eta - 1]
        H[..., j, i] += sign * Delta[eta - 1]
    return H


def spectrum_energies(M_star, mu_star, Delta, k):
    """The 18 non-negative quasiparticle energies at each momentum [MeV].

    The 36 eigenvalues come in +- pairs, and these are the positive half,
    sorted. At Delta = 0 they are |E_j -+ mu_j| over the nine modes, which is
    the unpaired spectrum `pair_block` subtracts.
    """
    M_star = np.asarray(M_star, dtype=float)
    mu_star = np.asarray(mu_star, dtype=float)
    Delta = np.asarray(Delta, dtype=float)
    k = np.asarray(k, dtype=float)
    lam = np.concatenate(
        [np.linalg.eigvalsh(spectrum_matrix(b, M_star, mu_star, Delta, k))
         for b in SPECTRUM_BLOCKS], axis=-1)
    return np.sort(lam, axis=-1)[..., 18:]


def _check_blocks_against_B_ETA():
    """`_PAIRED_MODES` and `_TRIPLE_MODES` against `B_ETA`, at import.

    Two statements of which modes pair would be two things to keep in step;
    this makes the block tables answerable to `B_ETA`, which `gap_matrix` and
    the counterterm already read. Cheap enough to run every import.
    """
    for eta, (mode_a, mode_b) in _PAIRED_MODES.items():
        a, b = MODES.index(mode_a), MODES.index(mode_b)
        if B_ETA[eta - 1, a, b] == 0.0:
            raise AssertionError(
                f"block table says Delta_{eta} pairs {mode_a} with {mode_b}, "
                f"which B_ETA does not")
    for eta, (slot_a, slot_b) in ((3, (0, 1)), (2, (0, 2)), (1, (1, 2))):
        a = MODES.index(_TRIPLE_MODES[slot_a])
        b = MODES.index(_TRIPLE_MODES[slot_b])
        if B_ETA[eta - 1, a, b] == 0.0:
            raise AssertionError(
                f"block table says Delta_{eta} couples the triple's slots "
                f"{slot_a} and {slot_b}, which B_ETA does not")


_check_blocks_against_B_ETA()


# =============================================================================
# QUADRATURE
# =============================================================================
# The panel-split rule itself is `eos.general.fermi_integrals.panel_nodes`,
# imported at the top rather than repeated here: a cut Fermi integral has the
# same two problems wherever it appears -- the integrand kinks at each Fermi
# momentum, and one panel cannot resolve a kink however many nodes it is given
# -- and the Fermi integrals of this repository have one home (CLAUDE.md
# section 7). What belongs to PAIRING is which momenta to break at, which is
# `pair_nodes` below.


#: Coarse grid on which `gapless_momenta` looks for a branch near zero. Every
#: entry of dH/dk is 0 or 1 with one per row, so |d lambda/dk| <= 1 (Weyl), and
#: on a grid of spacing h a branch can only reach zero inside an interval whose
#: endpoints carry |lambda| < h. That bound is what lets the grid be coarse.
GAPLESS_SCAN_POINTS = 48
GAPLESS_REFINE = 8
#: The cell below which `_dip_crossings` stops looking for a dip [MeV]: a
#: blocking region that narrow carries a density below 1e-12 of the quark
#: scale.
DIP_XATOL = 1.0e-7
#: Momenta per level of `_dip_crossings`' zoom, evaluated in one batch.
DIP_ZOOM = 16

#: A gap below this [MeV] is zero for the purpose of deciding which blocks
#: exist. A free solve leaves a gap it does not condense at +-1e-13 rather
#: than at 0.0, and read as nonzero that activates a block whose branches
#: sit at |xi| -- reported gapless, and breaking the quadrature at a
#: "crossing" that is the Fermi surface itself, twice. Its physical content,
#: Delta^2 ~ 1e-26 MeV^2, is nothing.
GAP_FLOOR = 1.0e-9


def active_gaps(Delta):
    """Which of the three gaps are nonzero, as the tuple `_BY_PATTERN` keys."""
    return tuple(bool(d) for d in np.abs(np.asarray(Delta, dtype=float)) > GAP_FLOOR)


def _nearest_branch(block, M_star, mu_star, Delta, k):
    """The signed eigenvalue closest to zero at one momentum."""
    lam = np.linalg.eigvalsh(spectrum_matrix(block, M_star, mu_star, Delta,
                                             np.array([float(k)])))[0]
    return lam[np.argmin(np.abs(lam))]


def _dip_crossings(block, M_star, mu_star, Delta, fine, lam, negatives):
    """The crossing PAIRS on the fine grid `fine` of one coarse
    interval (`lam` its sorted eigenvalues, `negatives` their counts below
    zero): a branch dipping through zero and back between two grid points,
    which leaves the count unchanged at both. Near a gapless onset the pair
    is narrower than any grid, yet it carries the occupation step of a
    blocking region; missed, it reaches the charge and colour rows at 1e-3
    (CFL at its band edge) and puts a step into them.

    The sorted eigenvalues are continuous in k, so the lowest non-negative
    branch and the highest negative one are functions to extremize. A dip is
    one smooth extremum near a Fermi surface, within a grid spacing of the
    grid's own extremum, so only there is it looked for: on the two
    neighbouring cells, sampled at `DIP_ZOOM` + 1 momenta in one batch, then
    on the two cells around the lowest sample, and so on, stopped as soon as
    the branch is past zero (the pair then brackets on either side), stands
    higher than half a cell everywhere (the slope bound above), or the cell
    is below `DIP_XATOL`. Where it is never past zero there is no pair; where
    it is, each crossing is located by Brent's method on that branch itself.
    A golden-section search did the same in one momentum per step: 8 steps
    on average and 35 where a branch touches zero without crossing (the
    two-gap patterns), and it was 45% of the time of a table line.
    """
    from scipy.optimize import brentq
    h = fine[1] - fine[0]
    size = lam.shape[1]
    out = []
    for offset, sign in ((0, 1.0), (-1, -1.0)):
        index = negatives + offset
        valid = (index >= 0) & (index < size)
        psi = np.full(len(fine), np.inf)
        psi[valid] = sign * lam[np.arange(len(fine))[valid], index[valid]]
        for j in range(len(fine)):
            lo_j, hi_j = max(j - 1, 0), min(j + 1, len(fine) - 1)
            if (not 0.0 <= psi[j] < h or psi[j] > psi[lo_j]
                    or psi[j] > psi[hi_j]
                    or not negatives[lo_j] == negatives[j]
                    == negatives[hi_j]):
                continue
            k_at = int(index[j])

            def branch(k):
                return sign * np.linalg.eigvalsh(spectrum_matrix(
                    block, M_star, mu_star, Delta, np.atleast_1d(k)))[:, k_at]

            a, b = fine[lo_j], fine[hi_j]
            while True:
                k = np.linspace(a, b, DIP_ZOOM + 1)
                value = branch(k)
                i = int(np.argmin(value))
                cell = k[1] - k[0]
                # |d lambda/dk| <= 1: a branch above half a cell at every
                # sample cannot reach zero between them
                if value[i] < 0.0 or value[i] > 0.5 * cell or cell < DIP_XATOL:
                    break
                a, b = k[max(i - 1, 0)], k[min(i + 1, DIP_ZOOM)]
            if value[i] < 0.0:
                def f(x):
                    return branch(x)[0]
                out += [brentq(f, fine[lo_j], k[i], xtol=1.0e-9, rtol=1.0e-12),
                        brentq(f, k[i], fine[hi_j], xtol=1.0e-9, rtol=1.0e-12)]
    return out


def gapless_momenta(M_star, mu_star, Delta, blocks, k_lo, k_hi):
    """The momenta where a quasiparticle branch crosses zero [MeV], sorted.

    In a gapless phase a branch of one paired block changes sign at two
    momenta on either side of a Fermi surface, and at T = 0 the occupation
    weight sign(lambda) STEPS there. Those momenta are not the unpaired Fermi
    momenta the panel rule already breaks at -- for a u-s pair mismatched by
    delta mu they sit at xi ~ +- sqrt(delta mu^2 - Delta^2) away -- so without
    a breakpoint the step lands inside a Gauss panel, the quadrature error
    floors near 1e-5 and moves with the unknowns, and the outer solve stalls
    decades above its gate. That is how every gapless CFL and gapless 2SC
    state at T = 0 was being lost to a metastable gapped one.

    A crossing is where the count of negative eigenvalues changes, which is
    robust where the smallest |lambda| alone is not (a branch can touch zero
    without crossing). Each block is scanned on `GAPLESS_SCAN_POINTS` momenta
    over [k_lo, k_hi]; an interval whose count changes holds a crossing, and
    an interval whose endpoints both sit within the slope bound of zero is
    refined `GAPLESS_REFINE`-fold before deciding. A PAIR of crossings inside
    one refined cell leaves the count unchanged at both ends; it is found as
    a branch dipping through zero and back (`_dip_crossings`). It is not
    negligible: at the gapless onset of CFL the pair is ~1 MeV wide against a
    refined spacing of 3.7 MeV, carries n_C ~ 2e-3 fm^-3, and missed it put
    a step of 2e-3 into the colour rows (an isolated root no warm Newton run
    could reach). Each crossing is then located by Brent's method on the
    branch itself.

    Only CROSSINGS are breakpoints. At T > 0 a branch that comes within a few
    T of zero without crossing is a sharp feature too, and a 2SC state a hair
    inside its gapless onset can stall a decade above the gate on it; but a
    breakpoint that exists only while min |lambda| sits below some threshold
    appears and disappears as the unknowns move, which is a discontinuity in
    the residual, and measured it lost as many cold solves as it rescued
    warm ones. That case is left to the thermal collar around the Fermi
    momenta.

    """
    from scipy.optimize import brentq
    k = np.linspace(k_lo, k_hi, GAPLESS_SCAN_POINTS)
    h = k[1] - k[0]
    found = []
    for block in blocks:
        lam = np.linalg.eigvalsh(spectrum_matrix(block, M_star, mu_star, Delta, k))
        negatives = np.sum(lam < 0.0, axis=1)
        nearest = np.min(np.abs(lam), axis=1)
        brackets = []
        for i in range(len(k) - 1):
            if negatives[i] != negatives[i + 1]:
                brackets.append((k[i], k[i + 1]))
            elif nearest[i] < h and nearest[i + 1] < h:
                fine = np.linspace(k[i], k[i + 1], GAPLESS_REFINE + 1)
                lam_f = np.linalg.eigvalsh(
                    spectrum_matrix(block, M_star, mu_star, Delta, fine))
                neg_f = np.sum(lam_f < 0.0, axis=1)
                for j in np.nonzero(np.diff(neg_f))[0]:
                    brackets.append((fine[j], fine[j + 1]))
                found += _dip_crossings(block, M_star, mu_star, Delta,
                                        fine, lam_f, neg_f)
        for lo, hi in brackets:
            # The bracket was found on the eigenvalue COUNT and the root is
            # located on the nearest branch, which are two different functions
            # -- exactly the difference the paragraph above calls robust. Where
            # they disagree the nearest branch does not change sign across the
            # interval (two crossings inside one, or the nearest branch
            # changing identity across it) and Brent raises rather than
            # returning. A BREAKPOINT IS NOT A PHYSICAL QUANTITY: it splits the
            # quadrature, so the midpoint of an interval one scan spacing wide
            # serves, and the alternative is a ValueError out of a table build.
            f_lo = _nearest_branch(block, M_star, mu_star, Delta, lo)
            f_hi = _nearest_branch(block, M_star, mu_star, Delta, hi)
            if f_lo * f_hi <= 0.0:
                found.append(brentq(
                    lambda x: _nearest_branch(block, M_star, mu_star, Delta, x),
                    lo, hi, xtol=1.0e-9, rtol=1.0e-12))
            else:
                found.append(0.5 * (lo + hi))
    return np.array(sorted(found))


def pair_nodes(M_star, mu_star, T, k_max, nodes_per_panel=NODES_PER_PANEL,
               max_panel_ratio=None, Delta=None):
    """(k, w): a panel-split Gauss-Legendre rule on [0, k_max] [MeV].

    Breakpoints at each of the nine Fermi momenta k_F,j = sqrt(mu*_j^2 - M_f^2)
    and, at T > 0, at k_F,j +- 25 T. The |xi_j| subtraction in the pairing
    potential kinks at every one of them. Given `Delta`, breakpoints go as
    well at the gapless momenta of `gapless_momenta`, where the T = 0
    occupation steps; without them a gapless state cannot be converged.

    THE CUTOFF IS THE PANEL LIMIT, imposed before the panels are built. The
    tempting alternative -- build the breakpoints, then filter out the ones
    above the cutoff -- can delete the Fermi-surface break and revert silently
    to a single panel; that produced 1e-1 errors at T = 30 MeV during
    development of the specification this module implements.
    """
    M_mode = np.asarray(M_star, dtype=float)[FLAVOUR_OF_MODE]
    mu_star = np.asarray(mu_star, dtype=float)
    inside = np.abs(mu_star) > M_mode
    kF = np.sqrt(np.maximum(mu_star[inside] ** 2 - M_mode[inside] ** 2, 0.0))
    if Delta is not None:
        kF = np.concatenate([kF, gapless_breakpoints(M_star, mu_star, Delta,
                                                     k_max)])
    return panel_nodes(kF, T, k_max, nodes_per_panel, max_panel_ratio)


def gapless_breakpoints(M_star, mu_star, Delta, k_max):
    """The zero-crossing momenta of the CURRENT state [MeV], or none.

    `gapless_momenta` confined to the band where a crossing can be: a branch
    only reaches zero within a gap or so of a Fermi surface, so the scan runs
    over [min k_F - reach, max k_F + reach] with reach = 3 max|Delta| + 100.
    Empty when no gap is on or no mode is above threshold. `pair_nodes` breaks
    the quadrature here and `pair_hessian` puts the T = 0 Fermi-surface terms
    here: one definition of the band, so the two cannot disagree on where the
    occupation steps.
    """
    M_star = np.asarray(M_star, dtype=float)
    mu_star = np.asarray(mu_star, dtype=float)
    Delta = np.asarray(Delta, dtype=float)
    M_mode = M_star[FLAVOUR_OF_MODE]
    inside = np.abs(mu_star) > M_mode
    kF = np.sqrt(np.maximum(mu_star[inside] ** 2 - M_mode[inside] ** 2, 0.0))
    if not any(active_gaps(Delta)) or not kF.size:
        return np.zeros(0)
    blocks = _BY_PATTERN[active_gaps(Delta)][0]
    reach = 3.0 * float(np.max(np.abs(Delta))) + 100.0
    k_lo = max(0.0, float(np.min(kF)) - reach)
    k_hi = min(k_max, float(np.max(kF)) + reach)
    return gapless_momenta(M_star, mu_star, Delta, blocks, k_lo, k_hi)


# =============================================================================
# THE PAIRING BLOCK: ONE QUADRATURE PASS
# =============================================================================
#: A quasiparticle branch closer to zero than this fraction of the largest gap
#: means the phase is gapless: a branch has crossed the Fermi surface and the
#: BCS blocking region has opened.
GAPLESS_FRACTION = 1.0e-3

@dataclass(frozen=True)
class PairBlock:
    """Everything the pairing correction contributes, from one quadrature pass.

    Every entry is a CORRECTION -- a difference between the paired spectrum
    and the unpaired one -- so every entry is identically zero at Delta = 0
    and a model adds them to its unpaired sums without a second code path.

    delta_omega   [MeV^4]  the pairing piece of Omega, WITHOUT the condensation
                           cost sum_eta Delta_eta^2/(4 G_D), which is the
                           model's own coupling and is added by the model.
    delta_n       [MeV^3]  per mode, in MODES order: n_j = n_j^unpaired + this.
    delta_rho_s   [MeV^3]  per flavour: the scalar density the gap equation
                           for M_f must include.
    delta_s       [MeV^3]  the entropy correction. At T = 5 MeV in a gapped
                           phase this cancels the unpaired entropy to four
                           significant figures; using the unpaired value there
                           is not approximately wrong but qualitatively so.
    gap_kernel    [MeV^3]  per gap eta: the Hellmann-Feynman integral that the
                           gap equation Delta_eta/(2 G_D) = kernel_eta balances.
    min_energy    [MeV]    the smallest quasiparticle energy on the grid.
    gapless       bool     whether a branch has reached zero (see
                           `GAPLESS_FRACTION`). A gapless solution is a real
                           physical state, but pattern ENUMERATION by comparing
                           Omega is not valid across one, so it is reported.
    """
    delta_omega: float
    delta_n: np.ndarray
    delta_rho_s: np.ndarray
    delta_s: float
    gap_kernel: np.ndarray
    min_energy: float
    gapless: bool


def _phi(x, T):
    """phi(x) = x + 2 T ln(1 + e^(-x/T)), the per-branch potential [MeV].

    Through `logaddexp`, never `log(1 + exp(...))`: the naive form overflows
    at x/T of a few hundred, which a T = 1 MeV point with a 300 MeV branch
    reaches immediately.
    """
    if T <= 0.0:
        return x
    return x + 2.0 * T * np.logaddexp(0.0, -x / T)


def _dphi(x, T):
    """phi'(x) = tanh(x / 2T), the occupation factor the derivatives carry."""
    if T <= 0.0:
        return np.sign(x)
    return np.tanh(0.5 * x / T)


def _dphi_dT(x, T):
    """d phi / d T at fixed x, which is minus the entropy per branch."""
    if T <= 0.0:
        return np.zeros_like(x)
    z = x / T
    # 2z/(e^z + 1) written through tanh, which is stable at every z; the
    # naive exponential overflows at z of a few hundred, which a T = 1 MeV
    # point with a 300 MeV branch reaches immediately.
    return 2.0 * np.logaddexp(0.0, -z) + z * (1.0 - np.tanh(0.5 * z))


# =============================================================================
# THE UNPAIRED REFERENCE
# =============================================================================
def _unpaired_reference(k, weight, M_mode, mu_star, T, covered):
    """What every entry of `PairBlock` is a correction TO.

    At Delta = 0 the 36 eigenvalues are +-(E_j -+ mu_j) over the nine modes,
    so the positive half is |xi| with xi = E_j - r mu_j for r = +-1, and it is
    written out here rather than diagonalised: it is analytic, it is the same
    for both flavours of the pass, and computing it the same way twice is what
    would let the correction fail to vanish at Delta = 0.

    `covered` names the modes to include -- the ones the blocks of
    `_spectrum_blocks` carry, since a mode absent from both sides cancels
    exactly rather than approximately.

    Returns (omega, entropy, per-mode d/dmu, per-flavour d/dM), each summed
    over the quadrature and UNSCALED by 1/(2 pi^2).
    """
    E = np.sqrt(k[:, None] ** 2 + M_mode[covered][None, :] ** 2)
    mu_star = mu_star[covered]
    flavour = FLAVOUR_OF_MODE[covered]
    omega = 0.0
    entropy = 0.0
    d_mu = np.zeros(N_MODES)
    d_M = np.zeros(3)
    for r in (+1.0, -1.0):
        xi = E - r * mu_star[None, :]
        omega += -float(np.sum(weight[:, None] * _phi(np.abs(xi), T)))
        entropy += float(np.sum(weight[:, None] * _dphi_dT(np.abs(xi), T)))
        tanh_xi = _dphi(xi, T)              # tanh(|xi|/2T) sign(xi)
        d_mu[covered] += -r * np.sum(weight[:, None] * tanh_xi, axis=0)
        per_mode = np.sum(
            weight[:, None] * tanh_xi * (M_mode[covered][None, :] / E), axis=0)
        for i_f in range(3):
            d_M[i_f] += float(np.sum(per_mode[flavour == i_f]))
    return omega, entropy, d_mu, d_M


# =============================================================================
# THE COMPILED PASS
# =============================================================================
# The same seven blocks, diagonalised by cyclic Jacobi in a compiled loop
# instead of by a batched LAPACK call. Only the PAIRED half is compiled: the
# unpaired reference above is analytic and cheap, and one copy of it is one
# fewer place for the two flavours to disagree.
#
# Hellmann-Feynman throughout, and the derivative matrices are why it is
# cheap: dH/dmu_j and dH/dM_f are DIAGONAL -- +-1 on the rows of that mode --
# so their expectation values are sums of squared eigenvector components, and
# dH/dDelta_eta has two or four nonzero entries. Nothing here builds a matrix
# product.
#
# ONE SELECTION RULE, stated once because it is the part that goes wrong
# quietly: the 36 eigenvalues come in +- pairs and Omega wants the positive
# half, which is taken as HALF THE SUM OVER ALL 36 of |lambda|. A branch that
# crosses zero inside a gapless window therefore needs no bookkeeping: its
# partner crosses back, and the derivative of |lambda| carries sign(lambda),
# which is the `sgn` factor below.


@njit(cache=True)
def _phi_scalar(x, T):
    """phi(x) = x + 2 T ln(1 + e^(-x/T)), overflow-safe, scalar."""
    if T <= 0.0:
        return x
    z = -x / T
    if z > 0.0:
        log_term = z + np.log1p(np.exp(-z))
    else:
        log_term = np.log1p(np.exp(z))
    return x + 2.0 * T * log_term


@njit(cache=True)
def _dphi_scalar(x, T):
    """phi'(x) = tanh(x / 2T); sign(x) at T = 0."""
    if T <= 0.0:
        if x > 0.0:
            return 1.0
        if x < 0.0:
            return -1.0
        return 0.0
    return np.tanh(0.5 * x / T)


@njit(cache=True)
def _dphi_dT_scalar(x, T):
    """d phi / d T at fixed x; zero at T = 0."""
    if T <= 0.0:
        return 0.0
    z = x / T
    if -z > 0.0:
        log_term = -z + np.log1p(np.exp(z))
    else:
        log_term = np.log1p(np.exp(-z))
    return 2.0 * log_term + z * (1.0 - np.tanh(0.5 * z))


@njit(cache=True)
def _symmetric_eigh(A, V, d, e, n):
    """Eigenvalues into `d`, eigenvectors into the columns of `V`. In place.

    Householder reduction to tridiagonal form followed by the implicit-shift
    QL iteration -- EISPACK's tred2 and tql2, which is what LAPACK's dsyev
    does and what `numpy.linalg.eigh` is measured against here: over a
    thousand random symmetric matrices of order 2 to 12 the eigenvalues agree
    to 3.2e-15 relative and the residual ||A v - lambda v|| is 5.6e-15.

    Only the leading n x n of the buffers is touched, so one preallocated
    12x12 pair serves every block. Cyclic Jacobi was written first and is
    four times slower on the 12x12: 7.6 ms against 1.9 ms over a 672-node
    pass, which is most of the pairing cost.
    """
    for i in range(n):
        for j in range(n):
            V[i, j] = A[i, j]
    # --- Householder reduction to tridiagonal form (EISPACK tred2) --------
    for j in range(n):
        d[j] = V[n - 1, j]
    for i in range(n - 1, 0, -1):
        scale = 0.0
        h = 0.0
        for q in range(i):
            scale += abs(d[q])
        if scale == 0.0:
            e[i] = d[i - 1]
            for j in range(i):
                d[j] = V[i - 1, j]
                V[i, j] = 0.0
                V[j, i] = 0.0
        else:
            for q in range(i):
                d[q] /= scale
                h += d[q] * d[q]
            f = d[i - 1]
            g = np.sqrt(h)
            if f > 0.0:
                g = -g
            e[i] = scale * g
            h -= f * g
            d[i - 1] = f - g
            for j in range(i):
                e[j] = 0.0
            for j in range(i):
                f = d[j]
                V[j, i] = f
                g = e[j] + V[j, j] * f
                for q in range(j + 1, i):
                    g += V[q, j] * d[q]
                    e[q] += V[q, j] * f
                e[j] = g
            f = 0.0
            for j in range(i):
                e[j] /= h
                f += e[j] * d[j]
            hh = f / (h + h)
            for j in range(i):
                e[j] -= hh * d[j]
            for j in range(i):
                f = d[j]
                g = e[j]
                for q in range(j, i):
                    V[q, j] -= (f * e[q] + g * d[q])
                d[j] = V[i - 1, j]
                V[i, j] = 0.0
        d[i] = h
    for i in range(n - 1):
        V[n - 1, i] = V[i, i]
        V[i, i] = 1.0
        h = d[i + 1]
        if h != 0.0:
            for q in range(i + 1):
                d[q] = V[q, i + 1] / h
            for j in range(i + 1):
                g = 0.0
                for q in range(i + 1):
                    g += V[q, i + 1] * V[q, j]
                for q in range(i + 1):
                    V[q, j] -= g * d[q]
        for q in range(i + 1):
            V[q, i + 1] = 0.0
    for j in range(n):
        d[j] = V[n - 1, j]
        V[n - 1, j] = 0.0
    V[n - 1, n - 1] = 1.0
    e[0] = 0.0
    # --- the implicit-shift QL iteration (EISPACK tql2) -------------------
    for i in range(1, n):
        e[i - 1] = e[i]
    e[n - 1] = 0.0
    f = 0.0
    tst1 = 0.0
    eps = 2.0 ** -52
    for l in range(n):
        if abs(d[l]) + abs(e[l]) > tst1:
            tst1 = abs(d[l]) + abs(e[l])
        m = l
        while m < n:
            if abs(e[m]) <= eps * tst1:
                break
            m += 1
        if m > l:
            while True:
                g = d[l]
                p = (d[l + 1] - g) / (2.0 * e[l])
                r = np.hypot(p, 1.0)
                if p < 0.0:
                    r = -r
                d[l] = e[l] / (p + r)
                d[l + 1] = e[l] * (p + r)
                dl1 = d[l + 1]
                h = g - d[l]
                for i in range(l + 2, n):
                    d[i] -= h
                f += h
                p = d[m]
                c = 1.0
                c2 = c
                c3 = c
                el1 = e[l + 1]
                s = 0.0
                s2 = 0.0
                for i in range(m - 1, l - 1, -1):
                    c3 = c2
                    c2 = c
                    s2 = s
                    g = c * e[i]
                    h = c * p
                    r = np.hypot(p, e[i])
                    e[i + 1] = s * r
                    s = e[i] / r
                    c = p / r
                    p = c * d[i] - s * g
                    d[i + 1] = h + s * (c * g + s * d[i])
                    for q in range(n):
                        h = V[q, i + 1]
                        V[q, i + 1] = s * V[q, i] + c * h
                        V[q, i] = c * V[q, i] - s * h
                p = -s * s2 * c3 * el1 * e[l] / dl1
                e[l] = s * p
                d[l] = c * p
                if abs(e[l]) <= eps * tst1:
                    break
        d[l] += f
        e[l] = 0.0


@njit(cache=True)
def _pair_pass(k, w, M_star, mu_star, Delta, T, size, row_mode, row_s_mu,
               row_s_M, row_flavour, mom_n, mom_i, mom_j, gap_n, gap_i, gap_j,
               gap_s, gap_eta):
    """The paired half of `pair_block`'s quadrature, one compiled pass.

    Returns the UNSCALED accumulators (omega, d/dmu[9], d/dM[3],
    d/dDelta[3], entropy, min_energy), each in the same convention as the
    reference path's, so `pair_block` subtracts one unpaired reference from
    either.
    """
    n_blocks = size.shape[0]
    width = row_mode.shape[1]
    A = np.zeros((width, width))
    V = np.zeros((width, width))
    lam = np.zeros(width)
    work = np.zeros(width)

    omega = 0.0
    entropy = 0.0
    d_mu = np.zeros(N_MODES)
    d_M = np.zeros(3)
    d_Delta = np.zeros(3)
    min_energy = np.inf

    for node in range(k.shape[0]):
        kk = k[node]
        weight = w[node] * kk * kk
        for b in range(n_blocks):
            n = size[b]
            for i in range(n):
                for j in range(n):
                    A[i, j] = 0.0
            for i in range(n):
                mode = row_mode[b, i]
                A[i, i] = (row_s_mu[b, i] * mu_star[mode]
                           + row_s_M[b, i] * M_star[row_flavour[b, i]])
            for m in range(mom_n[b]):
                i, j = mom_i[b, m], mom_j[b, m]
                A[i, j] += kk
                A[j, i] += kk
            for g in range(gap_n[b]):
                i, j = gap_i[b, g], gap_j[b, g]
                value = gap_s[b, g] * Delta[gap_eta[b, g]]
                A[i, j] += value
                A[j, i] += value

            _symmetric_eigh(A, V, lam, work, n)

            for branch in range(n):
                energy = abs(lam[branch])
                if energy < min_energy:
                    min_energy = energy
                omega -= 0.5 * weight * _phi_scalar(energy, T)
                entropy += 0.5 * weight * _dphi_dT_scalar(energy, T)
                occ = 0.5 * weight * _dphi_scalar(energy, T)
                if lam[branch] < 0.0:
                    occ = -occ
                for i in range(n):
                    share = occ * V[i, branch] * V[i, branch]
                    d_mu[row_mode[b, i]] += row_s_mu[b, i] * share
                    d_M[row_flavour[b, i]] += row_s_M[b, i] * share
                for g in range(gap_n[b]):
                    i, j = gap_i[b, g], gap_j[b, g]
                    d_Delta[gap_eta[b, g]] += (2.0 * gap_s[b, g] * occ
                                               * V[i, branch] * V[j, branch])

    return omega, d_mu, d_M, d_Delta, entropy, min_energy


@njit(cache=True)
def _fprime_bracket(lam_b, lam_c, T):
    """[F'(lam_b) - F'(lam_c)] / (lam_b - lam_c) for F(x) = phi(|x|)/2.

    The divided difference of Daleckii and Krein: what the second derivative
    of Tr F(H) contracts the off-diagonal matrix elements with. On the
    diagonal it is F''(lam) = sech^2(lam/2T)/4T, and a pair closer than
    round-off takes that value at the midpoint rather than dividing 0 by 0.
    At T = 0, F' = sign(lam)/2 is a step: the difference is zero between
    branches of one sign, 1/(|lam_b| + |lam_c|) across a sign change, and the
    step itself -- the delta function on the diagonal -- is the Fermi-surface
    term `pair_hessian` adds at each crossing.
    """
    if T <= 0.0:
        s_b = 1.0 if lam_b > 0.0 else (-1.0 if lam_b < 0.0 else 0.0)
        s_c = 1.0 if lam_c > 0.0 else (-1.0 if lam_c < 0.0 else 0.0)
        if s_b == s_c:
            return 0.0
        d = lam_b - lam_c
        if abs(d) < 1.0e-12:
            return 0.0
        return 0.5 * (s_b - s_c) / d
    d = lam_b - lam_c
    if abs(d) < 1.0e-7 * (1.0 + abs(lam_b) + abs(lam_c)):
        z = 0.25 * (lam_b + lam_c) / T
        if abs(z) > 300.0:
            return 0.0
        c = np.cosh(z)
        return 0.25 / (T * c * c)
    return 0.5 * (np.tanh(0.5 * lam_b / T) - np.tanh(0.5 * lam_c / T)) / d


@njit(cache=True)
def _pair_hessian_pass(k, w, M_star, mu_star, Delta, T, with_mu, size, row_mode,
                       row_s_mu, row_s_M, row_flavour, mom_n, mom_i, mom_j,
                       gap_n, gap_i, gap_j, gap_s, gap_eta):
    """The second derivatives of the paired half of `pair_block`, one pass.

    Returns the UNSCALED 15 x 15 Hessian of

        G = sum_nodes w k^2 sum_blocks sum_b F(lambda_b),   F(x) = phi(|x|)/2

    -- minus the paired accumulator `_pair_pass` calls omega -- with respect
    to the 15 parameters (mu*_0..8, M_u, M_d, M_s, Delta_1, Delta_2, Delta_3),
    the ones H(k) is linear in. Only the upper triangle of each parameter pair
    is filled, in whichever order the block lists them: the caller symmetrises.

    Second-order perturbation theory in the Daleckii-Krein form, which is
    what makes it one pass: with H linear in every parameter,

        d^2 G / dp dq = sum_nodes w k^2 sum_{b,c} [F'(l_b) - F'(l_c)]/(l_b - l_c)
                        (V^T H_p V)_bc (V^T H_q V)_bc

    needs the eigenvectors once and no second derivative of H. The matrix
    elements are cheap for the same reason the first derivatives were: H_mu
    and H_M are diagonal and H_Delta has two or four entries, so every
    (V^T H_p V)_bc is a handful of products of eigenvector components. The
    T = 0 delta-function terms on the diagonal are NOT here; see
    `pair_hessian`.

    `with_mu` False leaves the nine potentials out of the parameter set: a
    vacuum block is evaluated at mu* = 0 and is a function of the masses and
    the gaps alone, so its potential derivatives are discarded anyway, and
    dropping them halves the contraction.
    """
    n_blocks = size.shape[0]
    width = row_mode.shape[1]
    A = np.zeros((width, width))
    V = np.zeros((width, width))
    lam = np.zeros(width)
    work = np.zeros(width)
    G = np.zeros((15, width, width))
    active = np.zeros(15, dtype=np.int64)
    present = np.zeros(15, dtype=np.bool_)
    H = np.zeros((15, 15))

    for node in range(k.shape[0]):
        kk = k[node]
        weight = w[node] * kk * kk
        for b in range(n_blocks):
            n = size[b]
            for i in range(n):
                for j in range(n):
                    A[i, j] = 0.0
            for i in range(n):
                mode = row_mode[b, i]
                A[i, i] = (row_s_mu[b, i] * mu_star[mode]
                           + row_s_M[b, i] * M_star[row_flavour[b, i]])
            for m in range(mom_n[b]):
                i, j = mom_i[b, m], mom_j[b, m]
                A[i, j] += kk
                A[j, i] += kk
            for g in range(gap_n[b]):
                i, j = gap_i[b, g], gap_j[b, g]
                value = gap_s[b, g] * Delta[gap_eta[b, g]]
                A[i, j] += value
                A[j, i] += value

            _symmetric_eigh(A, V, lam, work, n)

            # the parameters this block's H depends on
            n_act = 0
            for p in range(15):
                present[p] = False
            for i in range(n):
                p = 9 + row_flavour[b, i]
                if not present[p]:
                    present[p] = True
                    active[n_act] = p
                    n_act += 1
                if with_mu:
                    p = row_mode[b, i]
                    if not present[p]:
                        present[p] = True
                        active[n_act] = p
                        n_act += 1
            for g in range(gap_n[b]):
                p = 12 + gap_eta[b, g]
                if not present[p]:
                    present[p] = True
                    active[n_act] = p
                    n_act += 1
            for a in range(n_act):
                p = active[a]
                for r in range(n):
                    for c in range(n):
                        G[p, r, c] = 0.0

            # (V^T H_p V)_rc, symmetric in (r, c): the upper triangle only
            for i in range(n):
                p_mu = row_mode[b, i]
                p_M = 9 + row_flavour[b, i]
                s_mu = row_s_mu[b, i]
                s_M = row_s_M[b, i]
                for r in range(n):
                    v_ir = V[i, r]
                    for c in range(r, n):
                        prod = v_ir * V[i, c]
                        G[p_M, r, c] += s_M * prod
                        if with_mu:
                            G[p_mu, r, c] += s_mu * prod
            for g in range(gap_n[b]):
                i, j = gap_i[b, g], gap_j[b, g]
                p = 12 + gap_eta[b, g]
                s = gap_s[b, g]
                for r in range(n):
                    for c in range(r, n):
                        G[p, r, c] += s * (V[i, r] * V[j, c] + V[j, r] * V[i, c])

            # the contraction, each off-diagonal pair once and doubled
            for r in range(n):
                for c in range(r, n):
                    D = weight * _fprime_bracket(lam[r], lam[c], T)
                    if D == 0.0:
                        continue
                    if c != r:
                        D *= 2.0
                    for a in range(n_act):
                        p = active[a]
                        g_p = G[p, r, c]
                        if g_p == 0.0:
                            continue
                        for a2 in range(a, n_act):
                            q = active[a2]
                            H[p, q] += D * g_p * G[q, r, c]
    return H


def _pair_pass_reference(k, weight, M_star, mu_star, Delta, T, blocks):
    """The paired half, batched over the quadrature with `numpy.linalg.eigh`.

    The same accumulators `_pair_pass` returns, computed the same way -- one
    Hellmann-Feynman expectation value per branch per parameter -- with the
    node loop pushed into LAPACK instead of into numba.
    """
    omega = 0.0
    entropy = 0.0
    d_mu = np.zeros(N_MODES)
    d_M = np.zeros(3)
    d_Delta = np.zeros(3)
    min_energy = np.inf

    for rows, momentum, gaps in blocks:
        H = spectrum_matrix((rows, momentum, gaps), M_star, mu_star, Delta, k)
        lam, V = np.linalg.eigh(H)                       # (nk, n), (nk, n, n)
        energy = np.abs(lam)
        min_energy = min(min_energy, float(np.min(energy)))

        omega += -0.5 * float(np.sum(weight[:, None] * _phi(energy, T)))
        entropy += 0.5 * float(np.sum(weight[:, None] * _dphi_dT(energy, T)))

        occ = 0.5 * weight[:, None] * _dphi(energy, T) * np.sign(lam)
        # dH/dmu_j and dH/dM_f are diagonal, so their expectation values are
        # the squared components of each eigenvector, summed over the rows of
        # that mode -- one contraction serves every one of the twelve.
        share = np.einsum("kb,kib->i", occ, V * V)        # (n,)
        for i, (mode, s_mu, s_M) in enumerate(rows):
            d_mu[mode] += s_mu * share[i]
            d_M[FLAVOUR_OF_MODE[mode]] += s_M * share[i]
        for i, j, sign, eta in gaps:
            d_Delta[eta - 1] += 2.0 * sign * float(
                np.sum(occ * V[:, i, :] * V[:, j, :]))

    return omega, d_mu, d_M, d_Delta, entropy, min_energy


def pair_block(M_star, mu_star, Delta, T, k_max,
               nodes_per_panel=NODES_PER_PANEL, quadrature=None,
               backend="reference"):
    """The pairing correction to Omega, n_j, rho_s,f, s and the gap equations.

    One quadrature pass, one set of diagonalisations, five results: computing
    them separately would diagonalise the same blocks five times, and
    finite-differencing them instead was measured 40x slower and
    ill-conditioned enough to lose convergence.

    Every entry is a CORRECTION to the unpaired spectrum -- the paired sum
    minus `_unpaired_reference` -- so every entry is identically zero at
    Delta = 0 and a model adds them to its unpaired sums without a second code
    path.

    Parameters
    ----------
    M_star : (3,) effective masses per flavour [MeV]
    mu_star : (9,) effective mode potentials [MeV], in MODES order
    Delta : (3,) the three gaps [MeV]
    T : temperature [MeV]; T = 0 is a branch, not a limit -- in a fully gapped
        phase every Taylor coefficient in T vanishes, so an expansion must be
        bypassed there rather than corrected
    k_max : the pairing cutoff [MeV]
    quadrature : an explicit (k, w) rule, if the caller is holding one; by
        default `pair_nodes` builds it from the CURRENT masses and potentials,
        which move as an outer solve converges
    backend : 'reference' (default) or 'fast'. The two diagonalise the same
        seven blocks, by LAPACK batched over the quadrature or by compiled
        cyclic Jacobi node by node, and agree to round-off; the choice belongs
        to the caller that already declared one (CLAUDE.md section 9). Without
        numba, 'fast' runs the reference path -- the same numbers, not a
        different answer.

    Both the particle branches and the ANTIPARTICLE branches are summed; they
    are two halves of the one spectrum here, since the Dirac basis carries
    both. The antiparticle piece is not a small correction and it grows with
    the cutoff: 8.8% of the particle piece at Lambda = 600 MeV, 17.1% at
    Lambda = 1000 MeV.
    """
    M_star = np.asarray(M_star, dtype=float)
    mu_star = np.asarray(mu_star, dtype=float)
    Delta = np.asarray(Delta, dtype=float)

    if not any(active_gaps(Delta)):
        zero_n = np.zeros(N_MODES)
        return PairBlock(delta_omega=0.0, delta_n=zero_n,
                         delta_rho_s=np.zeros(3), delta_s=0.0,
                         gap_kernel=np.zeros(3), min_energy=0.0, gapless=False)

    if quadrature is None:
        quadrature = pair_nodes(M_star, mu_star, T, k_max, nodes_per_panel,
                                Delta=Delta)
    k, w = quadrature
    weight = w * k ** 2

    blocks, covered, tables = _BY_PATTERN[active_gaps(Delta)]
    if backend == "fast" and _NUMBA_OK:
        omega, d_mu, d_M, d_Delta, entropy, min_energy = _pair_pass(
            np.ascontiguousarray(k, dtype=float),
            np.ascontiguousarray(w, dtype=float),
            np.ascontiguousarray(M_star, dtype=float),
            np.ascontiguousarray(mu_star, dtype=float),
            np.ascontiguousarray(Delta, dtype=float), float(T), *tables)
    elif backend in ("reference", "fast"):
        omega, d_mu, d_M, d_Delta, entropy, min_energy = _pair_pass_reference(
            k, weight, M_star, mu_star, Delta, T, blocks)
    else:
        raise ValueError(f"unknown backend {backend!r}; eos.general.pairing "
                         f"has 'reference' and 'fast'")

    M_mode = M_star[FLAVOUR_OF_MODE]
    omega_0, entropy_0, d_mu_0, d_M_0 = _unpaired_reference(
        k, weight, M_mode, mu_star, T, covered)

    inv = 1.0 / (2.0 * np.pi ** 2)
    scale = float(np.max(np.abs(Delta)))
    gapless = bool(min_energy < GAPLESS_FRACTION * scale)
    if gapless:
        # A gap the solver has driven to its own round-off -- 1e-9 MeV beside
        # a 220 MeV one, which is what a CFL-layout solve converging on the
        # 2SC root leaves in Delta_1 and Delta_2 -- still sits above
        # GAP_FLOOR, so its block is built, and that block's branches cross
        # zero at the Fermi surface of a mode that is, physically, unpaired.
        # Numerically harmless (the crossing IS a breakpoint already), but
        # it would report a fully gapped 2SC state as gapless. So the flag
        # is judged over the blocks of the gaps that are real by the
        # `realised_pattern` standard, and only when it would otherwise fire.
        real = tuple(bool(d) for d in np.abs(Delta) > REALISED_TOL * scale)
        if real != active_gaps(Delta) and any(real):
            energy = np.inf
            for block in _BY_PATTERN[real][0]:
                lam = np.linalg.eigvalsh(spectrum_matrix(block, M_star, mu_star,
                                                          Delta, k))
                energy = min(energy, float(np.min(np.abs(lam))))
            gapless = bool(energy < GAPLESS_FRACTION * scale)
    return PairBlock(delta_omega=(omega - omega_0) * inv,
                     delta_n=(d_mu - d_mu_0) * inv,
                     # rho_s = +dOmega/dM, and the sign is in here
                     delta_rho_s=-(d_M - d_M_0) * inv,
                     delta_s=(entropy - entropy_0) * inv,
                     gap_kernel=d_Delta * inv,
                     min_energy=float(min_energy),
                     gapless=gapless)


@dataclass(frozen=True)
class PairHessian:
    """The derivatives of `PairBlock`'s three solver-facing entries.

    Each is a matrix over the 15 parameters the spectrum is linear in, in the
    order (mu*_0..8, M_u, M_d, M_s, Delta_1, Delta_2, Delta_3):

    d_delta_n       (9, 15)   d(delta_n_j)/d(parameter)      [MeV^2]
    d_delta_rho_s   (3, 15)   d(delta_rho_s,f)/d(parameter)  [MeV^2]
    d_gap_kernel    (3, 15)   d(kernel_eta)/d(parameter)     [MeV^2]

    Every entry is a second derivative of the pairing correction to Omega, so
    the three share one symmetric Hessian and differ only in sign and which
    rows they read; a model's analytic Jacobian chains them to its own
    unknowns. Zero, like the block, when no gap is on.
    """
    d_delta_n: np.ndarray
    d_delta_rho_s: np.ndarray
    d_gap_kernel: np.ndarray


def _sech2(z):
    """sech^2(z) without overflow: (2 e^-|z| / (1 + e^-2|z|))^2."""
    e = np.exp(-np.abs(z))
    return (2.0 * e / (1.0 + e * e)) ** 2


def _unpaired_reference_hessian(k, weight, M_mode, mu_star, T, covered):
    """The Hessian of `_unpaired_reference`'s omega, with the sign of G.

    G_0 = sum_nodes w k^2 sum_{j covered} sum_r Phi(xi_jr), Phi(x) = phi(|x|),
    xi = E_j - r mu*_j, whose derivatives are closed form: d xi/d mu = -r,
    d xi/d M = M/E, d^2 xi/dM^2 = k^2/E^3. Phi'' = sech^2(x/2T)/2T is the
    thermal smearing of the Fermi surface; at T = 0 it is 2 delta(x), and the
    delta integrates to 2 k_F E_F at each occupied Fermi momentum, which is
    the term the block's own crossings get in `pair_hessian`.
    """
    H0 = np.zeros((15, 15))
    for j in covered:
        M = M_mode[j]
        mu = mu_star[j]
        f = FLAVOUR_OF_MODE[j]
        E = np.sqrt(k ** 2 + M ** 2)
        for r in (+1.0, -1.0):
            xi = E - r * mu
            if T > 0.0:
                Phi2 = _sech2(0.5 * xi / T) / (2.0 * T)
                Phi1 = np.tanh(0.5 * xi / T)
            else:
                Phi2 = np.zeros_like(xi)
                Phi1 = np.sign(xi)
            H0[j, j] += float(np.sum(weight * Phi2))
            H0[j, 9 + f] += float(np.sum(weight * Phi2 * (-r) * (M / E)))
            H0[9 + f, 9 + f] += float(np.sum(weight * (Phi2 * (M / E) ** 2
                                                       + Phi1 * k ** 2 / E ** 3)))
            if T <= 0.0 and r * mu > abs(M):
                kF = np.sqrt(mu ** 2 - M ** 2)
                EF = abs(mu)
                H0[j, j] += 2.0 * kF * EF
                H0[j, 9 + f] += -2.0 * r * kF * M
                H0[9 + f, 9 + f] += 2.0 * kF * M ** 2 / EF
    for j in covered:
        f = FLAVOUR_OF_MODE[j]
        H0[9 + f, j] = H0[j, 9 + f]
    return H0


def _crossing_terms(M_star, mu_star, Delta, blocks, crossings):
    """The T = 0 Fermi-surface terms of the paired spectrum, as a Hessian.

    F'(lam) = sign(lam)/2 steps by one where a branch crosses zero, so F''
    carries delta(lam_b(k)) there and the k-integral collapses to the
    crossing:

        k_c^2 (dlam/dp)(dlam/dq) / |dlam/dk|   at each branch with lam(k_c) = 0

    with the derivatives by Hellmann-Feynman at k_c. The momentum derivative
    is the same expectation value with H_k, which has a 1 wherever the
    spectrum matrix has k. A branch that touches zero without crossing has no
    step and no term; its slope vanishes and it is skipped.
    """
    H = np.zeros((15, 15))
    tol = 1.0e-6 * max(1.0, float(np.max(np.abs(Delta))))
    # `gapless_momenta` reports a crossing once per block that holds it, and
    # a branch and its +- partner sit in different blocks: every momentum
    # comes back twice. The loop below visits every block at each momentum,
    # so the list is deduplicated first or the terms double.
    crossings = np.unique(np.round(np.asarray(crossings, dtype=float), 6))
    for k_c in crossings:
        for rows, momentum, gaps in blocks:
            block = (rows, momentum, gaps)
            A = spectrum_matrix(block, M_star, mu_star, Delta, np.array([k_c]))[0]
            lam, V = np.linalg.eigh(A)
            for b in np.nonzero(np.abs(lam) < tol)[0]:
                v = V[:, b]
                g = np.zeros(15)
                for i, (mode, s_mu, s_M) in enumerate(rows):
                    g[mode] += s_mu * v[i] ** 2
                    g[9 + FLAVOUR_OF_MODE[mode]] += s_M * v[i] ** 2
                for i, j, sign, eta in gaps:
                    g[12 + eta - 1] += 2.0 * sign * v[i] * v[j]
                slope = sum(2.0 * v[i] * v[j] for i, j in momentum)
                if abs(slope) < 1.0e-12:
                    continue
                H += k_c ** 2 * np.outer(g, g) / abs(slope)
    return H


def pair_hessian(M_star, mu_star, Delta, T, k_max,
                 nodes_per_panel=NODES_PER_PANEL, quadrature=None,
                 backend="fast", crossings=None, with_mu=True):
    """The derivatives of the pairing correction, for an analytic Jacobian.

    The second derivatives of `pair_block`'s delta_omega with respect to the
    15 parameters the spectrum is linear in, read off as the derivatives of
    delta_n, delta_rho_s and the gap kernel (`PairHessian`). Same quadrature
    rule as the block -- pass the same `quadrature` and the Hessian is the
    derivative of the integral the block approximates, to that rule's
    accuracy -- and the same correction form: the unpaired reference is
    differentiated in closed form and subtracted, so every entry vanishes
    identically at Delta = 0.

    Three pieces. The bulk is `_pair_hessian_pass`, second-order perturbation
    theory over the quadrature. At T = 0 the occupation is a step, and its
    derivative lives on the Fermi surfaces: on the unpaired ones in closed
    form inside `_unpaired_reference_hessian`, and on the paired spectrum's
    own zero crossings -- the gapless momenta `pair_nodes` already breaks the
    quadrature at -- through `_crossing_terms`. A gapped state at T = 0 has no
    crossing and the paired half is bulk only.

    `crossings` are the zero-crossing momenta of `gapless_breakpoints`, if
    the caller already holds them (it built `quadrature` from them); None
    finds them here. `with_mu` False returns zero in every potential row and
    column and does not compute them, for a block evaluated at mu* = 0 whose
    potential derivatives the caller will discard. Compiled only: `backend` accepts 'fast', and asks for
    numba, because the Hessian is a second implementation of the same
    equations (CLAUDE.md section 9) whose reference is the finite difference
    of the reference residual, checked in the models' `verify/` suites.
    """
    M_star = np.asarray(M_star, dtype=float)
    mu_star = np.asarray(mu_star, dtype=float)
    Delta = np.asarray(Delta, dtype=float)
    if not any(active_gaps(Delta)):
        return PairHessian(d_delta_n=np.zeros((N_MODES, 15)),
                           d_delta_rho_s=np.zeros((3, 15)),
                           d_gap_kernel=np.zeros((3, 15)))
    if backend != "fast":
        raise ValueError(f"pair_hessian has backend 'fast' only; got "
                         f"{backend!r}")
    if not _NUMBA_OK:
        raise NotImplementedError("pair_hessian needs numba; without it the "
                                  "solver differences its residual instead")

    if quadrature is None:
        quadrature = pair_nodes(M_star, mu_star, T, k_max, nodes_per_panel,
                                Delta=Delta)
    k, w = quadrature
    weight = w * k ** 2
    blocks, covered, tables = _BY_PATTERN[active_gaps(Delta)]

    H = _pair_hessian_pass(
        np.ascontiguousarray(k, dtype=float),
        np.ascontiguousarray(w, dtype=float),
        M_star, mu_star, Delta, float(T), bool(with_mu), *tables)
    H = H + H.T - np.diag(np.diag(H))
    if T <= 0.0:
        if crossings is None:
            crossings = gapless_breakpoints(M_star, mu_star, Delta, k_max)
        crossings = np.asarray(crossings, dtype=float)
        if crossings.size:
            H += _crossing_terms(M_star, mu_star, Delta, blocks, crossings)

    M_mode = M_star[FLAVOUR_OF_MODE]
    H0 = _unpaired_reference_hessian(k, weight, M_mode, mu_star, T, covered)

    inv = 1.0 / (2.0 * np.pi ** 2)
    correction = H - H0
    if not with_mu:
        correction[0:9, :] = 0.0
        correction[:, 0:9] = 0.0
        H[:, 0:9] = 0.0
    return PairHessian(d_delta_n=inv * correction[0:9],
                       # rho_s = +dOmega/dM = -dG/dM, as in `pair_block`
                       d_delta_rho_s=-inv * correction[9:12],
                       d_gap_kernel=inv * H[12:15])


def delta_omega_pair(M_star, mu_star, Delta, T, k_max, **kwargs):
    """The pairing potential alone [MeV^4] (see `pair_block`).

    Identically zero at Delta = 0 -- exactly 0.0, not small -- which is what
    makes the unpaired phase a clean limit of the same code. In the clean
    weak-coupling limit it obeys the BCS logarithm,

        -delta_omega / [mu^2 Delta^2 (ln(2 Lambda / Delta) - 1/2)] -> 2/pi^2

    approached from below as Delta falls: 1.9955, 1.9948, 1.9941, 1.9933
    times 1/pi^2 at Delta = 2, 5, 10, 20 MeV.
    """
    return pair_block(M_star, mu_star, Delta, T, k_max, **kwargs).delta_omega


def gap_residuals(Delta, G_D, block):
    """The three gap equations, as residuals that must vanish [MeV^3].

        R_eta = Delta_eta / (2 G_D) - kernel_eta

    with `kernel_eta` the Hellmann-Feynman integral `pair_block` returns:

        kernel_eta = (1/2 pi^2) sum_(r=+-) int dk k^2
                     sum_a <V_a| [[0, B_eta], [B_eta, 0]] |V_a> tanh(E_a / 2T)

    NEVER the Delta/|E| form obtained by differentiating |E| as though every
    branch were positive. Against finite differences of delta_omega at
    mu_u = 400, mu_d = 500 MeV that form is wrong by a factor 12.0 at
    Delta = 40 MeV, 1.7 at 60 and 1.3 at 80, and it makes the gap GROW with
    the mismatch -- the opposite of the physics. The sign structure is what
    the gapless window is made of.
    """
    return np.asarray(Delta, dtype=float) / (2.0 * G_D) - block.gap_kernel


def gap_roots(residual, hi, n_scan=60, xtol=1.0e-10):
    """Every root of a one-dimensional gap equation on (0, hi], by scanning.

    With a mismatch between the paired Fermi surfaces R(Delta) has THREE
    roots: Delta = 0, a barrier maximum, and the physical BCS root. A fixed
    bracket handed to `brentq` returns whichever the bracket happens to
    contain, or fails, and neither failure is loud. So scan, then bracket each
    sign change; the caller compares the candidates by Omega.

    Delta = 0 is always a root and is NOT returned: it is the unpaired
    pattern, which is enumerated on its own.
    """
    from scipy.optimize import brentq

    grid = np.linspace(hi / n_scan, hi, n_scan)
    values = np.array([residual(d) for d in grid])
    roots = []
    for i in range(len(grid) - 1):
        if values[i] == 0.0:
            roots.append(float(grid[i]))
        elif values[i] * values[i + 1] < 0.0:
            roots.append(float(brentq(residual, grid[i], grid[i + 1],
                                      xtol=xtol)))
    return roots


# =============================================================================
# THE RG-CONSISTENT REGULARIZATION OF THE PAIRING SECTOR
# =============================================================================
# Taking the medium integral to Lambda_UV >> Lambda is what removes the cutoff
# artifacts of a cut four-fermion model (Gholami, Hofmann and Buballa, Phys.
# Rev. D 111, 014021 (2025), arXiv:2408.06704), but the medium part of a PAIRED
# phase does not converge there: it carries a logarithmic divergence
#
#     Omega_med  ~  -(1/pi^2) sum_pairs mubar_ij^2 Delta_eta^2 ln Lambda_UV
#
# which exists only when mu != 0 AND Delta != 0 and does not scale with the
# quark masses. The counterterm that cancels it depends on the gaps, the
# effective potentials of the six Cooper pairs and the two cutoffs and on
# nothing else, so its shape, the pairs it is summed over and the quadrature
# rules of the split live here, beside the pairing block they regularize; the
# model that uses them (`eos.njl.thermodynamics.counterterm`,
# `eos.njl.thermodynamics.rg_pair_block`) supplies Lambda and Lambda_UV.
#
# The counterterm is the MASSLESS scheme (Gholami et al., Eq. C7), which sets
# the quark masses to zero in the renormalization factors and is therefore the
# one with a closed form. It is the scheme the RG-consistent papers use:
# Gholami et al., arXiv:2411.04064 section II, states it in so many words, and
# Kunkel et al., arXiv:2607.11537, inherit it. The massive scheme is rejected
# by its own authors (it inverts the gap ordering to Delta_3 < Delta_1 =
# Delta_2 and so predicts the wrong melting pattern). The authors' own code --
# the MUSES NJL module, Zenodo 10.5281/zenodo.18249033 -- exposes four
# spellings under `RG_scheme`, and the closed form below is the one it calls
# 'analytic'. Its shipped default is 'minimal', which keeps only the leading
# logarithm g -> ln(Lambda_UV/Lambda); that agrees with the form below to 0.01%
# at Delta = 10 MeV but is 5% off at Delta = 250 MeV, and at eta_D = 1.45 it
# moves the 2SC window away entirely.

#: The six Cooper pairs, as (eta, mode_i, mode_j) in the flavour-major mode
#: index j = 3 i_f + i_a. Delta_1 pairs d with s, Delta_2 pairs u with s and
#: Delta_3 pairs u with d; each gap has TWO pairs, the two ways of choosing the
#: colours epsilon leaves. This is Table I of Ruester et al., PRD 72, 034004
#: (2005), and it is the same partition `_spectrum_blocks` block-diagonalises
#: the spectrum by -- (u_r, d_g, s_b) supply one member each to three pairs,
#: (u_g, d_r), (u_b, s_r) and (d_b, s_g) are the other three.
COOPER_PAIRS = ((0, 4, 8), (0, 5, 7),      # Delta_1: (d_g, s_b), (d_b, s_g)
                (1, 0, 8), (1, 2, 6),      # Delta_2: (u_r, s_b), (u_b, s_r)
                (2, 0, 4), (2, 1, 3))      # Delta_3: (u_r, d_g), (u_g, d_r)

#: Geometric refinement of the pairing panels above the Fermi momenta, used
#: only when the medium cutoff is a decade clear of them. Halving is enough:
#: it already reaches round-off, and a finer ratio only buys nodes. Without it
#: the default panel layout leaves the whole tail up to Lambda_UV in ONE panel
#: and mis-integrates its 1/p decay by 4e-7 relative.
RG_PANEL_RATIO = 2.0

#: Gauss-Legendre nodes per panel on the two VACUUM passes of the RG split,
#: half the in-medium rule. A vacuum pass is taken at mu* = 0 and T = 0
#: whatever the state's temperature, so it has no Fermi surface and no thermal
#: collar, and its rule cannot depend on T the way the in-medium pass's does.
#: Measured on `eos.njl` against 64 nodes on the same panels, at converged CFL
#: and 2SC states over n_B = 0.55-1.50 fm^-3: 12 nodes leave delta_rho_s at
#: 2.4e-11 in the worst case (2SC at 1.30 fm^-3, where M_u = 10.7 MeV sits
#: inside the lowest geometric panel, [0, Lambda_UV/2^7]) and at round-off
#: elsewhere. Against 24 nodes, on 200-point tables at T = 0 and at points at
#: T = 20 and 30 MeV, both backends, every realised state is the same, P moves
#: by at most 4e-9 and the masses by at most 3e-10 relative (M_u in dense 2SC,
#: the same panel). 8 nodes do not hold: they leave M_u at 2e-8 there. The
#: residual and its analytic Jacobian must take the vacuum passes on the SAME
#: rule, which is why both read this one constant.
VACUUM_NODES_PER_PANEL = 12


def counterterm_shape(Delta, Lambda, Lambda_UV):
    """g(Delta), the dimensionless shape of the massless counterterm.

        g = Lambda / sqrt(Lambda^2 + Delta^2)
          - Lambda_UV / sqrt(Lambda_UV^2 + Delta^2)
          + ln[ (Lambda_UV + sqrt(Lambda_UV^2 + Delta^2))
              / (Lambda    + sqrt(Lambda^2    + Delta^2)) ]

    Two limits carry the whole design. `g -> ln(Lambda_UV/Lambda)` for large
    Lambda_UV, which is the logarithm the medium divergence needs cancelled;
    and **g = 0 identically at Lambda_UV = Lambda**, so lambda = 1 recovers
    conventional sharp-cutoff regularization with no counterterm and no branch
    to select it.
    """
    hi = math.hypot(Lambda_UV, Delta)
    lo = math.hypot(Lambda, Delta)
    return Lambda / lo - Lambda_UV / hi + math.log((Lambda_UV + hi)
                                                   / (Lambda + lo))


def counterterm_shape_derivative(Delta, Lambda, Lambda_UV):
    """d/dDelta [ Delta^2 g(Delta) ] [MeV], for the gap equation.

        3 Delta (Lambda/A - Lambda_UV/B) + 2 Delta ln[(Lambda_UV + B)/(Lambda + A)]
          + Delta^3 (Lambda_UV/B^3 - Lambda/A^3)

    with A = sqrt(Lambda^2 + Delta^2), B = sqrt(Lambda_UV^2 + Delta^2).
    Written out rather than differenced because the gap equation is solved by
    Newton and a noisy row costs more than the algebra does.
    """
    hi = math.hypot(Lambda_UV, Delta)
    lo = math.hypot(Lambda, Delta)
    return (3.0 * Delta * (Lambda / lo - Lambda_UV / hi)
            + 2.0 * Delta * math.log((Lambda_UV + hi) / (Lambda + lo))
            + Delta ** 3 * (Lambda_UV / hi ** 3 - Lambda / lo ** 3))


def counterterm_shape_second_derivative(Delta, Lambda, Lambda_UV):
    """d^2/dDelta^2 [ Delta^2 g(Delta) ], for an analytic Jacobian.

    `counterterm_shape_derivative` differentiated once more, term by term,
    with d(Lambda/A)/dDelta = -Lambda Delta/A^3 and
    d ln(Lambda + A)/dDelta = Delta/(A (Lambda + A)).
    """
    hi = math.hypot(Lambda_UV, Delta)
    lo = math.hypot(Lambda, Delta)
    D = Delta
    return (3.0 * (Lambda / lo - Lambda_UV / hi)
            + 3.0 * D * (-Lambda * D / lo ** 3 + Lambda_UV * D / hi ** 3)
            + 2.0 * math.log((Lambda_UV + hi) / (Lambda + lo))
            + 2.0 * D * (D / (hi * (Lambda_UV + hi)) - D / (lo * (Lambda + lo)))
            + 3.0 * D ** 2 * (Lambda_UV / hi ** 3 - Lambda / lo ** 3)
            + D ** 3 * (-3.0 * Lambda_UV * D / hi ** 5 + 3.0 * Lambda * D / lo ** 5))


# =============================================================================
# THE PAIRING PATTERNS
# =============================================================================
# Which of the three gaps a pattern makes free, and where a solve of it starts.
# A pattern is a DECLARATION, like a mode: it does not add code, it says which
# unknowns exist. The gap equation has three roots at any mismatch -- zero, a
# barrier maximum and the physical BCS root -- so which root a solve lands on
# is decided by the seed, and the seeds below are what make an enumeration an
# enumeration rather than one solve repeated.
#
# The mask says which Delta_eta are unknowns; the seed is in units of the gap
# scale the caller supplies. Recall that Delta_1 pairs d with s, Delta_2 pairs
# u with s and Delta_3 pairs u with d, so 2SC -- the pattern that survives a
# large strange-quark mass -- is the one with Delta_3 alone.
#
# 'free' carries the same freedom as CFL and differs only in seeding: started
# asymmetrically it can converge on uSC, dSC or an unequal-gap state that none
# of the named seeds would have found. That is the point of enumerating seeds
# rather than patterns.
#
# It is NOT enumerated by default, and the reason is what it is for rather
# than what it costs. The asymmetric states it aims at are, with two
# exceptions, states 'uSC' and 'dSC' name and seed directly; and those two are
# in _REALISED, so a converged candidate can seed the next density, which
# 'free' can never do -- realised_pattern cannot return 'free', so a solver's
# `pattern_realised == pattern` seed filter can never pass for it and it hunts
# from cold forever. Measured cold on eos.njl at 12 points over T = 0/30/50
# and n_B = 0.8-2.0 fm^-3: in 11 of them every asymmetric state 'free' reached
# was reached by 'uSC' or 'dSC' as well, more cheaply and converging where
# 'free' did not; in the twelfth it found a uSC state neither did, losing by
# 95.7 MeV/fm^3 in f. It is also the less reliable probe -- at T = 30,
# n_B = 1.2 fm^-3 it collapsed to 2SC while both named seeds held their own
# asymmetric layouts.
#
# So it stays REQUESTABLE and nothing raises: it is the only seed aiming at
# unequal-gap CFL states. Every one of the eight gap masks now has a name and a
# seed of its own, so a caller who wants the asymmetric sector asks for it by
# the name of the state -- `ALL_PATTERNS` is all of them. Whether any of them
# should join the default is open: no asymmetric state won anywhere in the
# box measured above, but the RG-consistent melting of CFL into dSC (Gholami,
# Hofmann & Buballa, PRD 111, 014021 (2025)) lies outside it, and the d-s
# state below wins outright at large negative mu_C.
#
# The three masks with Delta_3 = 0 are the s-pairing states, and at fixed
# potentials they are not exotic: a negative charge potential fills the d and
# s Fermi seas and empties the u one, so the d-s condensate is the one that
# survives it.
#
#   2SC_ds  (Delta_1 only)  d-s pairing: Buballa's 2SC rotated into the d-s
#           flavour pair. At `rg_njl1`, T = 10 MeV, mu_C = -240 MeV it beats
#           2SC and CFL at every mu_B from 1200 to 1800 MeV; the MUSES NJL
#           module (Zenodo 10.5281/zenodo.18249033) calls it `twoSC_ds`.
#   2SC_us  (Delta_2 only)  u-s pairing, its mirror at positive mu_C.
#   sSC     (Delta_1 and Delta_2, no Delta_3)  both s-pairing channels without
#           the u-d one: the "sSC" phase of Neumann, Buballa and Oertel
#           [arXiv:hep-ph/0210078].
#
# The table is here rather than in either model because both of them pair, and
# which gaps a named pattern makes free is a property of the gap matrix above,
# not of the Lagrangian that supplies G_D (CLAUDE.md section 7).

PATTERNS = {
    "unpaired": ((False, False, False), (0.0, 0.0, 0.0)),
    "2SC":      ((False, False, True),  (0.0, 0.0, 1.0)),
    "uSC":      ((False, True, True),   (0.0, 0.6, 1.0)),
    "dSC":      ((True, False, True),   (0.6, 0.0, 1.0)),
    "2SC_ds":   ((True, False, False),  (1.0, 0.0, 0.0)),
    "2SC_us":   ((False, True, False),  (0.0, 1.0, 0.0)),
    "sSC":      ((True, True, False),   (1.0, 0.6, 0.0)),
    "CFL":      ((True, True, True),    (1.0, 1.0, 1.0)),
    "free":     ((True, True, True),    (0.3, 0.6, 1.0)),
}

#: Every named STATE, one per gap mask, in the order the gaps open: the
#: patterns a fixed-potential caller may ask for. 'free' is not among them --
#: it names a seed, not a state, and `realised_pattern` never returns it.
ALL_PATTERNS = ("unpaired", "2SC", "uSC", "dSC", "2SC_ds", "2SC_us", "sSC",
                "CFL")

#: The patterns a model enumerates by default, in the order they are tried.
#: Omega decides between them; the order only decides which of two exactly
#: degenerate answers is reported. The asymmetric and s-pairing states and
#: 'free' are requestable and not enumerated: see the comment above for why
#: they are asked for by name rather than carried by every solve.
DEFAULT_PATTERNS = ("unpaired", "2SC", "CFL")


def pattern_mask(pattern):
    """Which of (Delta_1, Delta_2, Delta_3) this pattern makes unknowns."""
    if pattern not in PATTERNS:
        raise ValueError(f"unknown pairing pattern {pattern!r}; the patterns "
                         f"declared here are {sorted(PATTERNS)}")
    return PATTERNS[pattern][0]


def pattern_seed(pattern, scale):
    """The starting gaps of this pattern [MeV], at a gap scale of `scale`."""
    if pattern not in PATTERNS:
        raise ValueError(f"unknown pairing pattern {pattern!r}; the patterns "
                         f"declared here are {sorted(PATTERNS)}")
    return tuple(scale * s for s in PATTERNS[pattern][1])


#: Which pattern a SOLVED set of gaps actually realises, by the mask of the
#: gaps that came out nonzero. Every one of the eight masks is named, and each
#: name is a key of `PATTERNS`, so a realised state can always be requested
#: back. (The two single s-pairing masks were reported as 'dsSC' and 'usSC'
#: before they were requestable; they are '2SC_ds' and '2SC_us' now.)
_REALISED = {
    (False, False, False): "unpaired",
    (False, False, True): "2SC",
    (False, True, False): "2SC_us",
    (True, False, False): "2SC_ds",
    (False, True, True): "uSC",
    (True, False, True): "dSC",
    (True, True, False): "sSC",
    (True, True, True): "CFL",
}

#: A gap smaller than this fraction of the largest one is zero. Solved gaps a
#: pattern leaves free come back as exactly +-0.0 when the state does not
#: condense them, so this only has to separate that from a real gap.
REALISED_TOL = 1.0e-6


def realised_pattern(Delta, rel_tol=REALISED_TOL, abs_floor=1.0e-6):
    """The pattern a solved gap vector IS, which is not what was requested.

    A pattern is a DECLARATION of which gaps are free (`pattern_mask`), and a
    free gap is free to come out zero: Delta_1 = Delta_2 = 0 is a perfectly
    good root of the CFL layout, and it is the 2SC state. So a solve requested
    in one pattern can converge on another, and the requested name is then a
    statement about the unknown vector rather than about the phase.

    That is not hypothetical and it is not rare. A warm-started sweep asked for
    'CFL' from below the CFL onset converges on 2SC at its first density and
    carries that root up the whole sweep; every point comes back labelled 'CFL'
    with Delta = (0, 0, ~260). Nothing downstream could see it, because the
    only pattern a point carried was the one that had been asked for.

    Returns one of the eight names of `_REALISED` (`ALL_PATTERNS`), every one
    of them a key of `PATTERNS` that can be requested back.

    The comparison is relative to the largest gap, so it is scale-free; a
    vector whose largest gap is below `abs_floor` [MeV] is unpaired.
    """
    Delta = np.abs(np.asarray(Delta, dtype=float))
    scale = float(Delta.max()) if Delta.size else 0.0
    if scale <= abs_floor:
        return "unpaired"
    mask = tuple(bool(d > rel_tol * scale) for d in Delta)
    return _REALISED[mask]
