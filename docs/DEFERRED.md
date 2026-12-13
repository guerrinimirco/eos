# DEFERRED — known gaps, per model

The tracked ledger CLAUDE.md refers to: modes a model does not support, physics
not yet wired, and behaviour that is understood but not yet fixed. A gap
recorded here is a decision; a gap not recorded here is a bug.

Each entry says what the gap is, how it shows up, and what closing it would
take. Entries are removed when closed, not marked "done".

---

## Cross-cutting

### A potential is only pinned as tightly as its conjugate density responds

**Models:** sfho and vmit (observed), and any model exposing `fixed_YC_YS` or
a charge-neutral mode at Y_C = 0.

Two cases, one cause. A chemical potential is fixed by the residual only
through the density it conjugates, so where that density is zero the solver
has little or nothing to go on.

In `fixed_YC_YS` with Y_S = 0 — symmetric nuclear matter, the heavy-ion slice —
no strange species is thermally populated at the densities and temperatures
tested (Lambda ~ 1e-16 fm^-3, Xi ~ 1e-32 fm^-3, n_S = 0 exactly). The
strangeness constraint n_S = n_B Y_S is then satisfied for a whole range of
mu_S: the residual has no gradient in that direction and the Jacobian is
singular there. The solver converges — every other quantity is determined and
reproducible to the last digit — but reports whichever mu_S its path happened
to reach. Recompiling the Numba integral kernels moves it by ~10 MeV.

Seen at n_B = 0.16, 0.32, 0.64 fm^-3, T = 10 MeV, SFHo-Y (Fortin) with the
full baryon octet. `eps`, `P`, `mu_B` and every density are unaffected.

**mu_e where no electrons are present** — a charge-neutral phase at Y_C = 0.
Here mu_e = 0 IS the answer, so it is determined rather than free, but only
weakly: dn_e/dmu_e is of order T^2/(hbar c)^3, about 4e-6 fm^-3 MeV^-1 at
T = 10 MeV, so a residual gate at 1e-10 on the density leaves mu_e loose at
the 1e-5 MeV level. Its landing point is round-off. Seen in vmit, dd2, sfho,
zl and alphabag, in every `fixed_YC` slice at Y_C = 0.

Closing either means deciding what the API should say when a conserved charge
is carried by no populated species. Options: report the potential as undefined
(NaN) with a status flag; pin it by convention (mu = 0) and document that; or
have the mode raise. Until then `test/baseline` does not freeze mu_S where n_S
is zero, or mu_e where n_e is zero, because there is nothing there to freeze.

### The pure-Python integral fallback is not a bit-exact reference

`general/fermi_integrals.py` and `general/bose_integrals.py` define their
kernels under `@njit(fastmath=True, cache=True)`, with a pure-Python fallback
used when Numba is absent (or `NUMBA_DISABLE_JIT=1`). The two paths agree to
about 1e-7 relative, not to machine precision, because `fastmath` lets the
compiler reassociate floating-point operations.

That is expected rather than wrong, but it means the fallback is not the
"reference flavour" in the sense of CLAUDE.md §9 — it is a second
implementation with its own error, and no parity test currently pins the two
together. Worth deciding during the `general/` refactor whether to add a
parity check at a documented tolerance, or to drop `fastmath` on the kernels
where the speed gain does not justify it.

### ASY-EOS band columns are headed "low"/"up" but are stiff/soft edges

`plot/data/samples/ASYEOS_2016_Esym.txt` and the CSV derived from it carry the
header `rho_fm3 Esym_low_MeV Esym_up_MeV`, but the two curves cross at
saturation: below n_0 the "low" column is the larger of the two, above it the
smaller. That is the physics — the constraint bounds the SLOPE of E_sym, so
the band is pinned where E_sym is already known and fans out either side — but
the column names invite exactly the wrong fix, which is to sort them.

Drawing is unaffected (`fill_between` fills between two curves in any order)
and both the crossing and the pivot are pinned by tests. What is left is to
rename the columns to something like `Esym_stiff` / `Esym_soft` in SOURCES.md
and the converter, so the file stops implying an ordering it does not have.

### astro/gmode is expensive, not hung

Worth recording because it was misdiagnosed once in this repository's own
notes. `test/gmode` does not hang. It is slow, and the cost is the
crust-attached background. Measured:

    no crust data, -m "not slow"      69 s      29 passed, 5 skipped
    crust configured, -m "not slow"   17.5 min  34 passed
    one `slow` test on its own        3.6 min

`pyproject.toml` already declares the convention --
`markers = ["slow: long-running (excluded with -m 'not slow')"]` -- so a gate
should use it. A run that looks stuck after a dozen dots is a `slow` test
doing a complex frequency scan, and a run that looked stuck BEFORE the
astro/tov session was the crust being found through a hardcoded path and the
full background being built.

The five crust-dependent tests now skip when no crust table is configured,
rather than erroring, for the same reason the rotating ones do: a fresh clone
carries no external data and must still produce a green suite.

### The freeze selector of `eos_response` is a fixed menu, not a selection

CLAUDE.md §5 requires the freeze to be selectable case by case. Today each
model takes a single string from a short hard-coded list — dd2
`('equilibrium', 'composition')`, vmit `('equilibrium',)`, mixed
`('equilibrium', 'chi')` — so a combination nobody anticipated cannot be
asked for. The target is a *set* of held quantities, with the named freezes as
presets that expand to one:

    "equilibrium"  frozenset()                    nothing held
    "fast"         {every species Y_i} | {"chi"}  no reaction has time
    "slow"         {"Y_C", "chi"}                 all chemical equilibria but beta
    "conserved"    {"Y_C", "Y_S", "chi"}          strong imposed, both weak frozen

so that `frozen={"Y_C", "Y_S"}` (chi free), `frozen={"chi"}` and
`frozen=set(species)` are all reachable. The names come from Constantinou,
Guerrini et al., arXiv:2506.20418 §IV, whose fast and slow limits are taken at
fixed (y_i, chi) and fixed (Y_e, chi) respectively — the {y_i} there are
PARTICLE fractions, and the conserved-charge description appears only in the
slow limit, where imposing every equilibrium but beta collapses them to Y_C.

A second, orthogonal axis is missing entirely: the thermal condition. Every
`eos_response` in the repository differentiates at fixed T, while the adiabatic
sound speed of the CompOSE manual and of that paper is taken at fixed entropy
per baryon. At T = 0 they agree; at T = 50 MeV they do not.

The NAMING half of that is now closed across the models: every one returns
`cs2_isothermal`, and `did`, `njl`, `ccdm`, `sfho` and `dd2` return
`cs2_adiabatic` beside it, derived through C_P/C_V. What remains is that `zl`,
`vmit` and `alphabag` return no adiabatic speed at all — they carry no C_P to
form it with. Two surfaces also still spell the pair for the composition axis
rather than the thermal one: `mixed.eos_response` returns `cs2_eq`/`cs2_frozen`,
and `astro/gmode` takes `cs2_eq`/`cs2_ad` as argument and background-field
names. Those two share the `sound_speed_eq` / `sound_speed_frozen` vocabulary of
`mixed/responses.py` and are one rename, not two.

That the word itself is contested is the reason the pair is carried on two
axes rather than one. In Zhao & Lattimer (arXiv:2204.03037) Eq. (1) the
"adiabatic sound speed" `c_s` means FROZEN COMPOSITION and the g-mode is the
difference between it and the equilibrium `c_e`; in the CompOSE manual
"adiabatic" means FIXED ENTROPY. The repository serves both, so the
composition is said by the `frozen=` argument and the thermal condition by the
key name, and no model returns a word doing both jobs.

---

### The response functions are three finite-difference stencils, not one derivation

C_V, C_P, Gamma and c_s^2 are all second derivatives of the same free energy
per baryon F(T, n_B, Y_C), and the CompOSE manual (arXiv:2203.03209 §3.6)
derives every one of them from d2F/dT2, d2F/dn_B dT and d2F/dn_B^2. The code
instead takes a separate central difference per quantity at a relative step of
1e-3, which is the least accurate step in the response path. Constantinou,
Guerrini et al. arXiv:2506.20418 Eq. (76)-(77) closes the loop:
(dP/dn_B)_S = (C_P/C_V) (dP/dn_B)_T, so the adiabatic sound speed follows
algebraically from the isothermal one and the heat-capacity ratio — one
stencil instead of two. Worth doing when the freeze selector is built, since
both touch the same code.

### The ideal pion gas leaves its domain just above saturation

`eos/general/thermal_mesons.py` is now the single implementation, with physical
masses and the isospin partners split, and both dd2 and sfho go through it.
What is NOT implemented is what happens when a meson's effective potential
reaches its mass: the species condenses and the ideal-gas expressions stop
describing it. `solve_bose_jel` caps mu at m rather than diverging, so nothing
blows up -- a caller that does not look simply receives a saturated gas where
a condensate belongs.

Every entry point therefore reports `condensation`, the largest |mu*_j| / m_j
over the active species, and BOTH models refuse such a point -- sfho by
setting `converged=False`, dd2 by raising, each matching how that model
already reports a bad state. `eos_point` says which, in both. That is the
agreed interim behaviour, an error rather than a wrong number, until a
condensate is written.

What a condensate needs, when it is written: mu*_j pinned AT m_j as an
equation rather than derived, the condensed density n_cond,j as a new unknown
of the solve, and its contribution added as eps = m_j n_cond,j with P = 0 and
s = 0 -- the p = 0 state carries charge and energy but neither pressure nor
entropy. The thermal part is already right: capping mu at m returns the
critical density of the excited states, which is what it should be.

WHY IT HAPPENS SO EARLY, which is the part worth understanding before anyone
concludes the code is wrong. In beta equilibrium the pion potential is

    mu*_pi- = -(mu*_p - mu*_n) = mu_e + 2 Gamma_rhoN rho0

(the 2 is t3_p - t3_n in dd2's tau_3 = +-1 convention; up to 374e4f9 the code,
and the numbers this section first carried, had 1, i.e. half the rho shift)
and the rho term is NEGATIVE in neutron-rich matter, so it SUPPRESSES
condensation. What drives it is mu_e (DD2, npe(mu) matter, T = 10 MeV):

      n_B     mu_e   2 Gamma_rho rho0   mu*_pi-   /m_pi
     0.10   102.25            -43.44     58.81    0.421
     0.20   136.56            -41.26     95.30    0.683
     0.25   149.94            -35.60    114.34    0.819
     0.30   161.94            -29.56    132.38    0.948
     0.40   182.40            -19.04    163.36    1.171
     0.60   213.56             -6.84    206.72    1.481

mu_e crosses m_pi = 139.57 MeV at about n_B = 0.27 fm^-3, and mu*_pi- at about
0.32. That is the textbook s-wave criterion for pi- condensation,
mu_e >= m_pi*, and it is met not far above saturation in every
beta-equilibrium nucleonic model. The arithmetic here is right.

What is missing is the repulsive s-wave piN interaction, which raises the
in-medium pi- energy and is precisely what suppresses s-wave pion condensation
in realistic matter. An IDEAL pion gas shifted only by the vector mean fields
has no such term, so it condenses spuriously early. The domain where the gas
as implemented is valid is the one it was written for -- heavy-ion and
early-protoneutron-star conditions, high T and low mu_B, where mu_e is small
(Lavagno) -- and NOT cold beta-equilibrium neutron-star matter above about
0.25 fm^-3.

So the refusal is not a nuisance to be worked around: it marks a real boundary
of the model. Two things would move it, and they are different work. An
in-medium pion self-energy (an s-wave optical potential) pushes the threshold
up to where it physically belongs and is what makes the gas usable in
beta-equilibrium matter at all. A condensate handles what happens past
whatever threshold survives. The first is the more valuable.

NEGATIVELY CHARGED BARYONS SUPPRESS IT, and strongly enough to matter. The
condition is driven by mu_e, and Sigma- and Delta- take over the job of
neutralising the protons, so the electrons are no longer needed and mu_e
collapses. DD2/DD2Y, beta equilibrium, T = 10 MeV, mu*_pi- / m_pi:

      n_B    nucleons   +hyperons   +hyperons+Deltas
     0.25       0.819       0.819              0.814
     0.30       0.948       0.946              0.864   <- peak with Deltas
     0.40       1.171       1.056              0.782
     0.60       1.481       0.973              0.583
     1.00       1.837       0.591              0.210

With nucleons alone the gas condenses from n_B ~ 0.33 upward and never
recovers. With hyperons it condenses over a WINDOW, 0.33 to 0.56 (0.01 grid),
and comes back out above it as mu_e turns over. With the Deltas open as well
the ratio peaks at 0.864 and the condition is never met at all. (Before the
factor-2 fix: 0.28, 0.28-0.59 and a peak of 0.975.)

So the sector that makes the ideal gas usable in beta-equilibrium matter is the
one that was physically motivated anyway. Two caveats: it is
parametrization-dependent -- the Delta coupling ratios move it, and with a
repulsive U_Sigma the Sigma- comes too late to help (below) -- and this is
T = 10 MeV, with higher T lowering mu_e further and making it safer.
A caller wanting the thermal gas in cold neutron-star matter should open the
Deltas and check `condensation` rather than assume.

How far it reaches today. In SFHo, over beta equilibrium and fixed
Y_C = 0.05 / 0.5, nucleons and hyperons, |mu*|/m reaches 3.11 (pi+), 3.52 (K+)
and 2.62 (K0) by n_B = 1.2 fm^-3. In DD2 BETA EQUILIBRIUM (npe(mu), gas off,
corrected shift) the pions are past threshold from n_B = 0.33, 0.34 and 0.45
fm^-3 at T = 10, 40 and 80 MeV, and the kaons from 0.53-0.59.

The eta = 0.5 table and the n_B = 0.7 point below were measured before the
factor-2 fix of the rho shift (374e4f9); they have not been re-measured.

A claim that used to stand here -- that there is therefore NO state both inside
the DD2+vMIT coexistence window and outside condensation -- was WRONG, and is
withdrawn. It was measured through a broken seed (below), which refused on the
BETA-EQUILIBRIUM gas rather than on the mixed phase's own; the mixed phase sits
at different potentials and its gas is markedly less critical. Solvable states
inside the window, eta = 0.5:

      T     n_B     chi    |mu*|/m
     60    0.50   0.480      0.914
     60    0.60   0.967      0.756
     70    0.40   0.418      0.755
     70    0.50   0.954      0.627
     80    0.40   0.825      0.491

And ETA decides it, more strongly than temperature does. At eta = 0 (Gibbs)
only GLOBAL neutrality is imposed, the hadronic phase stays positively charged,
mu_C is far less negative than in beta equilibrium, and mu*_pi- = -mu_C +
2 Gamma_rhoN rho0 stays below m_pi. At n_B = 0.7, T = 20 MeV -- deep in the
region the old code refused outright -- eta = 0 gives chi = 0.342 and
|mu*|/m = 0.907, inside the window and inside the model, while eta = 0.5 and
eta = 1.0 at the same point are condensed and are refused. That is the same
mechanism by which Sigma- and Delta- suppress condensation in a pure hadronic
phase, with the quark phase playing the negative-charge carrier.

So the hybrid engine IS usable with a thermal meson gas: at eta = 0 across the
transition, and at any eta above about T = 60 MeV.

Every consumer is now guarded. `PhaseThermo` carries `condensation` -- the
shared record and `eos/mixed`'s own -- both adapters fill it (a quark phase has
no meson gas and reports 0), and `solve_mixed` refuses a condensed phase the
way dd2 does. What that uncovered: `eos/mixed` could not run with the gas AT
ALL. Both `solvers/point.default_guess` and `adapters.hadronic_seed` built
their starting configuration from a full beta-equilibrium dd2 solve carrying
the meson flags, and dd2 raises on a condensed gas -- so every gas-enabled
mixed call died in its seed, and the condensation check downstream never ran.
The gas sources none of the four field equations and adds no unknown to either
vector being seeded, so both seeds now switch it off: a seed must not fail for
a reason that has nothing to do with seeding.

### The pion upgrades for supernova and merger tables: deferred (2026-11-16)

Discussed for the simulation-case tables of the `maxwell-to-gibbs` project
(DD2 N/NY/NYD + RG-NJL, fixed Y_C 0.01-0.6, T up to 100 MeV) and put off by
the user until the low-n_B, high-T part of those tables is discussed. Measured
at 374e4f9 (the half rho shift), with the gas in the solve, the hadrons of
those tables are refused from 1.8 n_sat in beta equilibrium (T <= 30), from
1.1-1.4 n_sat at Y_C = 0.01 and from 2.0 at Y_C = 0.1; Y_C >= 0.3 never.
Their hyperon sector (U_Sigma = +30 MeV) brings the Sigma- in only at 2.67
n_sat, so NY condenses like N; the Delta- (1.86 n_sat, universal couplings)
removes it except in a cold window. The corrected shift moves the thresholds
up by about 0.3 n_sat only. What the two papers the gas follows do:

- Lavagno, PRC 81, 044909 (arXiv:1004.0822): pi, K, eta, eta' (+ vectors) at
  mu*_j = differences of effective baryon potentials, no field sources, no
  condensate; |mu*| <= m "is never achieved" in his range (heavy ions,
  Z/A = 0.4-0.5, T = 60-160 MeV). He notes the Deltas lower |mu_C|.
- Mueller, NPA 618, 349 (nucl-th/9701035): pions only, nu_pi = mu_3 - R; the
  rho field is sourced by nucleon AND pion isospin (so the pressure is
  stationary in rho0, which a gas that sources nothing is not); a condensate
  past threshold (nu_pi pinned at -m_pi, the p = 0 mode carries isospin and no
  pressure); the piN interaction left out on purpose.

The two upgrades, in order of value:

1. The s-wave piN repulsion, the Weinberg-Tomozawa shift
   (n_n - n_p)/(4 f_pi^2) of mu*_pi- (Fore and Reddy, arXiv:1911.02632;
   Fore, Kaiser, Reddy, Warrington, arXiv:2301.07226). It is rho exchange at
   the universal (KSRF) coupling, constant in density, while DD2's
   Gamma_rho is fitted to the symmetry energy and falls: in the tau_3 = +-1
   convention the corrected dd2 shift is 1.54, 0.55, 0.19 times the WT one at
   1, 2, 3 n_sat. With WT in place of the rho shift (no feedback), beta
   equilibrium and Y_C = 0.1 stay below threshold (max mu*/m 0.89-0.91 to
   T = 30; 1.03 at Y_C = 0.1, T = 50), Y_C = 0.01 does not (1.33 cold).
2. A Mueller-type condensate, for what survives 1 (Y_C ~ 0.01 at high n_B).
   What it needs is written in the section above.

The kaons there feel only the omega shift (no scalar or WT attraction). With
SU(3) vector couplings at alpha_V = 1, x_omega_Lambda = 1 and the kaon omega
shift vanishes, so N and NY tables differ in kaons by convention. Where the
gas solves, pions matter only hot and neutron-rich: net pi- per baryon 0.2 %
(T = 30) and ~2.5 % (T = 50) at Y_C = 0.3, up to 8-12 % at Y_C = 0.01-0.1,
T = 50.

Against item 1: Fore and Reddy, PRC 101, 035809 (2020), arXiv:1911.02632,
build the pi-N interaction from measured phase shifts (virial expansion; the
p-wave Delta resonance enhances the pi- population) and find the energy shift
of a zero-momentum pi- in neutron-rich matter at n_sat negligible, so s-wave
condensation at mu_e ~ m_pi, below 2 n_sat. Whether the s-wave repulsion is
large enough to keep the pi- below threshold is therefore not settled. The
supernova and merger studies with pions so far use a free gas (Peres, Oertel
and Novak, arXiv:1210.7435, LS220 + pi: earlier black-hole formation, same
qualitative evolution) or a free gas with a condensate and a chosen effective
mass (Vijayan et al., arXiv:2302.12055).
For the hadron-quark onsets of those tables a free thermal gas moves the
onset up by < 0.03 n_sat at T <= 50 MeV and ~0.08 n_sat at T = 70 MeV
(Y_C = 0.3, 0.5), so the user keeps pions out for now (2026-11-18).

### astro/gmode is DD2-only until the other models implement a composition freeze

RESOLVED as a section 1 breach; what remains is a per-model capability gap.

`eos/astro/gmode` used to import model internals at four sites, one of them
`rates.py:85` at top level, so `import eos.astro.gmode` pulled DD2 in whether
or not the caller wanted a DD2 background. The contract that replaced them is
`eos.general.sound_speeds.EOSTable_for_gmode`: the `(P, eps, n_B)` table plus
`cs2_equilibrium` and `cs2_frozen` on the same rows, living beside
`EOSTable_for_TOV` in the layer both `astro/` and the models may import. A
model produces one; the mode solver consumes one; `test_imports.py` gates it
both as source text and at runtime in a fresh interpreter.

The payload is the two SOUND SPEEDS, not a composition derivative: Zhao and
Lattimer (arXiv:2204.03037) Eq. (1),
`nu_g^2 = g^2 (1/c_e^2 - 1/c_s^2) e^(nu-lambda)`, needs only those two per
point, and `eos_response` already computes both. T = 0 only -- Zhao's operative
clause is "without varying chemical composition", not the zero temperature, so
T = 0 collapses the thermal axis and leaves the composition axis intact.

**What is still deferred.** `frozen='composition'` is implemented in `eos.dd2`
alone; the other models expose only `equilibrium`. So they cannot compute the second sound speed
under any conditioning and cannot fill the contract; one that cannot raises
saying so, which is section 3's own answer to a partly-filled surface. This
makes "gmode is DD2-only" a visible, per-model gap.

Also deferred: the DD2 producer itself. `dd2.eos_response(frozen='composition')`
returns the LEPTONLESS frozen speed, which is the right probe of the nucleonic
sector but the wrong half of a g-mode -- differencing it against the
with-leptons equilibrium speed compares two different fluids, and the lepton
term is a sizeable fraction of the whole buoyancy signal. The with-leptons
producer belongs in `eos.dd2`, reached through section 5's third response axis
(`leptons=`). It currently sits in
`eos/astro/gmode/verify/run_full_check.py` as `dd2_table` / `dd2_frozen_cs2`,
which is where the tests import it from, so there is one copy rather than two.

**The verify/ carve-out, ruled.** Section 1's `verify/` exemption is written
for the model-to-model half of the rule; it extends to an ASTRO suite importing
a model, and not to the reverse. The two directions are not symmetric. A model
importing `astro/` is the cycle the rule exists to prevent and has no carve-out
anywhere. An astro suite importing a model creates no cycle -- `astro/` already
sits above the models -- and the carve-out's own justification, that a suite is
not on the path an inference sampler imports, is a statement about suites and
not about which layer they sit in. `gmode/verify/run_full_check.py` uses it
narrowly: five of its eight checks are model-free and `include_dd2=False` turns
the rest off.

### The composition freeze: what each model owes, and the order it lands in

`RESPONSE_FREEZES` measured across the models and the composite engine,
against the tree rather than restated from an audit:

    dd2                              ('equilibrium', 'composition')
    mixed                            ('equilibrium', 'chi')
    sfho did zl vmit alphabag
      abpr njl ccdm                  ('equilibrium',)

`composition` therefore exists in exactly ONE unit, and `mixed` --
absent from every earlier count -- carries a third spelling that is neither.

**Why this is not one job done nine times.** A composition freeze needs the
model evaluated at PRESCRIBED SPECIES DENSITIES with no equilibrium condition
imposed: section 13's `thermo_from_n`, the direction that INVERTS the Fermi
integrals rather than solving them forward. It cannot be reached by re-tuning
(mu_B, mu_C, mu_S), because three conserved potentials cannot hold eight
species fractions -- so any model with more than nucleons needs the
density-side block outright, and cannot borrow the potential-side one it
already has. Who has that block today:

    zl     thermo_from_n(n_n, n_p, T)          nucleonic, complete
    vmit   thermo_from_n(n_u, n_d, n_s, T)     three flavours, complete
    dd2    solve_composition(n_n, n_p, T)      NUCLEONIC ONLY
    sfho did alphabag abpr njl ccdm mixed      absent

Note what the fourth line says about the one working implementation:
`solve_composition` is a single `brentq` on the sigma gap over n and p, so with
`hyperons=True` or `deltas=True` **dd2 cannot freeze either**. What exists is
the nucleonic freeze, not the freeze.

**What each model's freeze costs, in its own physics.** They are not alike, and
assuming they were is what made this look like one ticket:

- `dd2` -- has it, nucleonic. Owes the with-leptons variant (below) and the
  extension past n, p: with hyperons the sigma gap is unchanged in form but the
  freeze needs all eight densities as inputs, i.e. `thermo_from_n` after all.
- `zl` -- cheapest of the eleven. The interaction is a closed-form function of
  two densities, so at fixed (n_n, n_p) NO fixed point is solved at all: the
  potentials are read off and the Fermi integrals inverted once.
  `thermo_from_n` already does it. This is wiring, not physics.
- `vmit` -- cheapest in the quark sector, and for the same reason: one
  algebraic mean field, no scalar sector, three independent Fermi inversions.
  `thermo_from_n` already does it.
- `sfho` -- the first real cost. Its four field equations are NONLINEAR in the
  fields (the c3 omega^4 self-coupling and the omega-rho mixing A(omega, rho)),
  so at prescribed densities they are a coupled four-dimensional root find, not
  dd2's single scalar gap. The block has to be written; `thermo_from_mu`
  (`thermodynamics.py:556`) solves the same four equations from the other side
  and is the shape to mirror.
- `did` -- dd2's shape plus a physics choice that is DID's alone. Its couplings
  depend on n_B *and* on the isospin asymmetry beta = sum_i tau_3i n_i / n_B,
  so the model carries TWO rearrangement self-energies. Along a frozen-
  composition sequence beta is constant by construction, so the beta channel
  contributes nothing to the frozen derivative while the n_B channel still
  does. That is defensible -- beta IS a composition variable -- but it makes
  DID's frozen sound speed structurally not the same object as the other RMFs',
  and it must be chosen deliberately rather than inherited from whichever model
  gets ported first.
- `alphabag` -- flavours decouple entirely in the unpaired sector
  (`quark_density(mu_q, T, m_q, alpha)` per flavour), so the freeze is three
  independent one-dimensional inversions. But of the ALPHA_S-CORRECTED density,
  which is not the free Fermi form, so `general.invert_fermi_density` does not
  serve and the model owes its own inverter. Per section 7 that is model
  physics, not an integral re-implementation.
- `abpr` -- **nothing to freeze, and this is a ruling rather than work.** The
  model is `cfl` and nothing else, and colour-flavour locking sets
  n_u = n_d = n_s identically, hence Y_C = 0 and Y_S = +1 with no fraction
  free (section 3 says exactly this). A composition freeze is therefore
  DEGENERATE: the frozen sound speed IS the equilibrium one, and a g-mode built
  on an ABPR background is identically zero for a physical reason, not a
  missing feature. What abpr owes is that sentence in its docstring and a
  `composition` entry that returns the equilibrium number, not a new solve.
- `njl`, `ccdm` -- the most expensive pair, for two reasons that compound.
  First, the freeze must re-solve the model's own self-consistency at each
  stencil point at prescribed flavour densities: the chiral gap equations for
  `njl`, those plus the dielectric field for `ccdm`. Their integrals are
  cutoff-regularised, so again the shared inverter does not serve. Second,
  **pairing means the composition is not independently free.** In CFL the
  locking is abpr's above and the freeze is degenerate; in 2SC two flavours of
  three are tied. Worse, both models SELECT their pattern (and ccdm its branch)
  by comparing pressures, and under a frozen composition that is not the same
  competition -- so the freeze must declare whether the pattern is held WITH
  the composition or re-selected at every stencil point. That declaration is
  the real cost.
- `mixed` -- **last, by construction rather than by priority.** Its `chi` freeze
  already holds the quark volume fraction and with it each phase's Y_C and Y_S,
  with the species re-equilibrating inside them. Section 5's `fast` preset
  additionally holds every Y_i, and the engine HAS no species of its own: the
  per-species freeze lives in the phase and is reached through the
  phase-adapter contract. So mixed can hold {Y_i} | {chi} only once BOTH phases
  of a pairing can hold their own {Y_i}, which is why it cannot be ordered
  earlier no matter how much its consumers want it.

**The order.** Driven by the live consumer -- the g-mode contract, which needs
the two sound speeds on the same rows -- and, after that, by taking the models
whose block already exists before the ones whose does not:

    1. dd2        move the with-leptons producer home and add the third axis;
                  this is what makes the ONE existing freeze usable for a
                  g-mode at all, and its test is already waiting
    2. zl, vmit   the two models whose `thermo_from_n` exists; wiring, and they
                  prove the axis generalises across a hadronic AND a quark
                  model before anything expensive is built
    3. abpr       the ruling above: degenerate, no new solve
    4. sfho, did  the two RMFs that must WRITE the density-side block; did's
                  two-rearrangement choice made deliberately, not inherited
    5. alphabag   its own alpha_s density inverter
    6. njl, ccdm  the pattern-under-freeze question decided FIRST, then the
                  gap-coupled block
    7. mixed      last by construction: needs both phases of a pairing to hold
                  their own species fractions first

Steps 1-3 are the ones that pay immediately: after them a g-mode has three
backgrounds (a DD-RMF, a nucleonic model with no fields, a bag model) and the
abpr zero is explained rather than missing.

**The third axis, and a name collision to resolve first.** Section 5's third
conditioning axis -- whether leptons re-neutralize against the held charge --
is what a g-mode needs and is missing everywhere but `mixed`. It cannot simply
be spelled `leptons=`, because that keyword is ALREADY TAKEN on `eos_response`
and means something else:

    sfho zl did vmit alphabag njl ccdm   leptons= is the section 3 MODE flag,
                                         routed into mode_spec(mode, fracs,
                                         leptons) exactly as on eos_point
    mixed                                leptons= is the RESPONSE axis, routed
                                         into sound_speed_frozen, deciding
                                         whether the perturbed mixture is
                                         re-neutralised
    dd2 abpr                             no such argument

One keyword, two jobs, already shipped in opposite senses -- section 13's "one
name per job", and the reason this spelling is decided here rather than in nine
per-model tickets, where it would drift on contact.

**Ruled: `leptons=` keeps its section 3 mode meaning on `eos_response`, and the
response axis takes a different name.** Three reasons, none of them a majority
count. The mode flag is the SAME argument `eos_point` and `eos_table` take, and
a uniform API (section 5) cannot have one entry point read a keyword one way
and its sibling another. The rule for it across the modes was just settled and
landed in every other model, so re-pointing the name would reopen a closed question
for a second one. And the two are genuinely orthogonal -- `leptons=` says
whether the STATE has leptons, the third axis says whether the PERTURBATION
re-neutralises -- so a caller can want both at once, which one keyword cannot
express.

The proposed name is `reneutralize=`, a bool, defaulting to True (the physical
choice for stellar matter, and what `mixed` already defaults to). A g-mode's
two speeds are then

    eos_response(par, mode, species, frozen='equilibrium',  n_B=...)
    eos_response(par, mode, species, frozen='composition', n_B=..., Y_p=...,
                 reneutralize=True)

and the leptonless nucleonic probe is the same call with
`reneutralize=False`, which is what `dd2.responses.sound_speed_adiabatic_frozen`
returns today. `mixed` is the one surface that changes, one rename against
the other models left alone.

Note that under this ruling the collision has a concrete casualty to watch:
`leptons=False` on a beta-equilibrium mode now RAISES, so the leptonless frozen
probe MUST be reached through `reneutralize=False` and not by turning the mode's
leptons off. The two would have meant the same thing to a caller reading only
the argument name, and one of them is an error.

**What is recorded here and what is not.** This entry is the measurement, the
per-model cost and the order. It implements no freeze; each step above is its
own piece of work, and the per-model entries later in this file
already carry the model-local half of the statement: the `eos_response` bullet
under each of `### dd2`, `### did`, `### sfho`, `### zl`, `### vmit`,
`### alphabag`, `### mixed`. They are cited by SECTION NAME and not by line,
because inserting this entry moved every one of the line numbers the ticket
that ordered it quoted.

### Eleven deferred imports are downward, where no cycle exists

Function-local imports are how this repository breaks a genuine cycle -- section
5's layer order makes `nmp.py` -> `solver.py` one, for instance. These eleven are
not that: each imports a module BELOW it in the same package, where a top-level
import would work. Style drift, cheap to fix, and recorded so the next reader
does not mistake them for cycles that must stay deferred:

    eos/sfho/nmp.py:66,67          solver.solve_fixed_yc, species.SpeciesFlags
    eos/sfho/nmp.py:138            solver.solve_fixed_yc again
    eos/did/nmp.py:162             solver.solve_beta_eq_neutrinoless
    eos/sfho/thermodynamics.py:583 species.active_baryons
    eos/njl/thermodynamics.py:479  species.pattern_seed
    eos/ccdm/thermodynamics.py:557 species.branch_seed, species.pattern_seed
    eos/sfho/api.py:193            responses          (as `_fd`)
    eos/did/api.py:145             responses          (as `_fd`)
    eos/njl/api.py:174             responses          (as `_fd`)
    eos/ccdm/api.py:197            responses          (as `_fd`)

The `api.py -> responses.py` shape is four of the eleven and is the same edge
four times: section 5 puts `responses.py` below `api.py`, so it is a plain
top-level import in every one of them. The `dd2` sibling this list was first
written against no longer exists -- `eos/dd2/api.py` now defers only
`backends/responses_jac` (`:166`) and `responses` (`:178`), both inside the
branch that selects an analytic Jacobian, which is a deliberate optional-backend
deferral rather than drift.

### Two physics-bearing module constants have no override path

CLAUDE.md section 6: model parameters are arguments, never module-level
constants. These numbers are, and each one moves a result:

    eos/astro/tov/rns_backend.py:94-95
                                RNS_RHO_SURFACE = 7.8           g/cm^3
                                RNS_P_SURFACE = 1.01e8          dyn/cm^2
    eos/zlvmit/hybrid_table_generator.py:46
                                B4 = 165.0                      MeV

Deferred rather than fixed: neither is a coupling an inference run varies. The
two RNS surface values mirror hardwired numbers in the C
source and changing them makes the backend disagree with the code it wraps; and
`B4` is in `eos/zlvmit/`, which section 5 exempts wholesale. Promoting one
to an argument is worth doing when something needs to vary it, and
nothing does yet.

### sfho and zl parameter dataclasses are not frozen

Section 6 asks for no global mutable state and permits read-only caches keyed by
immutable parameters. Both dataclasses pickle, so multiprocessing and MPI work
today; neither is hashable, so neither can key such a cache.

`eos/zl/parameters.py:28` is the benign half -- eight `str`/`float` fields, so
`@dataclass(frozen=True)` is a one-word change whenever anything wants it.

`eos/sfho/parameters.py:69` is the reason this is deferred and not done.
It carries `a_coeffs: np.ndarray` (`:152`), which is unhashable whatever the
decorator says, and a `couplings_map: Dict[str, Dict[str, float]]` (`:160`)
that is WRITTEN AFTER CONSTRUCTION by every published set --
`:373,389,400,425,441,452,480`. Freezing it is therefore not a decorator change
but a rewrite of five constructors into either `dataclasses.replace()` or a real
`__init__` that takes the couplings.

### `output/public/` does not exist yet

CLAUDE.md section 11 describes it as the existing tracked subfolder of an
otherwise-gitignored `output/`. `.gitignore:36-38` reserves it correctly --
`output/`, then `!output/public/` and `!output/public/**` -- but `ls output/`
returns nine entries and none of them is `public/`. Nothing is broken: an
un-ignore rule for a path that does not exist is inert.

Not created here because an empty tracked folder is not a deliverable and git
will not carry one. The `mkdir` belongs with the first table that deserves to be
in it, which waits on the replacement notebooks: they produce tables under
standardised names, and WHICH of those tables are worth publishing is a curation
decision that cannot be made before the tables exist.


### The solve loop is Python around a jitted core, and that is what a point costs

**Models:** dd2, sfho, did (measured); every model with a warm-started sweep.

A warm point is dominated by the interpreter between the iterations, not by
the physics in them. Measured on CPython 3.9 / anaconda, DD2Y with the octet
and the Delta quartet, beta_eq_neutrinoless at T = 0, 300 densities from
0.016 to 1.6 fm^-3:

- one full Newton iteration through `dd2/backends/kernel_numba` -- residual,
  analytic Jacobian and the 6x6 linear solve, no Python in the loop --
  costs **4.2 us**;
- `scipy.optimize.root` called FROM the converged solution, so that it does
  no real work, costs **19-26 us** in trampoline alone;
- the Fermi integrals are 16-24% of a line in sfho and did, and less in dd2.

So the shipped path spends most of a point outside the equations. The
per-point breakdown of a warm dd2 solve was 0.064 ms in `assemble`, 0.019 ms
in `root` (iterations included), 0.021 ms building the context and the kernel
arrays, against 0.152 ms for the solve as a whole.

**What closing it would take.** The loop that scipy runs in Python -- guess,
residual, Jacobian, step, convergence test -- written once inside numba and
handed the whole density grid, so a line is one call rather than 300; plus a
jitted `assemble`, which is the other half of the per-point cost. dd2 already
has both kernels (`residual_t0_jit`, `jacobian_t0_jit`), so it is the model to
do first and the one that says whether the estimate holds; sfho and did would
each need their residual and Jacobian jitted before the same loop could drive
them. A prototype sweep over dd2's kernels ran at 0.11 ms/pt against 1.6 ms/pt
for the shipped path in the same process, which is where the estimate of about
an order of magnitude comes from -- but it held the density-dependent
couplings fixed, so it is a timing harness and not the DD2 solve.

This is section 9's fast flavour and takes section 9's terms: it lives in the
model's `backends/`, the NumPy reference path stays the oracle, and a
backend-parity check in `verify/` is part of the work rather than a follow-up.
It is deferred rather than declined because the reference path is what a
physicist reads and the cheap hoists came first: sharing F_M(x) and w(x,beta)
across did's twenty vertices, lifting sfho's per-species couplings out of the
residual, and ending a dd2 line at the branch instead of cold-starting 104
densities past it are together about 1.3-2.5x per model, each verified
bit-identical, and none of them costs any readability.

One further hoist was measured and NOT taken: caching `did.Parameters`'s
`strengths()` and `shapes()`, which are pure functions of a frozen dataclass,
is another 8%. Section 6 permits a read-only cache keyed by immutable
parameters, but an unbounded one keyed by parameter OBJECTS grows without
bound under exactly the inference sweep section 6 is written for, and 8% does
not pay for getting the bound right.


## Per model

### dd2
- **A hot, very dilute state converges by chance** (2026-12-13). At T = 100 MeV
  and Y_C = 0.3 a cold `solve_fixed_yc` succeeds in 26 of 40 calls at n_B =
  1e-8 fm^-3 (densities shifted by 1e-13 relative), 36 at 1e-7 and 40 at 1e-6:
  n_B is the small difference of large particle and antiparticle densities, so
  the attainable residual is at the 1e-10 gate. The failure is reported, and a
  simulation table takes the tabulated matter there. Closing it means a
  residual scaled on the pair density, or ideal-gas matter below a floor.
- **Z_sat is reported (2026-10-21), and imposing it stays deferred.**
  `compute_nmp` and `status.predictions` carry Z_sat from the sigma gap
  differentiated a third time — 5232.95 MeV on the published set, where the
  fourth finite difference ticket 105 measured spanned 4.8e+04 on 4547.
  Imposing it through the Typel-Wolter form is refused on a measurement, not
  a stencil: at fixed seven NMPs Z_sat(c_omega) FOLDS (up to three roots per
  target). Its reachable band over 25 prior draws, +3300..+8500 MeV, is where
  RMF functionals sit (Margueron et al. 2018, Table IV: 5058 +- 2294); the
  -500 +- 1000 of their Table VII is their ELFd metamodel's effective
  parameter, not a fourth derivative, and is not a prior for this row.

  The closed-form route was prototyped and REFUSED (2026-10-21). A general
  [2/2] rational omega coupling makes the tower triangular -- f'_omega(1)
  from P, then f'', f''', f'''' from K_sat, Q_sat, Z_sat, each affine with
  slope 9nW, 27nW, 81nW -- and returns DD2's own coupling to 1.9e-14, with
  90% of a Table IV Z_sat prior pole-free on [0, 10 n_sat]. But it holds the
  sigma shape instead of c_omega, and at fixed six NMPs a +-30% sigma shape
  moved nucleonic M_max over 1.48-2.20 M_sun at the 1F posterior point (two
  of nine sets with a pole), where c_omega over [0.3, 2] at fixed seven moves
  it 2.19-2.24; at DD2's own point three of nine had a pole or no stable
  branch. Four Taylor coefficients pin a [2/2]
  rational at saturation and leave its extrapolation loose. A closure that
  imposes Z_sat needs a form whose high-density behaviour is fixed by
  something other than the saturation tower.

  **Resolved and no longer deferred (ticket 111, 2026-08-28):**
  `nmp.invert_nmp(impose_Q_sat=True)` converges AND imposes what it names.
  K_sat, Q_sat, L_sym and K_sym are analytic — the gap equation differentiated
  implicitly twice and substituted into the closed-form E/A and E_sym — so the
  1.5e-03 relative floor the third finite difference carried is gone, and the
  closure's 259x amplification has nothing left to amplify. At DD2's own point
  it went from max|residual| = 1.4e-02 with Q_sat imposed only to 1.6 MeV, to
  1.5e-12 with Q_sat imposed to 1e-10 MeV; perturbed targets over dK_sat in
  [-20, +10] and dQ_sat in [-30, +100] MeV come back at the same order.
  `ISO_GATE` moved 2e-2 -> 1e-8 on the same measurement (see the `nmp` module
  docstring for the four-axis scan). Four published numbers moved by the
  correction, all inside their frozen baseline tolerances: K_sat 242.724055 ->
  242.724015, Q_sat 168.713524 -> 168.786877, L_sym 55.033672 -> 55.033667,
  K_sym -93.224031 -> -93.224009.
- `table.hadronic_row` emits a Y_C and Y_S that are BARYONS ONLY, while the
  `EoSPoint` it flattens carries the totals. It recomputes them itself:

      _, n_C, n_S = hadronic_charges(flags, p.composition_map)

  and `composition_map` holds baryons alone, so a thermal meson gas is dropped.
  Its own docstring says the row is "keyed exactly the way
  `eos.mixed.composition_row` keys a mixed point, so a pure-hadronic table and
  a hybrid table concatenate without renaming anything" — but the mixed side
  uses the totals, so the same column name carries different physics on the
  two sides, differing by 10–20 percent at T = 40 MeV with pions. This is the
  defect class already fixed once in the hadronic frozen wing (b83d162, then
  `sound_speed_frozen_pure`),
  in the sibling that was not checked then, and it contradicts CLAUDE.md §2.

  The fix is one line — `Y_C=p.Y_C, Y_S=p.Y_S` — but it CHANGES TABLE COLUMNS
  at T > 0, so it is a deliberate physics-changing fix: its own commit, the
  before/after quoted, and the affected baseline entries regenerated. It must
  not be folded into a refactor, which is why it is still here.
- Deleting `backends/` leaves every equation-of-state baseline BIT-IDENTICAL
  at rtol = 1e-10 — that is CLAUDE.md §5's property, measured — but moves the
  TOV sequences by 4.8e-07 relative and M_max by 2.5e-08 (6e-08 Msun on a
  2.4 Msun star). The jitted T = 0 kernel and the NumPy one evaluate the same
  closed form to machine precision, yet the two paths converge to roots
  differing in the last bits, and the adaptive integrator amplifies that by
  ~1e7 — the same amplification measured in the backend-parity entry under
  astro/tov. Nothing to fix in `backends/`; recorded so the next person to run
  the deletion check knows the tov baseline is expected to move and by how
  much.
- `susceptibilities` exists only in the analytic-Jacobian flavor. §9 says the
  fast flavor is validated against a reference, and for chi_ab there is none:
  the sound speeds and heat capacities have their finite-difference twins in
  `responses.py`, chi_ab does not. Two consequences. It is unvalidated except
  against its own symmetry and a hand-rolled grand-canonical difference in
  `test/dd2/test_dd2_m10_jac.py`; and `eos_response(frozen='equilibrium')`
  raises without `backends/` rather than degrading to a slower path, which is
  the one place §5's deletability is a feature gap rather than a speed cost.
  `thermo_from_mu` now makes the reference cheap to write — perturb
  mu_B, mu_C, mu_S, re-solve, read (n_B, n_C, n_S) — but writing it is new
  physics, so it waits for the response-function session.

  sfho has since found a cheaper reference that needs no new physics at all,
  and dd2 should adopt it: chi_ab is the INVERSE of dmu_a/dn_b, and
  `fixed_YC_YS` already computes that direction — impose (n_B, n_C, n_S),
  read back (mu_B, mu_C, mu_S), and require chi (dmu/dn) = I. It agrees to
  1.6e-05 at n_B = 0.8 fm^-3 with hyperons, and is pinned in sfho's
  `verify/run_full_check.py`. It has to be taken where the conjugate density
  is populated: at n_B = 0.16 with hyperons at T = 10 MeV, n_S is 2.5e-07
  fm^-3 and the numerical dmu_S/dn_S is meaningless (the flat-mu_S entry at
  the top of this file).
- The two models return chi_ab in DIFFERENT UNITS. dd2's is natural
  (MeV^2), sfho's is fm-based (fm^-3 MeV^-1). §5 makes fm-based the rule at
  every public boundary, so dd2's is the one to change; it is left alone here
  because it is dd2's number and this was an sfho session. Same quantity, same
  physics — a units convention, not a discrepancy.
- `eos_response` implements the freezes `equilibrium` (beta_eq_neutrinoless
  only: both sound speeds, C_V, C_P, chi_ab) and `composition` (nucleonic
  Y_p: both sound speeds and Gamma). Not yet wired: frozen conserved
  fractions (Y_C, Y_S fixed with species re-equilibrating), the leptonic
  re-neutralization variants, the thermal index through the API, and
  `equilibrium` for the other modes. All raise naming this file.
- `Gamma` under `frozen='composition'` is built on `cs2_isothermal`, so it is
  the ISOTHERMAL index; the fixed-entropy one is larger by the same C_P/C_V
  that separates the two sound speeds, and at T = 0 they coincide. The
  material to form it is already there — `responses._frozen_derivs` returns
  the heat capacities along the frozen-Y_p sequence — so this is a second key
  rather than new physics, left out because changing what the existing key
  means at T > 0 was not what the naming pass was authorised to do.
- The muon lepton family is not tracked in the trapped mode:
  `beta_eq_neutrino_trapped` takes (n_B, Y_Le, T) and Y_Lmu raises.
- `fixed_YC_YS` with neutralizing leptons (`leptons=True`) is not wired; the
  flag applies to `fixed_YC` only.
- The `thermal_neutrinos` sector is not wired. The FLAG is carried, so the six
  §4 names construct a dd2 `SpeciesFlags` the way they construct every other
  model's, but setting it True raises `NotImplementedError`: the neutrino
  flavours a mode does not track are not carried as mu = 0 gases here. dd2's
  own `neutrinos` is a different sector — the matter-composition electron
  neutrino of the trapped modes — and stays.
  (The naming half of this entry is closed: `include_pseudoscalars` and
  `include_thermal_vectors` are now `thermal_mesons` and the secondary
  `thermal_vectors`, §4's "pi, K (and optionally the vector nonet)".)

- **No isovector-scalar delta meson.** a0(980) is to the rho what the sigma
  is to the omega. It splits the neutron and proton Dirac masses in
  asymmetric matter and adds non-quadratic asymmetry dependence, which
  matters for hot matter away from beta equilibrium (finite-T tables at
  intermediate Y_C) more than for cold beta-equilibrated matter. It is left
  out because no experimental datum fixes it. The measured n-p effective-mass
  splitting is the non-relativistic (Landau) one; what the delta sets is the
  Dirac one, and only ab initio Dirac-Brueckner calculations constrain that,
  which is how DD-MEdelta was fitted (Roca-Maza et al., PRC 84, 054309
  (2011)). K_sym, the freedom a delta would also add, is already imposable
  through the rho shape terms (`invert_nmp(impose_K_sym=True)`). Add the delta
  when an ab initio splitting is to be imposed as data.
- **The SU(3) vector coordinates (`z_V`, `alpha_V`) are dd2-only.** sfho
  stores the same nine factors and takes the same factor keys, but
  `su3_vector_ratios` lives in `eos/dd2/couplings.py`, beside the SU(6) table
  it rotates into, and one model may not import another. The map is pure
  group theory, so its single home could be `general/`, with each model's
  factors derived from it. Until then, a sample carrying `z_V` drives dd2 and
  not sfho.
- **`y_rho_Lambda` is carried and must be 1.** It scales x_rhoLambda = 0
  (the Lambda is an isosinglet), so dd2's `Parameters` raises on any other
  value instead of accepting a factor that does nothing. sfho carries the same
  inert field without the guard, and both keep it in `SU6_FACTOR_KEYS` so
  that one sample dict still drives either model.

### did
- `build_core_table` still sorts by P instead of delivering the stable branch
  (`general.state.stable_branch`, which dd2 uses). A first-order hyperon onset
  in DID is therefore caught by `verify`'s delivered-table check, as an n_B
  out of order, rather than resolved by a Maxwell plateau. The check also
  guards gaps in DID's sweep, which drops a density it cannot solve, and a
  stable-branch delivery would hide a gap that happens to look smooth; closing
  this means keeping that guard.
- The low-density nuclear-statistical-equilibrium sector is not implemented.
  Section III of arXiv:2511.15646 embeds 8244 nuclei from AME20/FRDM12 as an
  excluded-volume van der Waals gas inside the RMF sea, and it is what the
  paper's crust and its Table VIII radii are built on. `eos/did` is the
  uniform-matter part alone; below saturation a caller attaches a crust table
  through `eos/astro/tov`, as every other model in this repository does. The
  consequence is measured rather than assumed: with BPS attached,
  R_1.4 = 12.07 km against the published 11.99 km, and M_max agrees to
  0.002 M_sun. Closing it means a cluster sector — a new module and a new set
  of degrees of freedom, not a wiring job — and it belongs with whatever
  session brings NSE to the whole repository.
- The inverse nuclear-matter map is not implemented and is not published for
  this functional form. `nmp.compute_nmp` is the forward direction only: the
  couplings come from a Bayesian analysis over 18 observables (hyperon
  potentials in two media, saturation properties, chi-EFT and heavy-ion
  pressures), and the nuclear-matter parameters are what that fit PREDICTS.
  An inversion would have to choose which 15 of those observables to impose,
  which is a modelling decision the paper does not make. DID also carries two
  inequivalent symmetry energies (S and S_2, differing by 2.72 MeV at
  saturation), so even the LIST to impose is undetermined: {n_0, B, K, S, L}
  and {n_0, B, K, S_2, L_2} are different inversions with different answers.
  The refusal is NAMED rather than absent: `nmp.invert_nmp` and `nmp.from_nmp`
  exist, are exported from `eos.did`, and raise `NotImplementedError` giving
  the reason and the two ways to close it. An absent attribute is an
  `AttributeError` a caller cannot interpret. (`eos.zl` used to refuse for the
  analogous reason and no longer does: its inverse is closed form, and the
  free choice six couplings leave against five NMPs is named by the caller
  rather than chosen by the function. DID cannot follow, because for DID it is
  the LIST to impose that is undetermined, not one member of a family.)
- `eos_response` implements the `equilibrium` freeze only (c_s^2 isothermal
  and adiabatic, C_V, C_P, Gamma_th, in every mode). The composition freezes
  — held species fractions, held Y_C with the species re-equilibrating — and
  the susceptibility matrix chi_ab are not wired and raise naming this file.
  For DID a frozen-composition derivative has a wrinkle the other models do
  not have: holding the composition holds beta, so the couplings stop moving
  too, and whether that is what "frozen" should mean is a physics choice to
  make deliberately rather than inherit.
- The muon lepton family is not tracked as a conserved charge:
  `beta_eq_neutrino_trapped` takes (n_B, Y_Le, T) and a Y_Lmu raises. The muon
  SPECIES is wired and selectable, and it matters: it moves the hyperon onsets
  up by about 0.03 fm^-3 relative to the paper's electron-only sector.
- The thermal kaon effective potentials carry the omega and rho shifts but not
  the phi. The arithmetic is inherited from `eos/dd2`, where g_phiN = 0 makes
  the omission exact; in DID the SU(3) vector sector gives the nucleon
  g_phiN = -5.2, so the kaon's strange quark sees a field the potential does
  not know about. Fixing it means deciding what the additive-quark shift is
  for a hidden-strange vector, which is model physics rather than a missing
  term, and it should be decided once for every model that carries a phi.
- The Delta(1232) quartet is an EXTENSION, not part of arXiv:2511.15646:
  there is no published DID Delta coupling table, so the ratios default to
  universal coupling and `nmp.delta_ratios_from_potential` offers the
  U_Delta inversion. Any Delta result from this model is this
  implementation's, and did.tex says so.
- DDBY, the comparison parameterisation of the paper's Table V, is not
  shipped. Its four sigma couplings are published there but the base DDB model
  they attach to is not (Ref. 92 of arXiv:2511.15646 carries it), so a DDBY
  set here would be four numbers on top of a parameterisation this repository
  does not have. It is a comparison curve, not part of DID, and adding it
  means adding DDB.
- The delta (a_0(980)) and f_0(980) mesons are absent by the model's own
  design, not by omission here, and there is no species flag for them. Adding
  either changes the model rather than switching on a sector.
- S_2, L_2 and K_sym2 are extracted as coefficients of a beta^4-truncated
  expansion (one Richardson step from beta = -1 and -0.5), and agree with the
  published values to about one percent, against two parts in a thousand for
  everything else in Table VI. The gap is a definition, not an error: the true
  beta -> 0 curvature is nearer 32.9 MeV, the published S_2 is 32.44, and
  which one a given extraction returns depends on how much beta^6 behaviour it
  absorbs. A small-step estimator cannot decide it either — at beta = 0.05 the
  signal is 0.08 MeV on a binding energy of 900 MeV. Closing it means asking
  the authors what their fit window was.

### sfho
- The muon lepton family is not wired: it appears in no residual, no
  neutrality row and no total. `include_muons=True` now raises (CLAUDE.md §4)
  where it used to be accepted and ignored.
- The NMP inversion is written, closed as {g_sigma_N, g_omega_N, g2, g3}
  against {n_sat, E_sat, K_sat, m*/m} in the isoscalar sector and
  **(g_rho_N, b1)** against {E_sym, L_sym} in the isovector one. What remains
  open is smaller and is recorded here rather than in the module, which states
  the closure it uses and why.

  Q_sat and K_sym are PREDICTIONS, as in dd2, and both are now ANALYTIC:
  `nmp.snm_derivatives` differentiates the gap equation implicitly rather than
  differencing the solver, so K_sat, Q_sat, L_sym and K_sym reproduce across
  interpreters to 5.9e-14 .. 6.8e-16 where the stencils they replaced moved
  Q_sat's h-plateau mean by 1.4e-02 MeV between two stacks.

  Unlike dd2 there is still no option to impose Q_sat, and the derivative
  accuracy was never what stood in the way. Doing so needs a fifth isoscalar
  knob, and sfho's only candidate is c3 — a high-density vector parameter that
  saturation says little about. Measured: its Jacobian column is 550x weaker
  than g_sigma_N's, and admitting it drops the closure's smallest singular
  value from 0.051 to 0.0063. That is a statement about what saturation
  constrains, not about numerics, so no derivative work reopens it.

  The hyperon sector's refit is now an ARGUMENT rather than a gap (ticket
  112, 2026-08-29). Hyperon couplings are stored as absolute values derived
  from ratios against the NUCLEON couplings, which the inversion changes, so
  the depths and the ratios cannot both survive it. `invert_nmp` therefore
  REFUSES to run on a base carrying hyperons unless told which to hold:
  `hold_hyperons='ratios'` keeps g_sigma_H/g_sigma_N and lets U_Y move,
  `hold_hyperons='depths'` keeps U_Lambda/U_Sigma/U_Xi and re-inverts the
  scalar couplings through `from_potential_depths` on the new nucleon sector.
  A nucleonic base has no such question and needs no answer. What is NOT
  deferred any more is the choice; what remains a modelling statement is that
  neither is a default.

  The closure has a second branch, and it is refused rather than returned.
  E_sym's potential term is n g_rho^2 / [8 (m_rho^2 + 2A)] with A = g_rho^2 f,
  so it SATURATES at n/(16 f) as g_rho grows: a runaway (g_rho_N, b1) can
  reproduce a target set exactly. A target at low m*/m and low L_sym
  (0.60, 20 MeV) has ONLY that root — a 19x23 seed scan finds no other — and
  it fits every NMP to 1e-9 at 2A/m_rho^2 = +108.9, against +0.37 for
  published SFHo. `invert_nmp` therefore checks |2A| < m_rho^2 at saturation
  after converging and reports ok=False when the fit lands there. Every
  accepted fit from L_sym = 40 to 140 sits inside [-0.40, +0.69]. The limit is
  the assumption the model form is written under — A is a correction to the
  rho mass term, not a replacement for it — but it is a single number, and
  where exactly the physical branch ends has not been mapped.
- The mean fields are `sigma, omega, rho, phi` here and `sigma, omega0, rho0,
  phi0` in dd2, in `EoSPoint` and in `PhaseThermo.fields` alike. One name per
  job (section 13), so one of the two spellings has to go; sfho's is also the
  `.dat` column header the published 2fam PNS tables carry, so the rename is a
  file-format change and belongs with the table-I/O unification rather than
  with a record swap.
- `eos_response` implements the `equilibrium` freeze only — `cs2_isothermal`,
  and at T > 0 also `cs2_adiabatic`, `C_V`, `C_P`, `Gamma_th` and the
  susceptibility matrix `chi`. Everything but chi is a finite difference along
  re-solved sequences in `sfho/responses.py`; chi comes off the analytic
  Jacobian. Not wired, and raising: every freeze that holds a composition. A
  per-species freeze needs the Y_i in the residual, which SFHo does not carry
  (dd2 reaches its `composition` freeze through `solve_composition(n_n, n_p)`,
  which has no SFHo counterpart), and holding the conserved fractions with the
  species free is the fixed_YC / fixed_YC_YS modes differentiated at fixed
  fraction — cheap to add, not yet asked for.

  The three-stencil objection in the cross-cutting section applies to this
  implementation as written: C_V, C_P and the two sound speeds are separate
  central differences rather than one derivation of F(T, n_B, Y_C). What it
  does NOT repeat is the naming defect — the returned sound speeds say which
  thermal condition they were taken at, and `cs2_adiabatic` is derived from
  `cs2_isothermal` through C_P/C_V rather than by a second stencil.
- An isentropic fixed-Y_C solve with neutralizing leptons raises: the
  electrons follow from n_C only after the solve, so they are missing from
  the entropy row that fixes T. Wiring it means putting mu_e in the unknown
  vector for that mode.

### zl
- `eos_response` implements the freeze `equilibrium` only, and computes it by
  central differences along the mode's own sequence (c_s^2 = dP/deps at fixed
  T, C_V = (T/n_B) ds/dT at fixed n_B) because ZL has no analytic Jacobian in
  this repository. Frozen composition, frozen conserved fractions and the
  leptonic re-neutralization variants all raise naming this file. An analytic
  Jacobian is easy here -- the interaction is a closed-form function of two
  densities, so d(mu_Hv_i)/dn_j is elementary -- and would give the
  susceptibility matrix chi_ab as well.
- The muon lepton family is not wired: `SpeciesFlags(muons=True)` raises, and
  `beta_eq_neutrino_trapped` takes (n_B, Y_Le, T) only.
- `thermal_neutrinos` -- flavours not tracked in the composition, carried as
  mu = 0 gases -- is not wired and raises.
- `eos_point` takes the entropy-per-baryon axis; `TableSpec` does not, and
  raises for `axes={'SnB': ...}` -- the same gap vmit has, and it closes the
  same way.
- `mu_S` is reported as 0.0 rather than as undefined. The model has no strange
  degree of freedom at all, so unlike the flat-mu_S entry at the top of this
  file this is a genuine convention rather than a weakly determined number;
  `fixed_YC_YS` raises rather than accepting a Y_S it would have to ignore.
  Whether the API should say "this charge does not exist here" differently
  from "this potential is undetermined" is the same open question.

### vmit
- `eos_response` implements the freeze `equilibrium` only, and computes it by
  central differences along the mode's own sequence (c_s^2 = dP/deps at fixed
  T, C_V = (T/n_B) ds/dT at fixed n_B) because vMIT has no analytic Jacobian
  in this repository. Frozen composition, frozen conserved fractions and the
  leptonic re-neutralization variants all raise naming this file. An analytic
  Jacobian is straightforward here -- the model has one algebraic mean field
  and no scalar sector -- and would give the susceptibility matrix chi_ab as
  well.
- The muon lepton family is not wired: `SpeciesFlags(muons=True)` raises, and
  `beta_eq_neutrino_trapped` takes (n_B, Y_Le, T) only.
- `thermal_neutrinos` -- flavours not tracked in the composition, carried as
  mu = 0 gases -- is not wired and raises.
- `eos_point` takes the entropy-per-baryon axis; `TableSpec` does not, and
  raises for `axes={'SnB': ...}`. The outer solve exists
  (`eos.general.tabulate.temperature_at_entropy`); wiring it into the table
  driver is what is left.
- The flavour densities are not constrained positive. At exotic fixed
  fractions (Y_C well above 1, say) the equations have solutions with net
  ANTI-down and anti-strange densities, and the solver returns them as
  converged. They are genuine states of the model at finite temperature, not
  solver failures, but nothing in the API says so; a scan over fractions
  should either filter them or the result should carry a flag.

### alphabag
- `eos_response` implements the freeze `equilibrium` only, and computes it by
  central differences along the mode's own sequence (c_s^2 = dP/deps at fixed
  T, C_V = (T/n_B) ds/dT at fixed n_B) because alphaBag has no analytic
  Jacobian in this repository. Frozen composition, frozen conserved fractions
  and the leptonic re-neutralization variants all raise naming this file. An
  analytic Jacobian is straightforward here -- the potential is explicit in
  mu, so dn_q/dmu_q is one derivative of a closed form plus one Fermi
  integral -- and would give the susceptibility matrix chi_ab as well.
- The muon lepton family is not wired: `SpeciesFlags(muons=True)` raises, and
  `beta_eq_neutrino_trapped` takes (n_B, Y_Le, T) only.
- `eos_point` takes the entropy-per-baryon axis; `TableSpec` does not, and
  raises for `axes={'SnB': ...}` -- the same gap vmit and zl have, and it
  closes the same way.
- The paired phase carries NO thermal neutrino gas, where every unpaired
  solver adds three flavours (two when the electron neutrino is trapped). The
  asymmetry is inherited: the first-generation CFL table builder never passed
  its own `include_thermal_neutrinos` down to `solve_cfl`, so the CFL branch
  of every table written for the 2fam PNS nucleation study is missing that
  gas while the unpaired branch has it. It is preserved deliberately rather
  than fixed here, because closing it changes the published CFL tables and
  the two branches are compared against each other in that study. Closing it
  means passing `species.thermal_neutrinos` through `table.solve_at`'s `cfl`
  arm and regenerating those tables together.

  What is no longer deferred is the SILENCE. `table.solve_at` used to accept
  `thermal_neutrinos=True` in the `cfl` mode and drop it on the floor, which
  section 4 forbids -- a sector a model does not implement raises, and a
  `NotImplementedError` is never turned into a silent no-op. The `cfl` arm
  now raises naming this entry. The physics gap above is unchanged; only the
  way it is reported is.

- **The colour-flavour-locked phase has no light bosonic sector at all**, and
  what it should have is not what the code used to add. Locking breaks
  `SU(3)_c x U(1)_Q` to a single unbroken `U(1)_Qtilde`, so exactly one of the
  nine gauge bosons stays massless -- the rotated photon, which `photons=True`
  supplies at leading order -- and all eight gluons acquire Meissner masses.
  The light degrees of freedom the phase genuinely carries are the superfluid
  phonon and the pseudo-Goldstone meson octet, neither of which is
  implemented. Until the CFL branch was ruled on, `gluons=True` added the
  UNPAIRED phase's free gas of `g_g = 2 x 8 = 16` massless bosons instead:
  the wrong count and the wrong dispersion, worth +0.119 MeV/fm^3 in P and
  1.4-3.0% of the phase's entropy at T = 30 MeV, and +1.900 MeV/fm^3 and
  5-11% of the entropy at T = 60. That term is gone and `gluons=True` now
  raises in the `cfl` mode. Closing the gap properly means a phonon
  dispersion (`v = 1/sqrt(3)` at leading order) and the meson octet's masses
  -- new physics with its own literature, not a mass added to the gluon gas,
  which is why it is a deferred sector rather than a corrected one.
- The flavour densities are not constrained positive -- the same gap vmit
  has, from the same cause: at exotic fixed fractions the equations have
  solutions with net anti-down and anti-strange densities and the solver
  returns them as converged.

### abpr
- The three inverse maps are closed forms rather than root finds, so this
  model reports a residual it can always compute exactly; what it cannot
  report is a failure mode that does not exist. The one status it does return
  is `converged = False` for a target outside the phase (a pressure below -B,
  an energy density below the bag), and that is a property of the request, not
  of a solve that might have gone better from another start.
- `eos_response` returns `cs2_isothermal` and nothing else. The heat
  capacities C_V and C_P and the thermal and adiabatic indices are not defined
  at T = 0; the susceptibilities chi_ab = dn_a/dmu_b are singular, flavour
  locking leaving n_C and n_S with no potential to respond to. Closing this
  would mean giving the model a temperature, which is `eos/alphabag`.
- Finite temperature is absent by construction, not deferred: the four terms
  of the ABPR pressure are a T = 0 expression, and the finite-T CFL phase --
  with its BCS gap Delta(T), its thermal quarks and its entropy correction --
  is the `cfl` mode of `eos/alphabag`. `T > 0` raises pointing there.
- The strange quark mass is carried to O(m_s^2) only, so this model and the
  CFL phase of `eos/alphabag` differ by the m_s^4 term of that expansion.
  Measured at the shipped set, at three equal potentials, the pressure gap
  runs from -5.694 MeV/fm^3 at mu = 350 MeV to -7.796 at mu = 800, which is
  the analytic term to within 0.7% and 0.1% respectively; at matched n_B the
  disagreement is 7.9e-2 in P and 1.3e-2 in eps at n_B = 0.3 fm^-3, falling to
  2.8e-3 and 1.1e-3 by 3 fm^-3. This is not a gap to close -- adding the term
  to abpr would make it eos/alphabag, and adding abpr's O(m_s^2) term to
  eos/alphabag would count the strange mass twice -- but a study needing the
  strange mass better than a percent at the lowest densities should use the
  other model. `verify/run_full_check.py` asserts the relation.
- There is no published single ABPR parameter set, so `Parameters.default()`
  is a choice within the range a hybrid study scans rather than a fit to
  anything. It is the set `test/baseline` is frozen at, and at it the P = 0
  surface has E/A = 831.58 MeV -- absolutely stable strange quark matter.
- `eos_table` takes only `axes={'nB': ..., 'T': [0.0]}`: there is one
  temperature and no fraction to sweep, so a table has exactly one line. The
  entropy axis is accepted only at SnB = 0, since s = 0 identically.

- **The model refuses all four of section 3's equilibrium modes, and the refusal
  is physics rather than missing implementation.** `abpr/solver.py:47-49` sets
  `MODE_FRACTIONS = {"cfl": ()}`; `:54-73` gives the four refusal messages; `:84`
  raises `NotImplementedError` naming the reason. Section 3 requires that a mode
  a model cannot support be recorded here, and this section already lists four
  other limits without listing the largest one.

  The reason is one sentence repeated four ways: colour-flavour locking has
  already fixed the composition those modes exist to determine.
  `beta_eq_neutrinoless` would fix mu_C through mu_C + mu_e = 0, but locking
  leaves mu_C = 0 with no electrons to equilibrate against, so the condition has
  no free variable; `beta_eq_neutrino_trapped` adds that the phase carries no
  leptons of any family, so there is no Y_Le to fix; `fixed_YC` asks for a Y_C
  the phase does not have, since Y_C = 0 identically at every density and for
  every parameter set, and Y_C = 0 IS the `cfl` mode; and `fixed_YC_YS` has both
  fractions as OUTPUTS of the closure, so in particular the symmetric-matter
  slice Y_C = 0.5, Y_S = 0 that the mode exists for is not a state of deconfined
  locked matter at all.

  So this is a gap that will not be closed: it is what makes `cfl` the model's
  only mode, and what makes `abpr` the one model section 5 lets default its
  `mode` argument.

### zlvmit
- `get_default_guess` calls the ZL fixed-fraction and trapped solvers
  with T and the fraction transposed -- `solve_pure_H_fixed_yc(n_B, T, Y_C,
  ...)` where the signature is `(n_B, Y_C, T, ...)`, and the same in the
  trapped branch. The call sits inside a `try` whose `except` falls back to
  the analytic guess, and it only ever produces a SEED, so it cannot change a
  converged answer; found while renaming the ZL entry points and left alone,
  because zlvmit is kept for its published results and even a seed change
  moves the last bits of a baseline row.
- Styling is DONE: `eos/general/figure_style.py` is now the only source of
  rcParams, colours and figure geometry anywhere in `eos/zlvmit`.
  `plot_results.setup_matplotlib_style` is a wrapper that passes this study's
  25/20 pt text and DejaVu-first font order into `set_paper_style` rather than
  setting anything itself -- that font order is deliberate and must not be
  "fixed" to prefer CMU, because these are published figures and some CMU
  Serif installs are partial. The usage example in `table_reader.py` was the
  last holdout (figsize, dpi and a literal 'b-') and now writes into
  `output/zlvmit/` instead of the working directory.
- What is deliberately NOT done, and is not a gap: the uniform API. CLAUDE.md
  section 1 exempts zlvmit from it, and new hybrid work goes through
  `eos/mixed`. The module keeps its own solvers, its own table stack and its
  own `.dat` reader. It carries no `.tex`, no `verify/` and no
  `eos_point`/`eos_table`, and none of those are owed.

### njl

- **RESOLVED: RG-consistent regularization is implemented and is now the
  default (`lambda_UV = 10`).** This entry is kept because what it recorded
  was measured, and because the sharp-cutoff model it describes is still
  reachable and still shipped -- at `lambda_UV = 1`, for validation against
  published sharp-cutoff results rather than for production.

  What was recorded, and still holds of `lambda = 1`: with everything cut at
  Lambda the density SATURATES at n_B = Lambda^3/pi^2 = 2.881 fm^-3, and the
  2SC gap dies at mu ~ 1.13 Lambda, so a sharp-cutoff three-flavour CSC
  calculation is quantitatively safe only for mu << Lambda/2, which is BELOW
  deconfinement onset.

  What closed it: the massless-scheme counterterm of Gholami, Hofmann &
  Buballa (arXiv:2408.06704, their Eq. C7), written out in `njl.md` and
  `njl.tex` and implemented as `thermodynamics.counterterm`. Two things the
  earlier entry did not know were needed, both found by measurement rather
  than by reading:

  * the vacuum piece of the RG split is `A_vac(chi)` at the SAME condensates,
    gaps included. Subtracting only the Delta-independent Dirac sea leaves the
    medium remainder diverging QUADRATICALLY rather than logarithmically, and
    no counterterm of the published form can cancel that. With the
    Delta-dependent vacuum block subtracted the remainder's measured
    d/d(ln Lambda_UV) is -4.21e8 MeV^4 against the counterterm's +4.21e8, a
    0.1% cancellation;
  * the pairing panels have to follow the cutoff. At lambda = 10 everything
    between the highest k_F and 6023 MeV falls in ONE panel and the pairing
    potential is mis-integrated by 4.0e-7 relative -- enough to make a
    warm-started table and a cold point solve disagree past their convergence
    gate. `panel_nodes(..., max_panel_ratio=)` adds geometric panels and
    brings it to 2.9e-13 at the same node count.

  The gap seed moved with it: `gap_seed_scale` is one rule read by all three
  cold starts, and 0.1 mu_q collapsed onto the trivial root on 20 of 36
  measured cold starts against 3 for the 0.35 mu_q now used.

  `verify/check_rg_consistency` is the acceptance test and needs no published
  number: RG consistency IS Lambda d(Gamma)/d(Lambda) -> 0, so a wrong
  counterterm shows up as an answer that still moves when Lambda_UV does.
  Residual drift between lambda = 10 and 20 is 1.4e-3 (2SC) and 1.9e-3 (CFL),
  the O(1/p^3) tail the asymptotic expansion drops.

  Still open, and narrower than before: `verify/check_sound_speed` asserts
  causality and monotonicity only. The density ceiling that made the conformal
  asymptotics unreachable is gone, so exhibiting c_s^2 -> max(1 - alpha, 1/3)
  is now a matter of sweeping far enough, not of the regularization.

- **The paired scalar density disagrees with the specification's 2SC light
  masses, and the thermodynamic identity decides in favour of the code.**
  At the solved 2SC point (mu_B = 1500 MeV, T = 0, eta_D = 0.75)
  docs/njl_csc_implementation.md section 6 reports M_u, M_d = (11.96, 7.65)
  MeV; this implementation gives (9.73, 8.90). Everything else in that row
  agrees to the reported precision: Delta_3 = 95.50, mu_3 = 0,
  mu_8 = -2.46 MeV, M_s = 243.13, mu_C = -62.3, n_B = 1.4887 fm^-3,
  P = 324.7 MeV/fm^3.

  The difference is the SIGN of the hole amplitudes in the paired scalar
  density delta_rho_s: whether the Hellmann-Feynman derivative of the BdG
  eigenvalue with respect to M_f carries (|top|^2 - |bot|^2) or
  (|top|^2 + |bot|^2). Reproducing the specification's masses requires the
  latter, and it was reproduced exactly with it -- so this is a convention
  difference, not a coincidence.

  It was settled by n_B = dP/dmu_B along the neutral solution, which is the
  statement that the gap equation IS stationarity of Omega rather than merely
  a plausible self-consistency. As implemented it holds to 3e-7, the
  finite-difference floor; with the other sign it fails by 2.6e-4, three
  orders of magnitude worse. `test/njl/test_pairing_patterns.py` and
  `verify/check_density_derivative` both pin this, and the light masses are
  deliberately left ungated in `verify/check_anchor` with the reason in its
  docstring.

  Why it shows up only in M_u and M_d: near chiral restoration M - m is the
  small difference of two large numbers, so a percent-level change in one
  scalar density moves the light constituent masses by twenty percent and
  moves nothing else measurably.

  **CLOSED by the independent third calculation.** The published NJL module of
  the same line of work (Hofmann, Gholami, Pelicer & Yang, Zenodo
  10.5281/zenodo.18249033, source `gitlab.com/nsf-muses/njl`) was built from
  source and run at exactly this point -- conventional cutoff
  (`RG_consistency: false`, which is `lambda_UV = 1` here), eta_D = 0.75,
  eta_V = 0, charge and colour neutral, beta equilibrium, T = 1 MeV,
  mu = 500 MeV. It gives, in the 2SC phase,

      M_u = 9.7004, M_d = 8.9190, M_s = 243.108, Delta_3 = 95.4995,
      mu_Q = -62.305, mu_8 = -1.41814, Omega = -324.791, n_q = 4.46663 fm^-3

  against this implementation's (9.73, 8.90), M_s = 243.13, Delta_3 = 95.50,
  mu_C = -62.27, n_B = 1.4887 = n_q/3, P = 324.75. The unpaired row agrees the
  same way (9.8432, 8.5534, 265.578, mu_Q = -34.195, P = 302.16 against
  9.84, 8.55, 265.59, -34.20, 302.12). **The (|top|^2 - |bot|^2) sign this code
  uses is the one the module uses; the specification's (11.96, 7.65) is not
  reproduced by either.** The identity n_B = dP/dmu_B and the module now agree.

  The same run confirms the mu_8 normalisation of `eos/general/pairing.py`
  numerically: the module reports -1.41814 where this code reports -2.46, and
  -2.46/-1.41814 = 1.7346 against sqrt(3) = 1.7321. The module computes in the
  FULL-lambda_8 convention its own paper prints halved.

- **CLOSED: the CFL branch disagreed with the MUSES module, and the spectrum
  was why.** Against the same build, parameter set `rg_njl1`, neutral
  beta-equilibrated matter with leptons at T = 1 MeV, the 2SC branch agreed to
  1e-4 in P at mu = 420, 460 and 500 MeV while CFL was 16.0 %, 9.0 % and 5.7 %
  too high, with phi_u = phi_d only 0.27-0.34 of the module's. The cause was
  the QUASIPARTICLE SPECTRUM: `eos/general/pairing` solved the free Dirac
  problem first and paired the on-shell modes in an 18x18 Bogoliubov-de Gennes
  problem, which drops the particle-antiparticle mixing the gap induces. That
  omission is controlled by the MASS MISMATCH of the pair -- exact at equal
  paired masses, wrong by MeV when a light quark pairs with a heavy one -- so
  it was invisible in 2SC (u with d) and 6-16 % in CFL (both with s).

  The module now diagonalises the full Dirac basis (36 states, six 4x4 blocks
  and one 12x12; Ruester et al., PRD 72, 034004 (2005), Appendix A). Every
  branch then agrees with the module to about 1e-6 in P, and the 2SC -> CFL
  transition lands at mu_B = 1380.3 MeV with n_B jumping 3.72 -> 4.68 n_0,
  which is the module's own answer and Kunkel et al.'s published 3.7 -> 4.7
  n_0. The 9 % offset is gone. `output/njl_muses/` holds the slices this was
  measured against.

- **The 't Hooft--diquark cross-term is omitted and eta_D absorbs it.** The
  determinant term expanded in the presence of diquark condensates generates a
  term coupling |Delta_eta|^2 to the quark-antiquark condensates. Ruester et
  al. state it explicitly and neglect it; SRP absorb it into their diquark
  coupling; Kunkel et al. do not include it. Baym et al. (arXiv:1707.04966) DO
  carry it, with a coupling K' ~= K from the Fierz transformation, and their
  form is stationarity-consistent (the apparent K'/2 versus K'/4 mismatch
  between Omega_cond and the two channels is required, not a typo). So a
  coefficient is available if it is wanted. It is not implemented here, which
  means eta_D = G_D/G_S must be READ as an effective coupling that has
  absorbed it -- any paper using this code should say so. Adding it is
  Baym's Eq. set, not an invention; what it would change is that it raises
  M_i and REDUCES the effective pairing strength H -> H - (K'/4) sigma_i, with
  sigma_i negative in the broken phase, so it encourages coexistence of the
  chiral and diquark condensates.

- **The octet vector coupling eta_V8 is constant only.** `Parameters` raises
  `NotImplementedError` for eta_V8 != 0 with `vector_form` 'power_law' or
  'gluon_exchange'. A density-dependent octet -- the per-flavour version of the
  gluon-exchange form, whose O(alpha_s) exchange energy is a sum over flavours
  -- is the natural extension and needs its own rearrangement term per
  flavour. Until then a run with a running singlet has no octet.

- **The octet's axial-vector partner is not in the vacuum fit.** Chiral
  symmetry pairs the octet vector channel with an octet axial-vector one. It
  has no mean field in matter, so the equation of state is complete without
  it, but in vacuum it mixes the pion with the a_1 and so moves f_pi and m_pi
  for a given (G_S, Lambda). The RKH fit is kept as published and the mixing
  is neglected, as in Ferreira et al. [arXiv:2105.06239]; a consistent refit
  would make eta_V8 a tier-1-coupled parameter.

- **The trapped muon lepton family is not a conserved charge.**
  `beta_eq_neutrino_trapped` takes (n_B, Y_Le, T) only; passing Y_Lmu raises.
  The muon SPECIES is fully available through `SpeciesFlags(muons=True)` and
  is populated in beta equilibrium above mu_e = m_mu. What is missing is the
  second lepton-family constraint and the mu_numu unknown that goes with it.
  This is the same gap alphabag has, and closing it is one more row and one
  more unknown in `_charge_rows` plus the muon-neutrino block in
  `lepton_block`.

- **`eos_response` implements only the `equilibrium` freeze.** The composition
  freezes of CLAUDE.md section 5 -- held Y_i, held Y_C -- and the one this
  model adds, held Delta, are not wired, and neither is the susceptibility
  matrix chi_ab. The gap freeze is the interesting one: holding Delta against
  its own gap equation while the density is perturbed is what a sound wave
  faster than the pairing-relaxation timescale would see, and there is no
  reason to expect it to equal the equilibrium value in a gapped phase.
  Everything returned is a finite difference along a re-solved sequence, which
  is the reference flavour; there is no accelerated flavour and none is owed.

- **A cold start stops converging around n_B = 2.1 fm^-3.** `default_guess`
  builds mu_B from the free massless relation, which knows nothing about a
  cutoff and therefore cannot see mu_B running away as the density approaches
  the saturation ceiling at 2.881 fm^-3. A warm-started sweep reaches
  2.82 fm^-3 without trouble (`verify/check_saturation_density` does exactly
  that), so this bites only a caller asking for a single high-density point
  cold. The fix is a guess that inverts the CUT density integral rather than
  the free one.

- **The mixed adapter runs a full internal solve per call, and may not cache
  its seed.** Unlike vMIT or alphaBag, whose thermodynamics is explicit in mu,
  `njl_phase.thermo` closes a Newton system (three masses, the free gaps, the
  two colour potentials, Sigma_V) at every call: about 0.15 s unpaired and
  several seconds paired. The mixed residual calls the adapter once per
  evaluation and is finite-differenced, so a window search is thousands of
  calls. `seed_cacheable=False` makes it worse and is nonetheless correct --
  the seed chooses the chiral branch, so caching it would change which state
  is found, not how fast.

  Consequences today: `test/mixed/test_njl_pair.py` locates its window once,
  on a coarse grid with `refine="bisect"`, and pins the finite-temperature
  behaviour with a single mixed solve rather than a second window search; and
  a CSC window is not attempted at all. What would fix it is a cheap analytic
  `jacobian_block` for this phase (the `Phase` contract already has the slot,
  and it is optional by design), or a seed cache keyed by the BRANCH rather
  than forbidden outright -- which needs a way for the adapter to say which
  chiral branch a seed belongs to. `eos.mixed.branches` does the second for
  its own windows: a held pattern IS the branch, and its seed is the field
  vector of that branch's own solved row nearest the engine's `n_B_guess`
  (the `_seed` of `njl_phase.branch_rows`). Measured on the `rg_njl1`
  2SC|CFL window at T = 0, eta = 1: 0.10 s per call against 0.22 s cold, and
  the chi = 0 boundary in 20 s against 38 s. Performance work is profile-driven and
  comes after correctness (CLAUDE.md section 6); this entry is the profile.

- **The pairing sector is the reference flavour only; there is no fast one.**
  A paired point diagonalises a batch of 18x18 matrices at every quadrature
  node and every residual evaluation, which makes a four-pattern enumeration
  at one (n_B, T) take a few seconds against a few tenths for the unpaired
  model. That is the honest cost of the general path, and the 2SC closed form
  of `eos.general.pairing.twosc_dispersion` is already there as the obvious
  fast path for the one pattern that has one -- it is used as a unit test of
  the general path but is not yet wired as a production shortcut. Doing so is
  a `backends/` job by CLAUDE.md section 9, and it comes after correctness.

- **The dilaton / colour-dielectric graft is not implemented.**
  docs/njl_csc_implementation.md section 10 works out four graft points for
  coupling a colour-dielectric field to the NJL four-fermion interaction and
  finds that exactly one of them works (Variant II / Graft D: chi dresses the
  medium term only, with a D2 chain-rule source, B_g, p = 1, q in {0, 1}). It
  also records that there is NO published model doing this -- every dielectric
  quark-matter paper pairs the dielectric with a linear sigma model instead --
  so it would be new work, and that it is untested for transition order,
  pairing coexistence and finite temperature. Parked with that section cited.

- **The CFL branch is the least robust of the enumerated patterns.** It is
  electrically neutral without electrons, so its seed puts mu_C at zero
  (docs/njl_csc_implementation.md section 6.3 records that an electron-bearing
  seed converges to a spurious point with an 11% flavour-density spread), and
  with that seed it converges cleanly at the densities tested here and wins on
  free energy at eta_D = 0.75. What is not done is a Ginzburg-Landau-informed
  seed, which is what the specification asks for and what would make the
  branch reliable across a whole table rather than at the points checked.

### ccdm
- **A note on where this model's integrals came from.** `eos.ccdm` does not
  implement its own Fermi integrals: the split-panel Gauss-Legendre ideal gas
  it shares with `eos.njl` was lifted into `eos.general.fermi_gauss` when this
  model was written, and the pattern declarations into `eos.general.pairing`,
  so that neither model carries a copy (CLAUDE.md section 7). Both moves are
  bit-exact no-ops for NJL -- `test/baseline/njl.npz` reproduces at
  rtol = 1e-10 across them. `test/general/test_fermi_gauss.py` is the
  validation against JEL that section 7 requires of an alternative
  implementation.

- **The `fixed_YC_YS` mode at Y_S = 0 does not converge**, and the cause is
  the cross-cutting degeneracy of this document's first entry rather than
  anything specific to this model: once M*_s rises above mu*_s the strange
  density is identically zero at T = 0, the strangeness row is satisfied for a
  whole RANGE of mu_S, and that column of the Jacobian vanishes. The solve
  stalls on the threshold with mu_S wherever its path reached. `eos.njl` shows
  the same thing at n_B = 2.0 fm^-3. Seeding mu_S on the strangeness-
  SUPPRESSING side (`solver.default_guess`) shortens the path to the
  degeneracy but cannot close it; closing it means deciding what the API says
  when a conserved charge is carried by no populated species, which is the
  decision that cross-cutting entry is waiting on. Non-convergence is a return
  value, so a sampler can score the point and move on.

- **`ccdm_phase` RAISES below the quark onset, and a mixed solve whose path
  wanders there stalls.** The confined branch is excluded from the adapter's
  default enumeration because its pressure is identically zero -- it is the
  vacuum, and in a hybrid construction the hadronic phase is what occupies
  that side of the transition. The consequence is that below the onset the
  adapter has nothing to return and raises, so the mixed engine meets an
  exception rather than a smooth boundary; since the mixed residual is
  finite-differenced, the Jacobian is then undefined and the solve reports
  "not making good progress".

  Measured on DID+CCDM at T = 30 MeV, beta equilibrium: the CCDM phase
  converges at no enumerated branch for mu_B below about 1400 MeV, and the
  mixed solve consequently fails for n_B in roughly 1.3-1.8 fm^-3 while
  succeeding at 0.9, 1.1 and 2.0. The WINDOW still locates correctly
  (0.711 -> 2.189 fm^-3 at T = 30 against 0.711 -> 2.261 at T = 0), because
  the probe only needs points where the solve succeeds. At T = 0 the same
  band solves, which is why `test/mixed/test_ccdm_pair.py` can use the window
  midpoint there and picks points either side of the band at T = 30.

  Restricting to a single branch does NOT fix it -- tried, and it does not --
  so this is the domain boundary itself, not the branch-choice discontinuity
  it first looked like.

  Closing it means deciding what a quark adapter should return below its own
  onset. Returning the confined vacuum (n_B = 0, P = 0) would make the
  adapter total and let the engine push back up, at the risk of the solver
  settling on spurious chi -> 0 states; raising, as now, keeps every returned
  block a real deconfined state. The other quark adapters here never face the
  choice because they have no confinement and so no domain boundary. This is
  the first adapter that does, and the decision wants more thought than a
  session that was adding a model.

- **The onset DENSITY is not located by this model, only by `eos.mixed`.**
  The deconfined branch's pressure crosses zero very close to where the branch
  itself terminates -- the crossing moves from about 1.34 to 1.38 fm^-3
  between B_g^(1/4) = 150 and 190 MeV -- so a grid scan for the crossing finds
  one parameter point's onset and falls off the end of the branch for the
  other. `verify/check_glue_scale_stiffens` therefore tests the robust
  statement of the same physics (a larger B_g costs pressure at fixed density)
  and section 6.5 of the specification says the same thing: locate transitions
  by root-finding on pressure differences, never by an argmin over a scan
  grid. That root-finding lives in `eos.mixed.boundaries`.

- **The dilaton gradient and finite-size terms are absent.** This is a bulk,
  homogeneous mean field, so surface tension, curvature and the finite-size
  physics of a strangelet or of a mixed-phase droplet are outside it. The
  Lagrangian carries (d phi)^2 and the model does not; anything that needs a
  droplet needs it added.

- **The de Carvalho contact coupling h(phi) is NOT used for G_D**, and that is
  a decision rather than an omission (section 10 of
  docs/ccdm_implementation.md). Their construction is sound and is *why*
  L_pair is a legitimate leading term rather than an ad hoc addition -- write
  the confining field as chi_bar + delta chi, integrate out delta chi at
  Gaussian order, and a contact interaction of range 1/M_chi falls out, an
  inverse glue mass the model already carries. Translated into this model's
  variables the coupling costs no new parameter (phi_0 cancels identically).
  But what it predicts is h/G_D^Fierz ~ 3e-4 in the deconfined branch and
  ~1e4 in the confined one: negligible where the quarks are light and enormous
  where they are heavy, which removes pairing from the deconfined phase where
  a star's core lives and would condense a diquark in the confining vacuum.
  It carries q = 4 at p = 1, violating the q <= p criterion. What is shipped
  instead is the mildest dielectric dressing, G_D -> G_D/chi^q with
  q in {0, 1} as a declared discrete choice.

- **g_s, gbar_omega and n_c are not pinned by the specification.** g_q = 3.0
  IS -- its section 10 table quotes M*_(u,d) = 826 MeV at phi_bar = 0.90 and
  1531 MeV at 0.95 in the confined branch, and both invert to 3.00 -- and
  B_g^(1/4) = 150 with m_sigma = 550 are its stated baseline. The other three
  are shipped at documented mid-prior values (3.0, 4.0, 1.0 fm^-3) and
  `parameters.py` says so rather than presenting them as measurements. G_D was
  calibrated in this session to the specification's 20-150 MeV gap window.
  A real calibration against neutron-star data is the work.

  Note one consequence of the shipped n_c = 1.0 fm^-3: the vector interaction
  energy W = (1/2) m_omega^2 omega_0^2 PEAKS at n_B = n_c and falls beyond it,
  so Sigma_V changes sign there and is -118 MeV at n_B = 1.5 fm^-3, putting
  -532 MeV/fm^3 into P. That is a property of the specification's coupling
  form, not of the implementation, but it means the shipped point sits right
  on the turnover and a calibration should move n_c rather than inherit it.

- **`eos_response` implements only the `equilibrium` freeze.** The composition
  freezes (held Y_i, held Y_C, held Delta, held fields) and the susceptibility
  matrix chi_ab = dn_a/dmu_b are not wired; holding a composition needs the
  species fractions carried through the solve as constraints, and holding the
  gaps or the fields needs them fixed against their own equations. Asking for
  one raises. `eos_response` DOES return `branch_changed`, because this model
  has a first-order transition and there is no way to see from a sound speed
  alone that its stencil straddled one.

- **The muon lepton family is not a conserved charge here.**
  `beta_eq_neutrino_trapped` takes (n_B, Y_Le, T) only; Y_Lmu raises. The muon
  SPECIES is available through `SpeciesFlags(muons=True)`, and in this model's
  deconfined matter it is never populated anyway: three-flavour quark matter is
  nearly charge neutral by itself, so mu_e comes out around 47 MeV at
  n_B = 1.5 fm^-3 against m_mu = 105.7. The same gap as in `eos.njl`.

- **`ccdm_phase` has no `frozen_thermo`**, so the frozen-composition responses
  raise for any pairing that includes it -- the same gap as `njl_phase` and
  `alphabag_phase`, and for the same reason: the model exposes no
  thermo-at-given-densities surface.

- **No `backends/`.** The reference NumPy path is the only one. A paired solve
  diagonalises an 18x18 matrix at every quadrature node and the branch times
  in `test/mixed/test_ccdm_pair.py` show where that lands; if paired hybrid
  tables are actually wanted, that is the thing to profile first. Nothing has
  been profiled yet, so nothing is written (CLAUDE.md section 6: performance
  work comes after correctness).

### general
- **The JEL fit does not converge back to the exact T = 0 closed form.**
  `solve_fermi_jel` switches branches at T != 0 and the answer steps
  discontinuously, then stays at that offset as T falls: between -6e-5 and
  +7e-6 relative in n and eps, flat from T = 1e-3 MeV down. A T -> 0
  continuity check therefore has a floor near 1e-4 relative. The T = 0 branch
  is kept exact: routing everything through the fit for smoothness would move
  every frozen number to buy 1e-5 of cosmetic continuity.
- Most of the thermal meson gas is missing from `general/particles.py`, so it
  cannot be summed as species. `pi+`, `pi-`, `pi0`, `K+`, `K-`, `K0` and `eta`
  are registered; `K0bar`, `eta'` and the whole vector nonet (`rho+-0`,
  `omega`, `phi`, `K*`) are not. Because `PhaseThermo.assemble` derives n_C and
  n_S from the species table, a gas listed in `densities` would land in the
  charge totals automatically — which is exactly what §2 wants and what the
  baryons-only bug class keeps coming from. Until the entries exist, the gas
  reaches the totals through `assemble`'s `extra_charges` argument instead: a
  second summation, correct today because `thermal_meson_charges` is
  validated, but a second path all the same. Adding the entries retires the
  argument. Watch the sign convention when doing it: S = +1 per s quark, so
  K+ = u sbar has S = -1 and K0bar = dbar s has S = +1. The check that the
  entries are right is that summing C_i n_i over the gas reproduces
  `thermal_meson_charges`.

- `fermi_integrals.py:518,524` holds the ONE unbounded loop in the package.
  Section 6 requires every solver to have a bounded iteration count, and a sweep
  of `eos/` found exactly these two `while` loops with no counter: the bracket
  expansion inside the inverse `n -> mu` solve, which multiplies `mu_hi` by 1.5
  until `n_hi >= n_target` and halves `mu_lo` until `n_lo <= n_target` before
  handing the bracket to `brentq`. Recorded rather than left silent, and recorded
  with its measurement: the growth is GEOMETRIC, so from any finite start the
  bracket clears any representable target in a few dozen iterations and a hang is
  practically unreachable -- which is why this has never been observed to bite. A
  non-finite or NaN `n_target` is the shape that would spin, and the caller-facing
  fix is a counter that returns non-convergence rather than a bound that happens
  to be large. The change rides with the T = 0 entry-point work on the same file.

- **CLOSED: `gapless_momenta` bracketed on one function and rooted on
  another.** Its brackets come from the count of NEGATIVE EIGENVALUES changing
  across a scan interval -- the robust criterion, and the one its own docstring
  argues for, since a branch can touch zero without crossing -- but the root
  was then located by `brentq` on `_nearest_branch`, the signed eigenvalue
  closest to zero. The two disagree whenever two branches cross inside one
  interval, or the nearest branch changes identity across it: the count says a
  crossing is in there, the nearest branch does not change sign, and Brent
  raises `ValueError: f(a) and f(b) must have different signs`. That escaped as
  an exception from deep solver code all the way out of a table build -- found
  when a mixed sweep over an `eos.njl` 2SC/CFL pair died on it, which is a
  public boundary returning a traceback where CLAUDE.md section 6 requires a
  status. A BREAKPOINT IS NOT A PHYSICAL QUANTITY: these momenta split the
  pairing quadrature, so where the nearest branch does not bracket, the
  midpoint of an interval one scan spacing wide is used instead, and the
  accurate Brent path still serves every case that does bracket.

### mixed
- **`branch_table` (the stable equation of state across N branches) leaves
  five things out.** Each one is a loud refusal or a flag on the line, never
  a silent skip:
  - **Three or more coexisting phases.** The engine mixes two. By the Gibbs
    phase rule, up to (number of global charges) + 1 phases coexist at fixed
    T: two in neutrinoless beta equilibrium at eta = 1, three at eta = 0 or at
    fixed Y_C, and more with trapped neutrinos or fixed Y_S. Overlapping
    windows are such a region. The line is reported not deliverable, naming
    the phases and the span, and an eta key naming three branches raises.
    - **Closing it** means generalising `eos/mixed/solver.py` from the two
      positions (H, Q) to N: one slot potential per phase, N - 1 volume
      fractions, per-phase mu_C and local electrons; N - 1 pressure rows; and
      `assemble`, `result_from_root` and `composition_row` over N.
    - **Gate:** N = 2 must stay bit-identical (test/baseline, the mixed
      suite).
    - **Shape of the answer:** at a triple point of a two-global-charge mode
      (beta eq, eta = 0) mu_B and mu_C are pinned by P_A = P_B = P_C, so the
      three-phase stretch is a constant-P segment with fractions linear in
      n_B. At 0 < eta < 1 it is not.
    - **Only declared branches take part.** Neumann, Buballa and Oertel,
      Nucl. Phys. A 714, 481 (2003) [hep-ph/0210078], find us/ds-paired
      components (`2SC_ds`, `2SC_us`, `sSC` here) inside globally neutral
      CSC mixtures, so a Gibbs construction should list those patterns
      among the branches.
  - **The 2SC|CFL window is constructed only in neutrinoless beta
    equilibrium at eta = 1.** These are `rg_njl1` with csc at T = 0, and
    every failure below comes back flagged rather than as a table:
    - **What builds:** beta equilibrium at eta = 1, quark-only and next to
      DD2. The DD2|2SC transition builds at any eta (0, 0.3, 1 measured).
    - **Beta eq, eta = 0.** The walk from inside the window stops at
      n_B = 0.55 (chi = 0.07) and 0.65 (chi = 0.42) with no mixed solution
      beyond either, although a fixed-chi solve from the crossing does reach
      chi = 1 at n_B = 1.101. About 27 minutes before it gives up.
    - **fixed_YC, Y_C = 0.1, leptons, eta = 1** (T = 0 and T = 10 MeV): no
      mixed state inside the crossing's jump n_B 0.706 -> 0.838, with every
      self-neutral declaration tried.
    - **Diagnosis.** At the mixture's potentials the CFL component is a
      GAPPED insulator (Delta ~ 180-200 MeV, n_C/n_B ~ 1e-11), while the pure
      CFL branch at Y_C = 0.1 is gapless and charged. So the CFL phase
      changes character inside the window, and one CFL `Phase` cannot follow
      that. Gibbs mixtures of colour-superconducting phases need more
      components than two (Neumann, Buballa and Oertel, above).
    - **The likely fix** is gapped and gapless CFL as two declared branches,
      together with a construction over more than two of them.
  - **An entropy-per-baryon axis raises.** A window is located at fixed T;
    at fixed S/n_B the coexistence equates T across the phases, so this
    needs an outer solve for T around the window as well as around each
    pure point.
  - **A branch that does not reach the top of the grid is not found.** The
    NJL and CCDM `branch_rows` walk down from the top density
    (`eos.njl.table.branch_ladder`) and stop at the first density that
    fails. A pattern existing only in the middle of the range (a gap that
    melts at T > 0 above some density) comes back empty. Walking down from
    the first density where it exists would close this.
  - **Requested densities near the grid ends can come back `trimmed`.**
    Beyond the lowest top-of-grid g of all branches, an unseen branch could
    still win. The remedy is a wider grid, not a guess.
  - **A CCDM chiral branch is a SEED, not a checked label.**
    `ccdm_phase(..., branches=("partial",))` keeps a density only if its
    pattern is realised, but nothing classifies which chiral root the solve
    landed on. At (1.2, 1.5, 1.8) fm^-3 in beta equilibrium, csc off, the
    'partial' and 'restored' candidates return the same state to every
    digit. Two coinciding branches make no crossing, so no false transition
    is constructed, but a row may name the wrong one. The fix is a
    post-solve classifier.
  - **A first-order transition INSIDE one branch** (two stable stretches of
    one pattern: a chiral jump within `unpaired`) is flagged, not
    constructed. The two roots would have to be declared as separate
    branches, which needs a branch-consistent root selection at fixed
    potentials.
- **Three species sectors are refused by a quark adapter, and each is a
  wing/window mismatch rather than a missing model capability.** A phase's
  `wing_sweep` carries the caller's flags (its rows are stitched into the
  hybrid table as they stand); its `thermo` — the surface the mixture
  assembles from — is matter only and takes no flags. A sector the wing
  solves and `thermo` cannot match therefore reaches the wing rows and not
  the window rows, and the two segments meet at n_offset where chi = 1 and
  describe the same matter. So `alphabag_phase` raises on `gluons` and on
  `two_flavour`, and `vmit_phase` raises on `two_flavour`, rather than
  becoming that step (CLAUDE.md section 4: never a silent no-op).
  `alphabag_phase` also raises on `thermal_neutrinos`, which
  `eos.mixed.species.SpeciesFlags` refuses at the mixture level anyway.
  Closing any of them means adding the sector to the adapter's `thermo`
  — and, for `two_flavour`, to the analytic quark Jacobian block of
  `backends/jacobian.py`, which builds the s-flavour kappa unconditionally.
- Capability gaps of the shipped pairings, each a loud NotImplementedError
  naming the phase, never a silent skip: `alphabag_phase` has no
  `frozen_thermo` (alphabag exposes no thermo-at-given-densities surface, so
  the frozen-composition sound speed is undefined for any pairing that
  includes it); `sfho_phase`/`zl_phase`
  wings cold-start per point (add their models' own warm_start if a wing
  shows holes). abpr is structurally excluded as a mixed-phase quark
  adapter: a single common potential, so its charge block is rank one and
  (mu_C, mu_S) have no independent meaning.
- **CLOSED: the eta = 1 construction could not see a phase that neutralizes
  without leptons.** `neutral_phase` located neutrality by bracketing a SIGN
  CHANGE in `n_C - n_e` across `MU_C_SCAN`, and a colour-flavour-locked quark
  phase has no sign to change: the locking forces n_u = n_d = n_s, so n_C = 0
  at every mu_C, the residual is `-n_e(-mu_C) <= 0` throughout, and it reaches
  zero only at mu_C = 0 — a TANGENTIAL root, and one that sat outside the
  scan window (which stopped at -2 MeV) besides. So `locate_maxwell` on an
  `eos.njl` 2SC/CFL pair returned `exists=False` — no crossing, on a grid
  that brackets one — and the failure looked like "these parameters have no
  transition", which is the same value a genuine absence returns. The physics
  was never in question: the branches cross at mu_B = 1369.9 MeV, P = 163.4
  MeV/fm^3, n_B 0.583 -> 0.736 fm^-3, which is where the published transition
  of that set is (Kunkel et al., 1380.3 MeV and 0.595 -> 0.749). Only the
  bracket was. `neutral_phase` now scans mu_C = 0 as well and accepts a
  scanned point whose residual is within `NEUTRAL_TOL` (1e-8 fm^-3) as the
  root, taking the one closest to mu_C = 0 since a self-neutral phase carries
  no leptons; every transversal phase is still located by the sign change,
  unchanged. Pinned by
  `test/mixed/test_locate_maxwell.py::test_maxwell_finds_a_phase_that_neutralizes_without_leptons`.
  Worth knowing for what comes next: any phase that is neutral by
  construction hits this, so an `abpr` branch (CFL by definition, CLAUDE.md
  section 3) would have hit it too.
- The zl+vmit pairing's offset refinement can fail on coarse probe scans (a
  mid-window continuation gap between n_B ~ 1.1 and 1.9 at the shipped
  parameters): the mixed solve converges on either side but the probe steps
  are too large in between, so `locate_window` reports the honest
  `offset_unbracketed` instead of a wrong number. Needs pairing-specific
  probe tuning (a denser scan or a smaller first-step) when zl+vmit tables
  are actually wanted.
- The analytic Jacobian (`backends/jacobian.py`) covers only the normal slot
  layout, where chi is the unknown. The fixed-chi layout of
  `mixed_slots(..., fixed_chi=True)` — chi imposed, n_B unknown, used by
  `boundaries.solve_fixed_chi` to land on a phase boundary in one solve —
  runs on the solver's numeric Jacobian. The missing column is cheap (the
  n_B column is constant: -1/n_scale in the density row, -Y_X/n_scale in
  each conservation row, zero elsewhere, replacing the chi column), but a
  boundary location is a couple of solves per isotherm, so nothing profiles
  as needing it yet.
- (The entry claiming the hadronic phase adapter treated the thermal meson gas
  as a spectator in the charge and strangeness bookkeeping was WRONG, and is
  removed. `hadronic_phase` takes n_C and n_S from `assemble_octet`'s totals,
  which count the gas, and the mixed residual uses those totals throughout, so
  the engine has always agreed with dd2 and with CLAUDE.md §2. A comment in
  `phases.py` asserted the opposite and has been corrected; a test now pins
  the behaviour. Nothing moved.)
- `eos_response` implements two of the freezes CLAUDE.md §5 names:
  `'equilibrium'` (nothing held) and `'chi'` (the quark volume fraction held,
  and with it each phase's Y_C and Y_S). Two are not wired and raise:
  frozen per-species composition (all Y_i held, which for a hadronic phase
  with hyperons or Deltas is strictly stronger than holding Y_C and Y_S), and
  frozen conserved fractions with chi left free — which in a Maxwell window
  simply returns to the plateau, so it is only meaningful at eta < 1. The
  susceptibility matrix chi_ab = dn_a/dmu_b is not computed for the mixture
  either; the natural definition has to say whether it is taken at fixed chi.
- `eos_response(frozen='equilibrium')` returns nan outside the coexistence
  window. The mixed system still has a root there (chi runs negative or past
  one) but it is an analytic continuation, not the state — at eta = 1 it sits
  on the pressure plateau at every density. The physically continuous answer
  is the pure phase's own `eos_response`, and stitching the three into one
  curve is left to the caller; the engine does not dispatch across the
  boundary because that would mean importing model internals past the
  phase-adapter surface.
- `mixed_slots` activates the local and global lepton populations at exactly
  eta > 0 and eta < 1. Within about 1e-3 of an endpoint the just-activated
  population carries almost no weight, its potential is a near spectator and
  the Jacobian is near-singular, so a cold start can stall there. Interior eta
  on practical grids is fine; a near-endpoint eta needs a warm start from the
  eta = 0 or eta = 1 solution.

- The muon lepton family is not wired into the trapped mode: `mixed/api.py:81-84`
  raises `NotImplementedError` on a `Y_Lmu` condition, so
  `beta_eq_neutrino_trapped` takes (n_B, Y_Le, T) only. Recorded because it is
  the identical gap the other models already carry a ledger bullet for, and `mixed`
  was the one unit missing it -- not a different limitation, and not evidence
  that the engine is further along than the models it couples.

### astro/tov
- The fast backend returns a silently wrong tidal deformability when the table
  it is handed is not monotone in pressure. On the eta = 1 hybrid table, whose
  Maxwell plateau produced a few dozen round-off inversions of order
  1e-13 MeV/fm^3, it gave Lambda = 14 for a 0.94 Msun star where the scipy
  reference gave 2.8e6 — while M and R still agreed to 1e-4, so nothing else
  flagged it. CLAUDE.md §6 says non-convergence is a return value: meeting a
  non-monotone table is exactly that case and must come back as a status, not
  as a number. The cause has been removed upstream — `build_hybrid_table`
  now enforces §8 before the table is delivered — but the backend is still
  fragile to any other caller that hands it one.
- Crust table paths are absolute and machine-specific. A missing crust file
  currently degrades to no crust, which shifts M_max by ~1%; it must instead
  be an explicit argument with an informative error.
- The two TOV backends differ by about 2% in the tidal deformability on a
  hybrid EoS, and that difference converges with the resolution of the EoS
  table rather than with the central-density grid: doubling the density grid
  from 220 to 440 points takes the gap from 6.3% to 2.2% at eta = 1 and leaves
  M_max agreeing to 4e-4 Msun. Neither backend is wrong, but 2% is large for
  two integrators on the same table, and where the remaining difference comes
  from has not been chased down — the interpolation of eps(P) near the
  transition is the first suspect. `test/mixed/test_tov_backend_parity.py`
  pins the measured numbers.

- **There is no `eos/astro/tov/verify/` at all.** `ls eos/astro/tov/` returns
  `crust.py`, `rns_backend.py`, `rotating.py`, `solver.py`, `solver_fast.py`,
  `data/`, and the document pair -- no suite. Every other unit that carries
  physics has one, and this is the unit holding the integrator, the tidal
  deformability, the crust attachment and the RNS backend.

  What makes it more than a template gap: section 12 pins "the DD2 published
  NMP/**TOV** values" as golden ground truth, and only `test/` checks them, so an
  installed package has NO way to check that its TOV integration is right. The two gaps already ledgered just above -- the ~2 %
  two-backend disagreement in Lambda, and the fast backend's silent wrong answer
  on a non-monotone table -- both name numbers that were measured in `test/`, and
  neither has a suite inside the package to be re-run from.

  What the suite owes, if the section 8 gate is read for this unit: the delivered
  table check (P non-decreasing in n_B, 0 <= c_s^2 <= 1) before integration,
  backend parity between `solver.py` and `solver_fast.py`, the DD2 published
  M_max and R_1.4, and a crust-attached against crust-free comparison now that
  the tables ship in `eos/astro/tov/data/`.

---

## njl, ccdm: the T = 0 solve at a gapless ONSET, and near-gapless states at T > 0

OPEN, measured 2026-09-03. Two limits of the pairing solve remain after the
quadrature was given breakpoints at the zero-crossings of the quasiparticle
branches (`eos.general.pairing.gapless_momenta`), which is what made gapless
CFL converge at T = 0 -- before it, a fixed-Y_C = 0.1 table reported a
metastable 2SC at 98 of 100 points because the gapless CFL that minimised f
could not reach the gate.

1. **A 2SC state sitting exactly on its gapless onset at T = 0.** At fixed
   Y_C = 0, Y_S = 0 (n_d = 2 n_u, no leptons) the u-d pair is driven to
   Delta - delta mu ~ 0.1 MeV from n_B ~ 0.945 fm^-3 upward and stays there:
   the residual floors at 1e-6..1e-5, the candidate is dropped, and the table
   falls back to the metastable unpaired state (f higher by ~140 MeV/fm^3).
   The same points close at T = 1 MeV to 1e-11..1e-13. This is the g2SC
   regime; the homogeneous phase is chromomagnetically unstable there in any
   case, so what is missing is a construction, not a tolerance.

2. **Near-touching branches at T > 0.** A branch that comes within a few T
   of zero without crossing is a feature of width ~T that no panel breaks at.
   At T = 1 MeV, Y_C = 0, Y_S = 0, the 2SC residual lands at 2e-10..2e-9 --
   2 to 20 times the gate -- at 2 of 100 densities and the point falls back
   to unpaired. Breakpoints placed at the near-touch (below 25 T, located by a
   bounded minimiser) were tried and REVERTED: they exist only while a
   threshold holds, so they appear and disappear as the unknowns move, and
   they lost as many cold solves as they rescued warm ones.

Neither is a wrong number at the gate; both are a candidate that misses the
gate and a metastable one reported in its place. `converged = True` on every
row of a table is therefore not evidence the table is the ground state: check
P monotone and 0 <= cs2 <= 1 along the sweep, and read alternation between
patterns as a lost root rather than a transition.

---

## njl: the vacuum-pairing bound on eta_D is cited but never computed

OPEN, 2026-09-04. `docs/njl_csc_implementation.md` asks twice — section 10.5
and the tier-3 table of section 13 — for "the published bound on
eta_D = G_D/G_S beyond which the *vacuum itself* would pair", and the number
appears nowhere. The only bound recorded in the repository is `njl.md`'s
`eta_D < 0.765`, and that is Ivanytskyi's NONLOCAL model with a Gaussian
formfactor; it does not transfer to a local model with a three-momentum
cutoff, and at face value it would exclude the shipped `rg_njl1` set at
eta_D = 1.45 outright.

**This is a ceiling on a whole line of physics, not a loose end.** Song, Baym,
Hatsuda and Kojo [arXiv:1905.01005] Appendix C put eta_D >~ 1.4 from the
N-Delta splitting and QHC19 uses 1.35-1.65, while Yuan and Gao
[arXiv:2605.19657] find that absolutely stable CFL matter — the only route to
a Bodmer-Witten window that survives reading, since a positive bag raises E/A
as B^(1/4) — needs eta_D >~ 1.5. If the local bound sits near 0.765 then that
entire route is closed before any code is written; if it sits above 1.7 the
route is open and the sampler prior of section 13 should be widened.

**It is cheap to settle and needs no new code.** The question is whether the
gap equation has a Delta != 0 root at mu* = 0, T = 0 as eta_D rises, and
`thermodynamics._vacuum_pair_block` already evaluates the pairing block at
exactly that point. The counterterm must be carried: it vanishes at
lambda_UV = 1 but not at the default lambda_UV = 10, which is the scheme any
answer has to be quoted in. Neither `verify/` nor `test/njl/` asks the
question today.

---

## njl, general: the zero-pressure locator does not terminate on a paired branch

OPEN, measured 2026-09-04 (python 3.14.2, numpy 2.3.5, scipy 1.17.0, RKH set,
lambda_UV = 10).

**The gap.** `njl/verify`'s `_check_zero_pressure` runs two arms, both
unpaired. On a beta-equilibrium mode strangeness self-equilibrates and
mu_S = 0, so the invariant `E/A = mu_B + Y_S mu_S` collapses to `E/A = mu_B`
on both and the second term is never exercised in this model. It is exercised
in `eos.alphabag`'s suite, on a CFL surface where mu_S = 40.68 MeV, and
`locate_zero_pressure` is shared `general/` code, so the TERM is guarded; what
is unguarded is this model's own `point_at` closure -- its `quark_charges`
call and its `p.mu_S` -- in a paired state.

**Why the obvious fix does not work.** A third arm at `SpeciesFlags(csc=True)`
was written and withdrawn. Per-point cost is not the obstacle: a paired
`eos_point` at T = 0 costs 2.4-3.0 s against 0.04-0.1 s unpaired, so a scan
plus a refinement should be about a minute. The obstacle is the REFINEMENT.
Measured pressures on the paired branch bracket the surface cleanly --

    n_B [fm^-3]   P unpaired      P csc
    0.20          -6.219          -6.053
    0.35          -6.228          -6.360
    0.50          +37.633         +35.354

-- and yet `locate_zero_pressure` did not return in 10 minutes on
`n_lo = 0.20, n_hi = 0.60, n_scan = 9`, nor in 3.5 minutes on the tight
bracket `n_lo = 0.35, n_hi = 0.50, n_scan = 4`, where the four scan points
alone are 12 s. So it is Brent, not the scan.

**The likely cause, stated as a hypothesis and not verified.** With `csc` on,
each `eos_point` enumerates the pairing patterns and returns the max-P
envelope. The winning pattern changes with density -- 2SC below, CFL above --
so the envelope Brent is handed is only piecewise smooth and may step at the
crossing. `brentq` on a function with a jump inside its bracket bisects
towards the discontinuity and never meets `xtol`, at 2.4-3.0 s per
evaluation. If that is right the fix belongs in `eos.general.zero_pressure`
(an iteration cap, and a root returned with a status when the bracket cannot
be closed -- CLAUDE.md section 6 makes non-convergence a return value), not in
any model, and it would let the paired arm come back.

**What this does not say.** The unpaired arms pass, at max_error = 1.0e-15,
and reproduce the published number: E/A = 1102.02 MeV at n_B = 0.3824 fm^-3
for the RKH set, against Buballa's 1102 MeV at 2.25 n_sat (Phys. Rept. 407,
205 (2005), section 3.3.2). Y_S = 0 on both arms, so the surface sits below
the s quark's threshold and the three-flavour call returns the two-flavour
number -- which is the behaviour `eos.general.zero_pressure` documents.

### njl — `TableSpec.solve_nodes` outside beta equilibrium

`solve_nodes` (the fast table mode, `eos.njl.table.build_fast_table`) answers
`beta_eq_neutrinoless` on a temperature axis and nothing else.

A branch is interpolated as a cubic Hermite spline of P(mu_B) whose slope is
the solved n_B, which needs dP/dmu_B = n_B to hold ALONG THE SWEEP. Gibbs-Duhem
at fixed T gives dP = n_B dmu_B + n_C dmu_C + n_S dmu_S + (lepton terms), and
only beta equilibrium kills the remainder: mu_S = 0, the leptons are tied to
the matter by mu_C + mu_e = 0, and neutrality makes n_C = n_e, so the charge
terms cancel identically. A fixed-Y_C sweep breaks it even with neutralizing
leptons — there mu_C is an independent unknown and mu_C + mu_e = 0 is exactly
what does not hold; trapping gives mu_C + mu_e = mu_nue instead; fixing Y_S
adds a live mu_S term. Measured on a 13-point 2SC sweep at T = 0,
|dP/dmu_B / n_B - 1| is 4.0e-4 in beta_eq_neutrinoless against 3.0e-2 to 6.9e-2
in the other four, which is percents in P — so `build_fast_table` raises
naming the mode rather than returning a table that looks fine.

An `SnB` axis is refused for two reasons: it puts an outer solve for T around
every node, a second continuation the branch ladder does not carry, and the
identity above holds at fixed T rather than at fixed S/n_B.

Lifting either would mean carrying the other conjugate pairs in the spline —
n_C against mu_C, n_S against mu_S — which is a multivariate interpolation and
a different piece of machinery. `solve_nodes=None` solves every mode and every
axis exactly, as it always has.

---

## njl, ccdm: where the asymmetric pairing sector wins is not known

`DEFAULT_PATTERNS` enumerates `unpaired`, `2SC` and `CFL`. The asymmetric
seeds — `uSC`, `dSC` and `free` — are requestable and not enumerated, because
`realised_pattern` can never return `'free'` (so that candidate can never seed
the next density and is re-hunted cold at every point of every sweep), and
because `uSC` and `dSC` reach the same states more cheaply and CAN be cached.

**What is measured.** On `eos.njl`, `Parameters.named("rg_njl1")`,
`beta_eq_neutrinoless`, every candidate solved cold and alone at 12 points over
T = 0, 30, 50 MeV and n_B = 0.8–2.0 fm^-3: no asymmetric state wins anywhere.
`dSC` converges as a real state throughout, losing to `CFL` by 57–114
MeV/fm^3. In 11 of the 12 points every asymmetric state the `free` seed reached
was reached by `uSC` or `dSC` as well, more cheaply and converging where `free`
did not; in the twelfth it found a uSC state neither did, losing by 95.7
MeV/fm^3.

**What is NOT measured, and is the gap.** Gholami, Hofmann & Buballa, PRD 111,
014021 (2025) — the model `eos.njl` implements by default — find the
RG-consistent phase diagram melts CFL in a **dSC** pattern. Melting is a
finite-T phenomenon and **that region is not inside the box above**: at T = 50
MeV, n_B = 0.8 fm^-3 CFL has already lost, but to `2SC`, not to an asymmetric
state. So the measurement bounds nothing about the melting pattern. Nothing
above varies `G_D`/`eta_D` or `m_s` either, which is the other axis uSC/dSC are
argued on.

**On `ccdm` an asymmetric state DOES win, and there the named seed is the
unreliable one.** `Parameters.default()`, `csc=True`, beta equilibrium, every
candidate solved cold and alone at T = 0, 30, 50 MeV and n_B = 1.3–2.5 fm^-3:
at T = 50, n_B = 1.3 uSC beats 2SC by 0.20 MeV/fm^3 (1720.398 against
1720.601), and the three-pattern default reaches it only because its CFL
candidate lands there. At T = 30 the named `uSC` seed collapses (to unpaired
or 2SC) at n_B = 1.3, 1.6 and 2.0, where `free` reaches uSC states that no
named seed does; those lose by 4.3–8.5 MeV/fm^3, so the delivered rows do not
move, and the three- and four-pattern defaults return the identical state and
f at all twelve points. So whether the named seeds dominate `free` has a
different answer per model.

**What closing it takes.** A T-scan at fixed n_B carried until CFL stops
winning, with `uSC` and `dSC` enumerated, recording what it melts INTO; then a
decision on whether those two join `DEFAULT_PATTERNS`. One precondition:
`eos.njl.solver._left_layout` drops a candidate that left its layout only for
`("2SC", "CFL")`, so a `uSC` or `dSC` candidate that falls to 2SC is currently
kept and competes — which makes the reported `pattern` label unstable between
tied candidates. That filter must widen before either could be a default.

**Until then**, a caller studying the asymmetric sector passes
`patterns=("unpaired", "2SC", "CFL", "uSC", "dSC")`, adding `"free"` for the
masks no pattern names (`sSC`, `usSC`, `dsSC`, unequal-gap states).
