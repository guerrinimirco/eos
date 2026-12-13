# NJL — three-flavour Nambu–Jona-Lasinio quark matter, with colour superconductivity

`njl.tex` is the same description written for LaTeX, with the bibliography;
this file carries the same physics in Markdown, with the equations in math
mode. Either one alone is enough to reproduce the model. The implementation
specification both follow is `docs/njl_csc_implementation.md`, which is the
authority wherever it and a document differ; where a document and the source
differ, **the source decides**.

---

## 0. Orientation: reading this model from a bag model

If the quark models you already know are `eos.vmit` and `eos.alphabag`, this
section is the map. Everything below is the same physics written out; nothing
here is a shortcut past it.

A bag model *declares* the things that NJL *derives*. That is the whole
difference, and it is why NJL costs a root find where vMIT costs a formula.

| quantity | `vmit` / `alphabag` | `njl` |
|---|---|---|
| quark masses | parameters $m_u, m_d, m_s$, constant | $M_u, M_d, M_s$ **solved** from a gap equation at every point; they fall from $\sim\!368$ MeV to $\sim\!m_f$ across chiral restoration |
| bag constant | an input $B$ | **derived**: $B_\mathrm{eff}$ is a vacuum pressure difference, reported, never set |
| pairing gap | `alphabag`: an input $\Delta_0$, with a BCS $\Delta(T)$ imposed | $\Delta_1,\Delta_2,\Delta_3$ **solved** from three gap equations |
| pairing pattern | `alphabag`: `cfl` is a *mode* the caller picks | an **outcome**: every candidate is solved, and the largest $P$ at fixed potentials (§20) or the lowest $f$ at fixed density (§12.5) picks the winner |
| colour neutrality | not present (CFL is neutral by construction) | two extra unknowns $\mu_3,\mu_8$ and two extra rows $n_3 = n_8 = 0$ |
| momentum integrals | to $\infty$ | **cut** at $\Lambda$ (vacuum) and $\Lambda_\mathrm{UV}$ (medium) |
| Dirac sea | absent — renormalised into $B$ | explicit, in closed form, and subtracted at the vacuum |
| vector repulsion | `vmit`: $V = a\,\hbar c \sum_q n_q$, one constant $a$ | $\Sigma_V = \mathrm{d}W/\mathrm{d}n_q$, with $G_V$ optionally a function of the density |
| unknowns per point | 2–4 | 3 (unpaired, no vector, at fixed potentials) to 12 (CFL, trapped, with vector, at fixed density) |
| cost per point | microseconds | milliseconds to seconds, measured in §24 |

Two consequences worth internalising before reading further.

**There is no “quark gas plus a correction”.** In `alphabag` the CFL phase is
the unpaired gas plus an analytic $\Delta^2\mu^2$ term. Here the paired phase
is a *different spectrum*: the gap mixes particles with holes, the
quasiparticle energies come out of a matrix diagonalisation at every momentum,
and the pairing piece of $\Omega$ is the difference between that spectrum and
the unpaired one. The `alphabag` form is the weak-coupling limit of it.

**A “bag constant” in the NJL literature is one of three different numbers.**
See §16; the numbers differ by well-defined terms and comparing them blindly
is a 20–25 % error.

---

## 1. The model: the Lagrangian, term by term

A contact interaction of the three light quarks, treated at mean field: the
scalar channel that breaks chiral symmetry, the 't Hooft determinant that ties
the three flavours together, a colour-antitriplet diquark channel that
condenses into a colour superconductor, and a vector channel whose repulsion
sets the high-density stiffness.

$$
\begin{aligned}
\mathcal{L} =\;& \bar q\,(i\,\partial\!\!\!/ - \hat m)\,q \\
&+ G_S \sum_{a=0}^{8}\Big[(\bar q\,\tau_a\,q)^2 + (\bar q\,i\gamma_5\tau_a\,q)^2\Big] \\
&- K\Big\{\det\nolimits_f\big[\bar q\,(1+\gamma_5)\,q\big] + \det\nolimits_f\big[\bar q\,(1-\gamma_5)\,q\big]\Big\} \\
&+ G_D \sum_{\eta}\big(\bar q\, i\gamma_5\,\epsilon_\eta\,\lambda_\eta\, C\,\bar q^{\,t}\big)\big(q^{t}\,C\,i\gamma_5\,\epsilon_\eta\,\lambda_\eta\, q\big) \\
&- G_V\,(\bar q\,\gamma^\mu q)^2
 - G_{V8} \sum_{a=1}^{8}\Big[(\bar q\,\gamma^\mu\tau_a\,q)^2 + (\bar q\,\gamma^\mu\gamma_5\tau_a\,q)^2\Big] .
\end{aligned}
$$

$\hat m = \mathrm{diag}(m_u, m_d, m_s)$ are the current masses, $\tau_a$ the
flavour Gell-Mann matrices with $\tau_0=\sqrt{2/3}\,\mathbb{1}$,
$\epsilon_\eta$ and $\lambda_\eta$ the antisymmetric flavour and colour
generators ($\eta = 1, 2, 3$), and $C = i\gamma^2\gamma^0$ the
charge-conjugation matrix. Each line, with the reason it is there:

**The kinetic term and the current masses.** $\hat m$ breaks chiral symmetry
explicitly; $m_u = m_d = 5.5$ MeV and $m_s = 140.7$ MeV are part of the vacuum
fit (§3) of Rehberg, Klevansky & Hüfner, PRC **53**, 410 (1996)
[arXiv:hep-ph/9506436].

**The scalar–pseudoscalar coupling $G_S$: chiral symmetry breaking.** The
$U(3)_L\times U(3)_R$-symmetric four-fermion interaction of Nambu &
Jona-Lasinio, Phys. Rev. **122**, 345 (1961) (pre-arXiv), is attractive in the
$\bar q q$ channel; above a critical coupling the vacuum condenses,
$\phi_f = \langle\bar q_f q_f\rangle \neq 0$, which breaks chiral symmetry
dynamically and turns the 5.5 MeV current mass into a constituent mass of
368 MeV (§16.1). Reviews: Hatsuda & Kunihiro, Phys. Rept. **247**, 221 (1994)
[arXiv:hep-ph/9401310]; Buballa, Phys. Rept. **407**, 205 (2005)
[arXiv:hep-ph/0402234]. At mean field it contributes $-4G_S\phi_f$ to $M_f$
and $2G_S\sum_f\phi_f^2$ to the condensate cost $\mathcal{C}$ (§6).

**The KMT determinant $K$: the $U_A(1)$ anomaly.** The six-fermion
interaction of Kobayashi & Maskawa, Prog. Theor. Phys. **44**, 1422 (1970), and
't Hooft, Phys. Rev. D **14**, 3432 (1976) (both pre-arXiv), is invariant under
$SU(3)_L\times SU(3)_R\times U(1)_V$ but not under $U(1)_A$: it is the
instanton-induced interaction that carries the axial anomaly, and it is what
lifts the $\eta'$ above the $\eta$ — $K\Lambda^5 = 12.36$ is fitted to
$m_{\eta'} = 957.8$ MeV (§3). At mean field it couples the flavours:
$+2K\phi_g\phi_h$ in $M_f$ and $-4K\phi_u\phi_d\phi_s$ in $\mathcal{C}$, so
$M_u$ depends on the strange condensate — which is why emptying the strange
Fermi sea keeps $\phi_s$ (§19.5).

**The diquark channel $G_D$: colour antitriplet, flavour antitriplet.** The
scalar ($J^P = 0^+$, $C\gamma_5$) diquark that is antisymmetric in colour
($\lambda_\eta$, $\eta \leftrightarrow A = 7, 5, 2$) and in flavour
($\epsilon_\eta$) is the attractive channel of both one-gluon exchange and the
instanton interaction, and its condensation at a Fermi surface is colour
superconductivity (Alford, Schmitt, Rajagopal & Schäfer, RMP **80**, 1455
(2008) [arXiv:0709.4635]). *Its Fierz origin:* a colour-current interaction
$-g(\bar q\gamma^\mu\lambda_a q)^2$, Fierz-transformed into the $\bar qq$ and
$qq$ channels, gives $G_D : G_S = 3 : 4$ and $G_V : G_S = 1 : 2$ (Buballa,
arXiv:hep-ph/0402234), which is where the default $\eta_D = G_D/G_S = 0.75$
(the "Fierz value") and the default $G_{V0}/G_S = 0.5$ of the gluon-exchange
form come from. Phenomenology asks for more: Song, Baym, Hatsuda & Kojo, PRD
**100**, 034018 (2019) [arXiv:1905.01005] Appendix C read $\eta_D \gtrsim 1.4$
off the $N$–$\Delta$ splitting, and Kunkel *et al.* [arXiv:2607.11537] use
$\eta_D = 1.45$ (`rg_njl1`). At mean field the three condensates are the gaps
$\Delta_\eta$ — $\Delta_1$ pairs $d$ with $s$, $\Delta_2$ $u$ with $s$,
$\Delta_3$ $u$ with $d$ — with cost $\sum_\eta\Delta_\eta^2/(4G_D)$ and the
gap matrix of §7.

**The vector channel $G_V$: repulsion, constant or gluon exchange.**
$-G_V(\bar q\gamma^\mu q)^2$ is repulsive in the quark number. At mean field
it shifts every quark potential by $\Sigma_V$, $\mu^\ast_j = \mu_j - \Sigma_V$,
and adds an interaction energy $W(n_q) = G_V n_q^2$; it is what stiffens the
equation of state at high density. With a *constant* $G_V$ the stiffening
runs away, $c_s^2 \to 1$ (§9). The *gluon-exchange* form of Song, Baym,
Hatsuda & Kojo [arXiv:1905.01005], their Eq. (23),

$$
G_V(n_q) = \frac{G_{V0}}{1 + \dfrac{8k_F^2}{9M_g^2}},
\qquad
k_F = \Big(\frac{\pi^2 n_q}{3}\Big)^{1/3},
\qquad
G_{V0} = \Big(\frac{G_{V0}}{G_S}\Big)\,G_S ,
$$

matches the NJL vector energy $G_V n_q^2$ to the one-gluon-exchange (Fock)
energy of quarks exchanging a gluon of propagator $1/(p^2 - M_g^2)$. **$M_g$
is that effective, non-perturbative gluon mass** (their estimate
$500 \pm 200$ MeV, the default here): it sets the quark Fermi momentum at which
the repulsion begins to fade. For $k_F \ll M_g$ the coupling is its vacuum
value $G_{V0}$; for $k_F \gg M_g$ it falls as $\pi\alpha_s/(6k_F^2) \propto
n_q^{-2/3}$ (their Eq. 22), which is what brings $c_s^2$ back to $1/3$ (§9);
and $M_g \to \infty$ is exactly the constant form (§3). $k_F$ is their
three-flavour Fermi momentum, $n_q = N_cN_f k_F^3/(3\pi^2) = 3k_F^3/\pi^2$ —
the relation that takes their Eq. (13) to Eq. (16), $k_F = 393$ MeV at
$5n_0$ — so $M_g$ is their $m_g$ and not a rescaled one.

*The same equation in other coordinates.* Their Eq. (23) reads
$g_V = (4\pi\alpha_s/3)/(9m_g^2 + 8p_F^2)$; dividing through by $9m_g^2$
gives the form above with $G_{V0} = 4\pi\alpha_s/(27m_g^2)$, their
$p_F \to 0$ limit (Eq. 22). Their Eq. (9), $G = 2g_V = C_s\alpha_s D(0)$ with
$C_s = -8\pi/27$ and $D(0) = -1/m_g^2$, identifies that limit with the vacuum
coupling they call $g_{V0}$. So $(G_{V0}/G_S,\ M_g)$ are their
$(\alpha_s,\ m_g)$ in other coordinates, one to one:
$\alpha_s = 27M_g^2G_{V0}/(4\pi)$, $1.36$ at the defaults. What is this
model's and not theirs:

1. **the default $G_{V0}/G_S = 1/2$** is their *vacuum* Fierz ratio held in
   medium, which they explicitly do not do; their phenomenological point
   ($\alpha_s \approx 3$, $m_g \approx 400$ MeV) is $G_{V0}/G_S \approx 1.7$
   against this model's $G_S$ ($1.9$ against their $\Lambda = 631.4$ MeV
   one), and the range of §3.4 follows their phenomenology;
2. **Eq. (23) is their interpolation**, between the two limits of the exact
   massive-gluon Fock energy, Eqs. (20)–(21). It lies above that result by up
   to 20% at 5–20 $n_0$ (16% at $p_F = 393$ MeV, $m_g = 500$ MeV) and meets
   it at both ends; the exact form is not implemented;
3. **their pairing reduction** (Sec. V: a 200 MeV CFL gap takes $g_V$ from
   about $0.9$ to $0.55\,G_0$ at $5n_0$) is not included;
4. **$k_F$ is read from the solved total $n_q$**, of massive and possibly
   flavour-asymmetric quarks, where they take the free equal-mass value;
   their Sec. IV finds the quark-mass effect on $g_V$ negligible, which is
   what makes one flavour-blind $k_F$ adequate;
5. **the thermodynamics**: they give $g_V(p_F)$, not a grand potential, so
   the rearrangement self-energy $\Sigma_V = dW/dn_q$ (§9) and the use of the
   same $G_V(n_q)$ at $T > 0$ are this model's.

A third form,
`power_law`, $G_V = \eta_V G_S (n_\mathrm{ref}/n_q)^\alpha$, is a
parametrization of this repository and is not derived here.

**The flavour-octet vector channel $G_{V8}$: the cost of unequal flavours.**
The singlet $(\bar q\gamma^\mu q)^2$ is chirally invariant on its own, and so
is the octet $\sum_{a=1}^{8}[(\bar q\gamma^\mu\tau_a q)^2 +
(\bar q\gamma^\mu\gamma_5\tau_a q)^2]$; symmetry allows the two with
independent couplings, and the singlet alone is a truncation. It is the
truncation the RG-NJL line uses: Gholami, Rather *et al.*
[arXiv:2411.04064], Eq. (5), add $-G_V(\bar\psi\gamma^\mu\psi)^2$ to stiffen
the equation of state, and Kunkel *et al.* and the MUSES module inherit it. It
traces to two-flavour matter at one common chemical potential, where only the
isoscalar vector has a mean field (Buballa, arXiv:hep-ph/0402234, Eq. 2.40).
At mean field the singlet shifts every flavour by the same $\Sigma_V$, so at
fixed $n_B$ it cancels from beta equilibrium, neutrality and the gap
equations: **it moves no mass, no gap and no flavour fraction.** The octet's
mean fields sit on the two diagonal flavour generators, $\rho_3 = n_u - n_d$
and $\rho_8 = (n_u+n_d-2n_s)/\sqrt3$, and its energy
$W_8 = G_{V8}(\rho_3^2+\rho_8^2) = G_{V8}(2\sum_f n_f^2 - \tfrac23 n_q^2)$
charges unequal flavour populations, so it brings the $s$ quark in earlier and
lowers $M_s$ where the singlet cannot (§9.1).
*Where the strength comes from.* The Fierz rearrangement of the colour-current
interaction $-g(\bar q\gamma^\mu\lambda_c q)^2$ (Buballa,
arXiv:hep-ph/0402234, Eq. A.16) gives the vector channel as the full nonet,
$-\tfrac12 G_S\sum_{a=0}^{8}(\bar q\gamma^\mu\tau_a q)^2$, i.e.
$(\eta_V, \eta_{V8}) = (1/3, 1/2)$ in this normalization alongside
$\eta_D = 3/4$. Nonet symmetry — singlet and octet of one $U(3)$ coupling,
the OZI rule, which ideal $\omega$–$\phi$ mixing and $m_\rho \simeq m_\omega$
support in vacuum — is $\eta_{V8} = \tfrac32\eta_V$. Ferreira, Pereira &
Providência [arXiv:2105.06239] carry the same two couplings ($G_\omega$,
$G_\rho$, octet summed over $a = 1\ldots8$) and find that $G_\rho$ lowers the
strangeness onset; Ali, Biswas & Islam [arXiv:2410.00653] bound both forms
from the lattice curvature of the chiral crossover. `eta_V8 = 0` is the
singlet-only model exactly, and is the default.
*What is not included.* The octet's axial-vector half has no mean field in
matter, but in vacuum it mixes the pion with the $a_1$, which the RKH fit
(§3.2) was made without; the fit is kept and the mixing is neglected, as in the
dense-matter literature. The coupling is a constant: a density-dependent octet
is not implemented, and a non-zero `eta_V8` under a running singlet form
raises (`docs/DEFERRED.md`).

**RG-consistent regularization** is not a term of $\mathcal{L}$ but part of
the model's definition: a four-fermion theory needs a cutoff, and a sharp
cutoff $\Lambda = 602.3$ MeV is reached by the quark Fermi momenta at the
densities this model is used at. Braun, Leonhardt & Pawlowski, SciPost Phys.
**6**, 056 (2019) [arXiv:1806.04432] require the predictions not to depend on
the scale the theory is initialized at; Gholami, Hofmann & Buballa, PRD
**111**, 014021 (2025) [arXiv:2408.06704] implement that for the NJL model
with colour superconductivity: the vacuum keeps the fitted $\Lambda$, the
medium runs to $\Lambda_\mathrm{UV} = \lambda\Lambda$, and a counterterm
cancels the logarithm a paired medium then carries. §8.

**Colour neutrality.** A bulk colour-superconducting phase must be colour
neutral; in QCD the gluon field enforces it, and the NJL model has no gluons,
so it is imposed by two colour chemical potentials $\mu_3$, $\mu_8$ chosen so
that $n_3 = n_8 = 0$ (Alford & Rajagopal, JHEP **0206**, 031 (2002)
[arXiv:hep-ph/0204001]; Steiner, Reddy & Prakash, PRD **66**, 094007 (2002)
[arXiv:hep-ph/0205201]). It is internal to the phase (§15). Electric
neutrality is not: it is a condition a mode may or may not impose (§12.2).

**What is neglected, and why.**

1. *The 't Hooft–diquark cross term.* The determinant expanded in the presence
   of diquark condensates generates
   $\propto K'\sum_\alpha\sigma_\alpha|\Delta_\alpha|^2$. Baym *et al.*, Rept.
   Prog. Phys. **81**, 056902 (2018) [arXiv:1707.04966] write it down and set
   $K' = 0$ in every published result; there is no published coefficient for
   this vacuum fit, so it is omitted and $\eta_D$ must be read as an effective
   coupling that absorbs it (§17.7). Nothing here invents a coefficient by
   analogy with the mass cross terms.
2. *Meson and kaon condensation.* Under the stress of $m_s$ the CFL phase can
   lower its free energy by condensing its light pseudo-Goldstone modes
   ($K^0$, $K^+$, $\pi$); in the NJL model these are pseudoscalar condensates
   $\langle\bar q\,i\gamma_5\tau_a q\rangle$ and flavour-rotated gaps (Buballa,
   arXiv:hep-ph/0410397; review arXiv:0709.4635). The mean-field ansatz here keeps only the three scalar
   condensates, three diagonal gaps and two colour potentials, so these
   phases are not candidates; whether one would win at a given point is not
   computed here.
3. *Crystalline (LOFF) phases.* In the stressed window where a homogeneous
   state turns gapless, pairing with nonzero total momentum can win (Alford,
   Bowers & Rajagopal, PRD **63**, 074016 (2001) [arXiv:hep-ph/0008208];
   Anglani *et al.*, RMP **86**, 509 (2014) [arXiv:1302.4264]). That needs a
   position-dependent $\Delta(\vec x)$, which a homogeneous mean field does
   not have. A point that comes back `gapless = True` (§14) is in that window;
   the model reports it and does not compare it against a crystalline phase.
4. *Fluctuations beyond mean field.* The mesons of this Lagrangian are the
   auxiliary fields of the four-fermion terms and carry no independent thermal
   population at mean field (§5, `thermal_mesons` raises).

**Almost nothing is an input.** The constituent masses come out of the gap
equation, the effective bag constant is a *derived* vacuum pressure
difference, and which colour-superconducting pattern the matter is in is an
*outcome* chosen by the thermodynamic potential (§20, §12.5), not a
declaration.

The scalar, vector and diquark mean fields all arise from ONE
Hubbard–Stratonovich step; none is more fundamental. Two places where the
analogy nevertheless breaks matter for the implementation.

1. The condensation-energy normalisations differ by a factor two — the scalar
   cost is $\sum_f (M_f-m_f)^2/(8G_S)$ and the pairing cost
   $\sum_\eta \Delta_\eta^2/(4G_D)$ — so $\eta_D = G_D/G_S = 1$ does **not**
   mean “equally strong channels”.
2. $\sigma$ enters the quasiparticle diagonal while $\Delta$ is strictly
   off-diagonal: the gap matrix has identically zero diagonal, mixes particles
   with holes, and therefore needs the doubled Dirac basis of §7. That is also
   why the gap kernel carries branch signs where the mass equation does not.

---

## 2. Conventions

Natural units inside the physics modules, $\hbar=c=k_B=1$ with MeV throughout:
momenta, masses and potentials in MeV, densities in MeV³, and $\Omega$, $P$,
$\varepsilon$ in MeV⁴. Every public boundary is fm-based — $n$ in fm⁻³, $T$
and $\mu$ in MeV, $P$ and $\varepsilon$ in MeV/fm³ — converted through
$(\hbar c)^3$ with $\hbar c = 197.3269804$ MeV fm.

Nine colour-flavour modes $j=(f,a)$, $f\in\{u,d,s\}$, $a\in\{r,g,b\}$, indexed
**flavour-major**, $j = 3\,i_f + i_a$. The spin degeneracy of one mode is
$g=2$; the Dirac sea of one flavour carries $g_\mathrm{sea} = 2N_c = 6$, since
the vacuum is not resolved by colour.

Charges $q_u = +2/3$, $q_d = q_s = -1/3$, and **strangeness $S=+1$ per $s$
quark**, the opposite of the PDG sign and this repository's convention
throughout. $C$ is the charge of strongly-interacting matter ONLY; the leptons
are excluded from it and enter through the separate condition of total
electric neutrality.

Colour generators:

$$
T_3 = \mathrm{diag}\Big(\tfrac12,\,-\tfrac12,\,0\Big),
\qquad
T_8 = \mathrm{diag}\Big(\tfrac13,\,\tfrac13,\,-\tfrac23\Big) = \frac{\lambda_8}{\sqrt3}.
$$

**Three normalisations of $T_8$ are in circulation** and mixing them corrupts
$\mu_8$ by factors of 1.15 to 1.7:

- the halved Gell-Mann form $\sqrt3\,T_8 = \mathrm{diag}(\tfrac12,\tfrac12,-1)$,
  for which $\mu_8^\mathrm{theirs} = (2/\sqrt3)\,\mu_8^\mathrm{ours} = 1.1547\,\mu_8^\mathrm{ours}$
  — Rüster *et al.*, Pagliara & Schaffner-Bielich, and Kunkel *et al.*'s Eq. (7)
  **as written**;
- the full $\lambda_8$, for which $\mu_8^\mathrm{ours} = \sqrt3\,\mu_8^\mathrm{theirs}$
  — Buballa, Steiner–Reddy–Prakash, Baym *et al.*, Gholami *et al.*, and the
  MUSES NJL module those papers are computed with;
- this repository's $T_8 = \mathrm{diag}(1,1,-2)/3$.

The RG-consistent line of papers therefore **splits**: Kunkel *et al.* print
the halved convention and compute in the full one, because their published
module is Gholami *et al.*'s. A comparison against either paper's CODE, or
against Gholami's equations, uses $\sqrt3$; only a comparison against the
symbols printed in Kunkel *et al.* uses $2/\sqrt3$.

As a worked consequence, the CFL result $\mu_8 = -\tfrac{1}{2\sqrt3}\,m_s^2/\mu$
of Steiner *et al.* reads $\mu_8 = -\tfrac12\,m_s^2/\mu$ here: at $m_s = 300$,
$\mu = 450$ MeV that is $-57.7$ MeV in their convention and $-100.0$ MeV in
ours.

The mode potentials, with all five conserved-charge potentials:

$$
\mu_{(f,a)} = \frac{\mu_B}{3} + q_f\,\mu_C + s_f\,\mu_S + (T_3)_a\,\mu_3 + (T_8)_a\,\mu_8 ,
\qquad
\mu_e = \mu_{\nu_e} - \mu_C ,
$$

the last of which is beta equilibrium in the sign convention
$\mu_C = \mu_p - \mu_n$ used across this repository.

**The effective potential.** Every medium integral, the pairing spectrum and
the counterterm see the vector-shifted potential

$$
\mu^\ast_{(f,a)} = \frac{\mu_B}{3} + q_f\,\mu_C + s_f\,\mu_S + (T_3)_a\,\mu_3 + (T_8)_a\,\mu_8 - \Sigma_f ,
\qquad
\Sigma_f = \Sigma_V + (\lambda_3)_{ff}\,\Sigma_{V3} + (\lambda_8)_{ff}\,\Sigma_{V8},
$$

with $s_u = s_d = 0$, $s_s = +1$, $\Sigma_V$ the singlet vector self-energy of
§9, $\Sigma_{V3}$ and $\Sigma_{V8}$ the octet ones of §9.1 (zero unless
$\eta_{V8} \neq 0$), and $\lambda_3 = \mathrm{diag}(1,-1,0)$,
$\lambda_8 = \mathrm{diag}(1,1,-2)/\sqrt3$ in FLAVOUR space
(`eos.general.pairing.FLAVOUR_LAMBDA_3`, `FLAVOUR_LAMBDA_8`).
`eos.general.pairing.mode_potentials` builds $\mu_{(f,a)}$,
`thermodynamics.state_at` subtracts $\Sigma_f$, and `NJLState.Sigma_flavour`
is $\Sigma_f$. The physical $\mu_{(f,a)}$ is
what enters the Euler relation and $\sum_j\mu_j n_j$; $\mu^\ast$ is what the
quarks feel.

**Converting the colour potentials.** $T_3$ here is the halved Gell-Mann
$\lambda_3/2$ and $T_8$ is $\lambda_8/\sqrt3$, so the two generators are not in
a common normalisation and the $\mu_3$ and $\mu_8$ conversions are different
numbers:

| a source whose colour term is | $\mu_3$ | $\mu_8$ | used by |
|---|---|---|---|
| $\mu_3 T_3 + \mu_8 T_8$ as above | as here | as here | this repository (`MuPoint`, `EoSPoint`) |
| $\mu_3\lambda_3 + \mu_8\lambda_8$ (full Gell-Mann) | $\mu_3^\mathrm{ours} = 2\,\mu_3^\mathrm{theirs}$ | $\mu_8^\mathrm{ours} = \sqrt3\,\mu_8^\mathrm{theirs}$ | Buballa [arXiv:hep-ph/0402234], Steiner–Reddy–Prakash, Gholami *et al.*, the MUSES NJL module |
| $\mu_3\lambda_3/2 + \mu_8\lambda_8/2$ (halved) | as here | $\mu_8^\mathrm{ours} = (\sqrt3/2)\,\mu_8^\mathrm{theirs}$ | Rüster *et al.*, Pagliara & Schaffner-Bielich, Kunkel *et al.* Eq. (7) as printed |

$\mu_3$ vanishes in the unpaired, 2SC and CFL states by symmetry, so its
conversion is invisible until a state without that symmetry is compared: in the
$d$–$s$ state `2SC_ds` of §12.3 the MUSES module's $\mu_3$ is half of ours,
and carrying it across unconverted moves $P$ by $10^{-3}$ and leaves the state
colour-charged (`eos.general.pairing`, module docstring).

**Two naming traps in the sources.** The $G_D$ of Steiner, Reddy & Prakash is
the 't Hooft coupling, not the diquark one (theirs is $G_\mathrm{DIQ}$); and
$\Delta_2$ in the Rüster/Buballa index convention means the *us* gap, not the
second largest. Our index convention is theirs: $\Delta_1$ pairs $d$ with $s$,
$\Delta_2$ pairs $u$ with $s$, $\Delta_3$ pairs $u$ with $d$.

---

## 3. Parameters

Every function takes the parameter set as its first argument and none reaches
for a default on the caller's behalf: the set is one frozen record,
`eos.njl.Parameters`, hashable and safely shared between processes. **Every
model number is a field of it**, so an inference run or an emulator can move
any of them; nothing on the solve path reads a module constant or a named set.
Three tiers, and the tiers say which numbers an inference run may move.

### 3.1 Every field

| field | unit | tier | meaning | `rkh` (default) | `rg_njl1` = `kunkel` | `gluon_exchange` | legal values |
|---|---|---|---|---|---|---|---|
| `Lambda` | MeV | 1 | $\Lambda$, the three-momentum cutoff of the vacuum | 602.3 | 602.3 | 602.3 | $> 0$ |
| `GS_Lambda2` | — | 1 | $G_S\Lambda^2$ | 1.835 | 1.835 | 1.835 | $> 0$ |
| `K_Lambda5` | — | 1 | $K\Lambda^5$ | 12.36 | 12.36 | 12.36 | $\ge 0$ |
| `m_u`, `m_d` | MeV | 1 | current masses | 5.5 | 5.5 | 5.5 | $\ge 0$ |
| `m_s` | MeV | 1 | current mass | 140.7 | 140.7 | 140.7 | $\ge 0$ |
| `lambda_UV` | — | 2 | $\lambda = \Lambda_\mathrm{UV}/\Lambda$, the regularization (§8) | 10 | 10 | 10 | $\ge 1$; 1 is the sharp cutoff |
| `vector_form` | — | 2 | which $G_V(n_q)$ (§9) | `"constant"` | `"constant"` | `"gluon_exchange"` | `"constant"`, `"power_law"`, `"gluon_exchange"` |
| `alpha` | — | 2 | exponent of `power_law` | 2/3 | 2/3 | 2/3 | $\ge 0$ |
| `n_ref` | fm⁻³ | 2 | reference **quark** density of `power_law` | 0.48 | 0.48 | 0.48 | $> 0$ |
| `eta_D` | — | 3 | $\eta_D = G_D/G_S$ | 0.75 | 1.45 | 0.75 | $\ge 0$ |
| `eta_V` | — | 3 | $\eta_V = G_V/G_S$ of `constant` and `power_law` | 0.0 | 0.7 | 0.0 | $\ge 0$ |
| `eta_V8` | — | 3 | $\eta_{V8} = G_{V8}/G_S$, the flavour-octet vector coupling (§9.1) | 0.0 | 0.0 | 0.0 | $\ge 0$; non-zero only with `"constant"` |
| `G_V0_over_GS` | — | 3 | $G_{V0}/G_S$ of `gluon_exchange` | 0.5 | 0.5 | 0.5 | $\ge 0$ |
| `M_g` | MeV | 3 | gluon mass of `gluon_exchange` | 500 | 500 | 500 | $> 0$; `inf` allowed |

**Which fields each vector form reads** (`parameters.ACTIVE_VECTOR_FIELDS`):

| `vector_form` | active | inert | the sector is off when |
|---|---|---|---|
| `"constant"` | `eta_V`, `eta_V8` | `alpha`, `n_ref`, `G_V0_over_GS`, `M_g` | `eta_V == 0` (singlet), `eta_V8 == 0` (octet) |
| `"power_law"` | `eta_V`, `alpha`, `n_ref` | `G_V0_over_GS`, `M_g` | `eta_V == 0` |
| `"gluon_exchange"` | `G_V0_over_GS`, `M_g` | `eta_V`, `alpha`, `n_ref` | `G_V0_over_GS == 0` |

An inert field may carry any legal value and changes nothing. When the sector
is off (`couplings.has_vector` is False) $\Sigma_V$ is not an unknown and its
row is not solved, in every restriction of §12; likewise $\Sigma_{V3}$ and
$\Sigma_{V8}$ when `couplings.has_octet` is False. `eta_V8` is not inert under
the two density-dependent forms but refused: it is a second channel, not
another spelling of the singlet, and a non-zero value there raises
`NotImplementedError`. `gluon_exchange` at
`M_g = float("inf")` is the `constant` form at `eta_V = G_V0_over_GS`
exactly — $u = 8k_F^2/(9M_g^2) = 0$, so $G_V = G_{V0}$,
$\alpha_\mathrm{eff} = 0$ and $\Sigma_V = 2G_{V0}n_q$
(`couplings.vector_coupling`); no second spelling is needed.

**Validation.** `Parameters.__post_init__` refuses a set no equation here is
defined at, when the set is BUILT — by the constructor, by `named`, or by
`dataclasses.replace` — so a malformed point never reaches a solve: an unknown
`vector_form`, $\lambda < 1$, and any field outside the legal values above,
NaN included, raise `ValueError`. Which fields a form reads is not policed.

**How to set any of them.** `Parameters.default()` is `rkh`;
`Parameters.named(name)` returns one of `"rkh"`, `"rg_njl1"`, `"kunkel"`,
`"gluon_exchange"` (an unknown name raises `KeyError` listing them); and
`dataclasses.replace(par, field=value, ...)` changes any field of a set in
hand, e.g.

```python
from dataclasses import replace
from eos.njl import Parameters
par = replace(Parameters.named("rg_njl1"), eta_D=1.2,
              vector_form="gluon_exchange", G_V0_over_GS=0.6, M_g=600.0)
```

**The vacuum is memoized on its own six fields.** `vacuum_solution(par)`
depends on `Lambda`, `GS_Lambda2`, `K_Lambda5`, `m_u`, `m_d`, `m_s` and on
nothing else — not the diquark or vector couplings, which do not act at
$\mu = T = 0$ — and is cached on exactly those six (a read-only
`functools.lru_cache` of 32 entries keyed by a frozen `Parameters` that
carries only them). A run that varies `eta_D` or the vector sector reuses one
vacuum; changing any one of the six solves a new one.

**Strong-sector choices that are not fields.** Three more inputs change the
strong-sector answer and are arguments of the call instead, because they are
questions a caller asks rather than numbers of the model: the pairing pattern
(`patterns=`, §12.3), `SpeciesFlags.two_flavour` (the strange Fermi sea
emptied, §19.5) and, on the fixed-density entry points only,
`pair_nodes_per_panel` (a quadrature rule, §13.1). `backend` changes no number
beyond round-off (§21.8).

### 3.2 Tier 1 — the vacuum fit, never sampled

The Rehberg–Klevansky–Hüfner set, fitted to $m_\pi = 135.0$, $f_\pi = 92.4$,
$m_K = 497.7$, $m_{\eta'} = 957.8$ MeV:

| field | value | what it buys |
|---|---|---|
| `Lambda` | $\Lambda = 602.3$ MeV | the fit as a whole |
| `GS_Lambda2` | $G_S\Lambda^2 = 1.835 \Rightarrow G_S = 5.0584\times10^{-6}\ \mathrm{MeV^{-2}}$ | $m_\pi$, $f_\pi$ |
| `K_Lambda5` | $K\Lambda^5 = 12.36 \Rightarrow K = 1.5594\times10^{-13}\ \mathrm{MeV^{-5}}$ | $m_{\eta'}$ |
| `m_u`, `m_d` | 5.5 MeV | $m_\pi$ |
| `m_s` | 140.7 MeV | $m_K$ |

The *dimensionless* combinations are what is stored, because they are what the
fit determines; $G_S = 1.835/\Lambda^2$ and $K = 12.36/\Lambda^5$ are derived
properties and every equation below takes them in those units. Re-sampling one
of these five breaks the vacuum phenomenology the model is anchored to — and
$(f_\pi,\phi)$ alone leave a two-root degeneracy, so $m_\pi$ and $m_K$ must
stay in any refit. They are fields nonetheless, so a study of that dependence
needs no code change.

### 3.3 Tier 2 — structural, declared per run

These change the equations, not a number in them: `vector_form`, `alpha`,
`n_ref` and `lambda_UV` of the table above. The power law's `n_ref` is the
reference **quark** density, 0.48 fm⁻³ $= 3n_\mathrm{sat}$, so $G_V = \eta_V
G_S$ at $n_B = n_\mathrm{sat}$. $\lambda < 1$ would cut the medium below the
vacuum and raises. The lepton content is structural in the same sense and is
carried by the species flags (§5).

### 3.4 Tier 3 — the sampled vector

| field | default | range | meaning |
|---|---|---|---|
| `eta_D` | 0.75 | 0.75–1.65 | $\eta_D = G_D/G_S$; 0.75 is the Fierz value (§1), 1.4–1.65 the phenomenological one |
| `eta_V` | 0.0 | 0–1 | $\eta_V = G_V/G_S$, for `constant` and `power_law` |
| `eta_V8` | 0.0 | 0–$\tfrac32\eta_V$ | $\eta_{V8} = G_{V8}/G_S$, the octet; 0 is the singlet-only model, $\tfrac32\eta_V$ nonet symmetry, $1/2$ the Fierz value |
| `G_V0_over_GS` | 0.5 | 0.5–3 | vector strength of `gluon_exchange` only |
| `M_g` | 500 MeV | 300–700 MeV | the gluon mass of that form |

The ranges are where the literature cited in §1 places these numbers
(Song *et al.* [arXiv:1905.01005]: $\eta_D \gtrsim 1.4$, $M_g = 500\pm200$
MeV, and QHC19's $g_V = 0.6$–$1.3\,G_0$ at $5n_0$); they are not enforced.
`G_V0_over_GS` runs from the vacuum Fierz value $0.5$ to what that $g_V$
implies through Eq. (23) at $k_F = 393$ MeV, converted with their
$G_0 = 0.910\,G_S$: $0.85$–$1.83$ at $M_g = 500$ MeV, $0.70$–$2.99$ over
$M_g = 300$–$700$ MeV. **The shipped default $0.5$ sits below that band**: it
is the Fierz value, not a fit, and a run meant to support two-solar-mass stars
through this form should expect to need about twice it. What bounds $\eta_D$ from above is the coupling at
which the vacuum itself would pair, and it has not been computed for this model
(`docs/DEFERRED.md`). $\eta_D = 1$ does not mean equally strong channels (the
factor two of §1), and $\eta_D$ also has to absorb the omitted 't
Hooft–diquark cross term, so it is an effective coupling and a paper using it
should say so.

### 3.5 Derived properties

$G_S = \texttt{GS\_Lambda2}/\Lambda^2$, $K = \texttt{K\_Lambda5}/\Lambda^5$,
$G_D = \eta_D G_S$, $G_{V8} = \eta_{V8} G_S$, `current_masses` $= (m_u, m_d, m_s)$, and
`Lambda_medium` $= \lambda\Lambda = \Lambda_\mathrm{UV}$.

### 3.6 Published sets

| name | what it is |
|---|---|
| `"rkh"` | nothing changed — the shipped default, and the set every sharp-cutoff number below was produced at (with `lambda_UV=1`) |
| `"rg_njl1"` | $\eta_D = 1.45$, $\eta_V = 0.7$ |
| `"kunkel"` | an alias of `"rg_njl1"` |
| `"gluon_exchange"` | the `gluon_exchange` form, $G_{V0}/G_S = 0.5$, $M_g = 500$ MeV |

`rg_njl1` is “parameter set 1” of Gholami, Rather, Hofmann, Buballa &
Schaffner-Bielich [arXiv:2411.04064] — the soft one of their three, in the
paper that added the vector channel to the RG-consistent model of Gholami,
Hofmann & Buballa [arXiv:2408.06704], which has none — and the set Kunkel,
Rather *et al.* [arXiv:2607.11537] use for their
proto-neutron-star study. With the default $\lambda = 10$ the couplings AND
the regularization are theirs, which is what makes this a reproduction of that
model rather than a borrowing of its numbers: the two were never independent,
since RG-consistent gaps run well above sharp-cutoff ones at the same
coupling. `kunkel` is kept as an alias because that is what the set was called
before the regularization caught up with it.

**The constants the shared sectors carry**, not fitted here:
$m_e = 0.510999$ MeV and $m_\mu = 105.6584$ MeV with $g_e = g_\mu = 2$;
neutrinos massless with $g_\nu = 1$ per flavour, particles and antiparticles
summed; photons massless with $g_\gamma = 2$.

**From nuclear-matter parameters:** no route, and none is missing — NJL has no
nuclear sector, so there is no `nmp.py` and nothing to invert; its parameters
are fixed by vacuum data instead.

---

## 4. The integrals, against vMIT and alphaBag

This is the section a reader of `eos.vmit` or `eos.alphabag` should read
first. The physics is the same Fermi gas; four things are different, and each
one is a place a bag-model instinct gives the wrong answer.

### 4.1 One mode as a cut Fermi gas

One mode of mass $M$ at effective potential $\mu^\ast$ and temperature $T$,
with $E = \sqrt{k^2+M^2}$, $f^\pm = [1+e^{(E\mp\mu^\ast)/T}]^{-1}$ and
$x_\pm = E\mp\mu^\ast$:

$$
\begin{aligned}
n      &= \frac{g}{2\pi^2}\int_0^{\Lambda}\!\mathrm{d}k\;k^2\,\big(f^+ - f^-\big), \\
\rho_s &= \frac{g}{2\pi^2}\int_0^{\Lambda}\!\mathrm{d}k\;k^2\,\frac{M}{E}\,\big(f^+ + f^-\big), \\
\varepsilon &= \frac{g}{2\pi^2}\int_0^{\Lambda}\!\mathrm{d}k\;k^2\,E\,\big(f^+ + f^-\big), \\
s &= \frac{g}{2\pi^2}\int_0^{\Lambda}\!\mathrm{d}k\;k^2 \sum_{\pm}\Big[\frac{x_\pm}{T}f^\pm + \ln\!\big(1+e^{-x_\pm/T}\big)\Big], \\
P_{\log} &= \frac{g}{2\pi^2}\int_0^{\Lambda}\!\mathrm{d}k\;k^2\,T\Big[\ln\!\big(1+e^{-(E-\mu^\ast)/T}\big) + \ln\!\big(1+e^{-(E+\mu^\ast)/T}\big)\Big].
\end{aligned}
$$

Antiparticles **subtract** in $n$ and **add** in $\rho_s$, $\varepsilon$ and
$P$.

**Difference 1 — the upper limit is finite.** $\Lambda$ here is the cutoff on
the MEDIUM integral, which is $\Lambda_\mathrm{UV}$ and not the vacuum's
$\Lambda$ whenever $\lambda>1$ (§8). `eos.vmit` and `eos.alphabag` integrate to
infinity, because a bag model has no cutoff to regularise: the four-fermion
interaction is what needs one, and they have none. The cut is not decoration —
it is what makes $\phi_f$ finite, and it is what §8 exists to repair.

**Difference 2 — the mass is a solved quantity.** $M$ above is $M_f$ from the
gap equation of §6, not a parameter. Its density dependence is why the NJL
energy density is not a sum of independent flavour integrals: moving $\mu_u$
moves $M_s$.

At $T=0$ the occupations become step functions, $f^+ = \theta(\mu^\ast - E)$
and $f^- = 0$ for $\mu^\ast>0$, and with

$$
k_F = \min\!\Big(\sqrt{\mu^{\ast2}-M^2},\;\Lambda\Big),
\qquad E_F = \sqrt{k_F^2+M^2}
$$

every one of them integrates in closed form:

$$
\begin{aligned}
n &= \frac{g}{6\pi^2}k_F^3, \\
\rho_s &= \frac{g}{2\pi^2}\cdot\frac{M}{2}\Big[k_F E_F - M^2\,\mathrm{arcsinh}\frac{k_F}{M}\Big], \\
\varepsilon &= \frac{g}{2\pi^2}\cdot\frac18\Big[k_F(2k_F^2+M^2)E_F - M^4\,\mathrm{arcsinh}\frac{k_F}{M}\Big], \\
P_{\log} &= \mu^\ast n - \varepsilon, \qquad s = 0,
\end{aligned}
$$

and **all five vanish exactly** when $|\mu^\ast| \le M$: a mode too heavy for
its own potential is not in the medium, which is a statement rather than an
optimisation. These are the Dirac-sea integrals of §6 with $\Lambda$ replaced
by $k_F$ and $g_\mathrm{sea}$ by $g$ — the same integral over a different
interval. **The $\min$ is where a cut theory differs from an uncut one**, and
`vmit`'s closed forms are exactly these with the $\min$ removed.

**Difference 3 — the pressure must come from the logarithm.** The second
standard pressure form,

$$
P_{k^4} = \frac{g}{6\pi^2}\int_0^{\Lambda}\!\mathrm{d}k\;\frac{k^4}{E}\big(f^+ + f^-\big),
$$

follows from $P_{\log}$ by parts, and the boundary term does NOT vanish when
the integral is cut:

$$
P_{\log} - P_{k^4} = \frac{g}{6\pi^2}\,\Lambda^3\,T\Big[\ln\!\big(1+e^{-(E_\Lambda-\mu^\ast)/T}\big) + \ln\!\big(1+e^{-(E_\Lambda+\mu^\ast)/T}\big)\Big],
\quad E_\Lambda = \sqrt{\Lambda^2+M^2}.
$$

It is not small: 0.1 % of $P$ at $(M,\mu^\ast,T) = (100,500,20)$ MeV, 10.5 %
at $(40,590,30)$, 36.3 % at $(140,700,5)$ and 39.9 % at $(140,700,50)$.
**Every assembly here uses $P_{\log}$.** In `vmit`/`alphabag` the two forms
agree identically, because there the upper limit is infinite and the surface
term vanishes; here they agree only at $T=0$ with $k_F<\Lambda$, which is
exactly why the error would hide until a table is built at finite temperature.

**Difference 4 — the quadrature has to be told where the Fermi surface is,
and, under a cutoff a decade above it, where the tail is.** Gauss–Legendre on
one panel over $[0,\Lambda]$ cannot resolve the Fermi step. Breakpoints go at
each Fermi momentum $k_{F,j} = \sqrt{\mu^{\ast2}_j - M_{f(j)}^2}$ and, at
$T>0$, at $k_{F,j}\pm 25\,T$; each panel is integrated on 24 Gauss–Legendre
nodes, and **the cutoff is imposed as the panel upper limit before the panels
are built**, because filtering breakpoints afterwards can delete the
Fermi-surface break and revert silently to single-panel accuracy
(`eos.general.fermi_integrals.panel_nodes`).

When the medium runs to $\Lambda_\mathrm{UV} = \lambda\Lambda$ with
$\lambda > 1$, and $T > 0$, the rule also breaks at the FIXED geometric points
$\Lambda_\mathrm{UV}/2, \Lambda_\mathrm{UV}/4, \dots, \Lambda_\mathrm{UV}/2^8$
(`thermodynamics.medium_rule`; the jitted twin builds the same panels,
`backends/kernel_numba._edges`). A mode below threshold has no Fermi momentum
to break at, and a heavy mode just above threshold has a $\pm25T$ collar only a
few $T$ wide in energy, so without them its thermal tail is one 24-node panel
over $[0, 6023]$ MeV. Measured at the 2SC state of `rg_njl1` at
$(\mu_B, \mu_C, T) = (1500, -240, 10)$ MeV, whose three $s$ modes sit
3.80 MeV (the red and green ones; the blue one is 54 MeV above) below threshold [M6]: the single panel puts their density
4.3 % low (and their pressure 3.3 % low) off and the geometric rule agrees with 128 nodes per panel to
$10^{-15}$. The points are FIXED rather than placed down to the highest
Fermi momentum (as the pairing pass does, §8.2): a set that moves with the
Fermi momenta changes discretely as one of them passes a point, and that step
in the rows is enough to stall a differenced root finder
(`medium_rule`, docstring). Neither case adds anything at $T = 0$, where a mode
below threshold is absent and one above it is a step at $k_F$, nor at
$\lambda = 1$, where the cutoff is within a factor two of the Fermi scale.

`vmit` and `alphabag` sidestep all of this by using the JEL expansion, which
is a closed form and has no quadrature to break.

### 4.2 The three models side by side

| | `vmit` | `alphabag` | `njl` |
|---|---|---|---|
| degrees of freedom | 3 flavours, $g=6$ | 3 flavours, $g=6$ (+ gluons) | 9 colour-flavour modes, $g=2$ |
| mass in the integral | $m_q$ (parameter) | $m_q$ (parameter) | $M_f$ (solved) |
| upper limit | $\infty$ | $\infty$ | $\Lambda_\mathrm{UV}$ |
| evaluated by | JEL expansion | JEL + massless closed forms | panelled Gauss–Legendre |
| $P$ from | JEL | closed forms | $P_{\log}$, never $P_{k^4}$ |
| Dirac sea | none | none | $-\sum_f \varepsilon_{\mathrm{sea},f}$, closed form |
| condensate cost | none | none | $\mathcal{C} = 2G_S\sum\phi_f^2 - 4K\phi_u\phi_d\phi_s$ |
| pairing | none | $+\big(\mu_u^2+\mu_d^2+\mu_s^2\big)\Delta^2/\pi^2$, $\Delta$ imposed | $\delta\Omega_\mathrm{pair}$ from a 36-state spectrum, $\Delta$ solved |
| perturbative QCD | none | $\alpha_s$ multiplying the free-gas terms | none (the four-fermion couplings are the interaction) |
| vector | $P_V = \varepsilon_V = \tfrac12 a\hbar c\,n_q^2$ | none | $W = G_V(n_q)n_q^2$, $\Sigma_V = \mathrm{d}W/\mathrm{d}n_q$ |
| bag | $\pm B/(\hbar c)^3$ | $\pm B/(\hbar c)^3$ | $-\Omega_\mathrm{vac}$, derived |
| colour potentials | — | — | $\mu_3,\mu_8$, solved from $n_3 = n_8 = 0$ |

The Euler relation $\varepsilon + P = T s + \sum_i \mu_i n_i$ holds in all
three, and in all three it is an audit rather than a definition.

### 4.3 Where the alphaBag CFL term comes from

`alphabag` adds $\delta P = (\mu_u^2+\mu_d^2+\mu_s^2)\Delta^2/(\pi^2 (\hbar c)^3)$
— Alford, Braby, Paris & Reddy, ApJ **629**, 969 (2005). That is the standard
CFL condensation energy: nine gapped modes at a common $\mu$, counted, with
$\Delta$ an **input**.

Its counterpart here is not one term but the PAIR
$\delta\Omega_\mathrm{pair} + \mathcal{D}$ of §10 — the change in the
spectrum, plus the $\sum_\eta\Delta_\eta^2/(4G_D)$ cost of making the
condensate — evaluated where it is stationary in $\Delta$, which is the gap
equation. At that point the two scale the same way, $\sim \mu^2\Delta^2$,
and they differ in three ways that matter at $\Delta \sim 100$ MeV: the gap
is **solved** rather than declared, the nine modes are **not degenerate**
(the $s$ mass breaks the locking, so the three gaps are three numbers), and
the paired **densities and entropy** are not obtained by differentiating a
$\Delta^2\mu^2$ term but by the Hellmann–Feynman pass of §7.4 — the largest
single departure, worth tens of percent (trap 3).

---

## 5. Species flags

`eos.njl.SpeciesFlags` carries the repository's six names plus two of its own.
Every one defaults to `False`.

| flag | default | legal | meaning |
|---|---|---|---|
| `csc` | `False` | both | the colour-superconducting sector. Off: no gaps, no spectrum to diagonalise, $\mu_3=\mu_8=0$ identically, and the only pattern is `unpaired` |
| `muons` | `False` | both | the muon species, in leptonic equilibrium at $\mu_\mu = \mu_e - \mu_{\nu_e}$ |
| `thermal_neutrinos` | `False` | both | neutrino flavours NOT tracked in the composition, as $\mu=0$ gases: $\varepsilon$, $P$, $s$ only |
| `photons` | `False` | both | blackbody photons; $\varepsilon$, $P$, $s$ only, no conserved charge |
| `two_flavour` | `False` | both in `unpaired`/`2SC`; **raises** in every pattern with $\Delta_1$ or $\Delta_2$ free (`uSC`, `dSC`, `2SC_ds`, `2SC_us`, `sSC`, `CFL`, `free`) | switches the strange **Fermi sea** off (§19) |
| `hyperons` | `False` | `False` only | **raises**: this is a quark model; there are no baryons in it to be strange |
| `deltas` | `False` | `False` only | **raises**: no baryon resonances |
| `thermal_mesons` | `False` | `False` only | **raises**: the mesons of this Lagrangian are the auxiliary fields of the four-fermion terms, eliminated in favour of $G_S$, $K$, $G_D$; they carry no independent thermal population at mean field |

Setting a flag this model does not implement raises `NotImplementedError`
naming the reason; it is never quietly ignored.

`thermal_neutrinos` is meaningful alongside `beta_eq_neutrino_trapped` and
does not raise there: the flag covers the flavours absent from the matter
composition, which under trapping means the $\tau$ family.

---

## 6. The Dirac sea, the condensates and the vacuum

The vacuum integrals of one flavour, closed form, $g_\mathrm{sea} = 6$,
$R = \sqrt{\Lambda^2+M^2}$:

$$
\begin{aligned}
\rho_s^\mathrm{vac}(M) &= \frac{g_\mathrm{sea}}{2\pi^2}\cdot\frac{M}{2}\Big[\Lambda R - M^2\,\mathrm{arcsinh}\frac{\Lambda}{M}\Big], \\
\varepsilon_\mathrm{sea}(M) &= \frac{g_\mathrm{sea}}{2\pi^2}\cdot\frac18\Big[\Lambda(2\Lambda^2+M^2)R - M^4\,\mathrm{arcsinh}\frac{\Lambda}{M}\Big],
\end{aligned}
$$

and $\mathrm{d}\varepsilon_\mathrm{sea}/\mathrm{d}M = \rho_s^\mathrm{vac}$
identically. The condensate of one flavour is the sea's scalar density with
the medium's own occupation subtracted, summed over the three colours of that
flavour:

$$
\phi_f = -\rho_s^\mathrm{vac}(M_f) + \sum_a \rho_{s,(f,a)} + \delta\rho_{s,f},
$$

with $\delta\rho_{s,f}$ the pairing correction of §7. The constituent masses,
including the determinant cross-terms — the coefficients most often dropped or
mis-signed:

$$
\begin{aligned}
M_u &= m_u - 4G_S\,\phi_u + 2K\,\phi_d\phi_s, \\
M_d &= m_d - 4G_S\,\phi_d + 2K\,\phi_u\phi_s, \\
M_s &= m_s - 4G_S\,\phi_s + 2K\,\phi_u\phi_d.
\end{aligned}
$$

$\phi_f = \langle\bar q_f q_f\rangle$ is negative in the broken phase. The
convenient identity $2G_S\sum_f\phi_f^2 = \sum_f (M_f-m_f)^2/(8G_S)$ holds
ONLY at $K=0$, where it is exact to $4\times10^{-16}$; with the determinant on
it fails by 34 %. The condensate cost entering both $\Omega$ and $\varepsilon$
is

$$
\mathcal{C} = 2G_S\sum_f \phi_f^2 - 4K\,\phi_u\phi_d\phi_s .
$$

**The vacuum solution.** At $\mu = T = 0$ the mass and condensate equations
close on themselves and are solved by a **damped fixed point** on the masses,

$$
M \leftarrow M + \lambda_\mathrm{damp}\big(M_\mathrm{new}[\phi(M)] - M\big),
\qquad \lambda_\mathrm{damp} = 0.3,
$$

to a step below $10^{-12}$ MeV in at most 4000 iterations, and NOT by a root
finder on the condensates, which diverges and returns masses that increase
with density. The vacuum constant is

$$
\Omega_\mathrm{vac} = \varepsilon_\mathrm{vac} = -\sum_f \varepsilon_\mathrm{sea}(M_f^\mathrm{vac}) + \mathcal{C}^\mathrm{vac},
$$

and the equality of the two is what makes the Euler relation survive the
subtraction. It is asserted at construction.

**Vacuum diagnostics.** The pion decay constant from the quark loop,

$$
f_\pi^2 = 2M^2 I_2,
\qquad
I_2 = \frac{N_c}{4\pi^2}\Big[\mathrm{arcsinh}\frac{\Lambda}{M} - \frac{\Lambda}{\sqrt{\Lambda^2+M^2}}\Big],
$$

and the effective bag constant, $\Omega$ at fixed masses evaluated at the
current masses minus at the broken-phase ones,

$$
B_\mathrm{eff} = \Omega\big[M_f = m_f\big] - \Omega\big[M_f = M_f^\mathrm{vac}\big].
$$

$B_\mathrm{eff}$ is a **derived** quantity here, not an input the way a bag
constant is in `vmit` or `alphabag`. §16 gives its published counterparts and
the terms by which they differ.

---

## 7. The pairing sector

The gap matrix, the 36-state Dirac-basis spectrum, the pairing correction to
$\Omega$ and the Hellmann–Feynman kernels are NOT in this package: they are
`eos/general/pairing.py`, shared with the chiral colour-dielectric model,
because the pairing sector of the two is the same sector. The cut medium
integrals ARE here, under the carve-out for cutoff-regularized NJL integrals,
which are model physics.

### 7.1 The gap matrix

$$
\mathcal{G}_{(fa),(gb)} = \sum_\eta \Delta_\eta\,\epsilon^{ab\eta}\,\epsilon_{fg\eta}
= \sum_\eta \Delta_\eta\,(B_\eta)_{(fa),(gb)},
$$

so $\Delta_1$ pairs $d$ with $s$, $\Delta_2$ pairs $u$ with $s$, and
$\Delta_3$ pairs $u$ with $d$ — the 2SC gap. The matrix is symmetric with
identically zero diagonal. Its eigenvalue multiplicities are a *derived*
property of the pattern and are never assigned by hand; at $\Delta_0 = 60$ MeV
the spectrum of $\mathcal{G}$ is [M1]

| pattern | mask $(\Delta_1,\Delta_2,\Delta_3)$ | spectrum of $\mathcal{G}$ [MeV] |
|---|---|---|
| `unpaired` | $(0,0,0)$ | $0\ (\times 9)$ |
| `2SC` | $(0,0,D)$ | $-60\ (\times2)$, $0\ (\times5)$, $+60\ (\times2)$ |
| `CFL` | $(D,D,D)$ | $-60\ (\times5)$, $+60\ (\times3)$, $+120$ |
| `uSC` | $(0,D,D)$ | $\pm84.85$, $\pm60\ (\times2)$, $0\ (\times3)$ |
| `dSC` | $(D,0,D)$ | as `uSC` |
| `2SC_ds` | $(D,0,0)$ | as `2SC` |
| `2SC_us` | $(0,D,0)$ | as `2SC` |
| `sSC` | $(D,D,0)$ | as `uSC` |

With independent gaps the $\pm\sqrt2\,\Delta_0$ eigenvalue generalises to
$\pm\sqrt{\Delta_2^2+\Delta_3^2}$.

### 7.2 The quasiparticle spectrum

The mean-field inverse propagator is diagonalised in the **full Dirac basis**:
four components per colour-flavour mode — two particle, two antiparticle — so
36 states at each momentum, with the gap mixing them. This is Appendix A of
Rüster *et al.*, PRD **72**, 034004 (2005), and it is what the published MUSES
NJL module diagonalises.

The 36 states block-diagonalise. Six of the nine modes pair off pairwise —
$(d_r,u_g)$ through $\Delta_3$, $(s_r,u_b)$ through $\Delta_2$, $(s_g,d_b)$
through $\Delta_1$ — and each such pair $(a,b)$ gives two $4\times4$ blocks,
one per sign $\varsigma = \pm1$:

$$
\mathcal{M}^{(\varsigma)}_{ab}(k) =
\begin{pmatrix}
-\varsigma\mu^\ast_a + \varsigma M_a & k & 0 & -\Delta_\eta \\
k & -\varsigma\mu^\ast_a - \varsigma M_a & \Delta_\eta & 0 \\
0 & \Delta_\eta & \varsigma\mu^\ast_b + \varsigma M_b & k \\
-\Delta_\eta & 0 & k & \varsigma\mu^\ast_b - \varsigma M_b
\end{pmatrix}.
$$

The remaining triple $(u_r,d_g,s_b)$ is coupled by all three gaps at once and
gives one $12\times12$ block: slot $m$ (mode $j$) carries rows
$4m+(0,1,2,3)$ with diagonal
$(-\mu^\ast_j - M_j,\; -\mu^\ast_j + M_j,\; \mu^\ast_j - M_j,\; \mu^\ast_j + M_j)$
and $k$ at $(4m, 4m{+}1)$ and $(4m{+}2, 4m{+}3)$, and the gap $\Delta_\eta$
joining slots $A$ and $B$ enters symmetrically at

$$
(4A{+}0,\,4B{+}3) = -\Delta_\eta,\quad
(4A{+}1,\,4B{+}2) = +\Delta_\eta,\quad
(4A{+}2,\,4B{+}1) = +\Delta_\eta,\quad
(4A{+}3,\,4B{+}0) = -\Delta_\eta,
$$

with $\Delta_3$ joining slots $(0,1)$, $\Delta_2$ slots $(0,2)$ and $\Delta_1$
slots $(1,2)$. Every matrix is real symmetric, its spectrum comes in $\pm$
pairs, and $\Omega$ wants the positive half — taken as **half the sum over all
36 of $|\lambda_a|$**, so a branch crossing zero inside a gapless window needs
no bookkeeping: its partner crosses back, and
$\mathrm{d}|\lambda|/\mathrm{d}x = \mathrm{sgn}(\lambda)\,\mathrm{d}\lambda/\mathrm{d}x$
carries the branch sign.

A mode **no nonzero gap touches** is left out of the blocks altogether, and
out of the unpaired reference with it. Its four Dirac components are then
exactly the unpaired ones and it contributes nothing — but as a difference it
would be zero minus an ill-conditioned number, since an ungapped branch
crosses zero at its own Fermi surface with its partner at $-0$ in the same
block. Leaving it out makes the zero exact; carrying it stalls the equilibrium
solve at $10^{-8}$.

**Why not the on-shell reduction.** Solving the free Dirac problem first,
fixing $E_f = \sqrt{k^2+M_f^2}$ and pairing the on-shell modes in an
$18\times18$ Bogoliubov–de Gennes problem
$\big[\begin{smallmatrix}\mathrm{diag}(\xi^r) & \mathcal{G}\\ \mathcal{G} & -\mathrm{diag}(\xi^r)\end{smallmatrix}\big]$
with $\xi^r_j = E_{f(j)} - r\mu^\ast_j$, is the familiar construction, and for
one gap it gives

$$
E^\pm = \sqrt{(\bar E - \bar\mu)^2 + \Delta^2} \pm \Big[\frac{E_d - E_u}{2} - \delta\mu\Big],
\quad
\bar E = \frac{E_u+E_d}{2},\;
\bar\mu = \frac{\mu^\ast_{ur}+\mu^\ast_{dg}}{2},\;
\delta\mu = \frac{\mu^\ast_{dg}-\mu^\ast_{ur}}{2}.
$$

It drops the particle–antiparticle mixing the gap induces, and what controls
that is the **mass mismatch of the pair**: at equal paired masses the closed
form reproduces the exact spectrum to $10^{-13}$ MeV whatever the mass is, and
the two part company as the masses differ — 3.4 MeV at $M = (5.5,300)$ MeV,
$\Delta = 80$ MeV, $k = 320$ MeV. So the reduction is harmless for 2SC, which
pairs $u$ with $d$, and not harmless for CFL, which pairs both with $s$: at
parameter set 1 it moves the CFL branches by up to 11 MeV, the pressure by
6–16 %, and the 2SC $\to$ CFL transition density by 9 %. $E^-$ may be
**negative**: that is the gapless window, the BCS blocking region, not an
error.

### 7.3 The pairing potential

Written as a *correction* — a difference from the unpaired spectrum:

$$
\delta\Omega_\mathrm{pair} = -\frac{1}{2\pi^2}\int_0^{\Lambda}\!\mathrm{d}k\;k^2
\Big[\tfrac12\sum_{a=1}^{36}\varphi(|\lambda_a|) - \sum_{r=\pm}\sum_{j\in\mathcal{C}}\varphi(|\xi^r_j|)\Big],
$$
$$
\varphi(x) = x + 2T\ln\!\big(1+e^{-x/T}\big),
\qquad \varphi(x) = x \text{ at } T = 0 .
$$

This vanishes **identically** at $\Delta = 0$, which is what makes the
unpaired phase a clean limit of the same code, and in the clean weak-coupling
limit it obeys the BCS logarithm,

$$
-\delta\Omega_\mathrm{pair} \longrightarrow \frac{2}{\pi^2}\,\mu^2\Delta^2\Big[\ln\frac{2\Lambda}{\Delta} - \frac12\Big],
$$

which is the `alphabag` $\delta P$ of §4.3 with the logarithm still in it.
$\mathcal{C}$ is the set of modes the blocks cover. Both signs of $r$ are
summed in the reference: the antiparticle branches contribute 8.8 % of the
particle piece at $\Lambda = 600$ MeV and 17.1 % at 1000 MeV. The $|\xi_j|$
subtraction kinks at each of the nine $k_{F,j}$, so the pairing quadrature is
split there (and at $k_{F,j}\pm 25T$) exactly as in §4.1. It is the
*splitting* that buys the accuracy, not the node count: at 100 nodes per panel
the relative error is $3\times10^{-14}$ where a single panel of 800 nodes
reaches $2\times10^{-7}$. The shipped rule is 24 Gauss–Legendre nodes per
panel on the in-medium pass, overridable per call, and 12 on the two vacuum
passes of the RG split (§8.2), which the call does not reach.

### 7.4 The gap equations, and everything else the same pass returns

Since $\varphi'(x) = \tanh(x/2T)$, differentiating by Hellmann–Feynman on
$H^r$ gives, with eigenvectors $|V_a\rangle$ in the doubled basis and $P_j$
the projector on mode $j$:

$$
\frac{\Delta_\eta}{2G_D} - \frac{1}{2\pi^2}\sum_r\int\!\mathrm{d}k\,k^2 \sum_a
\Big\langle V^r_a \Big| \begin{pmatrix}0 & B_\eta\\ B_\eta & 0\end{pmatrix} \Big| V^r_a \Big\rangle
\tanh\frac{E^r_a}{2T} \;=\; 0,
$$

$$
\delta n_j = \frac{1}{2\pi^2}\sum_r\int\!\mathrm{d}k\,k^2
\Big[\sum_a \tanh\frac{E^r_a}{2T}\frac{\partial E^r_a}{\partial\mu_j} + r\tanh\frac{\xi^r_j}{2T}\Big],
\qquad \frac{\partial H^r}{\partial \mu_j} = -r\,(P_j \oplus -P_j),
$$

$$
\delta\rho_{s,f} = -\frac{1}{2\pi^2}\sum_r\int\!\mathrm{d}k\,k^2
\Big[\sum_a \tanh\frac{E^r_a}{2T}\frac{\partial E^r_a}{\partial M_f} - \sum_{j\in f}\frac{M_f}{E_j}\tanh\frac{\xi^r_j}{2T}\Big],
$$
$$
\frac{\partial H^r}{\partial M_f} = \mathrm{diag}(d)\oplus-\mathrm{diag}(d), \quad d_j = \frac{M_f}{E_j}\delta_{f(j),f},
$$

$$
\delta s = \frac{1}{2\pi^2}\sum_r\int\!\mathrm{d}k\,k^2\sum_a\big[\psi(E^r_a) - \psi(|\xi^r_a|)\big],
\qquad \psi(x) = 2\ln\!\big(1+e^{-x/T}\big) + \frac{x}{T}\Big[1-\tanh\frac{x}{2T}\Big].
$$

All four come from ONE quadrature pass and one batched diagonalisation;
computing them separately would diagonalise the same blocks five times, and
finite-differencing them instead was measured 40× slower and ill-conditioned
enough to lose convergence.

**The kernel is not $\Delta/|E|$** (trap 2). That form — obtained by
differentiating $|E|$ as though every branch were positive — is wrong by a
factor 12.0 at $\Delta = 40$ MeV, 1.7 at 60 and 1.3 at 80 for $\mu_u = 400$,
$\mu_d = 500$ MeV, and it makes the gap *grow* with the mismatch, the opposite
of the physics. It agrees with the true kernel only where every branch is
positive.

**Paired densities and entropy are not the unpaired integrals** (trap 3). At
$\mu_B = 1400$ MeV, $T = 20$ MeV, $\Delta_3 = 80$ MeV the unpaired density
formula is wrong by $-21.1\,\%$ on the paired $u$ modes and $+11.6\,\%$ on the
paired $d$ modes. The entropy is worse: in a fully gapped phase the ratio of
paired to unpaired entropy is $2\times10^{-4}$ at $T = 5$ MeV. This is the
single largest departure from the `alphabag` treatment, where the pairing term
is added to $P$ and differentiated analytically.

**The gap equation has three roots** (trap 4). With a mismatch,
$R(\Delta) = \Delta/2G_D - \mathrm{kernel}$ vanishes at $\Delta = 0$, at a
barrier maximum, and at the physical BCS root, so a fixed bracket returns
whichever it happens to contain. At $\mu^\ast = 450$ MeV, $\eta_D = 0.75$ the
roots are 92.71 MeV at zero mismatch and $(32.4, 92.71)$, $(52.5, 92.71)$,
$(59.9, 92.71)$ at $\delta\mu = 50, 60, 65$ MeV; the free-energy crossover sits
at $\delta\mu_c = 63.59$ MeV, a fraction 0.970 of the weak-coupling
Clogston–Chandrasekhar value $\Delta_0/\sqrt2$, the 3 % deficit being the
finite cutoff.

---

## 8. Regularization: the vacuum at $\Lambda$, the medium at $\Lambda_\mathrm{UV}$

A sharp cutoff on EVERY momentum integral is what the model was fitted with,
and it is unusable at the densities this model is applied to. With
$\Lambda = 602.3$ MeV and quark potentials of 400–500 MeV the medium reaches
the cutoff: the 2SC gap peaks at $\mu^\ast = 0.83\,\Lambda$ and is identically
zero by $\mu^\ast = 1.13\,\Lambda$, where the loop contributions are cut off
entirely and the model silently returns a free gas. Measured here at
$\eta_D = 1$:

| $\mu^\ast/\Lambda$ | 0.664 | 0.830 | 0.996 | 1.129 | 1.328 | 1.494 |
|---|---|---|---|---|---|---|
| $\Delta_3$ [MeV] | 141.06 | 149.48 | 113.33 | 0.00 | 0.00 | 0.00 |

The fix is renormalization-group consistency (Gholami, Hofmann & Buballa, PRD
**111**, 014021 (2025) [arXiv:2408.06704]): require that the answer not depend
on the scale the theory is initialized at,

$$
\lim_{\Lambda_\mathrm{UV}\to\infty}\;\Lambda_\mathrm{UV}\,\frac{\partial\Gamma}{\partial\Lambda_\mathrm{UV}} = 0 .
$$

The vacuum keeps the cutoff it was FITTED at and only the medium runs:

$$
\Omega = \mathcal{V}(\chi) - \frac{1}{2\pi^2}\Big[\int_0^{\Lambda}\!\mathrm{d}p\,p^2\,A_\mathrm{vac}(\chi)
+ \int_0^{\Lambda_\mathrm{UV}}\!\mathrm{d}p\,p^2\big(A(\mu,T,\chi) - A_\mathrm{vac}(\chi)\big)\Big],
$$

with $A_\mathrm{vac}(\chi) = A(\mu=0,T=0,\chi)$ the vacuum integrand AT THE
SAME CONDENSATES — **gaps included**, which is the half that is easy to drop.
The $\Delta$-dependent Dirac sea is a vacuum quantity and keeps $\Lambda$;
leaving it in the medium remainder makes that remainder diverge
QUADRATICALLY in $\Lambda_\mathrm{UV}$ instead of logarithmically, and no
counterterm of the form below can cancel that.

$\lambda = \Lambda_\mathrm{UV}/\Lambda$ is the one parameter that says which
scheme is in use. It is 10 by default and $\lambda = 1$ is the conventional
sharp-cutoff model, exactly and not approximately — see the counterterm's
$\lambda = 1$ limit below.

### 8.1 The medium divergence, and the counterterm that removes it

In an UNPAIRED phase the medium remainder converges and nothing more is
needed: at $T = 0$ the occupations are step functions cut at $k_F$ and the
cutoff never binds, so the unpaired numbers are independent of $\lambda$ to
the last bit. This is the “vacuum/medium separation” that works in ordinary
NJL and fails under pairing, because there the cancellation that makes
$f_\mathrm{vac} = 2\sqrt{M^2+p^2}$ no longer happens and the remainder carries
a logarithm. Summing the six Cooper pairs $(i,j)$ with mean potential
$\bar\mu_{ij} = (\mu^\ast_i + \mu^\ast_j)/2$,

$$
\Omega_\mathrm{med} \;\sim\; -\frac{1}{\pi^2}\sum_{(ij)} \bar\mu_{ij}^2\,\Delta_\eta^2\,\ln\Lambda_\mathrm{UV}.
$$

The counterterm is the **massless scheme** of Gholami *et al.* (their
Eq. C7), which sets $M = 0$ in the renormalization factors — and is therefore
the scheme with a closed form, the one Kunkel *et al.* use, and the one
implemented here:

$$
\delta\Omega_\mathrm{ct} = \frac{1}{\pi^2}\sum_{(ij)}\bar\mu_{ij}^2\,\Delta_\eta^2\;g(\Delta_\eta),
$$

$$
g(\Delta) = \frac{\Lambda}{\sqrt{\Lambda^2+\Delta^2}}
- \frac{\Lambda_\mathrm{UV}}{\sqrt{\Lambda_\mathrm{UV}^2+\Delta^2}}
+ \ln\frac{\Lambda_\mathrm{UV}+\sqrt{\Lambda_\mathrm{UV}^2+\Delta^2}}{\Lambda+\sqrt{\Lambda^2+\Delta^2}} .
$$

The six pairs are the two colour choices per gap:

| gap | pairs |
|---|---|
| $\Delta_1$ | $(d_g,s_b)$, $(d_b,s_g)$ |
| $\Delta_2$ | $(u_r,s_b)$, $(u_b,s_r)$ |
| $\Delta_3$ | $(u_r,d_g)$, $(u_g,d_r)$ |

Within a pair the colour potential $\mu_3$ cancels, so the two pairs of one
gap share a $\bar\mu$ and the sum may equally be written over the three gaps
with a coefficient $2/\pi^2$, which is how Eq. C7 states it.

**Two limits.** $g \to \ln(\Lambda_\mathrm{UV}/\Lambda)$ for large
$\Lambda_\mathrm{UV}$, which is the logarithm the divergence needs cancelled;
and $g = 0$ IDENTICALLY at $\Lambda_\mathrm{UV} = \Lambda$. The second is why
one parameter carries the scheme and no boolean stands beside it (CLAUDE.md
§4): at $\lambda = 1$ the counterterm is not small, it is zero, and the
sharp-cutoff model is recovered bit for bit.

**It is not only a term in $\Omega$.** $\delta\Omega_\mathrm{ct}$ depends on
the potentials, so it carries a density, and on the gaps, so it enters the gap
equations:

$$
\delta n_j = -\frac{\partial\,\delta\Omega_\mathrm{ct}}{\partial\mu^\ast_j}
= -\frac{1}{\pi^2}\sum_{(ij)\ni j}\bar\mu_{ij}\,\Delta_\eta^2\,g(\Delta_\eta),
$$

$$
\frac{\mathrm{d}}{\mathrm{d}\Delta}\Big[\Delta^2 g\Big]
= 3\Delta\Big(\frac{\Lambda}{A} - \frac{\Lambda_\mathrm{UV}}{B}\Big)
+ 2\Delta\ln\frac{\Lambda_\mathrm{UV}+B}{\Lambda+A}
+ \Delta^3\Big(\frac{\Lambda_\mathrm{UV}}{B^3} - \frac{\Lambda}{A^3}\Big),
$$

with $A = \sqrt{\Lambda^2+\Delta^2}$, $B = \sqrt{\Lambda_\mathrm{UV}^2+\Delta^2}$.
So the gap row of the residual is
$\Delta_\eta/(2G_D) - \mathrm{kernel}_\eta + \partial(\delta\Omega_\mathrm{ct})/\partial\Delta_\eta$.
Adding the counterterm to $\Omega$ alone leaves Euler violated and the gaps
solving the wrong equation, and both failures look like a plausible equation
of state. It carries no explicit $T$ and no mass, so it contributes to neither
$s$ nor the scalar density.

### 8.2 What it costs, and one numerical trap

Three quadrature passes instead of one — the medium at $\Lambda_\mathrm{UV}$,
and the vacuum block at $\Lambda_\mathrm{UV}$ and at $\Lambda$ — over a
momentum range ten times wider. At $\lambda = 1$ the two vacuum blocks are the
same integral and the single pass is taken directly.

**The vacuum passes run on half the nodes.** A vacuum block is evaluated at
$\mu^* = 0$ and $T = 0$ whatever the state's temperature, so it has no Fermi
surface to split at and no thermal collar, and its rule cannot depend on $T$.
It runs on 12 Gauss–Legendre nodes per panel against the in-medium pass's 24.
Measured against 64 nodes on the same panels, at converged CFL and 2SC states
over $n_B = 0.55$–1.50 fm⁻³, 12 nodes leave $\delta\rho_s$ at
$2.4\times10^{-11}$ in the worst case — 2SC at 1.30 fm⁻³, where
$M_u = 10.7$ MeV lies inside the lowest geometric panel
$[0, \Lambda_\mathrm{UV}/2^7]$ — and at round-off elsewhere; 8 nodes leave
$M_u$ at $2\times10^{-8}$ there. The in-medium pass keeps 24 because at
$T > 0$ its panels around each $k_F$ are the $\pm 25T$ collars of §4.1,
hundreds of MeV wide at $T = 20$–30 MeV, and 12 nodes across them leave $P$ at
up to $1.7\times10^{-7}$ and $s$ at up to $1.4\times10^{-6}$ relative (16 leave $P$ at
$2\times10^{-9}$ and $s$ at $3\times10^{-8}$). The three passes need not share
a rule — measured, the decoupled one takes the same Newton steps and delivers
the same rows — but the residual and its analytic Jacobian must take the
vacuum passes on the SAME rule, so both read one constant,
`thermodynamics.VACUUM_NODES_PER_PANEL`.

**The panels have to follow the cutoff.** The pairing quadrature breaks at
each Fermi momentum, which at $\lambda = 1$ covers the whole interval; at
$\lambda = 10$ it leaves everything between the highest $k_F$ and 6023 MeV in
ONE panel, across which no number of Gauss nodes resolves a $1/p$ tail. That
mis-integrates the pairing potential by $4.0\times10^{-7}$ relative — small
enough to look like round-off and large enough to make a warm-started table
and a cold point solve disagree past their convergence gate. Geometric panels
at $\Lambda_\mathrm{UV}/2, \Lambda_\mathrm{UV}/4, \dots$ down to the highest
Fermi momentum bring it to $2.9\times10^{-13}$ at the same node count.
The medium integrals of §4.1 take fixed geometric points of their own at
$T > 0$ (Difference 4).

### 8.3 What it buys

The gaps rise monotonically instead of collapsing — at $\eta_D = 1$ the table
above becomes 166.71, 214.51, 251.50, 276.16, 306.85, 327.65 MeV — and the
density ceiling $\Lambda^3/\pi^2 = 2.881$ fm⁻³, which is a regularization
artifact rather than physics, moves to $\Lambda_\mathrm{UV}^3/\pi^2$ and stops
binding. The residual $\lambda$-dependence is the $O(1/p^3)$ tail the
asymptotic expansion drops: doubling $\lambda$ from 10 to 20 moves $\Omega$
and the gaps by $1.4\times10^{-3}$ (2SC) and $1.9\times10^{-3}$ (CFL), which
matches the $<1\,\%$ Gholami *et al.* report for the same doubling.

---

## 9. The vector sector

With $n_q = \sum_j n_j$ the total quark density, the vector interaction energy
and self-energy are

$$
W(n_q) = G_V(n_q)\,n_q^2,
\qquad
\Sigma_V = \frac{\mathrm{d}W}{\mathrm{d}n_q} = \big(2 - \alpha_\mathrm{eff}\big)G_V(n_q)\,n_q,
$$
$$
\alpha_\mathrm{eff} = -\frac{\mathrm{d}\ln G_V}{\mathrm{d}\ln n_q},
\qquad
\mu^\ast_j = \mu_j - \Sigma_V .
$$

Three forms are implemented, selected by the tier-2 choice:

| `vector_form` | $G_V$ | $\alpha_\mathrm{eff}$ |
|---|---|---|
| `"constant"` | $\eta_V G_S$ | $0$ |
| `"power_law"` | $\eta_V G_S\,(n_\mathrm{ref}/n_q)^{\alpha}$ | $\alpha$ |
| `"gluon_exchange"` | $\dfrac{(G_{V0}/G_S)\,G_S}{1+u}$, $u = \dfrac{8k_F^2}{9M_g^2}$, $k_F = \big(\tfrac{\pi^2 n_q}{2}\big)^{1/3}$ | $\dfrac{2}{3}\dfrac{u}{1+u}$ |

The power law's $\eta_V G_S$ is the coupling *at* $n_\mathrm{ref}$, so the
constant form is the $\alpha = 0$ member of the same family; $n_\mathrm{ref}$
is declared in fm⁻³ and multiplied by $(\hbar c)^3$ before it meets $n_q$. The
gluon-exchange form takes its strength from its own $G_{V0}/G_S$ rather than
from $\eta_V$, because a run using it is not a run at a constant coupling of
the same size.

**Why the density dependence exists.** With chiral symmetry restored the
scalar channel dies and the high-density behaviour is set entirely by the
vector term. At constant $G_V$ the interaction energy grows like $n^2$ against
the kinetic $n^{4/3}$ and the sound speed runs away to 1 (Zel'dovich). Writing
$\varepsilon = \sum_i C_i n^{p_i}$, each term contributes
$P_i = C_i(p_i-1)n^{p_i}$, so

$$
c_s^2 = \frac{\sum_i C_i p_i (p_i-1) n^{p_i-1}}{\sum_i C_i p_i n^{p_i-1}},
\qquad
c_s^2(n\to\infty) = \max\big(1-\alpha,\;\tfrac13\big) \text{ for } G_V \sim n^{-\alpha},
$$

since the vector term then has $p_V = 2-\alpha$ against the free-quark $4/3$.
$\alpha = 2/3$ is the marginal exponent, and it is marginal *identically*, not
asymptotically: there the vector term's own pressure is exactly one third of
its own energy density at every density. The gluon-exchange form reaches
$\alpha_\mathrm{eff} = 2/3$ as a consequence of its own structure with no
tuning — 0.049, 0.419, 0.592, 0.649 at $n_q = 10^6, 10^8, 10^9, 10^{10}$ MeV³
— which is why it is the recommended variant. Pairing does not change the
asymptotics: $c_s^2 \to \tfrac13 + \tfrac29\Delta^2/\mu^2$, which dies as
$1/\mu^2$.

Ivanytskyi [arXiv:2409.05859] reaches the same conclusion from the other
direction, and the agreement is worth stating: in a *nonlocal* NJL a local
vector channel gives $\omega_\infty \to -\mu + (3\pi^2\mu/G_V d)^{1/3}$,
$p = \mu^2/4G_V$ and $c_s^2 = 1$ — the identical Zel'dovich runaway — and it
is cured by letting the interaction fall off with momentum. Our
density-dependent $G_V$ and his form factor are two ways of writing the same
suppression; §17 compares them.

**The rearrangement term is mandatory.** Once $G_V$ depends on the density,
$\Sigma_V$ is $\mathrm{d}W/\mathrm{d}n_q$ and not $2G_V n_q$; the ratio is
0.833 at $\alpha = 1/3$ and 0.667 at $2/3$, and using the naive form shifts
$P$ by about 5 % and breaks $n = \mathrm{d}P/\mathrm{d}\mu$ at the first
digit. (A coupling that depends on a mean *field* needs no such term, because
it enters through that field's own equation of motion. A density-dependent one
does.) `vmit`'s $V = a\hbar c\,n_q$ is the $\alpha_\mathrm{eff} = 0$ case with
$a\hbar c = 2G_V$, and needs no rearrangement for that reason.

### 9.1 The flavour octet

The second vector channel of §1,
$-G_{V8}\sum_{a=1}^{8}[(\bar q\gamma^\mu\tau_a q)^2 + (\bar q\gamma^\mu\gamma_5\tau_a q)^2]$
with $G_{V8} = \eta_{V8}G_S$. In uniform, unpolarized matter only the time
components of the two diagonal generators have an expectation value, the
octet densities

$$
\rho_3 = n_u - n_d, \qquad \rho_8 = \frac{n_u + n_d - 2n_s}{\sqrt3},
$$

and the mean-field energy and self-energies are

$$
W_8 = G_{V8}\big(\rho_3^2 + \rho_8^2\big)
    = G_{V8}\Big(2\sum_f n_f^2 - \tfrac23 n_q^2\Big),
\qquad
\Sigma_{V3} = \frac{\partial W_8}{\partial\rho_3} = 2G_{V8}\rho_3,
\qquad
\Sigma_{V8} = \frac{\partial W_8}{\partial\rho_8} = 2G_{V8}\rho_8 .
$$

Flavour $f$ is shifted by $(\lambda_3)_{ff}\Sigma_{V3} + (\lambda_8)_{ff}\Sigma_{V8}
= G_{V8}\,(4n_f - \tfrac43 n_q)$, on top of the singlet $\Sigma_V$ (§2).
$\Omega$ gains $-(\Sigma_{V3}\rho_3 + \Sigma_{V8}\rho_8 - W_8)$ and
$\varepsilon$ gains $+W_8$, the octet twins of the singlet's
$-(\Sigma_V n_q - W)$ and $+W$; $\Sigma_{V3}$ and $\Sigma_{V8}$ are two more
fields with two more rows (§12.1). The coupling is constant, so there is no
rearrangement term. Euler holds term by term because
$\sum_j(\mu_j - \mu^\ast_j)n_j = \Sigma_V n_q + \Sigma_{V3}\rho_3 + \Sigma_{V8}\rho_8$.

**Why the singlet cannot do what the octet does.** At fixed $n_B$ the singlet
shifts every $\mu^\ast_j$ by the same $\Sigma_V$; beta equilibrium,
neutrality, colour neutrality and the gap equations involve only differences of
potentials and the $\mu^\ast$ themselves, so the masses, gaps, flavour
fractions and the winning pattern do not depend on $G_V$ at all, and
$P \to P + \Sigma_V n_q - W$, $\varepsilon \to \varepsilon + W$,
$\mu_B \to \mu_B + 3\Sigma_V$ exactly — for any $G_V(n_q)$, at any $T$, paired
or not (`verify/check_vector_octet` holds it to $10^{-8}$ with the octet on, so
a scan over $\eta_V$ needs one solve per $(\eta_D, \eta_{V8})$).
`singlet_vector_terms(par, n_B)` returns the two additions,
$(\Sigma_V n_q - W,\; W)$ in MeV fm⁻³ with $n_q = 3n_B$, for a line solved at
$\eta_V = 0$; the shift of $\mu_B = (\varepsilon + P)/n_B$ follows from them.
A direct solve at $\eta_V \neq 0$ can land on a different root of a pattern
than the shifted one (its seed chooses the root): the shift is exact, the
root choice is not. The octet
gives each flavour its own shift: in cold neutral matter at $3n_0$, with
$n_u : n_d : n_s \approx 1 : 2 : 0$, the $d$ quark is pushed up by
$4G_{V8}n_d$ and the absent $s$ quark by nothing, which at $\eta_{V8} = 1.05$ is
158 MeV — more than the 45 MeV by which $\mu^\ast_d$ falls short of $M_s$ — so
strangeness appears where the singlet model has none.

**Where it vanishes.** In gapped CFL at $T = 0$ the locking forces
$n_u = n_d = n_s$, so $\rho_3 = \rho_8 = 0$ and the octet drops out of the
state identically (`verify/check_vector_octet`, $10^{-8}$). It acts in
unpaired, 2SC and gapless matter, on the competition between them and CFL, and
wherever a fixed $Y_C$ forces $n_u \neq n_d$.

**What it does to $M_s$.** Cold, neutral, unpaired beta equilibrium at the
RKH vacuum with $\eta_V = 0.7$ (the singlet changes nothing here), $M_s$ in
MeV:

| $\eta_{V8}$ | $3n_0$ | $4n_0$ | $5n_0$ | $6n_0$ | $8n_0$ | $10n_0$ | $s$ onset |
|---|---|---|---|---|---|---|---|
| 0 (singlet only) | 463.5 | 463.0 | 438.8 | 387.0 | 295.5 | 239.6 | $4.1n_0$ |
| 0.5 (Fierz) | 453.2 | 410.3 | 366.5 | 327.5 | 267.0 | 225.0 | $2.6n_0$ |
| 1.05 (nonet at $\eta_V = 0.7$) | 424.8 | 382.9 | 344.8 | 311.4 | 258.5 | 220.4 | $1.9n_0$ |

These agree to $10^{-8}$ MeV with an independent closed-form solution of the
same equations (`test/njl/test_vector_octet.py`). The octet matters most at
4–6 $n_0$ and fades at high density, where Pauli blocking sets $M_s$.

---

## 10. The grand potential, and the totals

### 10.1 $\Omega(T, \mu; M, \Delta, \mu_3, \mu_8, \Sigma_V, \Sigma_{V3}, \Sigma_{V8})$ in full

The strong sector alone — no leptons, no photons — at temperature $T$, the
three conserved-charge potentials, the two colour potentials, and the fields
$M_f$, $\Delta_\eta$, $\Sigma_V$, $\Sigma_{V3}$, $\Sigma_{V8}$. With $\mu^\ast_j$ the effective mode
potential of §2, $E_j(k) = \sqrt{k^2 + M_{f(j)}^2}$, $g = 2$,
$g_\mathrm{sea} = 6$:

$$
\Omega = \Omega_\mathrm{med} + \Omega_\mathrm{sea} + \mathcal{C}
 + \Omega_V + \delta\Omega_\mathrm{pair} + \mathcal{D} + \delta\Omega_\mathrm{ct}
 - \Omega_\mathrm{vac},
$$

term by term:

| term | written out | § |
|---|---|---|
| medium | $\Omega_\mathrm{med} = -\sum_{j=1}^{9}\dfrac{g}{2\pi^2}\displaystyle\int_0^{\Lambda_\mathrm{UV}}\!\mathrm{d}k\,k^2\,T\Big[\ln\big(1+e^{-(E_j-\mu^\ast_j)/T}\big)+\ln\big(1+e^{-(E_j+\mu^\ast_j)/T}\big)\Big]$ | 4.1 |
| Dirac sea | $\Omega_\mathrm{sea} = -\sum_f \varepsilon_\mathrm{sea}(M_f)$, $\varepsilon_\mathrm{sea}(M) = \dfrac{g_\mathrm{sea}}{2\pi^2}\cdot\dfrac18\Big[\Lambda(2\Lambda^2+M^2)R - M^4\,\mathrm{arcsinh}\dfrac{\Lambda}{M}\Big]$, $R = \sqrt{\Lambda^2+M^2}$ | 6 |
| condensates | $\mathcal{C} = 2G_S\sum_f\phi_f^2 - 4K\phi_u\phi_d\phi_s$, $\ \phi_f = -\rho_s^\mathrm{vac}(M_f) + \sum_a\rho_{s,(f,a)} + \delta\rho_{s,f}$ | 6 |
| vector | $\Omega_V = -\big(\Sigma_V n_q - W(n_q)\big) - \big(\Sigma_{V3}\rho_3 + \Sigma_{V8}\rho_8 - W_8\big)$, $W = G_V(n_q)\,n_q^2$, $W_8 = G_{V8}(\rho_3^2 + \rho_8^2)$ | 9, 9.1 |
| pairing | $\delta\Omega_\mathrm{pair} = \big[\delta\Omega(\Lambda_\mathrm{UV};\mu^\ast,T) - \delta\Omega(\Lambda_\mathrm{UV};0,0)\big] + \delta\Omega(\Lambda;0,0)$ | 7.3, 8 |
| | $\delta\Omega(k_\mathrm{max};\mu^\ast,T) = -\dfrac{1}{2\pi^2}\displaystyle\int_0^{k_\mathrm{max}}\!\mathrm{d}k\,k^2\Big[\tfrac12\sum_{a=1}^{36}\varphi(|\lambda_a|) - \sum_{r=\pm}\sum_{j\in\mathcal{C}}\varphi(|\xi^r_j|)\Big]$, $\varphi(x) = x + 2T\ln(1+e^{-x/T})$ | 7.3 |
| pairing cost | $\mathcal{D} = \sum_\eta \Delta_\eta^2/(4G_D)$ | 7.4 |
| counterterm | $\delta\Omega_\mathrm{ct} = \dfrac{1}{\pi^2}\sum_{(ij)}\bar\mu_{ij}^2\,\Delta_\eta^2\,g(\Delta_\eta)$, $\bar\mu_{ij} = (\mu^\ast_i+\mu^\ast_j)/2$ | 8.1 |
| vacuum | $\Omega_\mathrm{vac} = -\sum_f\varepsilon_\mathrm{sea}(M_f^\mathrm{vac}) + \mathcal{C}^\mathrm{vac}$ | 6 |

$\lambda_a(k)$ are the 36 eigenvalues of the Dirac-basis spectrum of §7.2 at
$(M, \mu^\ast, \Delta)$, $\xi^r_j = E_j - r\mu^\ast_j$ the unpaired ones, and
$\mathcal{C}$ in the pairing line the set of modes some nonzero gap touches.
At $\lambda = 1$ the two vacuum passes are the same integral and
$\delta\Omega_\mathrm{pair} = \delta\Omega(\Lambda;\mu^\ast,T)$, while
$g \equiv 0$ removes $\delta\Omega_\mathrm{ct}$. `thermodynamics.state_at`
assembles exactly this, in this order.

**Why $M_f$ and not $\sigma_f$.** The code takes the constituent masses as the
fields and evaluates the condensates $\phi_f$ from the integrals at the state;
the mass rows $M_f = m_f - 4G_S\phi_f + 2K\phi_g\phi_h$ of §12.1 are then the
stationarity of $\Omega$ in the scalar mean fields. The other rows are its
other stationarity conditions: $\partial\Omega/\partial\Delta_\eta = 0$ is the
gap row $\Delta_\eta/(2G_D) - \mathrm{kernel}_\eta + \partial\,\delta\Omega_\mathrm{ct}/\partial\Delta_\eta$,
$\Sigma_V = \mathrm{d}W/\mathrm{d}n_q$ and $\Sigma_{V3,8} = 2G_{V8}\rho_{3,8}$ are the vector ones, and colour
neutrality is $n_{3,8} = -\partial\Omega/\partial\mu_{3,8} = 0$. $\Omega$ at a
solution of all of them is the mean-field grand potential; off it, it is the
function the solver evaluates, and the solver drives the rows, not
$|\nabla\Omega|$, to zero.

### 10.2 $P$, $n_i$, $s$ and $\varepsilon$

$$
P = -\Omega,
\qquad
n_j = -\frac{\partial\Omega}{\partial\mu_j} = n_{\mathrm{med},j} + \delta n_j + \delta n_j^\mathrm{ct},
\qquad
s = -\frac{\partial\Omega}{\partial T} = \sum_j s_{\mathrm{med},j} + \delta s,
$$

with the medium integrals of §4.1, the Hellmann–Feynman corrections
$\delta n_j$, $\delta s$ of §7.4 (under the same RG split as
$\delta\Omega_\mathrm{pair}$) and the counterterm's $\delta n_j^\mathrm{ct}$ of
§8.1; the counterterm carries no $T$ and adds nothing to $s$. The energy
density is $\varepsilon = \Omega + Ts + \sum_j\mu_j n_j$, assembled term by
term so that no large cancellation is taken:

$$
\begin{aligned}
\varepsilon &= \sum_j \varepsilon_{\mathrm{med},j} - \sum_f \varepsilon_{\mathrm{sea},f} + \mathcal{C} + W + W_8
 + \varepsilon_\mathrm{pair} + \varepsilon_\mathrm{ct} - \varepsilon_\mathrm{vac}, \\
\varepsilon_\mathrm{pair} &= \delta\Omega_\mathrm{pair} + \mathcal{D} + T\,\delta s + \sum_j \mu^\ast_j\,\delta n_j, \\
\varepsilon_\mathrm{ct} &= \delta\Omega_\mathrm{ct} + \sum_j \mu^\ast_j\,\delta n_j^\mathrm{ct} .
\end{aligned}
$$

The terms that differ between $P$ and $\varepsilon$ are the medium ($P_\log$
against $\varepsilon_\mathrm{med}$), the vector sector ($-\Omega_V = \Sigma_V
n_q - W + \Sigma_{V3}\rho_3 + \Sigma_{V8}\rho_8 - W_8$ against $+W + W_8$) and the pairing and counterterm pieces, which enter
$\varepsilon$ with their $T\,\delta s + \sum\mu^\ast\delta n$; the sea, the
condensate cost and the vacuum constant enter both with opposite sign.

### 10.3 The charges, the colour densities and Euler

Both $\Omega$ and $\varepsilon$ carry the *same* vacuum constant, so
$\Omega_\mathrm{vac} = \varepsilon_\mathrm{vac}$ exactly and Euler survives the
subtraction. The conserved-charge sums are

$$
n_j = n_{\mathrm{med},j} + \delta n_j + \delta n_j^\mathrm{ct},
\qquad
n_q = \sum_j n_j, \quad n_B = \frac{n_q}{3},
$$
$$
n_C = \sum_j q_{f(j)} n_j,
\qquad
n_S = \sum_j s_{f(j)} n_j,
$$

and the colour densities that neutrality sets to zero,

$$
n_3 = \sum_f \big(n_{(f,r)} - n_{(f,g)}\big),
\qquad
n_8 = \sum_f \big(n_{(f,r)} + n_{(f,g)} - 2 n_{(f,b)}\big),
$$

these being the generator densities up to the constants $1/2$ and $1/3$; a row
that must vanish does not care about its normalisation.

**Euler.** The assembly gives

$$
\varepsilon + P = T s + \sum_j \mu_j n_j
$$

with the *physical* mode potentials, since
$\sum_j \mu^\ast_j n_j + \Sigma_V n_q + \Sigma_{V3}\rho_3 + \Sigma_{V8}\rho_8 = \sum_j \mu_j n_j$. This is audited at
every solved point. Three assembly bugs found during development each produced
a plausible equation of state and each was caught here: a sign error in
$\varepsilon$ ($O(1)$); the pairing cost and $\delta\Omega_\mathrm{pair}$
dropped from both sums ($7.7\times10^{-3}$, small enough to pass for
quadrature); and $\delta s$ dropped, which fails only at $T>0$.

---

## 11. Leptons, photons and the untracked neutrinos

The leptons are added to the totals **after** the matter and are not part of
the phase: they feel no field the quarks feel, carry no colour, and a phase
does not own them — which is why $\Omega$, $\varepsilon$ and $s$ above contain
none of them and why the phase-adapter block does not either. **Their
integrals are not cut**: the cutoff regularises the four-fermion interaction,
and a free lepton has none, so its momentum integral runs to infinity.

One charged lepton of mass $m_l$ and degeneracy $g_l = 2$ at potential
$\mu_l$:

$$
\begin{aligned}
n_l &= \frac{g_l}{2\pi^2}\int_0^{\infty}\!\mathrm{d}k\,k^2\,(f^+ - f^-), \\
\varepsilon_l &= \frac{g_l}{2\pi^2}\int_0^{\infty}\!\mathrm{d}k\,k^2\,E\,(f^+ + f^-), \\
P_l &= \frac{g_l}{2\pi^2}\int_0^{\infty}\!\mathrm{d}k\,k^2\,T\Big[\ln\big(1+e^{-(E-\mu_l)/T}\big)+\ln\big(1+e^{-(E+\mu_l)/T}\big)\Big], \\
s_l &= \frac{\varepsilon_l + P_l - \mu_l n_l}{T},
\end{aligned}
$$

the same integrands as the medium ones with the upper limit at infinity, so
their $T=0$ limit is the closed forms of §4.1 with
$k_F = \sqrt{\mu_l^2 - m_l^2}$ and no $\min$. They are evaluated by the JEL
expansion of `eos/general`, the one home the Fermi integrals of this
repository have; the forms above are what it approximates and what any
alternative implementation is checked against.

For a **massless** species — every neutrino here — they close in elementary
functions, with $g_\nu = 1$ per flavour and antineutrinos included:

$$
n_\nu = \frac{g_\nu}{6\pi^2}\big(\mu_\nu^3 + \pi^2\mu_\nu T^2\big),
\qquad
P_\nu = \frac{g_\nu}{24\pi^2}\Big(\mu_\nu^4 + 2\pi^2\mu_\nu^2 T^2 + \frac{7\pi^4}{15}T^4\Big),
$$
$$
\varepsilon_\nu = 3P_\nu,
\qquad
s_\nu = \frac{g_\nu}{6}\Big(\mu_\nu^2 T + \frac{7\pi^2}{15}T^3\Big),
$$

and the photon gas, massless with $g_\gamma = 2$ and $\mu = 0$, is
Stefan–Boltzmann:

$$
P_\gamma = \frac{\pi^2}{45}T^4,\quad
\varepsilon_\gamma = 3P_\gamma,\quad
s_\gamma = \frac{4\pi^2}{45}T^3,\quad
n_\gamma = \frac{2\zeta(3)}{\pi^2}T^3 .
$$

The neutrino form at $\mu_\nu = 0$ gives $P_\nu/P_\gamma = 7/8$, which is the
check that the degeneracy is the one stated.

**Which species are present, and at which potential.** Electrons always, at
$\mu_e = \mu_{\nu_e} - \mu_C$ in a beta-equilibrium mode; muons wherever the
`muons` flag allows them, at $\mu_\mu = \mu_e - \mu_{\nu_e}$, which is
muon-decay equilibrium with a transparent muon family. The electron neutrino
appears only when it is trapped, $\mu_{\nu_e}\neq0$; free streaming means
$\mu_{\nu_e} = 0$, and then it carries neither lepton number nor pressure,
which is what free streaming is. The `thermal_neutrinos` flag adds the
flavours NOT tracked in the composition as $\mu = 0$ gases: three when the
electron neutrino free-streams, two when it is trapped, since the trapped
flavour is already counted at its own potential. Photons follow the flag of
the same name.

In a fixed-fraction mode with `leptons=True` none of this applies: there
$\mu_C$ is an unknown fixed by the charge condition, so the leptons are solved
**after** the matter, from the one condition $n_e + n_\mu = n_C$ at a single
potential with $\mu_\mu = \mu_e$ (no neutrinos: a fixed-$Y_C$ table is not a
trapped one). Where the matter turns out *negatively* charged, $n_C \le 0$,
there is nothing for electrons to neutralize and the lepton blocks are empty
with $\mu_e = 0$; positrons are not added. With `leptons=False` the result is
charged matter, which is what a mixed-phase construction needs per pure phase.

---

## 12. The equations solved

### 12.1 One unknown set, one row per unknown

Every solve in this model is a RESTRICTION of one system. Its unknowns are the
nine fields (`species.FIELDS`), the three conserved-charge potentials
(`species.POTENTIALS`) and the electron-neutrino potential,

$$
U = \big(M_u, M_d, M_s,\ \Delta_1, \Delta_2, \Delta_3,\ \mu_3, \mu_8,\ \Sigma_V, \Sigma_{V3}, \Sigma_{V8};\ \ \mu_B, \mu_C, \mu_S;\ \ \mu_{\nu_e}\big),
$$

and **every unknown has one row, the equation that determines it**, in this
order:

| unknown | its row (what must vanish) | raw unit | scale the row is divided by | written in |
|---|---|---|---|---|
| $M_f$, $f=u,d,s$ | $M_f - \big[m_f - 4G_S\phi_f + 2K\phi_g\phi_h\big]$ | MeV | $p$, the potential scale of the restriction | `thermodynamics.internal_rows` |
| $\Delta_\eta$ | $\dfrac{\Delta_\eta}{2G_D} - \mathrm{kernel}_\eta + \dfrac{\partial\,\delta\Omega_\mathrm{ct}}{\partial\Delta_\eta}$ | MeV³ | $d = \max\big((|\mu_B|/3)^3/\pi^2,\,1\big)$ MeV³ | `internal_rows` |
| $\mu_3$ | $n_3$ | MeV³ | $d$ | `internal_rows` |
| $\mu_8$ | $n_8$ | MeV³ | $d$ | `internal_rows` |
| $\Sigma_V$ | $\Sigma_V - \mathrm{d}W/\mathrm{d}n_q$ | MeV | $p$ | `internal_rows` |
| $\Sigma_{V3}$ | $\Sigma_{V3} - 2G_{V8}\rho_3$ | MeV | $p$ | `internal_rows` |
| $\Sigma_{V8}$ | $\Sigma_{V8} - 2G_{V8}\rho_8$ | MeV | $p$ | `internal_rows` |
| $\mu_B$ | $n_B - n_B^\mathrm{target}$ | fm⁻³ | $\max(n_B^\mathrm{target}, 10^{-3})$ fm⁻³ | `solver.mode_rows` |
| $\mu_C$ | $n_C - n_e - n_\mu$ (neutrality) **or** $n_C - Y_C n_B$ (held charge) | fm⁻³ | as above | `mode_rows` |
| $\mu_S$ | $n_S - Y_S n_B$; at $T = 0$ with $Y_S = 0$ instead $\max_a\mu^\ast_{(s,a)} - M_s$ | fm⁻³ / MeV | as above / $\max(|\mu_B|,1)$ MeV | `mode_rows` |
| $\mu_{\nu_e}$ | $(n_e + n_{\nu_e}) - Y_{L_e} n_B$ | fm⁻³ | as above | `mode_rows` |

The field rows are the stationarity conditions of $\Omega$ (§10.1); the four
potential rows are the conditions a mode imposes. The $T = 0$, $Y_S = 0$
strangeness row is a threshold rather than a density because a vanishing
strangeness fraction at $T = 0$ is an empty strange sector, over which
$n_S = 0$ holds for a whole interval of $\mu_S$ and the density row has a null
Jacobian column; the row puts $\mu^\ast_s$ at its onset instead.

**Which fields are free** is decided by the pattern and the vector coupling,
and a field that is not free is held at zero (`thermodynamics.unpack`):

- $M_u, M_d, M_s$ — always;
- $\Delta_\eta$ — iff `pattern_mask(pattern)[eta]` (§12.3);
- $\mu_3, \mu_8$ — iff the pattern pairs at all. In an unpaired state
  $n_3 = n_8 = 0$ identically at $\mu_3 = \mu_8 = 0$, so they are pinned there
  rather than solved for (trap 5, §18);
- $\Sigma_V$ — iff `couplings.has_vector(par)` (§3.1);
- $\Sigma_{V3}, \Sigma_{V8}$ — iff `couplings.has_octet(par)`, i.e. $\eta_{V8} \neq 0$ (§9.1).

The free fields in this order are `thermodynamics.internal_unknowns(par,
pattern)`; a fixed-density mode appends the potentials it frees
(`solver.unknown_slots`). The layout of an unknown vector — what a warm start
has to match — is therefore a function of `(par, pattern)` and, at fixed
density, of the mode.

### 12.2 The restrictions

A restriction declares which unknowns are held and at what, and which scale
the potential rows are judged against; its rows are the rows of its free
unknowns and nothing else.

| restriction | held | free potentials | charge row | $p$ | entry point |
|---|---|---|---|---|---|
| **fixed potentials** | $\mu_B, \mu_C, \mu_S$ at the given values | none | none | $\max(|\mu_B|/3, 1)$ MeV | `thermodynamics.internal_solve` |
| `beta_eq_neutrinoless` | $\mu_S = 0$, $\mu_{\nu_e} = 0$ | $\mu_B$, $\mu_C$ | neutrality, $\mu_e = -\mu_C$ | $\max(|\mu_B|, 1)$ MeV | `solver.solve_pattern` |
| `beta_eq_neutrino_trapped` | $\mu_S = 0$ | $\mu_B$, $\mu_C$, $\mu_{\nu_e}$ | neutrality, $\mu_e = \mu_{\nu_e} - \mu_C$ | same | same |
| `fixed_YC` | $\mu_S = 0$, $\mu_{\nu_e} = 0$ | $\mu_B$, $\mu_C$ | $n_C = Y_C n_B$ | same | same |
| `fixed_YC_YS` | $\mu_{\nu_e} = 0$ | $\mu_B$, $\mu_C$, $\mu_S$ | $n_C = Y_C n_B$ | same | same |

In beta equilibrium strangeness self-equilibrates, which is $\mu_S = 0$. In a
fixed-fraction mode with `leptons=True` the neutralizing leptons are NOT a
row: they are solved after the matter, from the charge it turned out to carry,
at one potential with $\mu_\mu = \mu_e$ (`solver.point_from_state`), because
they feel no field the matter feels and nothing about them feeds back. With
`leptons=False` the result is charged matter, which is what a mixed-phase
construction needs per pure phase. All four modes close at any temperature;
wherever a temperature is accepted, entropy per baryon may be given instead, as
an outer one-dimensional solve for $T$ (`table.temperature_at_snb`). The muon
lepton *family* as a conserved charge is not implemented — $Y_{L_\mu}$ raises
(`docs/DEFERRED.md`) — while the muon *species* is available through the flag;
Kunkel *et al.* make the same simplification for the same reason (§17).

**The two restrictions judge the potential rows against different scales**,
$\mu_B/3$ at fixed potentials and $\mu_B$ at fixed density, both floored at
1 MeV. That is how each was built and frozen, and making them one would move
the convergence gate of one of them; the density scale $d$ is the same in both.

**The gate.** A state is accepted when the largest scaled row is at most
`eos.general.solve.RESIDUAL_TOL` $= 10^{-10}$ — one number for the whole
repository. The rows are handed to the root finder ALREADY divided by their
scales, with its own termination tolerance at `thermodynamics.ROOT_TOL`
$= 10^{-13}$, because the raw rows span twenty orders of magnitude (mass rows
in MeV against gap and colour rows in MeV³) and a root finder terminates on its
own view of the residual. Without that, every row but the largest is driven
only as far as the largest one needs, and a paired solve reports $10^{-8}$
where it can reach $10^{-16}$. Note in particular that a gap row is a
**density**, since $\Delta_\eta/2G_D$ carries MeV³, and judging it against a
potential is four orders of magnitude too strict.

### 12.3 The pairing patterns

A pattern is a DECLARATION of which gaps are free, not a statement about the
state: a free gap may come out zero, and the state a solve reaches is named by
`eos.general.pairing.realised_pattern`, from the gaps that came out nonzero
(relative to the largest, `REALISED_TOL` $= 10^{-6}$). Every one of the eight
gap masks is a named, requestable state (`ALL_PATTERNS`); `free` is a seed.
The seed gaps are the pattern's factors times
`thermodynamics.gap_seed_scale`$(\mu_q) = \max(0.35\,\mu_q, 50)$ MeV
(`pairing.pattern_seed`). $M$ stands for the three masses; free fields are
counted without $\Sigma_V$ (add one
with a vector coupling, and two more with an octet one) and at fixed potentials (a fixed-density mode adds
its potentials).

| pattern | mask $(\Delta_1,\Delta_2,\Delta_3)$ | seed factors | free fields | pairs | default enumeration | where it is physically relevant |
|---|---|---|---|---|---|---|
| `unpaired` | (F, F, F) | (0, 0, 0) | $M_u, M_d, M_s$ (3) | — | yes | below the pairing onset; the $\Delta = 0$ root every gap equation has |
| `2SC` | (F, F, T) | (0, 0, 1) | $M$, $\Delta_3$, $\mu_3$, $\mu_8$ (6) | $ud$ | yes | the pattern that survives a heavy $s$ quark; at `rg_njl1` the ground state below the CFL onset for $\mu_C \ge -180$ MeV [M4] |
| `uSC` | (F, T, T) | (0, 0.6, 1) | $M$, $\Delta_2$, $\Delta_3$, $\mu_3$, $\mu_8$ (7) | $ud$, $us$ | no | CFL melting in the sharp-cutoff model (Gholami *et al.* [arXiv:2408.06704]) |
| `dSC` | (T, F, T) | (0.6, 0, 1) | $M$, $\Delta_1$, $\Delta_3$, $\mu_3$, $\mu_8$ (7) | $ud$, $ds$ | no | CFL melting in the RG-consistent model (same reference) |
| `2SC_ds` | (T, F, F) | (1, 0, 0) | $M$, $\Delta_1$, $\mu_3$, $\mu_8$ (6) | $ds$ | no | a negative $\mu_C$ fills the $d$ and $s$ Fermi seas and empties the $u$ one, so the $d$–$s$ condensate is the one that survives: at `rg_njl1`, $T = 0$ and 10 MeV, $\mu_C \le -240$ MeV it is the ground state at every $\mu_B$ from 1200 to 2600 MeV [M4]; the MUSES module calls it `twoSC_ds`, and the anchors are below |
| `2SC_us` | (F, T, F) | (0, 1, 0) | $M$, $\Delta_2$, $\mu_3$, $\mu_8$ (6) | $us$ | no | the mirror of `2SC_ds` at positive $\mu_C$; exists in its own layout at 206 of the 210 scan points and wins at none [M4] |
| `sSC` | (T, T, F) | (1, 0.6, 0) | $M$, $\Delta_1$, $\Delta_2$, $\mu_3$, $\mu_8$ (7) | $ds$, $us$ | no | both $s$-pairing channels without $ud$, the “sSC” phase of Neumann, Buballa & Oertel [arXiv:hep-ph/0210078]; in the scan it exists for every $\mu_B$ at $\mu_C \ge -120$ MeV (119 of the 210 points) and is never in its own layout at $\mu_C \le -180$ MeV and wins at none [M4] |
| `CFL` | (T, T, T) | (1, 1, 1) | $M$, $\Delta_{1,2,3}$, $\mu_3$, $\mu_8$ (8) | all three | yes | colour-flavour locking, the ground state at large $\mu_B$ [arXiv:0709.4635]; at `rg_njl1` above an onset $\mu_B$ that rises with $\mu_C$ [M4] |
| `free` | (T, T, T) | (0.3, 0.6, 1) | as CFL (8) | — | no | not a state: the CFL freedom started asymmetrically, the one seed aimed at unequal-gap states. Requestable at fixed density only; `realised_pattern` never returns it (§12.5) |

**The $d$–$s$ anchors.** Against the MUSES NJL module at `rg_njl1`,
$\mu_C = -240$ MeV, $T = 10$ MeV, colour neutral and without leptons [M2]:

| pattern | $\mu_B$ [MeV] | $P$ here | $P$ MUSES | gap here | gap MUSES | $M_s$ here | $M_s$ MUSES |
|---|---|---|---|---|---|---|---|
| `2SC_ds` | 1800 | 633.6825 | 633.683 | $\Delta_1 =$ 302.750 | 302.750 | 178.423 | 178.423 |
| `2SC_ds` | 1500 | 305.4734 | 305.473 | $\Delta_1 =$ 278.138 | 278.138 | 225.295 | 225.295 |
| `2SC` | 1800 | 510.6508 | 510.652 | $\Delta_3 =$ 286.515 | 286.515 | 307.706 | 307.706 |
| `2SC` | 1500 | 243.9173 | 244.014 | $\Delta_3 =$ 271.681 | 271.681 | 449.948 | 449.948 |

($P$ in MeV/fm³, gaps and masses in MeV; the MUSES `Omega` is $-P$ there.) At
$\mu_B = 1800$ MeV the $d$–$s$ state lies 123.03 MeV/fm³ above 2SC, and
the CFL layout does not converge there [M2]. The one open disagreement, 2SC at
1500 MeV, is §16.5.

### 12.4 Seeds

The cold start is ONE rule, `thermodynamics.default_fields(par, pattern, mu_q,
vac)`: the masses interpolate linearly from the vacuum ones towards the current
masses as $\mu_q$ rises to 400 MeV; the gaps take the pattern's seed at
$\max(0.35\,\mu_q, 50)$ MeV; $\mu_8 = -0.02\,\mu_q$; $\mu_3 = \Sigma_V = \Sigma_{V3} = \Sigma_{V8} = 0$.
The fixed-potential solve reads it at $\mu_q = \mu_B/3$
(`default_internal_guess`); a fixed-density mode at
$\mu_q = (\pi^2 n_q/2)^{1/3}$, the free massless value for TWO flavours
(u, d) of its density, floored at 50 MeV. It is a seed, not the Fermi
momentum of the vector coupling (§1, which is three-flavour), and it is left
two-flavour deliberately. Measured at $T = 0$ in β-equilibrium over
$n_B = 0.4$–$6$ fm$^{-3}$, it is the closer of the two to the solved
$\mu_B/3$ at every density for `rg_njl1` and `gluon_exchange` — the vector
shift pushes $\mu_q$ above either free value — and for `rkh` up to
$0.8$ fm$^{-3}$, above which the three-flavour value is closer and the
two-flavour one is within 22%. A cold start decides which root a solve
reaches, so it is not moved for no gain. It then adds
$\mu_B = 3\mu_q$, $\mu_C = -0.05\,\mu_q$ (zero for CFL, which is neutral
without electrons) and $\mu_{\nu_e} = 0.3\,\mu_q$ (`solver.default_guess`).
The gap seed is set ABOVE the physical gap rather than below it: the gap
equation has a trivial root at $\Delta = 0$ as well as the physical one, the
residual between them is nearly flat, and a Newton step off a flat residual
overshoots onto zero — where a silently zero gap reads as an unpaired phase
rather than as a failure. Warm starts, cross seeds and the CFL unlocking move
are §21.7.

### 12.5 The pattern is not a mode: the fixed-density enumeration

At fixed density (`eos_point`, `eos_table`, `solver.solve`) which condensates
survive is decided by the free energy, not declared. Every enumerated
candidate — `unpaired`, `2SC` and `CFL` by default (`DEFAULT_PATTERNS`) — is
solved to self-consistency, and the converged one with the lowest
$f = \varepsilon - Ts$ is returned; at fixed potentials the criterion is the
largest $P$ instead (§20), and the two agree wherever one phase is stable. A
candidate that did not converge is dropped, not substituted. A caller who
wants other states names them — any of `ALL_PATTERNS`, e.g.
`patterns=("unpaired", "2SC", "CFL", "uSC", "dSC", "2SC_ds")` — and `free`
stays requestable for unequal-gap states no mask names. `free` is not
enumerated because `realised_pattern` can never return `"free"`, so that
candidate can never seed the next density and is re-hunted cold forever, while
the named states reach the same states more cheaply and can be cached; see the
comment above `PATTERNS` in `eos/general/pairing.py`.

Every point reports the winner, the three gaps, $\mu_3$, $\mu_8$ and whether
the state is gapless.

Three seeding facts. CFL is electrically neutral **without** electrons, so its
seed puts $\mu_C$ at zero; seeded with an electron-bearing potential the solve
reaches a spurious point with an 11 % flavour-density spread. In an
unpaired region $\mu_8$ is unconstrained — $n_8$ vanishes identically at
$\mu_8 = 0$ (trap 5) — so it is pinned there rather than solved for. And at
$T = 0$ in a mode that fixes a nonzero $Y_C$, a gapped CFL seed sits on a
plateau of the rotated charge $\tilde Q_{(f,a)} = q_f - q_a$ (the colour $a$
read as the flavour it locks to, r–u, g–d, b–s), moved by
$(\delta\mu_C, \delta\mu_3, \delta\mu_8) = t\,(1, -1, -1/2)$. Every CFL pair is
$\tilde Q$-neutral, so a gapped state does not respond to this potential at
all: every row is exactly flat along it until $|t|$ breaks a $\tilde Q$-charged
pair. A gapped CFL state carries $n_C = 0$ once colour neutral, so the CFL root
at $Y_C \neq 0$ is the gapless one, a finite distance along a direction the
Jacobian at the seed is singular in, and no derivative method started on the
plateau can tell which way it lies. The seed is therefore moved along
$\mathrm{sign}(Y_C)\,\tilde Q$ to just past the $t$ where the state first turns
gapless, found by bisection on that property (`unlocked_seed`); in beta
equilibrium the electrons give the charge row a slope along $\tilde Q$ and
nothing is moved. A warm start is keyed by pattern, because the pattern
decides the vector's *layout*; a density sweep carries every candidate that
held its layout (`solver.warm_start`) and lets the collapsed ones start cold,
which is also what keeps the enumeration honest.

**How hard each candidate is pushed.** Each candidate is handed to a root
finder that tries Powell's hybrid method and then Levenberg–Marquardt from the
seed, and closes with a Newton polish if neither reached the gate. With
`backend="fast"` the analytic Jacobian of `backends/` is passed in, a damped
Newton run comes first, and two rescues follow (§21.5): a solve that converged
but left its layout is re-seeded with its gaps reset and solved again, and one
that failed is repeated with a differenced Jacobian. A warm-started candidate
that still fails is retried once from its cold seed, on either backend. A
candidate seeded from *another* pattern's state — a cross seed, which is what
a sweep hands every pattern that did not win the previous density — is asking
whether this pattern has a root near the state the enumeration already holds,
and a no is an ordinary answer: the pattern owning the root it would collapse
onto is in the enumeration and finds it from its own seed. So on the fast
backend a cross-seeded candidate (`solve_pattern(..., cross_seeded=True)`, set
by `solve`) gets the Newton run and one hybrid solve, and no
Levenberg–Marquardt, no differenced repeat and no cold retry; the re-seed after
leaving its layout is kept. On the reference backend the bound does **not**
apply, and must not: the Newton run and the Jacobian-driven hybrid solve are
what reach the CFL root where its branch begins, and without them a bounded
sweep converges onto a second CFL root higher in $f$, carries it forward as its
own seed and never finds the 2SC → CFL onset (`solver.solve_pattern`,
docstring of `attempt`, which carries the measurement).

**The fixed-density switch is not the transition.** The lowest $f$ at each
density is the lower envelope of the candidates' $f(n_B)$, and inside a
first-order transition no single phase is the ground state at fixed $n_B$ —
a mixture is. The envelope's crossing therefore lies INSIDE the coexistence
window, not at an edge of it; the window is located from the branches at fixed
potentials (§20), and the plateau between its edges comes from a construction
(Maxwell, Gibbs or the $\eta$-mixed phase of `eos.mixed`) before any table
reaches a structure solver (`solver`, module docstring). Pass `patterns=` to
get one branch at a time, which is what a construction needs.

---

## 13. The API

Every entry point takes `par` first and never reaches for a default parameter
set. Non-convergence is a **return value**; a malformed *call* still raises,
because that is a programming error a sampler would otherwise re-make a
million times.

### 13.1 `eos_point`

```python
eos_point(par, mode, species=None, n_B=None, T=None, SnB=None,
          leptons=None, x0=None, patterns=None, backend="reference",
          pair_nodes_per_panel=None, **conditions) -> PointResult
```

| argument | type | legal values | default | meaning |
|---|---|---|---|---|
| `par` | `Parameters` | any frozen set (§3) | **required** | the model parameters |
| `mode` | `str` | `"beta_eq_neutrinoless"`, `"beta_eq_neutrino_trapped"`, `"fixed_YC"`, `"fixed_YC_YS"` | **required** | anything else raises `ValueError` listing the four |
| `species` | `SpeciesFlags` | §5 | `SpeciesFlags()` — unpaired, no muons, no photons | the active degrees of freedom |
| `n_B` | `float` | $>0$, fm⁻³ | **required in practice** | baryon density |
| `T` | `float` | $\ge 0$, MeV | — | temperature. Exactly one of `T`/`SnB` |
| `SnB` | `float` | $>0$, dimensionless | — | entropy per baryon; solved for $T$ by an outer 1-D bracket over $[0.2, 400]$ MeV. An unreachable target comes back as `ok=False`, not a raise |
| `leptons` | `bool` or `None` | `True`, `False`, `None` | `None` $\to$ `False` | fixed-fraction modes only. On a beta mode `True` is ignored, `False` raises |
| `x0` | array, or `{pattern: array}`, or `None` | a converged `point.x`, or `warm_start(point)` | `None` (cold) | warm start. A bare vector seeds the FIRST pattern tried; a mapping seeds each named pattern and leaves the rest cold |
| `patterns` | tuple of `str`, or `None` | any of `ALL_PATTERNS` (`"unpaired"`, `"2SC"`, `"uSC"`, `"dSC"`, `"2SC_ds"`, `"2SC_us"`, `"sSC"`, `"CFL"`), and `"free"` | `None` | restricts the enumeration. `None` means `DEFAULT_PATTERNS` = `("unpaired","2SC","CFL")` with `csc=True` and `("unpaired",)` with it off; the other states are requestable and not enumerated (§12.5) |
| `backend` | `str` | `"reference"`, `"fast"` | `"reference"` | which flavour of the nine medium integrals. `"fast"` needs numba and raises rather than falling back |
| `pair_nodes_per_panel` | `int` or `None` | $\ge 1$ | `None` $\to$ 24 | Gauss–Legendre nodes per panel of the in-medium PAIRING pass; the two RG vacuum passes stay at 12 (§8.2) |
| `**conditions` | | `Y_C`, `Y_S`, `Y_Le` as the mode requires | — | a missing one raises; an extra one raises; `Y_Lmu` raises `NotImplementedError`; `leptons` in here raises `TypeError` |

Returns `PointResult(ok: bool, message: str, point: EoSPoint)`. **`point` is
present even when `ok` is False** — it is the best iterate reached, which is
not a physical state. `message` names the pattern that converged, and says so
explicitly when the *realised* pattern differs from the *requested layout*.

**A pattern restriction is not a guarantee.** A pattern declares which gaps
are free, and a free gap may come out zero, so `patterns=("CFL",)` can return
a 2SC state. Read `point.pattern_realised`, which names the state; read
`point.pattern`, which names the layout, only when re-seeding.

**What `backend="fast"` is worth.** Three quarters of an unaccelerated CSC
solve is the spectral diagonalisation at each quadrature node, which is what
the compiled pass replaces; the analytic Jacobian (below) removes most of the
residual evaluations besides. Measured on a 9-point `csc=True`
`beta_eq_neutrinoless` table of `rg_njl1` over $n_B = 1.0$–1.4 fm⁻³ [M9]:
5.8 s reference against 1.2 s fast (4.6×) at $T = 0$ and 6.2 s against 0.7 s (8.5×) at $T = 30$ MeV. The two flavours sum the
modes in different orders, so they agree to round-off rather than bit for bit
($2.4\times10^{-10}$ in $P$ on those tables), which is why the default is the
reference one and `test/baseline` is frozen against it.

**What `pair_nodes_per_panel` is worth, and where.** It sets the in-medium
pairing pass only; the two vacuum passes stay at 12 (§8.2). At $T = 0$ every
kink of the integrand sits on a panel edge and 12 nodes are at the quadrature
floor; at $T > 0$ the panels around each $k_F$ are the $\pm 25T$ collars,
hundreds of MeV wide, and fewer nodes cost accuracy. Measured on 21-point fast
tables of `rg_njl1` over $n_B = 0.5$–1.5 fm⁻³ against the 24-node default
[M9]: at $T = 0$, 12 nodes build the table 1.23× faster with the same realised state at every density and $P$ within $4.4\times10^{-10}$; at $T = 20$ MeV 12 nodes leave $P$ at $5.9\times10^{-8}$ and $s$ at $5.1\times10^{-4}$ (16 nodes: $1.5\times10^{-9}$ and $4.7\times10^{-6}$); at $T = 30$ MeV 12 nodes leave $P$ at $1.7\times10^{-7}$ and $s$ at $2.9\times10^{-5}$ (16 nodes: $8.3\times10^{-10}$ and $9.1\times10^{-7}$), for 1.5× and 1.3×. So lowering it is a deliberate act by a caller who knows its
temperature and has decided what accuracy the answer needs.

**What `backend="fast"` also selects: the analytic Jacobian.** With
`backends/jacobian.py` present, the fast backend hands the root finder the
hand-derived Jacobian of the rows instead of letting MINPACK difference them,
on both kinds of solve: `internal_solve` at fixed potentials and
`solve_pattern` at fixed density. `eos.general.solve.solve_system` then runs a
damped Newton attempt first and falls back to MINPACK's hybrid and
Levenberg–Marquardt methods with the same Jacobian (§21.5). The Jacobian is one
function, `backends.jacobian.state_jacobian`, over the full unknown set of
§12.1; each restriction takes its own rows and columns of it (§21.6). The
leptons are the one differenced column. Measured at a CFL state of `rg_njl1`
[M9]: at `rg_njl1`, CFL, $(\mu_B, \mu_C) = (1500, -60)$ MeV, one fast residual costs 3.0 ms and one analytic Jacobian 3.5 ms at $T = 0$, 5.3 and 7.7 ms at $T = 50$ MeV. Every Jacobian-path solve that fails is repeated with the
differenced Jacobian from the same seed, so the analytic Jacobian can add
converged points and cannot lose one the differenced path finds.

### 13.2 `eos_table`

```python
eos_table(par, mode, species=None, axes=None, fixed=None, leptons=None,
          skip_errors=True, rows=False, progress=None, verbose=False,
          backend="reference", patterns=None,
          pair_nodes_per_panel=None, solve_nodes=None) -> TableResult | list[dict]
```

| argument | legal values | default | meaning |
|---|---|---|---|
| `axes` | `dict` with `"nB"` (required) and exactly one of `"T"` / `"SnB"`, plus optionally any fraction the mode fixes (`"Y_C"`, `"Y_S"`, `"Y_Le"`) as a further axis | `{}` | missing `"nB"`, or zero or two temperature axes, raises |
| `fixed` | `dict` of scalars | `{}` | the fractions the mode needs and the axes do not sweep |
| `skip_errors` | `bool` | `True` | drop non-converged points from their line rather than aborting |
| `rows` | `bool` | `False` | `False` returns a `TableResult`; `True` returns long-format dicts |
| `progress` | callable or `None` | `None` | invoked once per completed line |
| `verbose` | `bool` | `False` | installs the shared one-line printer as that callback |
| `solve_nodes` | `int` or `None` | `None` | solve this many densities per BRANCH and interpolate the rest (`table.build_fast_table`); `beta_eq_neutrinoless` only, and it moves numbers — the measurement is in `table.TableSpec`'s docstring |

The remaining arguments are `eos_point`'s and mean the same. A pattern
restriction is validated at `TableSpec` construction, not inside the sweep,
because `skip_errors` would otherwise swallow the error and return an empty
table.

The density axis is warm-started, bisecting a missed step back towards the
last solved point up to 6 times — which is what carries it across the two
thresholds a cold NJL density axis has, the strange quark's onset and the
pairing onset.

`progress` receives the repository's dictionary, the same in every model,
plus one key this model adds:

```
{mode, line, n_lines, temp_key, temp, fracs, n_solved, n_requested,
 elapsed_s, pattern}
```

`TableResult` carries `spec`, `nB` (the requested axis), `lines` (one dict of
conditions per line), `points` (`points[i_line][i_nB]`, shorter than `nB`
where points were skipped) and the convenience properties `P`, `eps`,
`nB_solved`, each a list of arrays, one per line.

**Table row keys** (`rows=True`, or `quark_row(point)`):

`n_B`, `T`, `chi` ($=1$), `phase` ($=$ `"Q"`), `P`, `eps`, `s`, `S_per_B`,
`mu_B`, `mu_C`, `mu_S`, `mu_e`, `Y_C`, `Y_S`, `Y_u`, `Y_d`, `Y_s`, `Y_e`,
`Y_mu-`, `M_u`, `M_d`, `M_s`, `pattern`, `pattern_realised`, `gapless`,
`Delta_1`, `Delta_2`, `Delta_3`, `mu_3`, `mu_8`, plus `Y_nue` and `mu_nue`
where the mode traps, plus whatever the line's conditions were. `chi` and
`phase` exist so that a quark table and a hadronic one concatenate without
renaming.

**Measured cost**: §24.

### 13.3 `eos_response`

```python
eos_response(par, mode, species=None, frozen="equilibrium", n_B=None, T=0.0,
             leptons=None, rel_dn=1e-3, dT=0.05, patterns=None,
             backend="reference", **conditions) -> dict
```

| argument | legal values | default |
|---|---|---|
| `frozen` | `"equilibrium"` only (`RESPONSE_FREEZES`) | `"equilibrium"` |
| `rel_dn` | relative density step of the central difference | $10^{-3}$ |
| `dT` | temperature step [MeV] | 0.05 |

Anything else for `frozen` raises `NotImplementedError` — holding the species
fractions, holding $Y_C$, holding the gaps, and the susceptibility matrix
$\chi_{ab} = \partial n_a/\partial\mu_b$ are all recorded in
`docs/DEFERRED.md`. At fixed potentials, within one pattern, $\chi_{ab}$ is
`point_from_mu(..., derivatives=True)` (§13.5).

Returns a plain `dict`. Always present:

| key | at $T = 0$ | at $T > 0$ |
|---|---|---|
| `cs2_isothermal` | the sound speed | $(\partial P/\partial n_B)_T/(\partial\varepsilon/\partial n_B)_T$ |
| `cs2_adiabatic` | equal to the isothermal one | larger by $C_P/C_V$ |
| `C_V` | absent | $T(\partial\sigma/\partial T)_{n_B}$ |
| `C_P` | absent | see below |
| `Gamma_th` | absent | thermal index |
| `converged` | `bool` | |
| `reason` | `str` | |

With $\sigma = s/n_B$ the entropy PER BARYON (CompOSE manual,
arXiv:2203.03209 §3.6):

$$
c_{s,\mathrm{isothermal}}^2 = \frac{(\partial P/\partial n_B)_T}{(\partial\varepsilon/\partial n_B)_T},
\qquad
C_V = T\Big(\frac{\partial\sigma}{\partial T}\Big)_{n_B},
$$
$$
C_P = T\Big[\Big(\frac{\partial\sigma}{\partial T}\Big)_{n_B}
- \Big(\frac{\partial P}{\partial T}\Big)_{n_B}\frac{(\partial\sigma/\partial n_B)_T}{(\partial P/\partial n_B)_T}\Big],
\qquad
c_{s,\mathrm{adiabatic}}^2 = \frac{C_P}{C_V}\,c_{s,\mathrm{isothermal}}^2,
$$
$$
\Gamma_\mathrm{th} = 1 + \frac{P(n_B,T) - P(n_B,0)}{\varepsilon(n_B,T)-\varepsilon(n_B,0)} .
$$

Both sound speeds are named for the thermal variable they hold and never
returned as a bare `cs2`. `Gamma_th` returns `nan` rather than a signed
nonsense where the cold reference is not below the hot one. A stencil point
the solver cannot reach is NOT an exception: the same dict comes back with
`converged=False` and `nan` in every quantity.

`frozen="equilibrium"` means **nothing is held**: the composition
re-equilibrates under the perturbation, and so does the pairing pattern —
every neighbour of the stencil re-runs the enumeration, so a central
difference straddling a pattern boundary returns the chord, not the tangent.
Pass `patterns=("2SC",)` to differentiate *within* one pattern. In a fully
gapped phase $C_V$ is exponentially small at low $T$, because the paired
entropy is: that suppression is real physics, and it is what makes a colour
superconductor cool differently from unpaired quark matter.

### 13.4 `zero_pressure_point`

```python
zero_pressure_point(par, species=None, n_lo=0.02, n_hi=1.5,
                    n_scan=60) -> ZeroPressurePoint
```

Locates the self-bound surface — $P = 0$, $T = 0$, `beta_eq_neutrinoless` —
and returns `ok`, `n_B`, `E_per_A`, `mu_B`, `Y_S`, `mu_S`, `identity_error`,
`P`, `two_flavour`, `below_iron`. See §19.

### 13.5 At fixed potentials: `point_from_mu` and `line_from_mu`

The grand-canonical entry points. They solve the strong sector at given
$(\mu_B, \mu_C, \mu_S, T)$ in every requested pairing pattern and return every
candidate together with the ground state among them (§20). Fm-based at the
boundary, like `eos_point`; non-convergence is a return value, a malformed call
raises.

```python
point_from_mu(par, patterns, *, mu_B, mu_C=0.0, mu_S=0.0, T=0.0,
              x0=None, vac=None, backend="fast", derivatives=False,
              species=None) -> MuResult

line_from_mu(par, patterns, *, mu_B, mu_C=0.0, mu_S=0.0, T=0.0,
             x0=None, vac=None, backend="fast", derivatives=False,
             stop_at_failure=False, species=None) -> list[MuResult]
```

| argument | legal values | default | meaning |
|---|---|---|---|
| `par` | `Parameters` (§3) | **required** | every model number |
| `patterns` | one name or a tuple of names from `ALL_PATTERNS` | **required** | each is solved at the same potentials. Unknown or repeated names, and `"free"`, raise |
| `mu_B` | scalar [MeV]; for `line_from_mu` a 1-D array, solved in the order given | **required** | baryon potential |
| `mu_C`, `mu_S` | scalar [MeV] | 0 | $\mu_C = \mu_p - \mu_n$ of the quarks alone; $S = +1$ per $s$ quark |
| `T` | scalar $\ge 0$ [MeV] | 0 | an array where a scalar belongs raises `TypeError`; $T < 0$ raises |
| `x0` | `None`, `{pattern: vector}` (a previous `MuResult.warm`), or one vector when one pattern is named | `None` (cold) | warm start; a vector of the wrong layout raises |
| `vac` | the `vacuum_solution(par)` | computed (memoized) | |
| `backend` | `"fast"`, `"reference"` | `"fast"` | the jitted kernels and the analytic Jacobian, or plain NumPy with a differenced Jacobian (the judge, §21.8) |
| `derivatives` | bool | `False` | attach `MuDerivatives` to every converged candidate |
| `stop_at_failure` | bool, `line_from_mu` only | `False` | a pattern stops at its first failed solve: at every later point it is present, unsolved (`n_residual_calls` 0), and the result reports `complete=False` |
| `species` | `None` or `SpeciesFlags` | `None` | `two_flavour` empties the strange Fermi sea (and refuses patterns with $\Delta_1$ or $\Delta_2$); `csc=False` refuses a paired pattern; `muons`, `photons`, `thermal_neutrinos` raise — the phase carries none |

`line_from_mu` seeds every pattern from ITS OWN last converged vector that
held its layout, so each pattern follows its own branch; a candidate that
collapsed onto another state hands nothing forward and cannot be captured by
that state's root (the rule `solver.warm_start` applies at fixed density). A
paired branch exists at the top of a range and ends below it, which is why a
line is entered cold at its highest $\mu_B$ and swept down.

**`MuResult`** (frozen):

| field | type | meaning |
|---|---|---|
| `candidates` | `{pattern: MuPoint}` | every requested pattern, converged or not |
| `winner` | `MuPoint` or `None` | largest $P$ among the VALID candidates — converged, and not a barrier root (§20) |
| `ground_state` | `str` or `None` | the winner's `pattern_realised` |
| `complete` | `bool` | False if any requested candidate failed: the comparison was then over fewer states than were asked for |
| `ties` | tuple of `str` | the realised states other than the winner's whose $P$ agrees with the winner's to `api.TIE_RTOL` $= 10^{-9}$ relative |
| `warm` | `{pattern: ndarray}` | the seeds for the next call: every candidate that converged AND realised its own layout |

**`MuPoint`** (frozen). STRONG SECTOR ONLY: no leptons, no photons, no thermal
neutrinos; vacuum-subtracted ($P = \varepsilon = 0$ in the vacuum); no bag
shift.

| field | unit | meaning |
|---|---|---|
| `converged` | bool | test it first; when False every other field is the best iterate reached, not a state (and `nan` where the candidate raised) |
| `error` | — | the largest scaled row (§12.2); the gate is $10^{-10}$ |
| `n_residual_calls` | — | states evaluated by the solve |
| `n_jacobian_calls` | — | analytic Jacobians taken, the stability judgement's included (0 on the reference backend) |
| `pattern` | str | the requested layout: which gaps were free |
| `pattern_realised` | str | the state the solved gaps are (`realised_pattern`); a `"CFL"` request can realise `"2SC"` |
| `gapless` | bool | a quasiparticle branch has reached zero (smallest $|\lambda| < 10^{-3}\max\Delta$) |
| `stable_in_gaps` | bool or `None` | $\Omega$ is a local minimum in the realised gaps (§20); False marks a barrier root. `None` where not judged: reference backend, unpaired state, unconverged candidate, a state with exactly two gaps open below $T = 1$ MeV |
| `mu_B`, `mu_C`, `mu_S`, `T` | MeV | the inputs |
| `P` | MeV/fm³ | $-\Omega$ |
| `eps` | MeV/fm³ | energy density |
| `s` | fm⁻³ | entropy density |
| `n_B`, `n_C`, `n_S` | fm⁻³ | conserved-charge densities; `n_C` is the quark charge only |
| `n_u`, `n_d`, `n_s` | fm⁻³ | flavour number densities ($n_s$: strange quarks, not a scalar density) |
| `n_3`, `n_8` | fm⁻³ | colour densities of §10; zero in a solved paired state |
| `M` | MeV | $(M_u, M_d, M_s)$ |
| `Delta` | MeV | $(\Delta_1, \Delta_2, \Delta_3)$: $ds$, $us$, $ud$ |
| `mu_3`, `mu_8` | MeV | colour potentials in this repository's normalisation (conversions in §2) |
| `Sigma_V` | MeV | singlet vector self-energy |
| `Sigma_V3`, `Sigma_V8` | MeV | octet vector self-energies (§9.1); zero unless $\eta_{V8} \neq 0$ |
| `euler_residual` | — | $(\varepsilon + P - Ts - \sum_j\mu_j n_j)/\varepsilon$ |
| `x` | MeV | the free-field vector, `internal_unknowns(par, pattern)` order: the warm start |
| `_state` | natural units | the internal `NJLState` (MeVⁿ); not on the fm boundary |
| `derivatives` | — | `None`, or `MuDerivatives` |

**`MuDerivatives`** (`eos.njl.responses`), the second derivatives of $P$ at
fixed potentials with every field re-solved, in one pattern:

| field | unit | meaning |
|---|---|---|
| `hessian` | fm⁻³ MeV⁻¹ | $4\times4$, $\partial(n_B, n_C, n_S, s)/\partial(\mu_B, \mu_C, \mu_S, T) = \partial^2P/\partial(\mu_B,\mu_C,\mu_S,T)^2$ |
| `chi` | fm⁻³ MeV⁻¹ | $3\times3$, $\chi_{ij} = \partial n_i/\partial\mu_j$, $i,j \in (B,C,S)$ |
| `dn_dT` | fm⁻³ MeV⁻¹ | $\partial n_i/\partial T$ at fixed potentials |
| `ds_dmu` | fm⁻³ MeV⁻¹ | $\partial s/\partial\mu_j$ at fixed $T$, computed independently of `dn_dT` |
| `ds_dT` | fm⁻³ MeV⁻¹ | $C_\mu/T$ |
| `method` | — | which block was computed how |
| `converged` | bool | False where a re-solved neighbour failed; every entry is then `nan` |
| `maxwell_asymmetry` | — | $\max|H - H^T|/\max|H|$ (property) |

$\chi$ comes from the implicit-function theorem on the analytic Jacobian
(§21.6) where there is one — `backend="fast"`, and not a state with exactly two
gaps open below 1 MeV: with $R$ the rows of the free fields $x$ and
$n = (n_B, n_C, n_S)$,

$$
\frac{\mathrm{d}x}{\mathrm{d}\mu} = -\Big(\frac{\partial R}{\partial x}\Big)^{-1}\frac{\partial R}{\partial\mu},
\qquad
\chi = \frac{\partial n}{\partial\mu}\Big|_x + \frac{\partial n}{\partial x}\,\frac{\mathrm{d}x}{\mathrm{d}\mu}.
$$

The linear system for $\mathrm{d}x/\mathrm{d}\mu$ is solved in the
least-squares sense with the singular values below `NEWTON_RCOND` ($10^{-12}$)
of the largest dropped, as the Newton step is: a field the rows leave
undetermined does not move. In 2SC that is $\mu_3$ under the gap (zero by
red-green symmetry; its singular value is $10^{-16}$ of the largest, the next
one $10^{-6}$), and solving exactly let a $\mu_3 \sim 10^{-8}$ MeV carried
over from a warm start reach $\chi$ through round-off ($\chi_{BB}$ off by up
to 6%).

Everything else is central differences of re-solved points, warm-started from
$x$ and Richardson-extrapolated from steps $h = 0.1$ and $h/2$ MeV
(`responses.MU_DERIVATIVE_STEP`, error $O(h^4)$): the $T$ column, the
$\partial s/\partial\mu$ row, and $\chi$ itself on the reference backend. At
$T = 0$ the mixed entries are set to their exact limit, zero — at fixed
potentials $n(T) - n(0) = O(T^2)$ and $s = O(T)$ — and $\partial s/\partial T$
is a one-sided difference. Because $\partial s/\partial\mu_j$ and
$\partial n_j/\partial T$ are computed independently, the symmetry of the
Hessian (the Maxwell relations) is a check, not a construction: measured
at most $3.2\times10^{-9}$ at `2SC`, `CFL` and `2SC_ds` states of `rg_njl1` at $T = 10$ MeV and $1.1\times10^{-15}$ at $T = 0$, and $\chi$ agrees with re-solved central differences to
$4.9\times10^{-7}$ relative or better [M7].

### 13.6 The layers below the API

These are public, and are what `eos.mixed`, `verify/`, downstream emulators
and a notebook drawing a branch use.

| callable | returns | what it is for |
|---|---|---|
| `solve(par, mode, n_B, T, flags, x0, patterns, vac, backend, pair_nodes_per_panel, **fractions)` | `EoSPoint` | the fixed-density enumeration; `eos_point` without the argument validation |
| `solve_pattern(...)` | `EoSPoint` | ONE mode in ONE declared pattern; the pattern is not chosen here |
| `solve_beta_eq_neutrinoless`, `solve_beta_eq_neutrino_trapped`, `solve_fixed_yc`, `solve_fixed_yc_ys` | `EoSPoint` | the named-mode spellings of `solve` |
| `warm_start(point)` | `{pattern: array}` | the seed a density sweep carries |
| `patterns_for(flags, patterns)` | tuple | the fixed-density enumeration, validated against the flags |
| `internal_solve(par, pattern, mu_B, mu_C, mu_S, T, x0, vac, backend, methods, two_flavour, pair_nodes_per_panel)` | `InternalSolution(state, converged, error, x, n_residual, n_jacobian, stable_in_gaps)` | ONE pattern at fixed potentials, with its cost; what `point_from_mu` calls |
| `thermo_from_mu(par, mu_B, mu_C, mu_S, T, pattern, x0, vac, return_state, backend, methods)` | `(NJLState, ok, err[, x])` | `internal_solve` in the shape the phase-adapter surface (§15) has always had |
| `internal_unknowns(par, pattern)` | tuple of names | the layout of the fixed-potential unknown vector (§12.1) |
| `stable_in_gaps(par, state, pattern)` | `(bool or None, lowest eigenvalue [MeV²])` | is a solved state a minimum of $\Omega$ in its gaps (§20) |
| `derivatives_from_mu(par, pattern, x, mu_B, mu_C, mu_S, T, vac, backend, two_flavour, state)` | `MuDerivatives` | the Hessian of $P$ at fixed potentials (§13.5) |
| `state_at(par, M, Delta, Sigma_V, mu_B, mu_C, mu_S, mu_3, mu_8, T, ...)` | `NJLState` | one state EVALUATED; no equilibrium condition imposed |
| `vacuum_solution(par)` | `Vacuum(M, phi, Omega, eps, f_pi)` | the chirally broken vacuum, memoized on its six fields (§3.1) |
| `bag_constant(par, vac=None)` | `float` [MeV⁴] | $B_\mathrm{eff}$ of §6 |
| `vector_coupling`, `vector_energy`, `vector_self_energy`, `effective_exponent`, `has_vector` | | §9, at a given $n_q$ [MeV³] |
| `counterterm_shape(Delta, Lambda, Lambda_UV)`, `counterterm(par, Delta, mu_star)` | | §8.1 |
| `backends.jacobian.state_jacobian(par, state, names)` | `StateJacobian` | the analytic Jacobian of §21.6, needs numba |

---

## 14. What a solved point returns

`EoSPoint`, fm-based throughout: densities in fm⁻³, potentials and masses in
MeV, $P$, $\varepsilon$ and $f$ in MeV/fm³, $s$ in fm⁻³.

| field | meaning |
|---|---|
| `converged`, `error` | the status, and the largest SCALED row. **Test it first**: when `converged` is False every other field is the best iterate reached, not a state |
| `mode` | which of the four equilibria was closed |
| `n_B`, `T` | the independent variables |
| `Y_C` | $n_C/n_B$, the non-leptonic charge fraction — imposed in a fixed-fraction mode, an outcome in a beta one |
| `Y_S` | $n_S/n_B$ |
| `Y_Le` | $(n_e + n_{\nu_e})/n_B$, the electron-family lepton fraction — defined in every mode, not only the one that holds it |
| `pattern` | which candidate LAYOUT won; what `x` has to be unpacked by |
| `pattern_realised` | the pattern the solved gaps ARE; where the two differ this is the one that names the physics |
| `gapless` | whether a quasiparticle branch has reached zero. A gapless state is physical, but comparing candidates by $\Omega$ across one is not, so it is reported rather than silently ranked |
| `Delta` | $(\Delta_1,\Delta_2,\Delta_3)$ [MeV], zero in the channels the winner leaves unpaired |
| `M` | $(M_u, M_d, M_s)$ [MeV] |
| `mu_B`, `mu_C`, `mu_S` | the conserved-charge potentials |
| `mu_3`, `mu_8` | the colour potentials (both pinned to zero in an unpaired region) |
| `mu_e`, `mu_nu` | the lepton potentials |
| `n_u`, `n_d`, `n_s` | the three FLAVOUR densities, $n_f = \sum_a n_{(f,a)}$ |
| `n_e`, `n_mu`, `n_nu` | the lepton densities |
| `n_3`, `n_8` | the COLOUR densities, whose vanishing is what makes the state colour-neutral |
| `n_q` | the total quark density, summed over flavour and colour |
| `Y_u`, `Y_d`, `Y_s`, `Y_e`, `Y_nu` | the same divided by $n_B$ |
| `P`, `eps`, `s` | the totals: matter + leptons + thermal gases |
| `f` | $\varepsilon - Ts$, and what the enumeration ranks by |
| `_state` | the matter block, **INTERNAL**, natural units [MeVⁿ]. `_state.euler_residual()` is dimensionless |
| `x` | the converged unknown vector — which is what a warm start is |

**`n_s` is the strange-quark density, not a scalar density.** Every other
model in this repository returns a field called `n_s` meaning the *scalar*
density, computed through $n_s = (\varepsilon - 3P)/m^\ast$. **Here it is the
number density of $s$ quarks**, the third entry of $(n_u, n_d, n_s)$, and the
collision is a real one: a caller moving from a hadronic model to this one and
reading `n_s` as a scalar density gets a plausible number that means something
else. This model's scalar densities are per flavour, are called $\rho_{s,f}$,
and are not returned on the point at all — they enter through the condensates
$\phi_f$, which are.

The trace identity itself does not survive here, and not for want of care:
$\varepsilon - 3P = M\rho_s$ holds mode by mode for the *medium* pieces alone
and with $P_{k^4}$ rather than $P_{\log}$, and the assembled $\varepsilon$ and
$P$ additionally carry the Dirac sea, the condensate cost $\mathcal{C}$, the
vector terms and the pairing correction, each entering the two with different
weight. So $\rho_{s,f}$ is integrated from the medium integral and corrected
by the Hellmann–Feynman pass, and the trace identity is not used as a
definition anywhere in this model.

**$s$ likewise is integrated, not divided.** The identity
$s = (\varepsilon + P - \sum_j \mu_j n_j)/T$ is Euler rearranged and holds
exactly, but it is used as an *audit* rather than as the definition. $s$ comes
from the entropy integrand plus the pairing correction $\delta s$, because the
identity is a difference of three numbers of order $10^9$ divided by $T$, and
in a cold nearly-degenerate gas — or in a fully gapped phase, where $s$ is
genuinely $e^{-\Delta/T}$ small — the cancellation eats every significant
digit.

---

## 15. The phase-adapter surface

`eos/mixed` consumes this model through one function: given
$(\mu_B, \mu_C, \mu_S, T)$ it returns the phase block, having closed the
model's own internal system — masses, gaps, the vector self-energies **and the two colour
potentials**. Colour neutrality is internal because $\mu_3$ and $\mu_8$ are
not conserved charges of the mixed system: no hadronic phase carries them and
there is nothing across the interface for them to equilibrate with. The slot
carries the **physical** baryon potential, and the seed is not cacheable: the
seed chooses the root, so caching it would change physics rather than speed.

The rows it drives to zero are the fixed-potential restriction of §12.2
(`thermodynamics.internal_solve`, reached through `thermo_from_mu`): the three
potentials are given, so there is no density row and no charge row, and the
unknowns are

$$
x_\mathrm{int} = \Big(M_u, M_d, M_s,\; \{\Delta_\eta\}_\mathrm{free},\;
\underbrace{\mu_3, \mu_8}_{\text{if paired}},\;
\underbrace{\Sigma_V}_{\text{if } G_V \neq 0},\;
\underbrace{\Sigma_{V3}, \Sigma_{V8}}_{\text{if } G_{V8} \neq 0}\Big),
$$

with the three mass equations, one gap equation per free gap, $n_3 = n_8 = 0$
where the pattern pairs, $\Sigma_V = \mathrm{d}W/\mathrm{d}n_q$ where
there is a vector coupling and $\Sigma_{V3,8} = 2G_{V8}\rho_{3,8}$ where there
is an octet one — in that order, scaled as in §12.2 with the
potential scale $\mu_B/3$. On `backend="fast"` the solve takes the analytic
Jacobian and rejects barrier roots (§20, §21.5).

The block handed back carries $T$, $\mu_B$, $\mu_C$, $\mu_S$; the three
flavour densities; the flavour potentials
$\mu_f = \mu_B/3 + q_f\mu_C + s_f\mu_S$ and their effective partners
$\mu_f - \Sigma_f$ ($\Sigma_f$ of §2, the singlet plus the flavour's own
octet shift); the effective masses $M_f$; $n_B$, $n_C$, $n_S$; $P$,
$\varepsilon$, $s$ and $\sum_j \mu_j n_j$; and, as declared fields, the three
masses, the three gaps, $\mu_3$, $\mu_8$, $\Sigma_V$, $\Sigma_{V3}$ and
$\Sigma_{V8}$. The adapter
enumerates the patterns at every call and keeps the one with the largest $P$,
which at fixed potentials is the stable one (§20); the *label* of that winner
comes back as the key of the warm-start mapping the adapter returns alongside
the block. While it enumerates, each candidate's internal solve declines
Levenberg–Marquardt (`thermo_from_mu(..., methods=("hybr",))`): a candidate
that misses the gate is dropped and its rivals still answer. An adapter held to
one pattern keeps the full ladder, since there that candidate *is* the phase.
No lepton enters it. There is no thermo-at-given-*densities* surface, so a
mixed-phase response that would need one raises.

---

## 16. What the implementation reproduces

### 16.1 The RKH vacuum

| quantity | computed | published (Rehberg *et al.*) |
|---|---|---|
| $M_u$ (vacuum) | 367.648 MeV | 367.7 |
| $M_s$ (vacuum) | 549.479 MeV | 549.5 |
| $(-\phi_u)^{1/3}$ | 241.946 MeV | 241.9 |
| $(-\phi_s)^{1/3}$ | 257.688 MeV | 257.7 |
| $f_\pi$ (quark loop) | 92.391 MeV | 92.4 |

The tier-1 parameters that produce them are in §3, so every number here is
checkable from this document alone.

### 16.2 A second published vacuum, as an independent check

The Hatsuda–Kunihiro set ($\Lambda = 631.4$ MeV, $G_S\Lambda^2 = 1.835$,
$K\Lambda^5 = 9.29$, $m_{u,d} = 5.5$, $m_s = 135.7$ MeV) is not shipped as a
named set, but the same code run at it gives $M_{u,d} = 335.5$ MeV and
$M_s = 528.1$ MeV against the 336 and 528 quoted by Baym *et al.*, Table I and
§IV H. Two independent vacuum fits reproduced by one gap equation is a
stronger statement than one.

### 16.3 The three published “bag constants”, and how they differ

This is the single most-mixed-up number in the NJL compact-star literature.
Three quantities are all called $B$; all three are reported here, and they
differ by well-defined terms.

$$
\begin{aligned}
B_\mathrm{eff} &= \Omega[M_f = m_f] - \Omega[M_f = M_f^\mathrm{vac}]
 && \texttt{bag\_constant(par)} \\
B_\mathrm{sea} &= B_\mathrm{eff} - \mathcal{C}(m_f)
 && \text{sea difference alone} \\
B_0 &= -\Omega_\mathrm{vac} = P_\mathrm{NJL}(\mu = T = 0)
 && \text{the vacuum-subtraction constant itself}
\end{aligned}
$$

where $\mathcal{C}(m_f)$ is the condensate cost of §6 evaluated at the
*current* masses.

| set | $B_\mathrm{eff}^{1/4}$ | $B_\mathrm{sea}^{1/4}$ | $B_0^{1/4}$ | published |
|---|---|---|---|---|
| RKH | 228.93 MeV | **217.59 MeV** | **425.44 MeV** | 217.6 MeV (Schertler *et al.*, via Pagliara & Schaffner-Bielich); $B_0 = 425.4$ MeV (Pagliara & Schaffner-Bielich footnote) |
| HK | 230.00 MeV | **218.28 MeV** | 444.50 MeV | $(218\ \mathrm{MeV})^4 = 296$ MeV/fm³ (Baym *et al.*, Eq. 57) |

So: the numbers quoted as “the NJL bag constant” by Baym *et al.* and by
Pagliara & Schaffner-Bielich are $B_\mathrm{sea}$, and this implementation
reproduces both to the digits they print. `bag_constant()` returns
$B_\mathrm{eff}$, which is larger by $\mathcal{C}(m_f)$ — 22 % in MeV⁴, 5 % in
MeV. $B_\mathrm{eff}^{1/4} = 228.93$ MeV $= 357.49$ MeV/fm³ is what the
colour-dielectric companion model quotes its own $B_g + B_\chi$ against.

**None of these three is a free parameter.** A bag model's $B$ is; here all
three are outputs of the vacuum fit, and $B_0$ in particular is nothing but
the vacuum subtraction $\Omega \to \Omega - \Omega_\mathrm{vac}$ written as an
additive constant. Papers that *add* a further bag constant by hand (Kunkel
*et al.*'s $B = 10$ MeV/fm³, Pagliara & Schaffner-Bielich's $B^\ast$) are
shifting the deconfinement onset relative to a hadronic model, not fixing the
NJL normalisation; see §17.

### 16.4 Solved points

The two neutral solved points at $\mu_B = 1500$ MeV, $T = 0$, $\eta_D = 0.75$,
sharp cutoff ($\lambda = 1$):

```
unpaired   M = (9.84, 8.55, 265.59) MeV,  mu_C = -34.20 MeV,
           n_B = 1.4319 fm^-3,  P = 302.12 MeV/fm^3
2SC        Delta_3 = 95.50 MeV, mu_3 = 0, mu_8 = -2.46 MeV,
           M_s = 243.13 MeV, mu_C = -62.27 MeV,
           n_B = 1.4887 fm^-3, P = 324.75 MeV/fm^3
```

Other anchors: the 2SC gap at $\mu^\ast = 450$ MeV, $\eta_D = 0.75$ is 92.71
MeV; the Clogston ratio $\delta\mu_c/(\Delta_0/\sqrt2)$ is 0.970 against the
weak-coupling 1.

At `Parameters.named("rg_njl1")` with the default $\lambda = 10$ the
2SC $\to$ CFL transition at $T = 0$ lands on the $3.7\,n_0 \to 4.7\,n_0$
density jump Kunkel *et al.* report.

**One deliberate discrepancy.** The specification reports
$M_u, M_d = (11.96, 7.65)$ MeV for the 2SC point and this implementation gives
$(9.73, 8.90)$. The difference is the sign of the hole amplitudes in the
paired scalar density $\delta\rho_{s,f}$, and $n_B = \mathrm{d}P/\mathrm{d}\mu_B$
along the neutral solution decides it: it holds to the finite-difference floor
with the sign used here and fails by $2.6\times10^{-4}$ with the other. Near
chiral restoration $M - m$ is the small difference of two large numbers, which
is why a percent-level change in one scalar density moves the light masses by
20 % and moves $M_s$, $\Delta_3$, $\mu_8$, $\mu_C$, $n_B$ and $P$ not at all.
Recorded in `docs/DEFERRED.md`.

### 16.5 Against the MUSES NJL module at fixed potentials

Four anchors from the MUSES NJL module (Zenodo 10.5281/zenodo.18249033,
v1.0.0): `rg_njl1`, `RG_scheme` analytic, $\lambda = 10$, colour neutral,
electric charge free, no leptons, $T = 10$ MeV, $\mu_S = 0$ and its
$\mu_Q$ = our $\mu_C = -240$ MeV; its `Omega` is $-P$. The table is in §12.3
[M2]. Every gap and $M_s$ agrees to the three decimals printed (0.0005 MeV); $P$ agrees to
$2.4\times10^{-6}$ relative or better at three of the four points.

**The open one: 2SC at $\mu_B = 1500$ MeV**, where $P$ is 243.9173 against
244.014, $-4.0\times10^{-4}$ relative, while its $\Delta_3$ and $M_s$ agree
with the module's to the digits printed. The $s$ quarks sit just below their
threshold there ($M_s \simeq 450$ MeV). It is not a lepton or photon term the
module might carry: every lepton and photon contribution depends on
$(\mu_C, T)$ alone, which are the same at the 1800 MeV anchor that agrees. The
cause is not located; rebuilding the module and comparing its per-mode
pressures is the next step.

---

## 17. This model against the published NJLs

Every entry below is the same Lagrangian of §1, or a stated subset of it. The
differences are in four places, and they are worth naming before the table:
**(i)** which channels are switched on, **(ii)** how the ultraviolet is
regularized, **(iii)** how the vacuum constant is fixed and whether a further
bag constant is added, **(iv)** whether the pairing pattern and the neutrality
conditions are solved or declared.

### 17.1 Master table

| | flavours | $G_S$, $K$ | diquark | vector | $K'$ | cutoff | pattern | colour neutrality | this repo's counterpart |
|---|---|---|---|---|---|---|---|---|---|
| **`eos.njl`** | 3 | RKH, $\Lambda=602.3$ | $\eta_D$ free, default 0.75 | singlet: 3 forms, $\alpha_\mathrm{eff}$ 0–2/3; octet $\eta_{V8}$, constant, default 0 | **omitted** | RG-consistent, $\lambda = 10$; $\lambda = 1$ reproduces sharp cutoff | solved (enumeration) | solved, $n_3 = n_8 = 0$ | — |
| Rehberg *et al.* 1996 | 3 | **the source** | none | none | — | sharp $\Lambda$ | — | — | `Parameters.default()` |
| Rüster *et al.* 2005 | 3 | RKH | $\eta_D$ varied around the Fierz $3/4$ | none | — | sharp $\Lambda$ | solved | solved | `csc=True`, `lambda_UV=1` |
| Pagliara & Schaffner-Bielich 2008 | 3 | RKH, identical | $G_D = 1.0, 1.2\,G_S$ | $G_V = 0, 0.2\,G_S$ | — | sharp $\Lambda$ | solved | solved | `eta_D=1.0/1.2`, `eta_V=0/0.2`, `lambda_UV=1` |
| Logoteta *et al.* 2012 | 3 | RKH, identical | **none** | **none** | — | sharp $\Lambda$ | — (unpaired) | — | `csc=False`, `eta_V=0`, `lambda_UV=1` |
| Lugones 2016 (review) | 3 | model-dependent | pattern-dependent | — | — | — | — | — | bulk only; no finite-size terms here |
| Baym *et al.* 2018 (QHC18) | 3 | HK ($\Lambda = 631.4$) | $H/G = 1.4$–1.6 | $g_V/G = 0.5$–1.0, **constant** | written, then **set to 0** | sharp $\Lambda$ | solved | solved, $\lambda_3,\lambda_8$ | `lambda_UV=1`, HK numbers, `vector_form="constant"` |
| Gholami, Hofmann & Buballa 2025 | 3 | RKH | $\eta_D = 1$ | **none** | — | **RG-consistent**, massless scheme, $\lambda = 10$ | solved | solved, $\lambda_8$ | **the shipped default** |
| Gholami, Rather *et al.* 2025 | 3 | RKH | $\eta_D = 0.9$–1.8; sets 1–3 | $\eta_V = 0$–1.5, **singlet** | — | RG-consistent, massless | solved | solved | set 1 is `Parameters.named("rg_njl1")` |
| Ferreira, Pereira & Providência 2021 | 3 | own fit, $\Lambda = 623.6$ | none | **singlet $G_\omega$ + octet $G_\rho$**, plus 8-quark terms | — | sharp $\Lambda$ | — (unpaired) | — | `eta_V` $= \tfrac23 G_\omega/G_S$, `eta_V8` $= G_\rho/G_S$; the 8-quark terms are not carried |
| Ivanytskyi 2025 | 3, mass-degenerate | nonlocal, Gaussian $g_k$ | $\eta_D = 0.27$–$0.44$ (bound $<0.765$) | $\eta_V = 0.55$–$1.21$, **nonlocal** | — | **no cutoff** (form factor) | CFL only, by argument | automatic (degenerate) | no counterpart; see §17.7 |
| Kunkel *et al.* 2026 | 3 | RKH | $\eta_D = 1.45$ | $\eta_V = 0.7$ | — | RG-consistent, massless | solved | solved | `Parameters.named("rg_njl1")` |
| MUSES NJL module | 3 | RKH | configurable | configurable | — | RG-consistent, 4 `RG_scheme` spellings | one phase per run | solved | our `analytic` $\equiv$ its `analytic` |

### 17.2 Rehberg, Klevansky & Hüfner, PRC 53, 410 (1996)

The parameter set is theirs and is reproduced digit for digit (§16.1). Their
model has no diquark and no vector channel: it is `SpeciesFlags(csc=False)`
with `eta_V = 0`. Their mass equation
$M_i = m_i - 4G_S\phi_i + 2K\phi_j\phi_k$ is ours unchanged.

### 17.3 Rüster, Werth, Buballa, Shovkovy & Rischke, PRD 72, 034004 (2005)

The neutral three-flavour pairing sector, and the source of two things this
implementation takes literally: the **Appendix A quasiparticle spectrum**
(§7.2), and the gap-index convention $\Delta_{1,2,3} = ds, us, ud$. Their
$\mu_8$ is the halved Gell-Mann one, $\mu_8^\mathrm{theirs} = 1.1547\,\mu_8^\mathrm{ours}$.
`lambda_UV=1` with `csc=True` is their calculation. Expected differences: they
work at fixed $\mu$ and $T$ and map a phase diagram, where we solve at fixed
$n_B$ and rank by free energy — the same criterion, read on the conjugate
axis.

### 17.4 Pagliara & Schaffner-Bielich, PRD 77, 063004 (2008) [arXiv:0711.1119]

**The closest published match to `eos.njl` at `lambda_UV=1`.** Same RKH
parameters, same Rüster dispersion relations, same six gap equations and same
three neutrality conditions $n_Q = n_3 = n_8 = 0$, plus a vector term with
$\omega_0 = 2G_V\langle\psi^\dagger\psi\rangle$ shifting $\mu\to\mu-\omega_0$
— which is our `vector_form="constant"` with $\Sigma_V = 2G_V n_q$.

Their pressure, their Eq. (7),

$$
p = \frac{1}{2\pi^2}\sum_{i=1}^{18}\int_0^\Lambda\!\mathrm{d}k\,k^2|\epsilon_i|
+ 4K\sigma_u\sigma_d\sigma_s - \frac{1}{4G_D}\sum_c|\Delta_c|^2
- 2G_S\sum_\alpha\sigma_\alpha^2 + \frac{\omega_0^2}{4G_V} + p_e ,
$$

is our $P = -\Omega$ of §10 term by term: their $-\mathcal{D}$, their
$-\mathcal{C}$ (the $-2G_S\sum\sigma^2 + 4K\sigma\sigma\sigma$ pair), their
$\omega_0^2/4G_V = -(\Sigma_V n_q - W)$ at constant $G_V$, and their
$\sum_i|\epsilon_i|$ integral is our spectrum sum without the unpaired
subtraction — they take the absolute spectrum, we take the difference from the
unpaired reference and add the unpaired integrals back. The two are
algebraically the same and numerically not: the difference form is what makes
$\delta\Omega_\mathrm{pair}$ vanish *identically* at $\Delta = 0$.

**We reproduce their two bag constants exactly**, $B_0 = (425.44\ \mathrm{MeV})^4$
against their 425.4 and $B_0^\mathrm{ref} = (217.59\ \mathrm{MeV})^4$ against
their 217.6 (§16.3).

*Expected differences.* (1) Their $B^\ast$ — the alternative bag constant that
makes deconfinement coincide with chiral restoration — is a **hadronic
matching choice**, not an NJL quantity, and has no counterpart here: it is the
job of `eos.mixed` or of a Maxwell construction the caller performs. (2) They
use only 18 eigenvalues, i.e. the on-shell BdG reduction; §7.2 measures what
that costs in CFL. (3) They find $\Delta_\mathrm{CFL}\sim160$ MeV at
$\mu = 500$ MeV for $G_D = 1.2G_S$ under a sharp cutoff; at
`lambda_UV=1, eta_D=1.2` we are in the same regime, and at the default
$\lambda = 10$ the gap is substantially larger — that is §8, not a
disagreement.

### 17.5 Logoteta, Bombaci, Providência & Vidaña, PRD 85, 023003 (2012) [arXiv:1203.4159]

The nucleation paper. Same RKH parameter set (their Eq. 15 and the numbers
below it; note their “$K\Lambda^2 = 12.36$” is a typo for $K\Lambda^5$), same
gap equation, **no colour superconductivity and no vector channel** — they say
so explicitly. So the counterpart is
`SpeciesFlags(csc=False)`, `eta_V = 0`, `lambda_UV = 1`.

Their $B_\mathrm{eff}$ deserves care, because it is not a constant and not our
`bag_constant()`. They write

$$
\varepsilon = \sum_i \frac{3}{\pi^2}\int_0^{k_{F_i}}\!\mathrm{d}k\,k^2\sqrt{m_i^2+k^2} + B_\mathrm{eff},
\qquad
B_\mathrm{eff} = B_0 - B,
$$
$$
B = \sum_i\Big[\frac{3}{\pi^2}\int_0^\Lambda\!\mathrm{d}k\,k^2\sqrt{m_i^2+k^2} - 2G\langle\bar q_i q_i\rangle^2\Big] + 4K\langle\bar u u\rangle\langle\bar d d\rangle\langle\bar s s\rangle .
$$

Substituting $B = \sum_f\varepsilon_\mathrm{sea}(M_f) - \mathcal{C}$ shows
that **their $B_\mathrm{eff}$ is exactly our vacuum-subtracted sea-plus-condensate
combination**,

$$
B_\mathrm{eff}^\mathrm{Logoteta} = \Big[-\sum_f\varepsilon_\mathrm{sea}(M_f) + \mathcal{C}\Big] - \varepsilon_\mathrm{vac},
$$

which is the pair of terms our $\varepsilon$ of §10 carries. It is therefore
*density-dependent* — they plot it running from 90 to 195 MeV/fm³ — and it
coincides with our `bag_constant()` only in the chirally restored limit
$M_f \to m_f$. Reading their Fig. 3 as a constant, or comparing its value at
the transition point with our 357.49 MeV/fm³, compares two different
quantities.

*Expected differences.* Their $Q^\ast$ phase is the *flavour-frozen* transient
of nucleation — quark matter at the strangeness content of the hadronic phase
it nucleated out of — which is a `fixed_YC_YS` call here, not a
beta-equilibrium one. And their conclusion that the NJL model makes the quark
star branch unreachable is a statement about the sharp-cutoff, unpaired,
$G_V = 0$ corner of the parameter space; the RG-consistent, paired, vector
corner this model defaults to is a different one.

### 17.6 Lugones, EPJA 52, 53 (2016) [DOI 10.1140/epja/i2016-16053-x]

A review of deconfinement nucleation: quark drops, finite-size effects,
surface and curvature terms, and the growth of a nucleated drop. **None of the
finite-size physics is in `eos.njl`, by design** — this is a bulk homogeneous
equation of state, so surface tension, curvature energy and the colour-Debye
screening of a finite drop are the caller's, and the model supplies the bulk
$\Omega$ they are corrections to. The relevant `eos.njl` entry point for a
nucleation study is `thermo_from_mu` (the bulk phase at given potentials,
§15), together with a `fixed_YC_YS` point for the flavour-conserving transient
phase.

### 17.7 Baym, Hatsuda, Kojo, Powell, Song & Takatsuka, RPP 81, 056902 (2018) [arXiv:1707.04966]

The QHC18 review, and the paper that puts the $K'$ cross-term on the record.
Their mean-field structure is ours with two additions:

$$
M_i = m_i - 4G\sigma_i + K|\epsilon_{ijk}|\sigma_j\sigma_k + \frac{K'}{4}|d_i|^2,
\qquad
\Delta_k = -2d_k\Big(H - \frac{K'}{4}\sigma_i\Big).
$$

Their $K|\epsilon_{ijk}|\sigma_j\sigma_k$ is our $2K\phi_j\phi_k$ once the
double sum over $j,k$ is written out — the same term, not a factor-2
disagreement. The genuinely new pieces are the $K'$ terms, and **they set
$K' = 0$ in every published QHC18 result**, on the argument that its effect is
absorbed into $g_V$ and $H$. That is precisely the position `eos.njl` takes,
and it is why $\eta_D$ here must be read as an effective coupling (§1).

Other differences, all expected:

- **Parameter set.** They use HK ($\Lambda = 631.4$ MeV, $K\Lambda^5 = 9.29$,
  $m_s = 135.7$ MeV), we ship RKH. §16.2 shows the same code reproduces their
  vacuum masses at their set.
- **Coupling range.** They need $H/G \simeq 1.4$–1.6 and $g_V/G = 0.5$–1.0 for
  a $2M_\odot$ star. Our default $\eta_D = 0.75$ is the Fierz value, and
  `rg_njl1` sits at 1.45 — inside their window.
- **Regularization.** Sharp cutoff throughout, i.e. `lambda_UV=1`. They are
  explicit that the NJL model is used only for $n_B \gtrsim 5n_0$ and
  interpolated to APR below, which is a *different* way of avoiding the
  artifacts §8 removes: they stay away from the region where the cutoff bites,
  we push the cutoff away.
- **Not an EoS on its own.** QHC18 is a polynomial interpolation in $\mu_B$
  between APR and NJL. `eos.njl` returns the NJL branch itself; the
  interpolation, if wanted, is the caller's or `eos.mixed`'s.
- **Vector form.** Constant $g_V$ only, $\hat\mu = \mu_q - 2g_V n_q + \dots$,
  which is our `vector_form="constant"`. Their §V A's scaling argument —
  a term $\alpha n^\gamma$ in $\varepsilon$ gives $(\gamma-1)\alpha n^\gamma$
  in $P$ — is the same algebra §9 uses to derive
  $c_s^2 \to \max(1-\alpha,1/3)$; they stop before drawing the
  density-dependent conclusion because they never go to asymptotic density.
- **Bag constant.** Their Eq. (29) is our $B_\mathrm{eff}$ definition and their
  quoted $(218\ \mathrm{MeV})^4$ is our $B_\mathrm{sea}$; see §16.3.
- **$\mu_8$ convention.** $\lambda_8$, so $\mu_8^\mathrm{ours} = \sqrt3\,\mu_8^\mathrm{theirs}$.

### 17.8 Gholami, Hofmann & Buballa, PRD 111, 014021 (2025) [arXiv:2408.06704]

**The model `eos.njl` implements by default.** It has no vector channel: the
$\eta_V$ survey and the three parameter sets are the follow-up paper,
Gholami, Rather *et al.* [arXiv:2411.04064] (§17.12). RG consistency, the medium
divergence $\sum \bar\mu^2\Delta^2\ln\Lambda$, the three counterterm schemes,
and the choice of the massless one. Their Eq. (C7) is our
`counterterm_shape`, with their per-gap coefficient $2/\pi^2$ equal to our
per-pair $1/\pi^2$ summed over the two colour pairs. Their $\lambda \gtrsim 5$
convergence and their $\lambda = 10$ choice are ours; their $<1\,\%$ change
between $\lambda = 10$ and 20 is our measured $1.4$–$1.9\times10^{-3}$.

Two of their conclusions are load-bearing here and are adopted rather than
re-derived: the **massive scheme must not be used** (it inverts the gap
ordering to $\Delta_3 < \Delta_1 = \Delta_2$ and predicts the wrong melting
pattern), and the RG-consistent phase diagram melts CFL in a **dSC** pattern
where the sharp-cutoff one melts it in a uSC pattern. Both are named states here,
`uSC` and `dSC` (§12.3), requestable at fixed density and at fixed
potentials and **not enumerated by default** (§12.5); the `free` seed covers
the unequal-gap states no mask names.
Measured cold at 12 points over $T = 0, 30, 50$ MeV and
$n_B = 0.8$–$2.0\ \mathrm{fm^{-3}}$, no asymmetric state wins anywhere: `dSC`
converges as a real state throughout and loses to `CFL` by 57–114 MeV/fm$^3$,
and every asymmetric state the `free` seed reached was reached by `uSC` or
`dSC` as well, bar one that lost by 95.7 MeV/fm$^3$. **That box does not
contain the melting region**, which is where this reference's dSC pattern
lives, so those numbers bound nothing about it; locating it is recorded in
`docs/DEFERRED.md`. A caller studying melting enumerates `uSC` and `dSC`
explicitly; at fixed potentials `point_from_mu(par, ALL_PATTERNS, ...)`
compares all eight states at once (§20).

Two things their prose does not state and that measurement forced (both in
`docs/DEFERRED.md` and §8):

1. the vacuum piece of the split is $A_\mathrm{vac}(\chi)$ at the SAME
   condensates, **gaps included**; subtracting only the $\Delta$-independent
   Dirac sea leaves the remainder diverging quadratically;
2. the pairing quadrature panels must follow $\Lambda_\mathrm{UV}$, or the
   $1/p$ tail is mis-integrated by $4\times10^{-7}$.

### 17.9 Ivanytskyi, PRD 111, 034004 (2025) [arXiv:2409.05859]

A **nonlocal** three-flavour NJL: the contact currents are smeared by a
Gaussian form factor $g_k = \exp(-k^2/\Lambda^2)$ with $\Lambda = 564$ MeV,
which makes every momentum integral converge and removes the cutoff from the
model entirely. This is the *other* published cure for the disease §8 treats,
and the two are worth holding side by side:

| | `eos.njl` (RG-consistent) | Ivanytskyi (nonlocal) |
|---|---|---|
| how the UV is tamed | vacuum at $\Lambda$, medium at $\Lambda_\mathrm{UV} = 10\Lambda$, plus a counterterm | a form factor that falls faster than $k^{-2}$ |
| vacuum fit | $m_\pi, f_\pi, m_K, m_{\eta'}$ | $M_{0,k=0} = 400$ MeV, $\langle\bar f f\rangle_0 = -(250\ \mathrm{MeV})^3$ |
| 't Hooft term | present | **absent** |
| quark masses | $m_u = m_d = 5.5$, $m_s = 140.7$ MeV | **degenerate**, $m = 3.5$ MeV (“CFLL”) |
| colour/electric neutrality | two colour potentials solved, $\mu_C$ from neutrality | automatic: degenerate masses $\Rightarrow$ equal densities $\Rightarrow$ neutral at one common $\mu$ |
| pattern | enumerated | CFL by construction, with a kinematic argument that $M_s$ never unlocks it above $\mu_B \simeq 1000$ MeV |
| $c_s^2$ asymptote | $\max(1-\alpha_\mathrm{eff}, 1/3)$, reached from above | $1/3$, reached from below |

**Where the two agree, and it matters.** He shows that a *local* vector
channel gives $\omega_\infty \to -\mu + (3\pi^2\mu/G_V d)^{1/3}$, hence
$p = \mu^2/4G_V$, $c_s^2 = 1$ and $\delta = -2/3$ — exactly the Zel'dovich
runaway §9 identifies for constant $G_V$ — and that a local *diquark* channel
gives a divergent gap and $c_s^2 = 1/5$. Our density-dependent $G_V$ and his
momentum-dependent form factor are two ways of suppressing the same
interaction at large momentum, and they reach the same conformal limit. The
difference is where the suppression is written: he puts it in the vertex, we
put it in the coupling's density dependence, which keeps the model local and
keeps the RKH vacuum fit intact.

*Expected differences.* No `eos.njl` parameter set reproduces his numbers: the
Lagrangian is not the same one (no determinant term, degenerate masses,
nonlocal vertices), so this is a comparison of *behaviour*, not of values.

### 17.10 Kunkel, Rather, Gholami, Hofmann & Schaffner-Bielich [arXiv:2607.11537]

Proto-neutron-star evolution with colour superconductivity, and the paper
`Parameters.named("kunkel")` is named for. Their Eq. (1) is our §1 Lagrangian
including the term ordering; their Eq. (3),
$M_\alpha = m_\alpha - 4G_S\sigma_\alpha + 2K\sigma_\beta\sigma_\gamma$, is
our mass equation verbatim; their $\Delta_{1,2,3}$ are the $ds$, $us$, $ud$
channels as ours are. Regularization: sharp $\Lambda' = 602.3$ MeV for the
vacuum, RG-consistent **massless scheme** in medium, couplings
$G_D = 1.45\,G_S$ and $G_V = 0.7\,G_S$. That is `Parameters.named("rg_njl1")`
at the default $\lambda = 10$, and it is the same model.

Their lepton treatment matches ours in an unusual detail: they include muons
in the neutrino-transparent equation of state and **do not** fix a muon lepton
fraction in the trapped one, “for simplicity”. That is exactly the
`beta_eq_neutrino_trapped` we implement, taking $(n_B, Y_{L_e}, T)$ only, with
$Y_{L_\mu}$ raising (§12.2, `docs/DEFERRED.md`) — a shared deferral rather
than a divergence.

*Expected differences.*

- **They add a bag constant by hand**, $B = 10$ MeV/fm³, with
  $P \to P - B$ and $\varepsilon \to \varepsilon + B$, chosen so that a 2SC
  phase exists at $T = 0$ when matched to DD2. That is a matching knob on the
  *hybrid* construction, not part of the quark EoS, and `eos.njl` has no
  field for it: a caller wanting their hybrid curve applies the shift outside
  the model (or, better, uses `eos.mixed`).
- **They work at fixed $(T, \mu_B, \mu_Q)$** and interpolate to fixed
  $Y_{L_e}$ and fixed $s/n_B$ afterwards; `eos.njl` solves at fixed
  $(n_B, Y_{L_e}, T\ \text{or}\ S/B)$ directly. The states are the same; the
  independent variables are not, which is why their mixed 2SC/CFL region is an
  interpolation artifact of the procedure and ours is an enumeration outcome.
- **Their printed $\mu_8$ convention is the halved one** while their code
  (Gholami's) is the full $\lambda_8$; see §2. Compare against the code, not
  the symbol.
- **Their 2SC–CFL mixed phase** is constructed by linear volume-fraction
  interpolation of $s/n_B$ between the two phases. `eos.njl` returns the
  single lowest-free-energy phase at each point and does not interpolate; a
  two-quark-phase mixture is a construction for the caller.

Reproduced from their paper: the $T = 0$ 2SC $\to$ CFL density jump,
$3.7\,n_0 \to 4.7\,n_0$.

### 17.11 The MUSES NJL module (Zenodo 10.5281/zenodo.18249033)

The authors' own code, and what Gholami *et al.* and Kunkel *et al.* are
computed with; it ships in the Calliope release of the MUSES Calculation
Engine. `eos.njl` has been checked against it directly. Four traps in that
comparison, all recorded here because they are what makes a mismatch look like
a physics disagreement when it is not:

1. **`RG_scheme` defaults to `minimal`, and ours is `analytic`.** The minimal
   scheme keeps only the leading logarithm $g\to\ln(\Lambda_\mathrm{UV}/\Lambda)$;
   that agrees with the closed form to 0.01 % at $\Delta = 10$ MeV, is 5 % off
   at $\Delta = 250$ MeV, and at $\eta_D = 1.45$ moves the 2SC window away
   entirely. A comparison must select `analytic`.
2. **Its `Omega` includes the leptons**, ours does not (the phase does not own
   them, §11).
3. **Its `n` is the quark density**, $n_B = n/3$.
4. **Its `mu_8` and `mu_3` are the full-$\lambda$ conventions**, so
   $\mu_8^\mathrm{ours} = \sqrt3\,\mu_8^\mathrm{theirs}$ and
   $\mu_3^\mathrm{ours} = 2\,\mu_3^\mathrm{theirs}$ (§2); and its shipped
   config's couplings are $\eta_D = 1.5$, $\eta_V = 0.8$, not the paper's 1.45
   and 0.7.

That comparison is also what found the on-shell-reduction defect of §7.2: our
2SC sector always matched to $10^{-4}$ and our CFL pressure was 6–16 % high,
because the error is controlled by the paired pair's mass mismatch — zero for
$u$–$d$, MeV for anything with $s$ — so it hid in 2SC and broke CFL.

At fixed potentials the module has been compared directly, including the
$d$–$s$ state it calls `twoSC_ds`: §16.5.

### 17.12 The vector channel: singlet, octet, and who uses which

Gholami, Rather, Hofmann, Buballa & Schaffner-Bielich, PRD **111**, 103034
(2025) [arXiv:2411.04064] add $L_V = -G_V(\bar\psi\gamma^\mu\psi)^2$, their
Eq. (5), to the RG-consistent model "to stiffen the equation of state" enough
for $2M_\odot$ (after Klähn *et al.*), with $\tilde\mu = \mu - 2G_V n$ and
$\eta_V = 0$–1.5 surveyed against $\eta_D = 0.9$–1.8; their parameter set 1 is
`rg_njl1`. That is our singlet with `vector_form="constant"`, and Kunkel
*et al.* and the MUSES module take it from there. **None of them discusses the
flavour structure.** Its natural reasons are visible from their setup: the
vector term's only job there is stiffness; their maximum-mass stars have CFL
cores, where the octet vanishes identically (§9.1); and the singlet leaves the
vacuum pion fit alone, where the octet's axial partner would mix the pion with
the $a_1$.

The octet appears where composition is the question. Buballa's review
[arXiv:hep-ph/0402234], Eq. (A.16), Fierz-transforms the colour-current
interaction into the full $U(N_f)$ nonet, scalar and vector together with
$G_V = G_S/2$ on the nonet — $(\eta_V, \eta_{V8}) = (1/3, 1/2)$ here.
Ferreira, Pereira & Providência [arXiv:2105.06239] carry the singlet
$G_\omega(\bar\psi\gamma^\mu\lambda_0\psi)^2$ and the octet
$G_\rho\sum_{a=1}^{8}(\bar\psi\gamma^\mu\lambda_a\psi)^2$ (with their axial
partners and 8-quark terms) in unpaired three-flavour hybrid stars, and find
that $G_\rho$ "controls the onset density of the strange quark, larger values
giving lower onset densities" — the effect of §9.1; their $G_\rho$ is our
$G_{V8}$ and their $G_\omega$ is $\tfrac32 G_V$. Ali, Biswas & Islam
[arXiv:2410.00653] bound a flavour-independent and a flavour-dependent vector
coupling from the lattice curvature of the chiral crossover; their "Model II",
$g_V\sum_{a=0}^{8}$, is a nonet. The bounds are at $\mu_B \approx 0$ and
$T \approx 150$ MeV and constrain neither coupling at neutron-star densities.

---

## 18. The traps

Each of these returns a plausible-looking wrong answer; each is stated in full
where it belongs above.

1. **$P$ must come from the logarithm form when the integral is cut** (§4.1) —
   the surface term does not vanish at a finite cutoff, and at $T = 0$ below
   the cutoff the two forms agree, which is how the error hides.
2. **The gap kernel is not $\Delta/|E|$** (§7.4) — it is Hellmann–Feynman on
   the matrix, which carries the branch sign for free.
3. **Paired densities and entropy are not the unpaired Fermi integrals**
   (§7.4).
4. **The gap equation has three roots** under any mismatch (§7.4) — scan, then
   bracket each sign change.
5. **$\mu_8$ is unconstrained in an unpaired region** (§12.1), where $n_8$
   vanishes identically at $\mu_8 = 0$. It is pinned there, never solved for.
6. **A converged root of the gap equations can be a maximum of $\Omega$**
   (§20) — the barrier root of trap 4, which a Newton step can reach from a
   seed a differenced solver takes to the physical root. Judge the
   curvature in the gaps (`stable_in_gaps`).

Two more that belong to the regularization rather than to the equations: the
vacuum block of the RG split must be taken at the same **gaps** (§8), and the
pairing panels must follow $\Lambda_\mathrm{UV}$ (§8.2).

---

## 19. The self-bound surface, and the two-flavour arm

### 19.1 What is computed

A parametrization whose pressure crosses zero at finite density describes
**self-bound** matter: the phase ends there, with no crust below it. The
quantity reported at that endpoint is the energy per baryon,

$$
E/A = \frac{\varepsilon}{n_B}\quad\text{at}\quad P(n_B) = 0,\; T = 0 \qquad [\mathrm{MeV}],
$$

which is what a lump of this matter at rest weighs per baryon. The entry point
is `zero_pressure_point(par, species)`, and it returns a `ZeroPressurePoint`
carrying `n_B`, `E_per_A`, `mu_B`, `Y_S`, `mu_S`, the identity residual below,
the pressure actually reached, the flavour content requested, and whether
`E_per_A` fell below the 930.4 MeV of iron.

### 19.2 The identity that makes the read self-checking

At $T = 0$ the Euler relation is $\varepsilon + P = \sum_i \mu_i n_i$, so at
$P = 0$ the energy per baryon IS the Gibbs energy per baryon. Expanding the
species potentials in the conserved-charge basis and using beta equilibrium
($\mu_C + \mu_e = 0$) with total electric neutrality ($n_C = n_e$), the charge
and lepton terms cancel exactly:

$$
\sum_i \mu_i n_i = \mu_B n_B + \mu_C n_C + \mu_S n_S + \mu_e n_e = \mu_B n_B + \mu_S n_S ,
$$

and therefore

$$
\boxed{\;E/A = \mu_B + Y_S\,\mu_S\;},\qquad Y_S = n_S/n_B. \tag{$\ast$}
$$

**The full form is the one to use.** $E/A = \mu_B$ is the special case
$Y_S\mu_S = 0$, which holds in every beta-equilibrium mode because strangeness
self-equilibrates there and $\mu_S = 0$. It does NOT hold in a colour-flavour
locked phase, where the condensate pairs the three flavours at equal densities
and unequal masses force unequal potentials: on the CFL surface of
`eos.alphabag` at $\Delta_0 = 100$ MeV, $\mu_S = 40.68$ MeV, and $\mu_B$ alone
gives 895.87 MeV where $E/A$ is 936.55 MeV. $(\ast)$ is checked at every
located root; a root that misses it is a root of something other than $P$.

### 19.3 How the root is found

`eos.general.zero_pressure.locate_zero_pressure` samples $P(n_B)$ on a grid,
takes the LOWEST density at which $P$ rises through zero, and refines it by
Brent's method. The scan is not a convenience: $P(n_B)$ can cross zero more
than once, and a crossing where $P$ FALLS is the top of a mechanically
unstable region rather than a surface. It takes the state as a callable, so it
holds no model and lives in `general/`; a density where the solve does not
converge thins the scan rather than aborting it, and a set with no surface at
all comes back as a status, never as an exception.

### 19.4 The Bodmer–Witten window

| arm | condition | what it says |
|---|---|---|
| three-flavour | $E/A < 930.4$ MeV | strange quark matter is absolutely stable |
| two-flavour | $E/A > 930.4$ MeV | ordinary nuclei are not already decaying into it |

A set failing either is excluded. **Both facts are REPORTED and neither is
asserted**: whether a set sits in the window is a property of the set, so
`below_iron` is a field on the result and no `verify/` entry fails on it. Note
that the same `below_iron = True` reads in opposite directions on the two arms.

**The content requested and the content found can differ, and the result
carries both.** A three-flavour request returns whatever strangeness the
equilibrium actually populated: a set whose surface sits below the $s$ quark's
threshold returns $Y_S = 0$ and the two-flavour number from the three-flavour
call. Read the content off `Y_S`, never off `two_flavour`.

### 19.5 The `two_flavour` flag

Two-flavour quark matter is `beta_eq_neutrinoless` with the strange sector
switched off — which is what it physically is — and **not** `fixed_YC_YS` at
$Y_S = 0$. The distinction is not stylistic. With no populated species
carrying strangeness, $n_S = 0$ holds for a whole range of $\mu_S$, so the row
$n_S = Y_S n_B$ leaves $\mu_S$ undetermined and its Jacobian column null; a
solve then converges on round-off. Switching the sector off removes the
flavour from the unknown vector instead, and CLAUDE.md §4 states the rule
directly: *no sector is enabled or disabled implicitly because its coupling
happens to be zero*. Accordingly `eos.njl` **raises** on `fixed_YC_YS` with
the flag on.

With the flag on:

- $n_s = 0$, $Y_S = 0$ and $\mu_S = 0$ identically, exactly rather than
  approximately;
- $\mu_B = \mu_u + 2\mu_d$ and $\mu_C = \mu_u - \mu_d$ are unchanged, neither
  reading $\mu_s$, so $(\ast)$ collapses to $E/A = \mu_B$;
- $\mu_s$ is reported as the weak-equilibrium value $\mu_d$ — the relation
  $s \leftrightarrow d$ still holds, there is simply nothing populated at it.

**The $s$ condensate stays; only the $s$ Fermi sea is emptied.** The three
strange colour-flavour modes contribute nothing to the medium — no density, no
scalar density, no pressure, energy or entropy — but $\phi_s = \langle\bar s s\rangle$
is still solved from its own field equation, and it still feeds the
light-quark masses through the 't Hooft determinant, $2K\phi_d\phi_s$ in $M_u$
and $2K\phi_u\phi_s$ in $M_d$. That is the physics of two-flavour quark
matter: the strange Fermi sea is empty, while the strange condensate of the
QCD vacuum is not. Dropping the strange field from the equations instead would
move $M_u$, $M_d$ and the subtracted vacuum constant — it would change the
MODEL, not the flavour content asked of it.

**Pairing patterns.** A diquark containing an $s$ quark is not a state
two-flavour matter has. With the flag on, $\Delta_1$ ($ds$) and $\Delta_2$
($us$) have nothing to pair, so every pattern with $\Delta_1$ or
$\Delta_2$ free — `uSC`, `dSC`, `2SC_ds`, `2SC_us`, `sSC`, `CFL`, `free` —
leaves the default enumeration, and an explicitly requested one raises. The patterns that
survive are `unpaired` and `2SC`.

---

## 20. Ground-state selection at fixed potentials

**The criterion.** At fixed $(T, \mu_B, \mu_C, \mu_S)$ the thermodynamic
potential is $\Omega(T,\mu;\text{fields})$ and the stable phase is the solution
of the field equations with the LOWEST $\Omega$, i.e. the LARGEST
$P = -\Omega$ (Buballa [arXiv:hep-ph/0402234]; Rüster *et al.*
[arXiv:hep-ph/0503184], who map the neutral phase diagram this way). Each
pattern names which gaps are free; `point_from_mu` solves each at the same
potentials (`internal_solve`, colour neutrality closed inside) and the
pressures decide (`api._ranked`).

**Four rules make the comparison honest.**

1. *Only converged candidates compete.* A candidate that did not reach the gate
   is present in `candidates` with `converged=False` and makes the result
   `complete=False`; it is never ranked and never substituted. A candidate
   whose solve raised (a non-finite state, a singular linear algebra step) is
   reported the same way, unsolved. `winner` is `None` when nothing converged.
2. *A collapsed candidate competes under its realised name, once.* A free gap
   may come out zero, so a `CFL` layout can converge onto the 2SC state and an
   `sSC` layout onto the $d$–$s$ one. The comparison is between STATES, named by
   `pattern_realised`; several layouts reaching one state count once, the one
   that asked for it representing it where there is one (otherwise the one of
   larger $P$). A collapsed candidate carries no seed forward (`MuResult.warm`).
3. *A barrier root never wins.* With a Fermi-surface mismatch the gap equation
   has three roots — $\Delta = 0$, a barrier MAXIMUM of $\Omega$, and the
   physical root (trap 4, §7.4) — and a converged solve may be the middle one.
   On the fast backend every converged paired state is judged by
   `thermodynamics.stable_in_gaps`: the gap rows are
   $\partial\Omega/\partial\Delta_\eta$ at fixed other fields, and every other
   free row is itself a stationarity condition of $\Omega$, so the curvature of
   $\Omega$ along the realised gaps with the other fields relaxed onto their own
   solution is the Schur complement of the analytic Jacobian $J$ of the field
   rows,
   $$
   K = J_{gg} - J_{go}\,J_{oo}^{-1}\,J_{og},
   $$
   $g$ the realised gaps and $o$ every other free field. The state is stable in
   its gaps where $K$ is positive definite; `stable_in_gaps=False` (smallest
   eigenvalue of the symmetrised $K$ negative) marks a barrier root, which is
   never the winner. `internal_solve` goes further: a barrier root found by the
   Newton path is re-solved from the same seed with the differenced Jacobian,
   and replaced where that finds a stable root [M5]: at `rg_njl1`, `uSC`, $(\mu_B, \mu_C, T) = (1800, -60, 10)$ MeV from the cold seed, the Newton root has $P = 524.061$ MeV/fm³ and a lowest eigenvalue of $K$ of $-3.80\times10^{4}$ MeV², and the root returned has $P = 525.300$ MeV/fm³, $+1.41\times10^{4}$ MeV², the root the reference backend reaches. Not judged
   (`None`): the reference backend (no analytic Jacobian), an unpaired state,
   and a state with exactly two gaps open below $T = 1$ MeV
   (`TOUCHING_BELOW_T`, §21.6).

   *At fixed densities* the same question has another answer.
   `solver.stable_in_gaps_at_n` takes the Schur complement of the analytic
   Jacobian of a mode's rows — the field equations and the density rows, the
   potentials among the unknowns — over the realised gaps,
   $K_n = K + (\partial n/\partial\Delta)^T\chi^{-1}(\partial n/\partial\Delta)$
   with $\chi = \partial n/\partial\mu$ at fixed gaps: the curvature of $f$
   in the gaps at the held densities. A barrier root at fixed potentials can be
   a minimum there, and is then the state matter at those densities is in.
   Charged CFL past the upper edge of its band at $(\eta_D, \eta_V) =
   (1.475, 0.875)$, $T = 1$ MeV, strong matter at $Y_C = 0.01$,
   $n_B = 0.90$ fm$^{-3}$: lowest eigenvalue $-1.8\times10^{3}$ MeV² of $K$ at
   its own potentials, $+3.3\times10^{4}$ MeV² of $K_n$. The fixed-potential
   comparison of this section never sees it; a construction at fixed
   densities can use it. Not judged where $K$ is not: no
   analytic Jacobian, an unpaired state, two gaps open below $T = 1$ MeV.
   On such a root $\chi_{CC} < 0$, so with local electrons the denominator
   $\chi_e + \eta\chi_{CC}$ of the reduced Hessian is
   negative; the elimination holds at either sign. Its temperature column
   comes from differences at fixed densities; CFL at $n_C = 0$, whose densities
   do not fix $\mu_C$, takes the column at its own potentials instead.
   Where a state is stable at fixed potentials $\chi$ is positive, so the
   lowest eigenvalue of $K_n$ is at least that of $K$ (Weyl); `verify`
   checks it at a 2SC and a $d$–$s$ point (`check_gap_curvature_at_n`).
4. *A tie goes to fewer gaps.* Two states whose $P$ agree to
   `api.TIE_RTOL` $= 10^{-9}$ relative are a tie; the winner is the one with
   fewer gaps open, then the earlier in `ALL_PATTERNS`, and the others are
   listed in `ties`.

**Why this differs from the fixed-density comparison.** `eos_point` fixes
$n_B$ and ranks by $f = \varepsilon - Ts$ (§12.5). The two criteria are
Legendre-conjugate and pick the same phase wherever one phase is stable. They
cannot agree inside a first-order transition: there no single phase is the
ground state at fixed $n_B$, and the lower envelope of $f(n_B)$ switches inside
the coexistence window rather than at an edge, while at fixed potentials the
transition is a single $\mu_B$ where the two pressures cross — the
Maxwell/Gibbs statement, and what a phase construction needs. That is why the
fixed-potential comparison is the one that locates a transition, and why the
phase-adapter surface of `eos.mixed` (§15) uses it.

---

## 21. Numerical choices, and why

Each choice below is made once, in the function named, and read by every solve.

### 21.1 Panel-split Gauss–Legendre quadrature

Every momentum integral that is not in closed form — the nine medium modes,
the in-medium pairing pass, the two vacuum pairing passes — is Gauss–Legendre
on panels (`eos.general.fermi_integrals.panel_nodes`), because the integrands
kink or step at known momenta and one panel cannot resolve a kink however many
nodes it is given (§4.1, §7.3). The rules:

| integral | breakpoints | nodes per panel | function |
|---|---|---|---|
| one medium mode | its $k_F$; at $T>0$ also $k_F\pm25T$ (`THERMAL_COLLAR`); at $T>0$ and $\lambda>1$ also the fixed points $\Lambda_\mathrm{UV}/2^n$, $n = 1..8$ | 24 (`NODES_PER_PANEL`) | `thermodynamics.medium_rule`, `backends/kernel_numba._edges` |
| in-medium pairing pass | all nine $k_{F,j}$; the zero crossings of a gapless branch (`pairing.gapless_breakpoints`), a pair narrower than the scan included: a branch that dips through zero and back between two scan points is zoomed on in batches of `DIP_ZOOM` = 16 momenta (`pairing._dip_crossings`; at the CFL gapless onset such a pair is ~1 MeV wide and carries $n_C \sim 2\times10^{-3}$ fm$^{-3}$); at $T>0$ the $\pm25T$ collars; at $\lambda>1$ geometric points $\Lambda_\mathrm{UV}/2^n$ down to the highest Fermi breakpoint (`RG_PANEL_RATIO` = 2, at most `TAIL_STEPS` = 8) | 24, or `pair_nodes_per_panel` | `thermodynamics.rg_pair_rule` |
| the two vacuum pairing passes ($\mu^\ast = 0$, $T = 0$) | geometric points only | 12 (`VACUUM_NODES_PER_PANEL`) | `thermodynamics._vacuum_pair_block` |

The cutoff is always the last panel edge, imposed before the panels are built.
The in-medium rule and its crossings are built ONCE per state and carried on
it (`NJLState.pair_quadrature`, `pair_crossings`), so the analytic Jacobian
differentiates the integral on the very rule the rows were evaluated on. Why
each count and each break is what it is: §4.1 (medium), §7.3 and §8.2
(pairing).

### 21.2 The 36-state Dirac spectrum, as six $4\times4$ blocks and one $12\times12$

The quasiparticle energies are the eigenvalues of the mean-field inverse
propagator in the full Dirac basis — four components per colour-flavour mode,
36 states — because the on-shell reduction drops the particle–antiparticle
mixing a gap between unequal masses induces, which is a 6–16 % error in the CFL
pressure (§7.2). The gap matrix couples the modes in fixed groups: the pairs
$(d_r,u_g)$, $(s_r,u_b)$, $(s_g,d_b)$ each give two $4\times4$ blocks, one per
sign, and the triple $(u_r,d_g,s_b)$ one $12\times12$
(`eos.general.pairing._spectrum_blocks`, `spectrum_matrix`). Diagonalising
these instead of one $36\times36$ matrix is the whole saving, and a mode no
nonzero gap touches is left out of the blocks and out of the unpaired
reference together, which makes its zero contribution exact (§7.2). Half the
sum of $|\lambda_a|$ over all 36 is the positive branch set, so a branch
crossing zero needs no bookkeeping.

### 21.3 The Hellmann–Feynman kernels

The gap kernels, the paired corrections to the nine densities and three scalar
densities, and the paired entropy are derivatives of the same spectrum, taken
by Hellmann–Feynman on the eigenvectors of ONE batched diagonalisation per
quadrature node (`pairing.pair_block`; equations in §7.4). Since
$\mathrm{d}|\lambda|/\mathrm{d}x = \mathrm{sgn}(\lambda)\,\mathrm{d}\lambda/\mathrm{d}x$,
the branch sign of a gapless state comes for free, which is what the
$\Delta/|E|$ kernel gets wrong (trap 2). Differencing them instead was measured
40× slower and ill-conditioned (§7.4).

### 21.4 The three-root trap

With a Fermi-surface mismatch the gap equation has three roots — zero, a
barrier maximum and the physical one (§7.4) — and a single Newton solve
returns whichever its seed is nearest, silently. Four things answer it: the
gap seed is set ABOVE the physical gap (§12.4), so the iteration approaches
the physical root from outside the barrier; every candidate is a separate
enumerated solve, so the $\Delta = 0$ root is the `unpaired` candidate rather
than a failure of a paired one; a solved state's realised pattern is read off
its gaps, not its request (§12.3); and at fixed potentials a converged barrier
root is detected by `stable_in_gaps` and rejected (§20). For a
one-dimensional gap equation `pairing.gap_roots` scans and brackets every sign
change instead of trusting a bracket.

### 21.5 The root-finder sequence, and the gate

`eos.general.solve.solve_system` is the one sequence; `thermodynamics.solve_ladder`
declares which rescues a caller is owed on top of it.

1. **Damped Newton** (`newton_solve`), when an analytic Jacobian is given:
   least-squares steps (singular values below $10^{-12}$ of the largest
   dropped, which leaves an unknown that a symmetry makes undetermined where it
   is), each clipped to a quarter of the largest component of $x$ and halved
   up to 8 times until the scaled residual falls; at most 40 steps; it stops
   after 3 consecutive steps that gain less than a factor 2.
2. **MINPACK hybrid** (`hybr`: `hybrj` with the Jacobian, `hybrd` without)
   from the ORIGINAL seed — a Newton run that stalled has usually walked into a
   valley the root is not in.
3. **Levenberg–Marquardt** (`lm`), capped at 400 evaluations
   (`LM_MAX_EVALUATIONS`), unless the caller declines it.
4. **Newton polish** (`newton_polish`) from the best iterate if the gate was
   missed: central differences at relative steps $10^{-6}, 10^{-8},
   10^{-10}$, at most 3 steps — MINPACK stops on its own progress test, not on
   this gate.

The gate is the largest scaled row $\le 10^{-10}$ (`RESIDUAL_TOL`, §12.2),
judged on the rows themselves whatever the path. What each caller adds:

| caller | backend | sequence |
|---|---|---|
| `internal_solve` (fixed potentials) | reference | 2 → 3 → 4, MINPACK differencing |
| `internal_solve` | fast | 1 → 2 → 3 → 4 with the analytic Jacobian; if that fails, or converges on a barrier root (§20), 2 → 3 → 4 differenced from the same seed, taken if it converges (and, for a barrier root, is stable). No re-seed and no cold retry: at fixed potentials the caller owns the seed |
| `solve_pattern` (fixed density) | reference | 2 → 3 → 4; a warm start that fails is retried from the cold seed |
| `solve_pattern` | fast | 1 → 2 → 3 → 4; a solve that converged but let a free gap of a 2SC or CFL layout go is re-seeded with its gaps reset (`reinflated`) and solved again; one that failed is repeated differenced; a warm start that still fails is retried cold. A cross-seeded candidate gets 1 → 2 → 4 and the re-seed only; `rescue=False` is one Newton run |

`methods=("hybr",)` (an argument of `internal_solve` and `thermo_from_mu`)
declines step 3 for a caller to whom a failed candidate is an ordinary answer.
Rungs and tolerances are measured choices, each measured where it is defined
(`eos/general/solve.py`, `solver.solve_pattern`).

### 21.6 The analytic Jacobian

One function, `backends.jacobian.state_jacobian(par, state, names)`, returns
the derivatives of the nine field rows and of $(n_B, n_C, n_S)$ of an evaluated
state with respect to any subset `names` of the unknowns of §12.1. Every row is
a first derivative of $\Omega$ or a linear combination of densities, so the
Jacobian is made of SECOND derivatives of the blocks the state is built from,
taken with respect to the 15 block parameters
$\theta = (\mu^\ast_{1..9}, M_u, M_d, M_s, \Delta_1, \Delta_2, \Delta_3)$ and
chained to the unknowns through the linear map $\mathrm{d}\theta/\mathrm{d}x$
of §2 ($\mu_B$, $\mu_C$, $\mu_S$, $\mu_3$, $\mu_8$, $-\Sigma_V$ and
$-(\lambda_{3,8})_{ff}\Sigma_{V3,8}$ enter every $\mu^\ast_j$ linearly):

| block | second derivatives by | function |
|---|---|---|
| the nine medium modes | the Fermi integrals differentiated under the integral, with the $T = 0$ Fermi-surface terms | `backends/kernel_numba.modes_jacobian` |
| pairing, under the RG split | second-order perturbation theory of the 36-state spectrum, on the state's own rule, with the $T = 0$ terms at the zero crossings of a gapless branch | `pairing.pair_hessian`, `backends.jacobian.rg_pair_jacobian` |
| counterterm | closed form | `backends.jacobian.counterterm_jacobian` |
| Dirac sea | closed form, $\mathrm{d}\rho_s^\mathrm{vac}/\mathrm{d}M$ | `backends.jacobian.sea_scalar_density_derivative` |
| vector | $\mathrm{d}^2W/\mathrm{d}n_q^2$ | `couplings.vector_self_energy_derivative` |

A restriction takes its own rows and columns: `internal_jacobian(par, state,
names)` at fixed potentials, `residual_jacobian` at fixed density (plus the
mode rows, which are linear in the densities, and the lepton column, the one
that is differenced — a JEL fit has no derivative to write down). It is
computed on the restriction's own columns rather than cut out of the full one,
so its round-off is the same whichever way it is asked for. Against a central
difference of the REFERENCE rows at converged in-layout points of every pattern
[M8]: row-normalised, at most $3.7\times10^{-6}$ (`2SC` at $T = 10$ MeV) and at most $4.6\times10^{-8}$ in every other pattern at $T = 1$ and 10 MeV, and in every pattern with fewer or more than two gaps at $T = 0$.

**The one place it does not hold.** At $T = 0$ a state with exactly two gaps
open (`uSC`, `dSC`, `sSC`) carries a quasiparticle branch of the
$(u_r, d_g, s_b)$ $12\times12$ block that TOUCHES zero without crossing it, so
`gapless_breakpoints` places no break there and the $\pm$-partner term of the
pairing Hessian peaks over a momentum range no Gauss panel resolves [M8]:
the analytic Jacobian is off by 0.43 (`uSC`), 0.48 (`dSC`) and 0.72 (`sSC`) at $T = 0$, still by $7.8\times10^{-3}$ (`uSC`) and 0.44 (`sSC`) at $T = 0.2$ MeV, and within $3.1\times10^{-8}$ for all three at $T = 1$ MeV. Below `thermodynamics.TOUCHING_BELOW_T` = 1 MeV such a state is
therefore not judged by `stable_in_gaps` (`None`) and its $\chi$ is taken by
re-solved differences (§13.5). The solve does not depend on it: a Newton run
that stalls falls back to the differenced path (§21.5). Resolving the peak
analytically about its minimum is not attempted.

### 21.7 Seeds and warm starts

The cold start is §12.4. A warm start is keyed by PATTERN, because the pattern
decides the layout of the unknown vector — a 2SC vector has one gap and a CFL
vector three. Only a candidate that converged AND realised its own layout
hands its vector on (`solver.warm_start`, `MuResult.warm`): a candidate that
collapsed onto a rival's root would otherwise be seeded onto that root at the
next point and stay captured for the rest of the sweep. At fixed density a
pattern with no seed of its own is started from the first converged candidate
of the same point (`solver.seed_from`: its masses and potentials, the gaps
reset to the pattern's seed, $\mu_8 = -0.03$ times the gap scale, $\mu_C = 0$
for CFL), and is then a *cross seed* whose rescue ladder is bounded (§21.5).
A CFL seed on the rotated-charge plateau of a fixed-$Y_C$ mode at $T = 0$ is
moved to where it first unlocks (`solver.unlocked_seed`, §12.5). At fixed
potentials a warm CFL vector solved at another $\mu_C$ is first carried along
the same direction (`thermodynamics.plateau_seed`): on the plateau
$\mu_3 = -\mu_C$, so the move is $t = \mu_C + \mu_3$, and the moved vector is
the root at the new $\mu_C$ to the gate (`verify/check_cfl_plateau`: at
`rg_njl1`, $\mu_B = 1400$ MeV, moved 20 and 60 MeV either way, rows
$3.6\times10^{-13}$, $P$ to $2.7\times10^{-10}$). It is taken when its rows are the
smaller (a gapless seed is off the plateau). Started unmoved, Newton halves its
residual per step there (the rows turn on along $\tilde Q$ with a different
slope on either side of the root) and stops at $10^{-10}$--$10^{-9}$, just above
the gate; a run that stalls next to the plateau is projected onto it the same
way. A warm step from the band onto the gapless branch oscillates across the
onset (no crossing on one side, four on the other) and fails from $\sim 2$ MeV
up in the band for targets 0.1 to 5 MeV past it. The onset is where $\mu_3$
reaches $\Delta_3$, which on the plateau is $\mu_C = -\Delta_3$ (to the
$4\times10^{-7}$ MeV of a bisection), so a failed step to below it is carried
along the plateau to 0.5 MeV above the onset, solved `CFL_DETOUR` = 1 MeV past
its target, and solved back from there.
Closer to the onset a second difficulty takes over. $\varepsilon$ MeV below
it $n_C$ opens like $\sqrt\varepsilon$ and, within $\sim 10^{-3}$ MeV,
linearly ($-0.26\,\varepsilon$ fm$^{-3}$ at $(\eta_D, \eta_V) = (1.475, 0.75)$,
$\mu_B = 1364.85$ MeV), but the blocking branch dips below zero
by only $d \propto \varepsilon^2$, the blocking region is $\propto \sqrt d$
wide, and the crossing terms of the Jacobian grow like $1/\varepsilon$
(condition $3 \times 10^{10}$ at $\varepsilon = 10^{-4}$). An iterate that steps
across the onset loses them, and the step back points nowhere: warm runs from
$10^{-3}$ MeV below or from the band failed at every $\varepsilon \le 10^{-4}$.
From a gapless seed whose band ends above the target the run is therefore
repeated with every iterate held gapless (`newton_solve(admissible=...)`),
which reaches $\varepsilon$ from $\sim 10^{-6}$ MeV up. Its stall test is
`CFL_HELD_STALL` = 16 steps in a row gaining less than a factor 2 (it closes
in linearly before Newton takes over); without one, a run whose family had
ended took its 40 steps every time, 78 of the 102 s of a failing H+CFL point
at $(\eta_D, \eta_V) = (0.5, 0.05)$. The detour is tried only within
`CFL_ONSET_REACH` = 5 MeV below the onset (further down a step from the band
converged without it). A gapless seed is carried along the plateau too,
though it is not a root there (its $\Delta_3$ places the onset 0.06 to 11 MeV
too high at $10^{-3}$ to 1 MeV past it): started where it was, a 2SC+CFL
mixture at $Y_C = 0.01$, $\eta = 1$, $n_B = 0.56$ fm$^{-3}$ of those couplings
failed. Below $\sim 2\times10^{-7}$ MeV
$d$ is at the resolution of the eigenvalues ($\sim 10^{-13}$ MeV) and no root
is resolved, until near $10^{-8}$ MeV the band state itself meets the gate.
The regime is not exotic: a CFL fraction of a mixed phase with local leptons
($\eta > 0$) keeps its own charge neutral, $n_C = n_e(\mu_e)$ with
$|\mu_e|$ a few MeV, and that pins it to $\varepsilon \propto
|\tilde\mu_C - \mu_C^{\rm onset}|^3$ below its onset over a whole stretch of
the line.
At weak pairing the lower edge is of another kind. At $(\eta_D, \eta_V) =
(0.5, 0.05)$, $\mu_B = 1473.6$ MeV, the band runs from $\mu_C \approx -87.8$ to
$-37.8$ MeV with gaps $(17.8, 36.5, 56.7)$ MeV, well below
$-\Delta_3$, and its lower edge is a fold: the gapless family leaving it has
$\partial n_C/\partial\mu_C = -5.9\times10^{-3}$ fm$^{-3}$/MeV, a barrier
in the gaps (`stable_in_gaps` False) that runs up to $\mu_C \approx -52.4$
MeV, $n_C = -0.057$ fm$^{-3}$, and folds onto a stable charged family
($n_C \approx -0.23$ fm$^{-3}$ at $-78$ MeV, with the larger pressure below
$\mu_C \approx -65.5$). At fixed potentials the gapped and the charged CFL
are then two states of one pattern with a first-order transition between
them. At fixed
potentials `line_from_mu` seeds each pattern from its own last in-layout root,
one step up the line; a line is entered cold at its top $\mu_B$, where the
paired branches exist, and swept down.

### 21.8 The reference and the fast backends

The same equations twice (CLAUDE.md §9). **Reference**: the nine modes by
`eos.general.fermi_integrals.kinetic_thermo` on `medium_rule`, the pairing
block by batched LAPACK (`pair_block(..., backend="reference")`), and MINPACK
differencing the rows. **Fast**: the nine modes compiled
(`backends/kernel_numba.modes_thermo`, on the same panels), the pairing pass
compiled, and the analytic Jacobian of §21.6. The quadrature rules are the same
rule, so the two agree to round-off on the same root and not bit for bit —
the modes are summed in a different order — measured $4.4\times10^{-11}$ in $P$ at the
anchors [M2]. The reference is what correctness is judged against: `verify/`
checks the fast path against it, `test/baseline` is frozen against it, and
deleting `backends/` changes no number, only the time. The default is
`"reference"` on `eos_point`, `eos_table` and `thermo_from_mu`, and `"fast"`
on `point_from_mu` and `line_from_mu`, whose callers are emulators and
samplers that need the speed and read the realised state themselves.

---

## 22. The call chains

Inputs and outputs of every step, with units. "Natural" means MeV powers
(masses and potentials MeV, densities MeV³, $\Omega$, $P$, $\varepsilon$
MeV⁴); "fm-based" means fm⁻³ and MeV/fm³, converted through
$(\hbar c)^3$ (`eos.general.physics_constants.hc3`).

### 22.1 One point at fixed potentials: `point_from_mu`

1. `api.point_from_mu(par, patterns, mu_B=, mu_C=, mu_S=, T=, x0=, ...)` —
   potentials and $T$ in MeV. Validates: `_checked_patterns` (names, flags),
   `_scalar` (scalars, finite), $T \ge 0$; `_seeds` checks every `x0` vector
   against `internal_unknowns(par, pattern)`.
2. `thermodynamics.vacuum_solution(par)` → `Vacuum` (natural), memoized on the
   six vacuum fields.
3. For each pattern, `api._candidate` → `thermodynamics.internal_solve(par,
   pattern, mu_B, mu_C, mu_S, T, x0, vac, backend)`:
   1. `internal_unknowns(par, pattern)` → the names of the free fields;
      `default_internal_guess` → `default_fields` → `pairing.pattern_seed`,
      `gap_seed_scale` when there is no `x0` → $x$ [MeV];
   2. `internal_scales(names, mu_B, max(|mu_B|/3, 1))` → one scale per row;
   3. `ScaledRows` wraps the state map: $x$ → `unpack(x, names, held)` →
      `{name: value}` → `state_from` → `state_at(par, M, Delta, Sigma_V,
      mu_B, mu_C, mu_S, mu_3, mu_8, T)` → `NJLState` (natural):
      - `pairing.mode_potentials` → $\mu_j$; $\mu^\ast_j = \mu_j - \Sigma_{f(j)}$;
      - the nine modes: `fermi_integrals.kinetic_thermo` on `medium_rule`
        (reference) or `kernel_numba.modes_thermo` (fast) →
        $n, \rho_s, \varepsilon, P, s$ per mode;
      - `rg_pair_rule` (with `pairing.gapless_breakpoints`) → the pairing rule;
        `rg_pair_block` → `pairing.pair_block` on it, minus and plus the two
        memoized vacuum passes `_vacuum_pair_block` → $\delta\Omega$,
        $\delta n_j$, $\delta\rho_{s,f}$, $\delta s$, gap kernels;
      - `counterterm` → $\delta\Omega_\mathrm{ct}$, $\delta n^\mathrm{ct}_j$,
        $\partial\delta\Omega_\mathrm{ct}/\partial\Delta$;
      - `condensates`, `condensate_energy`, `sea_energy`,
        `couplings.vector_energy`, `vector_self_energy`, `octet_energy`,
        `octet_self_energy`,
        `pairing.colour_densities` → $\phi_f$, $\mathcal{C}$, sea, $W$,
        $\Sigma_V^\mathrm{new}$, $n_3$, $n_8$;
      - assembly of §10 → $\Omega$, $P$, $\varepsilon$, $s$, $n_j$, the three
        residual arrays;
   4. `internal_rows(state, names)` / scales → the scaled rows;
   5. `solve_ladder` → `eos.general.solve.solve_system` (→ `newton_solve`
      with `backends.jacobian.internal_jacobian` → `state_jacobian` on the fast
      backend; MINPACK `hybr`, `lm`; `newton_polish`) → $x$, error, converged
      (§21.5);
   6. on the fast backend `stable_in_gaps(par, state, pattern)` →
      `internal_jacobian`, Schur complement → (stable, lowest eigenvalue
      [MeV²]); a barrier root is re-solved differenced (§20);
   7. → `InternalSolution(state, converged, error, x, n_residual, n_jacobian,
      stable_in_gaps)`.
4. With `derivatives=True` and a converged candidate:
   `responses.derivatives_from_mu` → `_chi_implicit` → `state_jacobian`
   (implicit-function theorem), and `internal_solve` at the neighbours →
   `MuDerivatives` (fm⁻³ MeV⁻¹).
5. `api._mu_point` → `MuPoint`: natural → fm-based through `hc3`;
   `pairing.realised_pattern` names the state.
6. `api._ranked` → winner and ties (§20) → `MuResult(candidates, winner,
   ground_state, complete, ties, warm)`.

### 22.2 One line at fixed potentials: `line_from_mu`

1. `api.line_from_mu(par, patterns, mu_B=array, mu_C=, mu_S=, T=, ...)` —
   the same validation, once; `vacuum_solution` once.
2. For each $\mu_B$ in the order given: `api._point_from_mu` — steps 3–6 of
   §22.1 — with each pattern seeded from `seeds[pattern]`.
3. After each point, `seeds[pattern] = result.warm[pattern]` for every pattern
   that converged in its own layout; with `stop_at_failure`, a pattern that
   failed is skipped at every later point (present, unsolved).
4. → `list[MuResult]`, one per $\mu_B$.

### 22.3 One point at fixed density: `eos_point`

1. `api.eos_point(par, mode, species, n_B=, T= | SnB=, leptons=, x0=,
   patterns=, backend=, **conditions)` — $n_B$ in fm⁻³, $T$ in MeV. `_check`
   validates the mode and its conditions.
2. With `SnB`: `table.temperature_at_snb` → an outer bracketed solve for $T$
   (MeV) over `solver.solve`.
3. `solver.solve(par, mode, n_B, T, flags, x0, patterns, ...)`:
   `mode_spec` → `ModeSpec`; `patterns_for(flags, patterns)` → the
   enumeration; `vacuum_solution`.
4. For each pattern, `solve_pattern(par, mode, n_B, T, flags, pattern, spec,
   x0, cross_seeded=)`: `default_guess` (or `seed_from` a converged candidate)
   → $x$ laid out by `unknown_slots`; `ScaledRows` with
   `state_of` = `_state` → `state_from` → `state_at` (as in §22.1) and
   `rows_of` = `internal_rows` + `mode_rows` (→ `lepton_block`, the lepton
   Fermi integrals of `eos.general.thermodynamics_leptons`);
   `residual_scales`; `unlocked_seed`; `solve_ladder` (fast: with
   `backends.jacobian.residual_jacobian` → `state_jacobian` +
   `lepton_derivatives`); the cold retry → `point_from_state`: leptons
   (`neutralizing_leptons` or `lepton_block`), `thermal_sectors` (photons,
   thermal neutrinos) added; natural → fm → `EoSPoint`.
5. The converged candidate of lowest $f = \varepsilon - Ts$ [MeV/fm³] wins;
   `_seeds` records every in-layout candidate.
6. → `PointResult(ok, message, point)`.

### 22.4 A table: `eos_table`

1. `api.eos_table(par, mode, species, axes={"nB": ..., "T" | "SnB": ...,
   [fractions]}, fixed=, backend=, patterns=, solve_nodes=, progress=)` →
   `table.TableSpec` (validated at construction, including the patterns).
2. `table.build_table(spec)` (or `build_fast_table` when `solve_nodes` is
   set) → `eos.general.tabulate.lines_from_axes` → one line per temperature
   and fraction combination.
3. `eos.general.tabulate.sweep_lines` walks each line along `nB` in order,
   calling `solve_one` → `table.solve_at` → `solver.solve` (§22.3, steps
   3–5) with `x0 = solver.warm_start(previous point)`, and bisecting a missed
   step back towards the last solved point up to `MAX_BISECT` = 6 times;
   `progress` once per line.
4. → `TableResult(spec, nB, lines, points)` (fm-based `EoSPoint`s), or with
   `rows=True` the flat rows of `table.quark_row`.

---

## 23. Use by a downstream emulator

An emulator of $P(\mu_B, \mu_C, \mu_S, T;\theta)$ per pairing pattern needs,
at each grid point and parameter draw, the state of every pattern and the
ground state among them. The fixed-potential entry points of §13.5 are built
for that. The example below runs from the repository root as
`python3 - < example.py` [M10].

**Free parameters, gluon exchange included.** `par` is required and every
model number is a field (§3.1); start from a published set and
`dataclasses.replace` anything. A vector form reads only its active fields,
and an invalid set raises when it is built, so a sampler learns of a bad draw
at the draw. Pass `vac=vacuum_solution(par)` once per parameter point: it is
memoized on the six vacuum fields anyway, so draws that vary only the
couplings share it.

**Per-pattern lines, entered cold at the top $\mu_B$ and swept down.** A paired
branch exists above an onset and ends below it, so a line started at the
highest $\mu_B$ has a root at every step until the branch ends, and
`line_from_mu` seeds each pattern from its own last in-layout root (§21.7). A
branch that has ended stays failed; `stop_at_failure=True` stops solving it
there, at the price of not finding it again should it re-appear lower down.

**The ground state is read from `winner`** — `result.ground_state`,
`result.winner.P` — never from what was requested: a candidate may have
collapsed onto another state, and then it competes under that state's name
(§20). `complete=False` says the comparison is over fewer states than asked
for; `ties` lists states within $10^{-9}$ of the winner.

**Classifying a point.** Every field needed is on the `MuPoint`:

| class | test |
|---|---|
| converged | `c.converged` (the gate is $10^{-10}$ on the scaled rows) |
| realised pattern | `c.pattern_realised`; collapsed where it differs from `c.pattern` |
| melted | a paired request whose `pattern_realised` is `"unpaired"`: every gap went to zero |
| gapless | `c.gapless`: a quasiparticle branch reached zero |
| barrier root | `c.stable_in_gaps is False` (fast backend only) |
| CFL locking | at $T = 0$ a gapped CFL state has $n_C/n_B = 0$ and $n_S/n_B = 1$: every Cooper pair is neutral in the rotated charge, so the densities lock (§12.5); a gapless CFL state does not |

**What $P$ contains, and what the caller adds.** `MuPoint.P` is $-\Omega$ of
§10: the quark medium, the Dirac sea, the condensates, the vector and pairing
terms and the counterterm, minus the vacuum, so $P = 0$ in the vacuum. It
contains NO leptons, NO photons, NO thermal neutrinos and NO bag shift, and
`n_C` is the quark charge alone. The caller adds, as the physics requires:
electrons and muons at $\mu_e = \mu_{\nu_e} - \mu_C$
(`eos.general.thermodynamics_leptons.electron_thermo`, `muon_thermo`), and
electric neutrality $n_C = n_e + n_\mu$ if it wants neutral matter, which then
fixes $\mu_C$; photons and untracked neutrinos (`photon_thermo`,
`neutrino_thermo`); and a bag constant $B$ if its hybrid construction uses
one, $P \to P - B$, $\varepsilon \to \varepsilon + B$.

**Units.** Inputs $\mu_B, \mu_C, \mu_S, T$ in MeV; $P$ and $\varepsilon$ in
MeV/fm³; $s$ and every density in fm⁻³; masses, gaps, colour potentials and
the vector self-energies in MeV; `x` in MeV. `_state` is natural units and is not on the
boundary.

**The cost per point**, measured on `rg_njl1` down 31-point lines [M3]:
a converged, warm-started point costs 10–17 ms in `2SC` and 36–85 ms in `CFL` at $T = 0$–50 MeV, four residuals and four Jacobians; a point where the layout does not converge costs seconds (the CFL line at $T = 50$ MeV averages 1.46 s per point over 31 points of which 16 fail). §24 has the full table.

```python
from dataclasses import replace

import numpy as np

from eos.general.thermodynamics_leptons import electron_thermo, photon_thermo
from eos.njl import Parameters, line_from_mu, vacuum_solution

# 1. Free parameters: start from a published set, replace any field.
par = replace(Parameters.named("rkh"), eta_D=1.3,
              vector_form="gluon_exchange", G_V0_over_GS=0.6, M_g=600.0)
vac = vacuum_solution(par)            # memoized on the six vacuum fields

# 2. One line per (mu_C, T): every pattern on its own branch, entered cold at
#    the top mu_B and swept down.
patterns = ("unpaired", "2SC", "2SC_ds", "CFL")
mu_B = np.arange(1800.0, 1199.0, -50.0)                         # MeV
line = line_from_mu(par, patterns, mu_B=mu_B, mu_C=-120.0, T=10.0, vac=vac)


# 3. Classify a candidate the way an emulator's training set needs it.
def classify(c):
    if not c.converged:
        return "failed"
    if c.pattern != "unpaired" and c.pattern_realised == "unpaired":
        return "melted"                       # every gap went to zero
    if c.pattern_realised != c.pattern:
        return f"collapsed to {c.pattern_realised}"
    if c.stable_in_gaps is False:
        return "barrier root"
    if c.pattern == "CFL" and c.T == 0.0 and abs(c.n_C / c.n_B) < 1e-6 \
            and abs(c.n_S / c.n_B - 1.0) < 1e-6:
        return "CFL, locked"
    return "gapless" if c.gapless else "in layout"


for mu, r in zip(mu_B, line):
    # 4. The ground state is read from the winner, never from a request.
    w = r.winner
    # 5. P is the strong sector only: the caller adds what it needs, here
    #    electrons in beta equilibrium with free-streaming neutrinos
    #    (mu_e = -mu_C, not neutral: n_C != n_e in general) and photons.
    P_total = None
    if w is not None:
        P_total = (w.P + electron_thermo(-w.mu_C, w.T).P
                   + photon_thermo(w.T).P)
    print(f"mu_B = {mu:6.0f} MeV  ground state {r.ground_state!s:8s} "
          f"P = {w.P if w else float('nan'):8.3f}  P + e + gamma = "
          f"{P_total if w else float('nan'):8.3f} MeV/fm^3  |  "
          + ", ".join(f"{p}: {classify(c)}" for p, c in r.candidates.items()))
```

---

## 24. Speed

Measured numbers only, each with its command in §27. One process on an Apple
silicon laptop on mains power, CPython 3.14.2 (numpy 2.3.5, scipy 1.17.0);
times are process CPU time.

**At fixed potentials** [M3]. `rg_njl1`, $\mu_C = -60$ MeV, $\mu_S = 0$, 31
points from $\mu_B = 1800$ down to 1200 MeV, each warm-started from the
previous one as `line_from_mu` does, fast kernels; "differenced" is the same
solve with the analytic Jacobian switched off, MINPACK differencing the rows.

| pattern | $T$ [MeV] | converged | median per warm converged point, analytic → differenced | residuals + Jacobians per point, analytic → differenced | mean over the whole line incl. failures, analytic → differenced |
|---|---|---|---|---|---|
| 2SC | 0 | 31/31 | 10.2 → 47.8 ms (4.7×) | 4 + 4 → 37 | 11.5 → 49.7 ms |
| 2SC | 10 | 31/31 | 17.2 → 95.2 ms (5.5×) | 4 + 4 → 46 | 20.1 → 98.8 ms |
| 2SC | 50 | 31/31 | 12.8 → 69.8 ms (5.5×) | 4 + 4 → 46 | 13.7 → 71.7 ms |
| CFL | 0 | 29/31 | 36.1 → 177.5 ms (4.9×) | 4 + 4 → 45 | 0.239 → 0.301 s |
| CFL | 10 | 27/31 | 85.3 → 339.2 ms (4.0×) | 4 + 4 → 40 | 0.547 → 0.614 s |
| CFL | 50 | 15/31 | 62.7 → 270.4 ms (4.3×) | 4 + 4 → 44 | 1.462 → 1.102 s |

A converged warm point costs four residuals and four Jacobians (one of them
the stability judgement of §20) against 37–46 differenced residuals. Where the
CFL layout does not converge — below its onset — the Jacobian path pays for
Newton, both MINPACK rungs and the differenced repeat, so at $T = 50$ MeV,
where 16 of the 31 CFL points fail, the line as a whole is slower with the
Jacobian than without. The three-pattern line
(`2SC`, `2SC_ds`, `CFL`) at $\mu_C = -240$ MeV, $T = 10$ MeV costs
5.81 s per point, nearly all of it the CFL layout, which converges at none
of the 31 points [M3]; at $\mu_B = 1800$ MeV that candidate alone takes
597 residuals and 34 Jacobians against 8 + 8 for each of the other two [M2].
All eight patterns on the scan grid of §12.3 take 1.5–7.2 s of wall time (the line's time over its 15 points) per point [M4].

**At fixed density** [M9]. `rg_njl1`, `csc=True`, `beta_eq_neutrinoless`,
default enumeration (`unpaired`, `2SC`, `CFL`):

| table | reference | fast | fast, analytic Jacobian off | fast vs reference |
|---|---|---|---|---|
| 9 points, $n_B = 1.0$–1.4 fm⁻³, $T = 0$ | 5.8 s | 1.2 s | 3.4 s | same realised state at every density, $P$ within $2.4\times10^{-10}$ |
| same, $T = 30$ MeV | 6.2 s | 0.7 s | 3.8 s | same, $P$ within $2.4\times10^{-10}$, $s$ within $7.6\times10^{-12}$ |

| 21-point fast table, $n_B = 0.5$–1.5 fm⁻³ | 24 nodes (default) | 16 nodes | 12 nodes |
|---|---|---|---|
| $T = 0$ | 4.7 s | 1.13× faster; $P$ within $4.5\times10^{-10}$ | 1.23× faster; $P$ within $4.4\times10^{-10}$ |
| $T = 20$ MeV | 4.8 s | 1.33×; $P$ $1.5\times10^{-9}$, $s$ $4.7\times10^{-6}$ | 1.54×; $P$ $5.9\times10^{-8}$, $s$ $5.1\times10^{-4}$ |
| $T = 30$ MeV | 6.2 s | 1.29×; $P$ $8.3\times10^{-10}$, $s$ $9.1\times10^{-7}$ | 1.51×; $P$ $1.7\times10^{-7}$, $s$ $2.9\times10^{-5}$ |

Every node count delivers the default's realised state at every density.

**The Jacobian against a residual** [M9]: at `rg_njl1`, CFL, $(\mu_B, \mu_C) = (1500, -60)$ MeV, one fast residual costs 3.0 ms and one analytic Jacobian 3.5 ms at $T = 0$, 5.3 and 7.7 ms at $T = 50$ MeV.

---

## 25. Layout

```
parameters.py      Parameters: every model number, the published sets, the
                   validation, ACTIVE_VECTOR_FIELDS
couplings.py       G_V as a function of the state, its rearrangement, and
                   has_vector
species.py         SpeciesFlags, the quantum numbers, FIELDS and POTENTIALS,
                   and the gap patterns (re-exported from eos.general.pairing)
thermodynamics.py  quantities computed FROM the state; the one unknown set,
                   its rows, scales and seeds; the root-finder ladder; and the
                   solve at fixed potentials (internal_solve, thermo_from_mu,
                   stable_in_gaps)
solver.py          the fixed-density restrictions (the modes), the leptons,
                   and the pattern enumeration by free energy
table.py           the warm-started density sweep + progress callback
api.py             eos_point / eos_table / eos_response / zero_pressure_point,
                   and point_from_mu / line_from_mu with MuPoint / MuResult
responses.py       second derivatives: at fixed density by re-solved
                   differences, at fixed potentials by the implicit-function
                   theorem (derivatives_from_mu, MuDerivatives)
backends/          the same medium integrals, jitted, and the analytic
                   Jacobian of every restriction (state_jacobian); deleting it
                   changes no number, only the time they take
verify/            the physics invariants
```

The pairing machinery itself is NOT here: the gap matrix, the quasiparticle
spectrum, the pairing correction, the Hellmann–Feynman kernels, the pattern
table and the counterterm's closed forms are `eos/general/pairing.py`, shared
with the colour-dielectric model.

Tests: `test/njl/` for the model (`test_fixed_potentials.py` for §13.5, §20
and §21.6), `test/general/test_pairing.py` for the shared pairing machinery.

---

## 26. Not implemented

Recorded in `docs/DEFERRED.md`: the 't Hooft–diquark cross-term $K'$; a
density-dependent octet vector coupling (`eta_V8` is constant, and refused
beside a running singlet); the vacuum $\pi$–$a_1$ mixing the octet's
axial-vector partner would bring into the RKH fit; the
trapped muon lepton family as a conserved charge ($Y_{L_\mu}$); the
composition and gap freezes of `eos_response`, and the susceptibility matrix
$\chi_{ab}$ at fixed density; and the dilaton/colour-dielectric graft, which
the specification marks as unverified for transition order, pairing
coexistence and finite temperature.

Stated here: meson and kaon condensation and crystalline phases, which the
homogeneous mean-field ansatz cannot represent (§1); the analytic Jacobian of
a two-gap state at $T < 1$ MeV, where a branch touches zero (§21.6); and the
$4.0\times10^{-4}$ pressure difference against the MUSES module for 2SC at
$(\mu_B, \mu_C, T) = (1500, -240, 10)$ MeV (§16.5).

## 27. Measurements

Every number the sections above cite as [M1]–[M10] was printed by the command below, run on 2026-09-29 from the repository root with CPython 3.14.2, numpy 2.3.5, scipy 1.17.0, numba present. Each is `python3 - <<'EOF' ... EOF`, so `import eos` resolves to the working tree.

**[M1]** the spectrum of the gap matrix of every pattern at $\Delta_0 = 60$ MeV (§7.1).

```bash
python3 - <<'EOF'
import numpy as np
from eos.general.pairing import ALL_PATTERNS, gap_matrix, pattern_mask

for p in ALL_PATTERNS:
    Delta = 60.0 * np.array(pattern_mask(p), dtype=float)
    ev = np.round(np.linalg.eigvalsh(gap_matrix(Delta)), 2) + 0.0
    values, counts = np.unique(ev, return_counts=True)
    print(f"{p:9s}", ", ".join(f"{v:+.2f} (x{c})" for v, c in zip(values, counts)))
EOF
```

**[M2]** the MUSES anchors, the $d$–$s$ ground state at $\mu_B = 1800$ MeV, and the backends' agreement (§12.3, §16.5, §21.8, §24).

```bash
python3 - <<'EOF'
from eos.njl import Parameters, point_from_mu

par = Parameters.named("rg_njl1")
P = {}
for backend in ("fast", "reference"):
    for pattern, mu_B in (("2SC_ds", 1800.0), ("2SC_ds", 1500.0),
                          ("2SC", 1800.0), ("2SC", 1500.0)):
        c = point_from_mu(par, pattern, mu_B=mu_B, mu_C=-240.0, T=10.0,
                          backend=backend).candidates[pattern]
        P[backend, pattern, mu_B] = c.P
        print(f"{backend:9s} {pattern:6s} {mu_B:.0f}  {c.pattern_realised}  "
              f"P = {c.P:.4f}  Delta = ({c.Delta[0]:.3f}, {c.Delta[1]:.3f}, "
              f"{c.Delta[2]:.3f})  M_s = {c.M[2]:.3f}  mu_3 = {c.mu_3:.3f}  "
              f"mu_8 = {c.mu_8:.3f}")
worst = max(abs(P["fast", p, m] / P["reference", p, m] - 1.0)
            for (b, p, m) in P if b == "fast")
print(f"fast vs reference: max |dP/P| = {worst:.1e}")
r = point_from_mu(par, ("2SC", "2SC_ds", "CFL"), mu_B=1800.0, mu_C=-240.0,
                  T=10.0)
print("ground state", r.ground_state, "ties", r.ties, "complete", r.complete)
for p, c in r.candidates.items():
    print(f"  {p:6s} converged={c.converged} realised={c.pattern_realised} "
          f"P={c.P:.3f} stable_in_gaps={c.stable_in_gaps} "
          f"residuals={c.n_residual_calls} jacobians={c.n_jacobian_calls}")
EOF
```

**[M3]** the cost down the benchmark lines, with and without the analytic Jacobian (§23, §24); about 6 minutes.

```bash
python3 - <<'EOF'
import statistics
import time

import numpy as np

import eos.njl.thermodynamics as th
from eos.njl import Parameters, point_from_mu

par = Parameters.named("rg_njl1")
vac = th.vacuum_solution(par)
mu_B = np.arange(1800.0, 1199.0, -20.0)          # 31 points, swept down
point_from_mu(par, "2SC", mu_B=1500.0, mu_C=-60.0, T=10.0, vac=vac)  # jit


def line(patterns, T, mu_C):
    """point_from_mu down the line, each pattern seeded as line_from_mu seeds
    it; per point (process-time seconds, MuResult)."""
    rows, x0 = [], {}
    for m in mu_B:
        t = time.process_time()
        r = point_from_mu(par, patterns, mu_B=m, mu_C=mu_C, T=T,
                          x0=x0 or None, vac=vac)
        rows.append((time.process_time() - t, r))
        x0 = {**x0, **r.warm}
    return rows


def report(label, patterns, T, mu_C):
    rows = line(patterns, T, mu_C)
    p = patterns[-1]
    warm = [(s, r.candidates[p]) for i, (s, r) in enumerate(rows)
            if i > 0 and r.candidates[p].converged]
    ok = sum(r.candidates[p].converged for _, r in rows)
    print(f"{label:28s} {p:4s} T={T:4.0f}  converged {ok:2d}/31  "
          f"median warm {statistics.median(s for s, _ in warm):.4f} s  "
          f"mean {statistics.mean(s for s, _ in rows):.4f} s  "
          f"residuals {statistics.median(c.n_residual_calls for _, c in warm):.0f}"
          f" + jacobians {statistics.median(c.n_jacobian_calls for _, c in warm):.0f}")
    return rows


analytic = th.internal_jacobian
for label, jacobian in (("analytic Jacobian", analytic),
                        ("differenced (Jacobian off)", None)):
    th.internal_jacobian = jacobian
    for pattern in ("2SC", "CFL"):
        for T in (0.0, 10.0, 50.0):
            report(label, (pattern,), T, -60.0)
th.internal_jacobian = analytic

t = time.process_time()
rows = line(("2SC", "2SC_ds", "CFL"), 10.0, -240.0)
print(f"(2SC, 2SC_ds, CFL) at mu_C = -240, T = 10: "
      f"{(time.process_time() - t) / len(mu_B):.2f} s/pt; ground states "
      f"{sorted(set(r.ground_state for _, r in rows))}; converged "
      + ", ".join(f"{p} {sum(r.candidates[p].converged for _, r in rows)}/31"
                  for p in ("2SC", "2SC_ds", "CFL")))
EOF
```

**[M4]** the ground state of `rg_njl1` over all eight patterns on a coarse grid (§12.3, §24); about 40 minutes.

```bash
python3 - <<'EOF'
import time

import numpy as np

from eos.njl import ALL_PATTERNS, Parameters, line_from_mu

par = Parameters.named("rg_njl1")
mu_B = np.arange(2600.0, 1199.0, -100.0)            # 15 points, swept down
held = {p: 0 for p in ALL_PATTERNS}
for T in (0.0, 10.0):
    for mu_C in (-300.0, -240.0, -180.0, -120.0, -60.0, 0.0, 60.0):
        t = time.perf_counter()
        results = line_from_mu(par, ALL_PATTERNS, mu_B=mu_B, mu_C=mu_C, T=T)
        per_point = (time.perf_counter() - t) / len(mu_B)
        winners = " ".join(f"{r.ground_state}{'*' if r.ties else ''}"
                           for r in results)
        line = dict.fromkeys(ALL_PATTERNS, 0)
        for r in results:
            for p, c in r.candidates.items():
                # exists as its own state: converged in its own layout, and
                # not a barrier root
                line[p] += (c.converged and c.pattern_realised == p
                            and c.stable_in_gaps is not False)
        for p in ALL_PATTERNS:
            held[p] += line[p]
        print(f"T={T:3.0f} mu_C={mu_C:5.0f} ({per_point:4.1f} s/pt): {winners}"
              f"  | in layout: 2SC_us {line['2SC_us']}, sSC {line['sSC']}")
print("in-layout, non-barrier solutions out of 210 points:", held)
EOF
```

**[M5]** a barrier root, and the stable root that replaces it (§20).

```bash
python3 - <<'EOF'
import eos.njl.thermodynamics as th
from eos.njl import Parameters

par = Parameters.named("rg_njl1")
args = (par, "uSC", 1800.0, -60.0, 0.0, 10.0)
for backend in ("fast", "reference"):
    sol = th.internal_solve(*args, backend=backend)
    print(f"{backend:9s} converged={sol.converged} P={sol.state.P:.3f} "
          f"stable_in_gaps={sol.stable_in_gaps} "
          f"lowest K eigenvalue={th.stable_in_gaps(par, sol.state, 'uSC')[1]:.4g}")
judge = th.stable_in_gaps
th.stable_in_gaps = lambda par, st, pattern: (None, float("nan"))
newton = th.internal_solve(*args, backend="fast")      # the root, unjudged
th.stable_in_gaps = judge
print(f"unjudged  converged={newton.converged} P={newton.state.P:.3f} "
      f"stable_in_gaps, lowest K eigenvalue={judge(par, newton.state, 'uSC')}")
EOF
```

**[M6]** the medium quadrature below threshold (§4.1).

```bash
python3 - <<'EOF'
import math

from eos.general.fermi_integrals import kinetic_thermo, panel_nodes
from eos.njl import Parameters, point_from_mu
from eos.njl.thermodynamics import medium_rule

par = Parameters.named("rg_njl1")
st = point_from_mu(par, "2SC", mu_B=1500.0, mu_C=-240.0,
                   T=10.0).candidates["2SC"]._state
M_s, T, k_max = st.M[2], st.T, par.Lambda_medium
for j in (6, 7, 8):                                     # s_r, s_g, s_b
    mu = st.mu_star[j]
    k_F = math.sqrt(mu ** 2 - M_s ** 2) if abs(mu) > M_s else 0.0
    single = kinetic_thermo(mu, M_s, T, k_max, quadrature=panel_nodes(
        [k_F] if k_F else [], T, k_max))
    shipped = kinetic_thermo(mu, M_s, T, k_max,
                             quadrature=medium_rule(par, mu, M_s, T))
    fine = kinetic_thermo(mu, M_s, T, k_max,
                          quadrature=medium_rule(par, mu, M_s, T, 128))
    print(f"s mode {j - 6}: mu* - M_s = {mu - M_s:+.2f} MeV  "
          f"n: single panel {single.n / fine.n - 1:+.2e}, "
          f"medium_rule {shipped.n / fine.n - 1:+.1e}  "
          f"P: single panel {single.P / fine.P - 1:+.2e}, "
          f"medium_rule {shipped.P / fine.P - 1:+.1e}")
EOF
```

**[M7]** the Hessian of $P$ at fixed potentials: Maxwell symmetry and $\chi$ against re-solved differences (§13.5).

```bash
python3 - <<'EOF'
import numpy as np

from eos.njl import Parameters, point_from_mu, vacuum_solution
from eos.njl.thermodynamics import internal_solve

par = Parameters.named("rg_njl1")
vac = vacuum_solution(par)
for pattern, mu_B, mu_C, T in (("2SC", 1800.0, -60.0, 10.0),
                               ("CFL", 1800.0, -60.0, 10.0),
                               ("2SC_ds", 1800.0, -240.0, 10.0),
                               ("2SC", 1800.0, -60.0, 0.0),
                               ("CFL", 1800.0, -60.0, 0.0)):
    c = point_from_mu(par, pattern, mu_B=mu_B, mu_C=mu_C, T=T, vac=vac,
                      derivatives=True).candidates[pattern]
    d = c.derivatives
    worst = 0.0
    for j in range(3):                    # chi against re-solved differences
        e = 0.05 * np.eye(3)[j]
        n = [internal_solve(par, pattern, mu_B + s * e[0], mu_C + s * e[1],
                            s * e[2], T, x0=c.x, vac=vac, backend="fast").state
             for s in (1.0, -1.0)]
        column = (np.array([n[0].n_B, n[0].n_C, n[0].n_S])
                  - np.array([n[1].n_B, n[1].n_C, n[1].n_S])) / 0.1
        worst = max(worst, np.max(np.abs(d.chi[:, j] - column))
                    / np.max(np.abs(d.chi)))
    print(f"{pattern:6s} ({mu_B:.0f}, {mu_C:.0f}, {T:.0f}) {c.pattern_realised}: "
          f"Maxwell asymmetry {d.maxwell_asymmetry:.1e}, chi vs re-solved "
          f"differences {worst:.1e}; chi by {d.method['chi']}")
EOF
```

**[M8]** the analytic Jacobian of the fixed-potential rows against central differences of the reference rows (§21.6); about 3 minutes.

```bash
python3 - <<'EOF'
import numpy as np

from eos.njl import Parameters, vacuum_solution
from eos.njl.backends.jacobian import internal_jacobian
from eos.njl.thermodynamics import (internal_rows, internal_solve,
                                    internal_unknowns, state_from, unpack)

par = Parameters.named("rg_njl1")
vac = vacuum_solution(par)


def parity(pattern, mu_B, mu_C, T):
    """Row-normalised max |J_analytic - J_central| of the fixed-potential
    rows, the central difference taken on the REFERENCE rows."""
    sol = internal_solve(par, pattern, mu_B, mu_C, 0.0, T, vac=vac,
                         backend="fast")
    names = internal_unknowns(par, pattern)
    held = {"mu_B": mu_B, "mu_C": mu_C, "mu_S": 0.0}

    def rows(x):
        st = state_from(par, unpack(x, names, held), T, vac, pattern)
        return np.array(internal_rows(st, names))

    J = internal_jacobian(par, sol.state, names)
    F = np.zeros_like(J)
    for i, xi in enumerate(sol.x):
        h = 1e-4 * max(abs(xi), 10.0)
        up, dn = sol.x.copy(), sol.x.copy()
        up[i] += h
        dn[i] -= h
        F[:, i] = (rows(up) - rows(dn)) / (2 * h)
    scale = np.abs(F).max(axis=1)
    alive = scale > 1e-6 * np.abs(F).max()
    return sol.converged, float((np.abs(J - F) / scale[:, None])[alive].max())


POINTS = {"unpaired": (1200.0, -60.0), "2SC": (1800.0, -60.0),
          "uSC": (1800.0, -60.0), "dSC": (1800.0, -60.0),
          "CFL": (1500.0, -60.0), "2SC_ds": (1800.0, -240.0),
          "2SC_us": (1800.0, 60.0), "sSC": (1800.0, -120.0)}
for T in (0.0, 0.2, 1.0, 10.0):
    print(f"T = {T:4.1f} MeV: " + ", ".join(
        f"{p} {parity(p, *POINTS[p], T)[1]:.1e}" for p in POINTS))
EOF
```

**[M9]** the fixed-density costs: backends, the analytic Jacobian, the pairing node count, a residual against a Jacobian (§13.1, §24); about a minute.

```bash
python3 - <<'EOF'
import time

import numpy as np

import eos.njl.solver as solver
from eos.njl import Parameters, SpeciesFlags, eos_table
from eos.njl.backends.jacobian import internal_jacobian
from eos.njl.thermodynamics import (internal_solve, internal_unknowns,
                                    state_from, state_values, vacuum_solution)

par = Parameters.named("rg_njl1")
flags = SpeciesFlags(csc=True)
vac = vacuum_solution(par)


def table(nB, T, backend, nodes=None):
    t = time.process_time()
    res = eos_table(par, "beta_eq_neutrinoless", flags,
                    axes={"nB": nB, "T": [T]}, backend=backend,
                    pair_nodes_per_panel=nodes)
    return time.process_time() - t, res.points[0]


def compare(label, base, other):
    same = [a.pattern_realised == b.pattern_realised for a, b in zip(base, other)]
    dP = max(abs(b.P / a.P - 1.0) for a, b in zip(base, other))
    ds = max((abs(b.s / a.s - 1.0) for a, b in zip(base, other) if a.s),
             default=0.0)
    print(f"  {label:34s} {len(other)}/{len(base)} points, same realised "
          f"state {all(same)}, max |dP/P| {dP:.1e}, max |ds/s| {ds:.1e}")


table(np.array([1.2]), 0.0, "fast")                                  # jit
nB = np.linspace(1.0, 1.4, 9)
for T in (0.0, 30.0):
    t_ref, ref = table(nB, T, "reference")
    t_fast, fast = table(nB, T, "fast")
    jacobian, solver.residual_jacobian = solver.residual_jacobian, None
    t_fd, fd = table(nB, T, "fast")
    solver.residual_jacobian = jacobian
    print(f"9-point table, n_B 1.0-1.4 fm^-3, T = {T:.0f}: reference "
          f"{t_ref:.1f} s, fast {t_fast:.1f} s ({t_ref / t_fast:.1f}x), fast "
          f"without the analytic Jacobian {t_fd:.1f} s")
    compare("fast vs reference", ref, fast)
    compare("fast, Jacobian off, vs reference", ref, fd)

nB = np.linspace(0.5, 1.5, 21)
for T in (0.0, 20.0, 30.0):
    t24, p24 = table(nB, T, "fast")
    print(f"21-point fast table, n_B 0.5-1.5 fm^-3, T = {T:.0f}: 24 nodes "
          f"{t24:.1f} s")
    for nodes in (12, 16):
        t_n, p_n = table(nB, T, "fast", nodes)
        compare(f"{nodes} nodes ({t24 / t_n:.2f}x faster) vs 24", p24, p_n)

for T in (0.0, 50.0):
    st = internal_solve(par, "CFL", 1500.0, -60.0, 0.0, T, vac=vac,
                        backend="fast").state
    names = internal_unknowns(par, "CFL")
    t = time.process_time()
    for _ in range(20):
        state_from(par, state_values(st), T, vac, "CFL", backend="fast")
    t_state = (time.process_time() - t) / 20
    t = time.process_time()
    for _ in range(20):
        internal_jacobian(par, st, names)
    t_jac = (time.process_time() - t) / 20
    print(f"CFL at (1500, -60, {T:.0f}) MeV: one fast residual "
          f"{1e3 * t_state:.1f} ms, one analytic Jacobian {1e3 * t_jac:.1f} ms")
EOF
```

**[M10]** the emulator example of §23.

```bash
python3 - <<'EOF'
from dataclasses import replace

import numpy as np

from eos.general.thermodynamics_leptons import electron_thermo, photon_thermo
from eos.njl import Parameters, line_from_mu, vacuum_solution

# 1. Free parameters: start from a published set, replace any field.
par = replace(Parameters.named("rkh"), eta_D=1.3,
              vector_form="gluon_exchange", G_V0_over_GS=0.6, M_g=600.0)
vac = vacuum_solution(par)            # memoized on the six vacuum fields

# 2. One line per (mu_C, T): every pattern on its own branch, entered cold at
#    the top mu_B and swept down.
patterns = ("unpaired", "2SC", "2SC_ds", "CFL")
mu_B = np.arange(1800.0, 1199.0, -50.0)                         # MeV
line = line_from_mu(par, patterns, mu_B=mu_B, mu_C=-120.0, T=10.0, vac=vac)


# 3. Classify a candidate the way an emulator's training set needs it.
def classify(c):
    if not c.converged:
        return "failed"
    if c.pattern != "unpaired" and c.pattern_realised == "unpaired":
        return "melted"                       # every gap went to zero
    if c.pattern_realised != c.pattern:
        return f"collapsed to {c.pattern_realised}"
    if c.stable_in_gaps is False:
        return "barrier root"
    if c.pattern == "CFL" and c.T == 0.0 and abs(c.n_C / c.n_B) < 1e-6 \
            and abs(c.n_S / c.n_B - 1.0) < 1e-6:
        return "CFL, locked"
    return "gapless" if c.gapless else "in layout"


for mu, r in zip(mu_B, line):
    # 4. The ground state is read from the winner, never from a request.
    w = r.winner
    # 5. P is the strong sector only: the caller adds what it needs, here
    #    electrons in beta equilibrium with free-streaming neutrinos
    #    (mu_e = -mu_C, not neutral: n_C != n_e in general) and photons.
    P_total = None
    if w is not None:
        P_total = (w.P + electron_thermo(-w.mu_C, w.T).P
                   + photon_thermo(w.T).P)
    print(f"mu_B = {mu:6.0f} MeV  ground state {r.ground_state!s:8s} "
          f"P = {w.P if w else float('nan'):8.3f}  P + e + gamma = "
          f"{P_total if w else float('nan'):8.3f} MeV/fm^3  |  "
          + ", ".join(f"{p}: {classify(c)}" for p, c in r.candidates.items()))
EOF
```

---

## 28. References

- P. Rehberg, S. P. Klevansky, J. Hüfner, *Phys. Rev. C* **53**, 410 (1996),
  arXiv:hep-ph/9506436 — the parameter set and the vacuum fit.
- M. Buballa, *Phys. Rept.* **407**, 205 (2005), arXiv:hep-ph/0402234 — the
  review.
- A. W. Steiner, S. Reddy, M. Prakash, *Phys. Rev. D* **66**, 094007 (2002),
  arXiv:hep-ph/0205201 — colour neutrality and the CFL $\mu_8$.
- S. B. Rüster, V. Werth, M. Buballa, I. A. Shovkovy, D. H. Rischke,
  *Phys. Rev. D* **72**, 034004 (2005), arXiv:hep-ph/0503184 — the neutral
  three-flavour pairing sector, and Appendix A, the spectrum this model
  diagonalises.
- M. Alford, M. Braby, M. Paris, S. Reddy, *Astrophys. J.* **629**, 969
  (2005), nucl-th/0411016 — the $\Delta^2\mu^2$ CFL term `eos.alphabag` uses.
- G. Pagliara, J. Schaffner-Bielich, *Phys. Rev. D* **77**, 063004 (2008),
  arXiv:0711.1119 — the closest published sharp-cutoff match, and the two bag
  constants of §16.3.
- M. G. Alford, A. Schmitt, K. Rajagopal, T. Schäfer, *Rev. Mod. Phys.* **80**,
  1455 (2008), arXiv:0709.4635 — the review of colour superconductivity.
- D. Logoteta, I. Bombaci, C. Providência, I. Vidaña, *Phys. Rev. D* **85**,
  023003 (2012), arXiv:1203.4159 — unpaired NJL and the chromodielectric model
  in quark-matter nucleation; the density-dependent $B_\mathrm{eff}$ of §17.5.
- G. Lugones, *Eur. Phys. J. A* **52**, 53 (2016),
  doi:10.1140/epja/i2016-16053-x — the nucleation review; finite-size physics
  this model does not carry.
- G. Baym, T. Hatsuda, T. Kojo, P. D. Powell, Y. Song, T. Takatsuka,
  *Rept. Prog. Phys.* **81**, 056902 (2018), arXiv:1707.04966 — QHC18, and the
  't Hooft–diquark cross-term $K'$ (set to zero there as here).
- H. Gholami, M. Hofmann, M. Buballa, *Phys. Rev. D* **111**, 014021 (2025),
  arXiv:2408.06704 — RG-consistent regularization; the model this
  implementation defaults to.
- H. Gholami, I. A. Rather, M. Hofmann, M. Buballa, J. Schaffner-Bielich,
  *Phys. Rev. D* **111**, 103034 (2025), arXiv:2411.04064 — the singlet vector
  channel added to the RG-consistent model, and parameter set 1 (`rg_njl1`).
- M. Ferreira, R. Câmara Pereira, C. Providência, arXiv:2105.06239 — singlet
  and octet vector couplings in three-flavour NJL hybrid stars; the octet
  lowers the strangeness onset (§9.1, §17.12).
- M. S. Ali, D. Biswas, C. A. Islam, arXiv:2410.00653 — lattice-curvature
  bounds on flavour-independent and flavour-dependent vector couplings.
- O. Ivanytskyi, *Phys. Rev. D* **111**, 034004 (2025), arXiv:2409.05859 — the
  nonlocal alternative, and the local-vector/local-diquark pathologies of §9.
- S. Kunkel, I. A. Rather, H. Gholami, M. Hofmann, J. Schaffner-Bielich,
  arXiv:2607.11537 — the `rg_njl1`/`kunkel` couplings, proto-neutron stars.
- M. Hofmann, H. Gholami, C. Pelicer, Y. Yang, the MUSES NJL module,
  Zenodo 10.5281/zenodo.18249033 — the authors' own code.
- S. Typel, M. Oertel, T. Klähn *et al.*, the CompOSE manual,
  *Eur. Phys. J. A* **58**, 221 (2022), arXiv:2203.03209 — the response
  functions.

- Y. Nambu, G. Jona-Lasinio, *Phys. Rev.* **122**, 345 (1961) (pre-arXiv) —
  the four-fermion model and dynamical chiral symmetry breaking.
- M. Kobayashi, T. Maskawa, *Prog. Theor. Phys.* **44**, 1422 (1970);
  G. 't Hooft, *Phys. Rev. D* **14**, 3432 (1976) (both pre-arXiv) — the
  determinant interaction and the $U_A(1)$ anomaly.
- T. Hatsuda, T. Kunihiro, *Phys. Rept.* **247**, 221 (1994),
  arXiv:hep-ph/9401310 — the NJL review; the HK parameter set.
- J. Braun, M. Leonhardt, J. M. Pawlowski, *SciPost Phys.* **6**, 056 (2019),
  arXiv:1806.04432 — renormalization-group consistency.
- Y. Song, G. Baym, T. Hatsuda, T. Kojo, *Phys. Rev. D* **100**, 034018
  (2019), arXiv:1905.01005 — the gluon-exchange vector coupling and the
  phenomenological $\eta_D$.
- F. Neumann, M. Buballa, M. Oertel, arXiv:hep-ph/0210078 — mixed phases of
  colour-superconducting quark matter; the sSC phase.
- M. Alford, K. Rajagopal, *JHEP* **0206**, 031 (2002), arXiv:hep-ph/0204001 —
  colour and electric neutrality, and the fate of 2SC.
- M. Buballa, arXiv:hep-ph/0410397 — Goldstone-boson (kaon, pion)
  condensation in the CFL phase of an NJL model.
- M. Alford, J. A. Bowers, K. Rajagopal, *Phys. Rev. D* **63**, 074016 (2001),
  arXiv:hep-ph/0008208 — crystalline colour superconductivity.
- R. Anglani *et al.*, *Rev. Mod. Phys.* **86**, 509 (2014), arXiv:1302.4264
  — the review of crystalline colour superconductors.

The bibliography keys of the entries before these ten are in `docs/eos.bib`;
of the ten, only Nambu–Jona-Lasinio, 't Hooft and Braun *et al.* are.
