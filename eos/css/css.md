# CSS — a constant-speed-of-sound phase

`eos/css` is the agnostic, three-parameter equation of state of cold dense
matter whose squared sound speed is the same number at every density. It is
used for deconfined quark matter in both of the roles a quark phase can play:
absolutely stable strange matter making bare quark stars (the two-families
scenario), and a phase reached inside a hadronic star through a first-order
transition (hybrid stars).

## The pressure

With mu the baryon chemical potential and three parameters

    mu0       mu_B at P = 0                         [MeV]
    eps_star  the energy density at P = 0           [MeV/fm^3]
    cs2       c_s^2 = dP/deps, constant, 0 < cs2 <= 1

the grand potential density is Omega = -P with

    P(mu)   = B [ (mu/mu0)^(1 + 1/cs2) - 1 ],        B = eps_star cs2/(1 + cs2)

and everything else follows from it at T = 0:

    n_B(mu) = dP/dmu  = n0 (mu/mu0)^(1/cs2),         n0 = eps_star/mu0
    eps(mu) = mu n_B - P = (B/cs2) (mu/mu0)^(1+1/cs2) + B
    s       = 0,      f = eps - T s = eps
    c_s^2   = dP/deps = n_B / (mu dn_B/dmu) = cs2

Eliminating mu gives the familiar linear form, valid at every density above
the surface,

    P = cs2 (eps - eps_star).

At mu = mu0: P = 0, n_B = n0, eps = eps_star. For cs2 = 1/3 this is the MIT
bag, eps_star = 4B; for general cs2 it is Zdunik's linear fit to bag models
with massive strange quarks and alpha_s corrections, and Alford, Han and
Prakash's parametrization of quark matter in hybrid stars.

## The density inverse

    mu(n_B) = mu0 (n_B/n0)^cs2,

a closed form. Below n0 the pressure is negative (matter under tension), down
to P -> -B as n_B -> 0; such states are returned, and a stellar table keeps
only P > 0.

## Thermodynamic consistency

n_B is the mu-derivative of P and eps its Legendre transform, so the Euler
relation eps + P = mu_B n_B holds identically. `verify/run_full_check.py`
checks it, the linear P(eps), the constant c_s^2 and the surface.

## Composition, modes and species

CSS has no particles. Its one mode is `beta_eq_neutrinoless`, read as what the
parametrization describes: cold, neutral, beta-equilibrated matter. Every other
mode of CLAUDE.md section 3 holds a fraction, and there is nothing to hold, so
each raises naming itself. All six species flags raise if set. The point record
carries no fractions, and `zero_pressure_point` reports Y_S = nan: the model
cannot say whether its matter is strange.

## Bodmer-Witten

At P = 0 the Euler relation gives E/A = eps/n_B = mu_B, so

    E/A|_{P=0} = mu0

exactly, and `zero_pressure_point` returns it in closed form. mu0 < 930.4 MeV
is absolutely stable matter, a self-bound star; mu0 >= 930.4 MeV is a phase
that exists only under pressure. The two-flavour half of the window cannot be
asked of CSS, which has no flavours; it is the price of agnosticism.

## Scale invariance

P(eps) has one scale, eps_star. Every stellar quantity of a bare CSS star then
scales with it: masses and radii as eps_star^(-1/2), frequencies as
eps_star^(1/2), at fixed cs2 and fixed eps_c/eps_star. A table of rotating
models computed at one eps_star therefore serves them all.

## References

- J. L. Zdunik, Astron. Astrophys. 359, 311 (2000).
- M. G. Alford, S. Han and M. Prakash, Phys. Rev. D 88, 083013 (2013).
- E. Witten, Phys. Rev. D 30, 272 (1984); A. R. Bodmer, Phys. Rev. D 4, 1601
  (1971).
