"""The CSS invariants, end to end through the public API.

    python -m eos.css.verify.run_full_check

1. Euler: eps + P = mu_B n_B at every density.
2. The linear form: P = cs2 (eps - eps_star).
3. The sound speed: a finite-difference dP/deps equals cs2.
4. The surface: P(n0) = 0 and zero_pressure_point gives E/A = mu0 = eps/n_B.
5. The bag limit: cs2 = 1/3 gives eps_star = 4 B.
"""
import numpy as np

from eos.css import Parameters, eos_point, eos_table, zero_pressure_point

MODE = "beta_eq_neutrinoless"
SETS = (Parameters.default(), Parameters(mu0=1000.0, eps_star=450.0, cs2=1.0),
        Parameters(mu0=880.0, eps_star=200.0, cs2=1 / 3))


def run_all():
    worst = {}
    for par in SETS:
        grid = np.geomspace(par.n0, 8 * par.n0, 60)
        pts = eos_table(par, MODE, axes={"nB": grid}).points[0]
        P = np.array([p.P for p in pts]); e = np.array([p.eps for p in pts])
        n = np.array([p.n_B for p in pts]); mu = np.array([p.mu_B for p in pts])
        worst["euler"] = max(worst.get("euler", 0), np.max(np.abs(e + P - mu * n) / e))
        worst["linear"] = max(worst.get("linear", 0),
                              np.max(np.abs(P - par.cs2 * (e - par.eps_star))) / e.max())
        cs2 = np.diff(P) / np.diff(e)
        worst["cs2"] = max(worst.get("cs2", 0), np.max(np.abs(cs2 - par.cs2)))
        surf = eos_point(par, MODE, n_B=par.n0).point
        z = zero_pressure_point(par)
        worst["surface"] = max(worst.get("surface", 0), abs(surf.P) / par.eps_star,
                               abs(z.E_per_A - surf.eps / surf.n_B) / z.E_per_A,
                               abs(z.E_per_A - par.mu0) / par.mu0)
    bag = Parameters(eps_star=240.0, cs2=1 / 3)
    worst["bag"] = abs(bag.eps_star - 4 * bag.B) / bag.eps_star
    for name, value in worst.items():
        status = "PASS" if value < 1e-10 else "FAIL"
        print(f"{status}  {name:8s} worst relative error {value:.2e}")
    return all(v < 1e-10 for v in worst.values())


if __name__ == "__main__":
    raise SystemExit(0 if run_all() else 1)
