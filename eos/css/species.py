"""Which degrees of freedom a CSS calculation has: none that can be switched.

CSS is a parametrization of the pressure, not a theory of particles: it has no
composition to populate, so every sector below is a STATEMENT about the model
(CLAUDE.md section 4's second category) and raises if set. The six shared
names are carried so a caller writes the same `species` argument here as
anywhere else and is told why a sector is empty rather than being ignored.
"""
from dataclasses import dataclass

_WHY_OFF = {
    "hyperons": "a hadronic sector; CSS parametrizes P(mu_B) and has no "
                "particles to populate",
    "deltas": "a hadronic sector; CSS has no particles to populate",
    "thermal_mesons": "a hadronic thermal sector; CSS has no particles and "
                      "no temperature but zero",
    "muons": "a lepton family; CSS is a parametrized neutral phase with no "
             "composition, so there is no charge for leptons to neutralize",
    "photons": "a thermal sector, identically zero at T = 0, which is the only "
               "temperature CSS has",
    "thermal_neutrinos": "a thermal sector, identically zero at T = 0, which "
                         "is the only temperature CSS has",
}


@dataclass(frozen=True)
class SpeciesFlags:
    """All False, and setting any of them raises with the reason above."""
    hyperons: bool = False
    deltas: bool = False
    muons: bool = False
    thermal_mesons: bool = False
    thermal_neutrinos: bool = False
    photons: bool = False

    def __post_init__(self):
        for flag, why in _WHY_OFF.items():
            if getattr(self, flag):
                raise NotImplementedError(f"SpeciesFlags: {flag} is {why}")
