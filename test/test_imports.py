"""Import every module in the `eos` package.

Why this exists: `eos/sfho/compare_with_compose.py` sat un-importable for a long
time because it did `from eos.general.plotting_info import ... COLORS ...` and
`from eos.sfho.eos import SFHoEOS` -- two names that have never existed. Nothing
imported that module, so nothing noticed. A dangling name in a module no test
touches is invisible until someone opens it.

This sweep makes every module's import line a tested surface. It only imports;
it asserts nothing about behaviour.
"""
import importlib
import pkgutil

import matplotlib
matplotlib.use("Agg")          # no display in CI; some modules import pyplot

import pytest

import eos

# Modules that legitimately cannot be imported in a bare environment (optional
# heavy dependencies, __main__-only scripts). Keep this list SHORT and justified
# -- an entry here is a module the sweep no longer protects.
SKIP = {
    # (none at present)
}


def _all_modules():
    for mod in pkgutil.walk_packages(eos.__path__, prefix="eos."):
        if mod.name not in SKIP:
            yield mod.name


@pytest.mark.parametrize("name", sorted(_all_modules()))
def test_module_imports(name):
    importlib.import_module(name)


def test_eos_never_imports_nucleation():
    """`nucleation` depends on `eos`; the reverse would be a dependency cycle.
    """
    import sys

    blocked = "nucleation"

    class _Block:
        def find_spec(self, name, path=None, target=None):
            if name == blocked or name.startswith(blocked + "."):
                raise ImportError(f"{name} is blocked: eos must not import it")
            return None

    guard = _Block()
    sys.meta_path.insert(0, guard)
    # Drop anything already imported so the guard actually gets consulted.
    cached = {k: sys.modules.pop(k) for k in list(sys.modules)
              if k == blocked or k.startswith(blocked + ".")}
    try:
        for name in _all_modules():
            importlib.import_module(name)
    finally:
        sys.meta_path.remove(guard)
        sys.modules.update(cached)


#: The model subpackages of CLAUDE.md section 1. A model imports `eos.general`
#: and nothing else in the repository: no model imports another model, and none
#: imports a composite engine or `astro/`. `eos.zlvmit` is the first-generation
#: legacy hybrid and is exempt (it predates the rule and is kept for its
#: published results).
MODEL_PACKAGES = eos.MODELS

#: What a model may import from `eos`: itself and the shared infrastructure.
_ALLOWED_PREFIXES = ("eos.general",)

#: Files exempt from the rule, and why. A `verify/` suite is exempt from the
#: model-to-model half of it: it checks END-TO-END invariants -- a mixed window
#: through `eos.mixed`, one model's quark sector against another's -- and doing
#: that requires reaching sideways by construction. It is also not on the path
#: a sampler imports, which is what the layering rule protects.
#:
#: It is NOT exempt from `eos.astro`: CLAUDE.md section 1 says a model does not
#: import astro anywhere, verify/ included, and a model's M-R check belongs in
#: `test/<model>/`. `test_no_model_imports_astro` below enforces that with no
#: verify/ carve-out.
#:
#: No file is exempt beyond that. `dd2/notebook_api.py` was the last entry and
#: it is gone: CLAUDE.md section 11 says no *notebook_api* module exists, and a
#: notebook carries its own plotting code.
_EXEMPT_FILES = {}


def _imported_eos_modules(source):
    """The `eos.*` modules a source file imports, however it spells it."""
    import ast

    found = set()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names
                         if alias.name.startswith("eos"))
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("eos") and node.level == 0:
                found.add(node.module)
    return found


@pytest.mark.parametrize("model", MODEL_PACKAGES)
def test_a_model_imports_only_general(model):
    """The dependency direction of CLAUDE.md section 1, as a test.

    An import from one model into another is not a style question: it makes
    the two impossible to vary independently in a sampler, and it is how a
    shared piece of physics ends up existing twice. The pairing sector of
    `eos.njl` and `eos.ccdm` is the live example -- it lives in
    `eos.general.pairing` for exactly this reason.
    """
    import pathlib

    root = pathlib.Path(eos.__file__).resolve().parent / model
    offenders = {}
    for path in root.rglob("*.py"):
        relative = path.relative_to(root.parent).as_posix()
        if path.parts[-2] == "verify" or relative in _EXEMPT_FILES:
            continue
        imported = _imported_eos_modules(path.read_text())
        bad = sorted(name for name in imported
                     if not name.startswith(f"eos.{model}")
                     and not name.startswith(_ALLOWED_PREFIXES)
                     and name != "eos")
        if bad:
            offenders[str(path.relative_to(root))] = bad
    assert not offenders, (
        f"eos.{model} imports outside eos.general: {offenders}")


@pytest.mark.parametrize("model", MODEL_PACKAGES)
def test_no_model_imports_astro(model):
    """CLAUDE.md section 1: no model imports `astro/`, verify/ included.

    A model's side of the contract is producing an `EOSTable_for_TOV`, which
    lives in `eos.general.state` so that both layers may import it. Running a
    stellar sequence over one is astro's side, so a model's M-R check is a
    test in `test/<model>/`, not a `verify/` entry. `eos.mixed` is the one
    named exception and is not a model, so it is not checked here.
    """
    import pathlib

    root = pathlib.Path(eos.__file__).resolve().parent / model
    offenders = {}
    for path in root.rglob("*.py"):
        relative = path.relative_to(root.parent).as_posix()
        if relative in _EXEMPT_FILES:
            continue
        bad = sorted(name for name in _imported_eos_modules(path.read_text())
                     if name.startswith("eos.astro"))
        if bad:
            offenders[str(path.relative_to(root))] = bad
    assert not offenders, (
        f"eos.{model} imports eos.astro: {offenders}. A model's M-R check "
        f"belongs in test/{model}/.")


#: The `astro/` subpackages of CLAUDE.md section 1. `astro/` consumes tables and
#: arrays produced by models and engines and never imports model internals; the
#: contracts it consumes -- `EOSTable_for_TOV` and `EOSTable_for_gmode` -- live
#: in `eos.general`, the layer both sides may import.
ASTRO_PACKAGES = ("tov", "gmode")

#: What `astro/` may import from `eos`: itself and the shared infrastructure.
_ASTRO_ALLOWED_PREFIXES = ("eos.general", "eos.astro")


@pytest.mark.parametrize("package", ASTRO_PACKAGES)
def test_astro_imports_no_model(package):
    """CLAUDE.md section 1, the astro half: `import eos.astro.<x>` pulls in no
    model.

    `eos.astro.gmode` used to do `from eos.dd2.solver import solve_composition`
    at module level, which made the whole mode solver DD2-only by accident and
    put a model on the import path of every g-mode calculation. Both sound
    speeds now arrive as the columns of an
    `eos.general.sound_speeds.EOSTable_for_gmode`, which is a model's side of
    the contract exactly as `EOSTable_for_TOV` is for structure.

    A `verify/` suite is exempt, and only in this direction. An astro suite
    importing a model creates no cycle -- `astro/` already sits above the
    models -- and section 1's justification for the carve-out ("a suite is not
    on the path an inference sampler imports") is about suites, not about which
    layer they sit in. The reverse, a model importing `astro/`, has no
    carve-out at all and `test_no_model_imports_astro` above enforces that.
    """
    import pathlib

    root = pathlib.Path(eos.__file__).resolve().parent / "astro" / package
    offenders = {}
    for path in root.rglob("*.py"):
        if path.parts[-2] == "verify":
            continue
        bad = sorted(name for name in _imported_eos_modules(path.read_text())
                     if not name.startswith(_ASTRO_ALLOWED_PREFIXES)
                     and name != "eos")
        if bad:
            offenders[str(path.relative_to(root))] = bad
    assert not offenders, (
        f"eos.astro.{package} imports a model or an engine: {offenders}. "
        f"A model's side of the contract is producing a table in "
        f"eos.general; astro consumes it.")


@pytest.mark.parametrize("package", ASTRO_PACKAGES)
def test_importing_astro_loads_no_model_package(package):
    """The same rule at runtime, not only in the source text.

    The AST check above cannot see a function-local import, and a function-local
    `from eos.dd2.solver import ...` is the same breach one indent deeper. This
    imports the package in a fresh interpreter and asks which model packages
    came with it.
    """
    import subprocess
    import sys

    models = MODEL_PACKAGES + ("mixed", "zlvmit")
    code = (
        f"import importlib, sys\n"
        f"importlib.import_module('eos.astro.{package}')\n"
        f"print(' '.join(sorted(m for m in sys.modules if m.startswith('eos.') "
        f"and m.split('.')[1] in {models!r})))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, check=True).stdout.strip()
    assert not out, f"import eos.astro.{package} pulled in: {out}"


def test_njl_and_the_pairing_home_do_not_import_each_other():
    """The shared pairing sector goes UP into `eos.general`, never sideways.

    `eos.general.pairing` is the single home for the gap matrix, the BdG
    problem and the Hellmann-Feynman kernels, written for two consumers:
    `eos.njl` and (when it lands) `eos.ccdm`. It must know about neither, and
    they must not know about each other -- anything they come to share goes
    into `eos.general.pairing`, not across.
    """
    import pathlib

    pairing = pathlib.Path(eos.__file__).resolve().parent / "general/pairing.py"
    imported = _imported_eos_modules(pairing.read_text())
    assert all(name.startswith("eos.general") for name in imported), (
        f"eos.general.pairing imports a model: {sorted(imported)}")


def test_the_top_level_reaches_every_subpackage_lazily():
    """`import eos` then `eos.<anything>` — the surface CLAUDE.md section 5 and
    the README promise.

    The subpackages are imported on first attribute access (PEP 562), so a
    typo in the lazy hook is invisible to the module sweep above: every module
    still imports, and only `eos.dd2` after a bare `import eos` breaks. Two
    things are asserted -- that each name resolves to the module of that name,
    and that a name that is not a subpackage raises AttributeError rather than
    being silently importable.
    """
    for name in eos.MODELS + eos.ENGINES + ("general", "astro"):
        module = getattr(eos, name)
        assert module.__name__ == f"eos.{name}"
    assert eos.astro.tov.__name__ == "eos.astro.tov"
    with pytest.raises(AttributeError):
        eos.not_a_subpackage


def test_the_top_level_carries_the_mode_and_species_vocabulary():
    """CLAUDE.md sections 3 and 4, importable from the top level.

    The five mode names are what `eos_point`/`eos_table` take as `mode`, and
    the six flag names are the fields of every model's `SpeciesFlags` -- so
    both lists are checked against the code that consumes them rather than
    kept as prose.

    The species half iterates `eos.MODELS` MINUS a named exemption set, not a
    hand-written list of the models that happen to pass. The first version of
    this test listed seven, which silently left two models unchecked and would have left any model added later unchecked
    by default -- a drift check whose own shape permitted the drift. The
    exemption set is the finding, so it has to be the thing that is written
    down, and a model joining the repository is covered until someone argues
    it should not be.

    **The exemption set is now empty**: every model carries all six names.
    `dd2` was the last entry and lost it when its `include_pseudoscalars` /
    `include_thermal_vectors` pair became `thermal_mesons` (section 4's pi, K)
    plus the secondary `thermal_vectors`, and `thermal_neutrinos` was added as
    a flag that RAISES -- section 4 permits that for an unwired sector, and
    what it does not permit is the name being absent, because then the caller
    gets a `TypeError` reading as their own bug. Carrying the name is what
    this half checks; whether the sector is wired is not.
    """
    import dataclasses
    import importlib

    from eos.general.modes import ModeSpec

    for mode in eos.MODES:
        if mode == "cfl":
            continue                      # not a ModeSpec: see CLAUDE.md 3
        assert any(getattr(spec, "name", None) == mode for spec in (
            eos.beta_eq_neutrinoless(),
            eos.beta_eq_neutrino_trapped(0.4),
            eos.fixed_YC(0.3),
            eos.fixed_YC_YS(0.5, 0.0),
        )), f"{mode} is in eos.MODES but no factory builds it"
    assert isinstance(eos.beta_eq_neutrinoless(), ModeSpec)

    #: model -> why it does not carry all six section 4 names. Empty is the
    #: goal; every entry names the ticket that removes it.
    exempt = {}
    for model in eos.MODELS:
        flags = importlib.import_module(f"eos.{model}").SpeciesFlags
        fields = {f.name for f in dataclasses.fields(flags)}
        missing = set(eos.SPECIES_FLAGS) - fields
        if model in exempt:
            assert missing, (
                f"eos.{model} now carries all six section 4 flag names, so "
                f"its exemption is stale and should be deleted along with the "
                f"README and eos/__init__.py paragraphs describing the gap: "
                f"{exempt[model]}")
            continue
        assert not missing, f"eos.{model}.SpeciesFlags is missing {missing}"


def test_every_species_flag_defaults_off_or_raises():
    """CLAUDE.md section 4: a sector that is off is off because its flag says so.

    The companion to the six-name check above. That one asks whether a model
    carries section 4's vocabulary; this one asks what the vocabulary MEANS
    when the caller does not spell it out, and the two are separate defects.
    Carrying all six names still let `SpeciesFlags(hyperons=True)` give a
    photon gas in `dd2` and none in `abpr`, because the remaining five came
    from ten different default rows.

    That divergence was load-bearing rather than cosmetic: 66 bare
    `SpeciesFlags()` calls, 13 entry points in `njl`, `did` and `ccdm` that
    construct one when `species=None`, and 148 calls passing only `hyperons=`
    and inheriting the rest. So the default was reaching numbers, and it was
    reaching them differently per model.

    All six now default to False everywhere: off unless asked for, which is
    the only rule that cannot silently ADD physics to a call that did not
    request it. `SpeciesFlags()` therefore means one thing in every model.

    A MODEL'S OWN FLAGS FOLLOW THE SAME RULE, and this check covers every
    field rather than only the six. A flag with two legal values is a DEFAULT
    and must be False, whatever its name; a flag with only one legal value
    RAISES on the other and is a STATEMENT about the model. There is no third
    category -- a flag that defaults True and quietly accepts False is the
    same implicit switch-on under a model-specific name, which is how
    `alphabag.gluons` survived the six-name pass.

    There is no exemption list: a model that fixes every flag and raises on
    any move is simply the second category.
    """
    import dataclasses
    import importlib

    def refuses_the_other_value(flags, name, default):
        """True if `name` has only one legal value, i.e. the flag is a
        statement about the model rather than a default a caller inherits."""
        try:
            flags(**{name: not default})
        except NotImplementedError:
            return True
        return False

    for model in eos.MODELS:
        flags = importlib.import_module(f"eos.{model}").SpeciesFlags
        defaults = {f.name: f.default for f in dataclasses.fields(flags)}
        on = sorted(name for name, value in defaults.items()
                    if value is not False
                    and not refuses_the_other_value(flags, name, value))
        assert not on, (
            f"eos.{model}.SpeciesFlags defaults {on} to True while still "
            f"accepting False. CLAUDE.md section 4: a flag with two legal "
            f"values is a DEFAULT and must be False -- a default of True "
            f"switches that sector on for every caller who did not name it. "
            f"A flag that is genuinely fixed by the model must RAISE on the "
            f"other value instead.")


def test_phi_sector_is_off_exactly_when_its_coupling_is_zero():
    """CLAUDE.md section 4: a sector the model already carries a coupling for
    gets no flag -- it is controlled by that coupling. The hidden-strange
    vector phi is the worked case, and this is the drift check that stops the
    retired `phi_field` boolean returning under another name: no model may
    carry a flag for the sector, and zeroing the coupling must remove the
    field through the public `eos_point`."""
    import dataclasses
    from dataclasses import replace

    import eos.dd2 as dd2
    import eos.sfho as sfho

    for model in ("dd2", "sfho", "did"):
        import importlib
        names = [f.name for f in dataclasses.fields(
            importlib.import_module(f"eos.{model}").SpeciesFlags)]
        assert "phi_field" not in names, (
            f"eos.{model}.SpeciesFlags carries a phi_field flag. The phi "
            f"sector is carried by its coupling (dd2's y_phi factors, sfho's "
            f"g_phi_N and SU(6) column, did's derived g_phi); a second "
            f"boolean is the duplicate CLAUDE.md section 4 forbids.")

    # dd2: the x_phi = g_phiY/g_omegaN column of the hyperon rows.
    par_y = dd2.Parameters.named("DD2Y")
    par_off = replace(par_y, y_phi_Lambda=0.0, y_phi_Sigma=0.0, y_phi_Xi=0.0)
    assert par_y.has_phi_coupling and not par_off.has_phi_coupling
    flags = dd2.SpeciesFlags(hyperons=True)
    on = dd2.eos_point(par_y, "beta_eq_neutrinoless", flags, n_B=0.8, T=0.0)
    off = dd2.eos_point(par_off, "beta_eq_neutrinoless", flags, n_B=0.8, T=0.0)
    assert on.ok and off.ok
    assert on.point.matter.fields["phi0"] != 0.0
    assert off.point.matter.fields["phi0"] == 0.0
    assert on.point.P > off.point.P          # the phi repulsion stiffens

    # dd2's named route to a phi-free hyperonic set is the coupling itself:
    # x_phiY = y_phi * SU(6), so y_phi = 0 in every multiplet IS "no phi".
    base_nophi = replace(dd2.Parameters.default(),
                         y_phi_Lambda=0.0, y_phi_Sigma=0.0, y_phi_Xi=0.0)
    assert not dd2.from_hyperon_potentials(base=base_nophi).has_phi_coupling
    assert dd2.from_hyperon_potentials().has_phi_coupling

    # sfho: g_phi_N plus the SU(6) phi column of the hyperon couplings.
    par_phi = sfho.Parameters.named("SFHo_2fam_phi")
    par_nophi = sfho.Parameters.named("SFHo_2fam")
    fl = sfho.SpeciesFlags(hyperons=True, deltas=True)
    p_on = sfho.eos_point(par_phi, "beta_eq_neutrinoless", fl, n_B=0.8, T=0.0)
    p_off = sfho.eos_point(par_nophi, "beta_eq_neutrinoless", fl, n_B=0.8, T=0.0)
    assert p_on.ok and p_off.ok
    assert p_on.point.matter.fields["phi"] != 0.0
    assert p_off.point.matter.fields["phi"] == 0.0


def test_every_model_exposes_only_section_3_modes():
    """CLAUDE.md section 3's list IS the set of names `eos_point` accepts.

    The companion to the mode half of
    `test_the_top_level_carries_the_mode_and_species_vocabulary`, and the
    direction that one does not check. It asks whether every name in
    `eos.MODES` is buildable; it cannot see a model exposing a name that is
    NOT in `eos.MODES`, which is how `dd2` came to offer a sixth mode,
    `fixed_YS`, that section 3 never declared -- reachable through
    `eos_point`, absent from the other ten `MODE_FRACTIONS` dicts in the
    package, and announced only in a `general/modes.py` docstring.

    That name is now an internal `ModeSpec` label (see `ModeSpec.name`) and
    not a mode. Holding Y_S with the charge equilibrated is a fixed FRACTION
    only where strange species are populated to carry it; at Y_S = 0 it is a
    sector switched off through a fraction that happens to vanish, which
    section 4 forbids -- `mu_S` becomes a null Jacobian column, read out of a
    solve that does not determine it. Two-flavour quark matter is
    `beta_eq_neutrinoless` with the strange sector's flag False.

    Two halves, because they are two defects:

    1. **No model exposes a name outside section 3.** A model's public
       registry is a SUBSET of `eos.MODES`, not an equal set: `cfl` lives
       only on `alphabag` and `abpr`, and `abpr` has nothing else.
    2. **A section 3 name a model lacks raises saying which.** Section 3's
       own sentence, and the half that keeps the subset honest -- without it
       a model could satisfy (1) by exposing nothing at all. The message must
       name the mode, so a caller reads which name was refused rather than
       being handed a bare `KeyError`.
    """
    import importlib

    import pytest

    for model in eos.MODELS:
        package = importlib.import_module(f"eos.{model}")
        registry = None
        for submodule in ("api", "table", "solver"):
            try:
                module = importlib.import_module(f"eos.{model}.{submodule}")
            except ImportError:
                continue
            for name in ("MODE_FRACTIONS", "MODES"):
                table = getattr(module, name, None)
                if isinstance(table, dict):
                    registry = set(table)
                    break
            if registry is not None:
                break
        assert registry, f"eos.{model} publishes no mode registry"

        undeclared = registry - set(eos.MODES)
        assert not undeclared, (
            f"eos.{model} exposes {sorted(undeclared)}, which CLAUDE.md "
            f"section 3 does not declare. Section 3 opens 'Every model "
            f"exposes the same modes'; a name only one model answers to is "
            f"either a sixth mode the specification owes a row, or an "
            f"internal solver arm that should not be reachable by name.")

        par = package.Parameters.default()
        species = package.SpeciesFlags()
        for mode in sorted(set(eos.MODES) - registry):
            with pytest.raises((ValueError, NotImplementedError)) as raised:
                package.eos_point(par, mode, species, n_B=0.3, T=0.0)
            assert mode in str(raised.value), (
                f"eos.{model} refuses {mode!r} without naming it. Section 3: "
                f"a mode a model cannot support raises 'with a message saying "
                f"which'.")


# =============================================================================
# THE DRIFT CHECKS OF CLAUDE.md SECTIONS 3 AND 5
# =============================================================================

def _fixed_yc_models():
    """The models whose public registry offers `fixed_YC`.

    `abpr` is `cfl` and nothing else (section 3), so it has no fixed-fraction
    mode and no `leptons` flag to default.
    """
    import importlib

    out = []
    for model in eos.MODELS:
        package = importlib.import_module(f"eos.{model}")
        for submodule in ("api", "table", "solver"):
            try:
                module = importlib.import_module(f"eos.{model}.{submodule}")
            except ImportError:
                continue
            for name in ("MODE_FRACTIONS", "MODES"):
                table = getattr(module, name, None)
                if isinstance(table, dict) and "fixed_YC" in table:
                    out.append(model)
                    break
            else:
                continue
            break
    return out


def test_leptons_defaults_to_off_in_every_model_that_takes_it():
    """CLAUDE.md section 3's orthogonal flag, asked without being named.

    Section 3 makes `leptons` an orthogonal flag of `fixed_YC` and
    `fixed_YC_YS` but never states its default, and the models that have
    one used to disagree: False in dd2, sfho, did and alphabag, True in njl,
    ccdm, zl and vmit, and True again in `eos/mixed/solver.py`. So the
    same call, written the same way, added a neutralizing electron gas in some
    models and left the phase charged in the others.

    False is the only direction that cannot silently ADD physics to a call
    that did not ask for it -- ticket 65's rule for the species flags, and the
    same argument: `leptons=True` populates electrons (and muons, where the
    flags enable them), which move P, eps and s. A caller who wants them says
    so, exactly as they say `photons=True`.

    This is a BEHAVIOURAL check, not a signature one, and deliberately: the
    default a call inherits is not always in a signature. Several models carry
    `leptons=None` on the entry point and resolve it through
    `eos.general.modes.resolve_leptons(mode, leptons, default=...)`, where the
    number that matters is the `default=` argument, invisible to `inspect`.
    Comparing the unnamed call against the two named ones sees through both
    spellings at once.

    Y_C = 0.3 rather than 0: at zero non-leptonic charge there is nothing to
    neutralize, `leptons=True` adds an empty electron gas, and the check would
    pass vacuously in every model at once.
    """
    import importlib

    Y_C = 0.3
    for model in _fixed_yc_models():
        package = importlib.import_module(f"eos.{model}")
        par = package.Parameters.default()
        species = package.SpeciesFlags()
        # One density every model with a `fixed_YC` reaches. Higher than the
        # band check's, because `ccdm` has no deconfined root at fixed density
        # below its own onset, and `fixed_YC` pushes it up.
        common = dict(n_B=1.5, T=10.0, Y_C=Y_C)

        bare = package.eos_point(par, "fixed_YC", species, **common)
        off = package.eos_point(par, "fixed_YC", species, leptons=False,
                                **common)
        on = package.eos_point(par, "fixed_YC", species, leptons=True,
                               **common)
        assert bare.ok and off.ok and on.ok, (
            f"eos.{model}: fixed_YC did not converge at n_B=1.5, Y_C={Y_C} "
            f"({bare.message} / {off.message} / {on.message})")

        P_bare, P_off, P_on = (float(r.point.P) for r in (bare, off, on))
        assert P_bare == P_off, (
            f"eos.{model}.eos_point defaults leptons to ON: fixed_YC without "
            f"the flag gives P = {P_bare}, with leptons=False it gives "
            f"{P_off}. CLAUDE.md section 3 leaves the default unstated and "
            f"ticket 91 fixes it at False -- off unless asked for, the rule "
            f"the species flags already follow.")
        assert P_bare != P_on, (
            f"eos.{model}: leptons=True changes nothing at Y_C={Y_C}, so this "
            f"check cannot see the default. Either the flag is not wired or "
            f"the model populates no leptons at this point.")


def test_no_solver_takes_both_a_flags_object_and_a_parallel_sector_kwarg():
    """CLAUDE.md section 4: a sector is controlled by ONE switch, its flag.

    A function that accepts a `SpeciesFlags` AND a separate `include_photons=`
    (or `two_flavour=`, or any other name the flags object already carries) is
    two switches for one sector, and the two disagree by default: the flags
    object defaults every sector False since ticket 65, while the parallel
    kwargs defaulted True. `dd2` carried exactly that and ignored the flag
    (ticket 89); `zl`, `vmit` and `alphabag` carried the kwarg with no flags
    object at all and so could not honour one (tickets 94, 95, 96). Without
    this check nothing stops it coming back one signature at a time.

    The rule fires only where a flags object is actually present. A helper
    that takes `include_photons=` and no flags -- `eos.dd2.solver.solve_beta_eq`,
    the nucleon-only seed solve -- is not a second switch for anything; it is
    the only switch, on a function the uniform API does not expose.

    Layout helpers are exempt by the same test rather than by name: they carry
    no flags object either. `eos.vmit.solver.default_guess(..., leptons=True)`
    says whether the unknown vector has a mu_e slot, which is a statement
    about the residual's shape, not about a sector.
    """
    import dataclasses
    import importlib
    import inspect

    FLAG_NAMES = {"flags", "species"}

    for model in eos.MODELS:
        package = importlib.import_module(f"eos.{model}")
        sectors = {f.name for f in dataclasses.fields(package.SpeciesFlags)}
        for submodule in ("solver", "table", "api", "responses"):
            try:
                module = importlib.import_module(f"eos.{model}.{submodule}")
            except ImportError:
                continue
            for name, function in vars(module).items():
                if not inspect.isfunction(function):
                    continue
                if function.__module__ != module.__name__:
                    continue          # re-exported from elsewhere
                parameters = set(inspect.signature(function).parameters)
                if not (parameters & FLAG_NAMES):
                    continue
                parallel = sorted(
                    p for p in parameters
                    if p.startswith("include_")
                    or (p in sectors and p not in FLAG_NAMES))
                assert not parallel, (
                    f"eos.{model}.{submodule}.{name} takes a flags object AND "
                    f"{parallel}, which is a second switch for a sector "
                    f"`SpeciesFlags` already carries. CLAUDE.md section 4: a "
                    f"sector that is off is off because its flag says so. Two "
                    f"switches means the answer depends on which one the "
                    f"caller happened to know about, and they default "
                    f"differently.")


#: What each family of result fields must look like in an fm-based result, and
#: what it would look like if a natural-unit number leaked across the section 5
#: boundary. `hc^3 = 7.68e6 MeV^3 fm^3`, so a slip is SIX ORDERS OF MAGNITUDE
#: and the bands need five decades of margin rather than a tolerance. They are
#: bands, not values: this check must never become a second baseline.
#:
#:      P, eps, f   MeV/fm^3       natural units are ~1e6 x LARGER
#:      n_i, s      fm^-3          natural units are ~1e6 x LARGER
#:      eps         > 0 always     a slip the other way makes it ~1e-7
ENERGY_FIELDS = ("P", "eps", "f")
POSITIVE_ENERGY_FIELDS = ("eps",)
DENSITY_FIELDS = ("n_B", "n_C", "n_S", "s")
ENERGY_MAX = 1.0e5          # MeV/fm^3; a real one is O(1e2 - 1e4)
ENERGY_MIN = 1.0            # MeV/fm^3; eps at n_B = 0.3 is O(300)
DENSITY_MAX = 1.0e3         # fm^-3;   a real one is O(0.1 - 10)


#: No model is exempt. `njl` and `ccdm` carried their natural-units matter
#: record on the PUBLIC result until it became a `_`-prefixed internal and what
#: callers need was lifted onto the outer point in fm.
@pytest.mark.parametrize("model", eos.MODELS)
def test_every_result_field_is_in_its_fm_based_band(model):
    """CLAUDE.md section 5: every public boundary is fm-based.

    "Natural units stay inside the physics modules and never leak across a
    module boundary" is a sentence no test could see until this one: a
    natural-unit pressure is still a float on the same field, and every
    consistency identity the `verify/` suites check is homogeneous in the unit
    system, so `eps + P = T s + sum mu n` holds just as well in MeV^4. `njl`
    and `ccdm` returned natural-unit numbers on their public results precisely
    because nothing was looking.

    Written against MAGNITUDE BANDS rather than values, and that is the whole
    design: `hc^3 = 7.68e6`, so the defect this catches is six orders of
    magnitude. A band with five decades of margin needs no tolerance, cannot
    drift, and can never become a second `test/baseline/` to maintain.

    Every float on the result is walked, nested blocks included, so a field
    added later is covered without editing this list -- only fields whose
    NAME matches a family are asserted on, which is what keeps a new
    dimensionless column from failing spuriously.
    """
    import importlib

    package = importlib.import_module(f"eos.{model}")
    par = package.Parameters.default()
    species = package.SpeciesFlags()
    mode = "cfl" if model == "abpr" else "beta_eq_neutrinoless"
    # One density every model reaches. `ccdm` has no deconfined root below its
    # own onset, so the low-density choices this check would otherwise make are
    # not solvable there.
    n_B = 1.0

    result = package.eos_point(par, mode, species, n_B=n_B, T=0.0)
    assert result.ok, f"eos.{model} did not converge at n_B={n_B}: {result.message}"

    seen = 0
    for path, value in _float_fields(result.point):
        name = path.rsplit(".", 1)[-1]
        if name in ENERGY_FIELDS:
            seen += 1
            assert abs(value) <= ENERGY_MAX, (
                f"eos.{model}.{path} = {value:.6e}, which is not MeV/fm^3. "
                f"hc^3 = 7.68e6, so a natural-unit pressure or energy density "
                f"lands about six orders of magnitude above the band "
                f"(|x| <= {ENERGY_MAX:.0e}). CLAUDE.md section 5: every public "
                f"boundary is fm-based.")
        if name in POSITIVE_ENERGY_FIELDS:
            assert value >= ENERGY_MIN, (
                f"eos.{model}.{path} = {value:.6e}. An energy density at "
                f"n_B = {n_B} fm^-3 is O(100) MeV/fm^3; anything under "
                f"{ENERGY_MIN} MeV/fm^3 is a unit slip the other way, not a "
                f"soft equation of state.")
        if name in DENSITY_FIELDS or name.startswith("n_"):
            seen += 1
            assert abs(value) <= DENSITY_MAX, (
                f"eos.{model}.{path} = {value:.6e}, which is not fm^-3. A "
                f"density at n_B = {n_B} fm^-3 is O(0.1 - 10); natural units "
                f"multiply it by hc^3 = 7.68e6. This is the field family that "
                f"caught njl and ccdm -- n_s and s "
                f"included, which is why they are not special-cased out.")

    assert seen >= 3, (
        f"eos.{model}: the walk found only {seen} banded fields on "
        f"{type(result.point).__name__}, so this check is close to vacuous. "
        f"Either the result names its quantities something else or the walk "
        f"is not descending into the block that holds them.")


def _float_fields(obj, prefix="", depth=0):
    """Every float on a result, `name` -> `value`, descending into blocks.

    A result is a dataclass whose fields are floats, or blocks of floats
    (`matter`, `leptons`), or mappings of them (`densities`, `mu_i`). All
    three are walked, so the band check covers a field nobody thought to add
    to a list.

    A `_`-prefixed name is SKIPPED, and that is the boundary this check is
    about: section 5 binds the PUBLIC boundary, and an underscore is how this
    repository says a field is not on it. `njl`/`ccdm` keep their
    natural-units matter record as `_state` / `_point`, in MeV^n by design,
    reachable for `euler_residual()` and nothing a caller needs. The baseline
    flattener draws the same line at `generate_baseline.py:163`; drawing it
    differently here would mean one of the two is wrong about what "public"
    means.
    """
    import dataclasses

    if depth > 4:
        return
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        names = [f.name for f in dataclasses.fields(obj)]
    elif hasattr(obj, "__dict__"):
        names = sorted(vars(obj))
    else:
        return
    for name in names:
        if name.startswith("_"):
            continue
        value = getattr(obj, name, None)
        path = f"{prefix}.{name}" if prefix else name
        if isinstance(value, bool):
            continue
        if isinstance(value, float):
            yield path, value
        elif isinstance(value, dict):
            for key, item in value.items():
                if isinstance(item, float) and not isinstance(item, bool):
                    yield f"{path}.{key}", item
        elif dataclasses.is_dataclass(value) or hasattr(value, "__dict__"):
            yield from _float_fields(value, path, depth + 1)
