"""The constraint overlays: one call per plane, and adding one is a data entry.

These check the contract rather than the appearance. What must hold is that
every registered constraint names a real plane, that its data actually ships,
that a plane draws something, and that a constraint whose data is missing says
how to get it instead of failing with a bare FileNotFoundError.
"""
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from eos.general import constraints as C


@pytest.fixture
def ax():
    fig, axis = plt.subplots()
    yield axis
    plt.close(fig)


def test_every_entry_names_a_known_plane():
    for c in C.REGISTRY:
        assert c.plane in C.PLANES, f"{c.key} sits in unknown plane {c.plane}"


def test_every_entry_names_a_known_kind():
    for c in C.REGISTRY:
        assert c.kind in ("contour_2d", "band", "mass_band"), c.kind


def test_every_registered_constraint_ships_its_data():
    """A registry entry with no data is a silently missing constraint: the
    overlay would just draw less and no one would notice."""
    absent = [c.key for c in C.REGISTRY if not C._has_data(c)]
    assert not absent, f"registered but no data shipped: {absent}"


def test_every_entry_carries_a_reference():
    """A figure caption has to be writable from the registry alone."""
    for c in C.REGISTRY:
        assert c.reference.strip(), f"{c.key} has no literature reference"


@pytest.mark.parametrize("plane", sorted(C.PLANES))
def test_each_plane_draws_something(ax, plane):
    handles = C.overlay(ax, plane)
    assert handles, f"{plane} drew nothing"
    assert ax.patches or ax.lines or ax.collections or ax.images


def test_unknown_plane_raises(ax):
    with pytest.raises(KeyError):
        C.overlay(ax, "R-Lambda")


def test_bad_style_raises(ax):
    with pytest.raises(ValueError):
        C.overlay(ax, "M-R", style="rainbow")


def test_only_filters(ax):
    C.overlay(ax, "M-R", only=["J0030"])
    # One source: a 95% fill, a 68% fill, and the invisible legend swatch.
    assert len(ax.patches) == 3


def test_regions_are_never_outlined(ax):
    """No blob carries a border, in any style.

    The regions are soft fills. Outlining one of them so the legend had a line
    to point at made the GW primaries look different from their secondaries,
    which read as a distinction that does not exist.
    """
    C.overlay(ax, "M-Lambda")
    assert not ax.lines, "a credible region was given a border"


def test_legend_entry_without_a_border(ax):
    """One entry per source, carried by a swatch that draws nothing."""
    C.overlay(ax, "M-Lambda")
    labels = [t.get_text() for t in ax.legend().get_texts()]
    assert labels == ["GW170817", "GW190425"], labels


def test_inline_labels_add_no_legend_swatch(ax):
    C.overlay(ax, "M-Lambda", inline_labels=True)
    assert ax.get_legend_handles_labels() == ([], [])


def _n_mr_regions():
    """The M-R sources drawn as regions (each ships a density grid)."""
    return sum(c.plane == "M-R" and c.kind == "contour_2d" for c in C.REGISTRY)


def test_gradient_uses_density_where_present(ax):
    """M-R ships density grids, so 'gradient' must produce images, not fills."""
    C.overlay(ax, "M-R", style="gradient", show_mass_bands=False,
              inline_labels=True)
    assert len(ax.images) == _n_mr_regions(), "no density image was drawn"
    assert not ax.patches, "gradient should not also draw the 68/95 fills"
    assert not ax.lines


def test_gradient_plus_contours_draws_both(ax):
    """Density shade underneath, 68% and 95% boundaries as bare lines over it."""
    C.overlay(ax, "M-R", style="gradient+contours", show_mass_bands=False,
              inline_labels=True)
    assert len(ax.images) == _n_mr_regions()
    assert len(ax.lines) == 2 * _n_mr_regions(), "expected two levels per source"
    assert not ax.patches, "the levels must be lines, not fills"


def test_gradient_falls_back_where_no_density(ax):
    """M-Lambda has no density grids; a level set cannot be turned into a
    density, so those sources must fall back to contours rather than vanish."""
    C.overlay(ax, "M-Lambda", style="gradient")
    assert not ax.images
    assert ax.patches, "fallback to contours did not draw"


def test_missing_data_explains_itself(tmp_path, monkeypatch, ax):
    monkeypatch.setattr(C, "DATA_DIR", tmp_path)
    band = next(c for c in C.REGISTRY if c.kind == "band")
    with pytest.raises(C.MissingConstraintData) as excinfo:
        C._draw_band(ax, band, inline_labels=False, zorder=0)
    message = str(excinfo.value)
    assert "fetch_samples" in message and "constraints.build" in message


def test_list_available_returns_present_constraints(capsys):
    found = C.list_available("P-n")
    out = capsys.readouterr().out
    assert "P-n" in out and "Danielewicz" in out
    assert {c.key for c in found} == {"DLL_2002_PSM", "FOPI_2016_PSM"}


def test_bands_are_finite_and_ascending_in_density():
    """Deliberately does NOT require edge_a <= edge_b.

    The two columns are the band's edges, and for ASY-EOS they cross: that
    constraint bounds the slope of E_sym, so the band is pinned near saturation
    where E_sym is already known and fans out on both sides. Sorting the
    columns, or asserting an order, would misread real physics as corruption.
    """
    for c in C.REGISTRY:
        if c.kind != "band":
            continue
        data = np.loadtxt(C.DATA_DIR / f"{c.key}.csv", delimiter=",",
                          skiprows=1)
        n_B = data[:, 0]
        assert np.all(np.isfinite(data)), c.key
        assert np.all(np.diff(n_B) >= 0), f"{c.key}: density not ascending"


def test_asyeos_band_pinches_at_saturation():
    """Pin the pivot, since it is what makes the crossing above legitimate."""
    data = np.loadtxt(C.DATA_DIR / "ASYEOS_2016_Esym.csv", delimiter=",",
                      skiprows=1)
    n_B, edge_a, edge_b = data[:, 0], data[:, 1], data[:, 2]
    width = np.abs(edge_b - edge_a)
    inside = (n_B > 0.0)
    n_pinch = n_B[inside][np.argmin(width[inside])]
    assert 0.14 < n_pinch < 0.19, (
        f"ASY-EOS band is narrowest at n = {n_pinch:.3f} fm^-3, not at "
        f"saturation; the columns may no longer be the stiff/soft edges")
