"""`matrix_from_rows` — long-format rows laid back out on the grid they came
from.

`columns` gives one flat array per quantity in whatever order the rows are in;
this gives the same quantities indexed [i_temp, i_nB], which is the shape a
plot or a pcolormesh wants. The grid is ragged -- a line stops wherever the
solver ran out of solutions, and two lines at two temperatures stop in
different places -- so the empty slots are nan, and the tests below are mostly
about that: the nan pattern IS the result, not padding around it.
"""
import numpy as np
import pytest

from eos.general.table_io import columns, matrix_from_rows


NB = np.array([0.1, 0.2, 0.3, 0.4])
TEMPS = np.array([0.0, 10.0])


def _rows():
    """Two lines on the same density axis, the hot one two points short."""
    out = []
    for T, n_solved in ((0.0, 4), (10.0, 2)):
        for j in range(n_solved):
            out.append({"n_B": float(NB[j]), "T": T,
                        "P": 100.0 * T + float(j), "eps": float(j)})
    return out


def test_shape_and_placement():
    matrix, axes = matrix_from_rows(_rows(), NB, TEMPS)
    assert matrix["P"].shape == (len(TEMPS), len(NB))
    np.testing.assert_allclose(axes["nB"], NB)
    np.testing.assert_allclose(axes["T"], TEMPS)
    # every point sits at the (temperature, density) it was solved at
    assert matrix["P"][0][2] == 2.0
    assert matrix["P"][1][1] == 1001.0


def test_the_short_line_is_nan_not_shifted():
    """The hot line stops after two points; the rest of its row is nan.

    The failure this guards against is a line being packed from the left, so
    that a table with a gap reports the wrong density for every point past it.
    """
    matrix, _ = matrix_from_rows(_rows(), NB, TEMPS)
    assert not np.isnan(matrix["P"][1][:2]).any()
    assert np.isnan(matrix["P"][1][2:]).all()
    assert not np.isnan(matrix["P"][0]).any()


def test_agrees_with_the_long_format():
    rows = _rows()
    matrix, _ = matrix_from_rows(rows, NB, TEMPS)
    for row in rows:
        i = int(np.searchsorted(TEMPS, row["T"]))
        j = int(np.searchsorted(NB, row["n_B"]))
        assert matrix["P"][i][j] == row["P"]
        assert matrix["eps"][i][j] == row["eps"]


def test_axes_default_to_what_the_rows_carry():
    """Inferred axes hold only the values PRESENT, which is the smaller grid.

    Densities 0.3 and 0.4 survive here because the cold line reached them; a
    density no line reached would be absent rather than an all-nan column,
    which is why the docstring says to pass the requested axes.
    """
    matrix, axes = matrix_from_rows(_rows())
    np.testing.assert_allclose(axes["nB"], NB)
    np.testing.assert_allclose(axes["T"], TEMPS)

    short = [row for row in _rows() if row["n_B"] < 0.35]
    matrix, axes = matrix_from_rows(short)
    assert len(axes["nB"]) == 3            # 0.4 reached by nobody, so absent


def test_a_row_off_the_given_axes_raises():
    """Dropping it silently would report a table shorter than it is."""
    with pytest.raises(ValueError, match="not on the axes given"):
        matrix_from_rows(_rows(), np.array([0.1, 0.25, 0.4]), TEMPS)


def test_entropy_axis_is_named_not_assumed():
    rows = [{"n_B": 0.1, "SnB": 1.0, "P": 3.0}]
    matrix, axes = matrix_from_rows(rows, temp_key="SnB")
    assert matrix["P"].shape == (1, 1)
    assert "SnB" in axes
    with pytest.raises(KeyError):
        matrix_from_rows(rows)             # no 'T' column to pivot on


def test_columns_is_the_flat_form_of_the_same_rows():
    rows = _rows()
    flat = columns(rows)
    matrix, _ = matrix_from_rows(rows, NB, TEMPS)
    assert flat["P"].shape == (len(rows),)
    assert np.nansum(matrix["P"]) == pytest.approx(flat["P"].sum())
