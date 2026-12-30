"""A reduced operator stands for a full model only after a check on both.

The leakage is the block of the full operator between the selected states and all other states. The
tests build the operator from its blocks, so they know this block without the projection formula.
"""

from dataclasses import fields, replace

import numpy as np
import pytest

from q2m3.tcsir.errors import TcsirError
from q2m3.tcsir.recipes import recipe_id
from q2m3.tcsir.reductions import check_closure, merge_reductions
from q2m3.tcsir.tensors import ENERGY_UNITS, Axis, EnergyZero, Reduction, Tensor, tensor_id

ZERO = EnergyZero("unknown", "random numbers")
FULL_AXES = tuple(
    Axis("full", 7, f"{side} determinants", "one particle", tuple("pqrstuv"))
    for side in ("bra", "ket")
)
SELECTED_AXES = tuple(
    Axis("selected", 3, f"{side} states", "singlet", tuple("abc")) for side in ("bra", "ket")
)

RNG = np.random.default_rng(20261229)


def random_complex(*shape):
    return RNG.normal(size=shape) + 1j * RNG.normal(size=shape)


def hermitian(matrix):
    return (matrix + matrix.conj().T) / 2


UNITARY = np.linalg.qr(random_complex(7, 7))[0]
V, W = UNITARY[:, [1, 4, 6]], UNITARY[:, [0, 2, 3, 5]]  # selected states and all others
BLOCK = hermitian(300 * random_complex(3, 3))
REST = hermitian(300 * random_complex(4, 4))
COUPLING = 50 * random_complex(4, 3)
NO_COUPLING = np.zeros((4, 3))
ONES = np.ones((3, 3))


def full_operator(coupling=NO_COUPLING):
    """Full operator in cm^-1. ``coupling`` connects the other states to the selected states."""
    mixed = W @ coupling @ V.conj().T
    return hermitian(V @ BLOCK @ V.conj().T + W @ REST @ W.conj().T + mixed + mixed.conj().T)


def one_element(row, column, value, size=3):
    matrix = np.zeros((size, size), dtype=complex)
    matrix[row, column] = value
    return matrix


def operator(data, axes, unit="cm^-1", reduction=None):
    zero = ZERO if unit in ENERGY_UNITS else None
    return Tensor("hamiltonian", data, axes, unit, "test", "bra ket", zero, reduction)


def inputs(q=None, v=V, h=BLOCK, unit="cm^-1"):
    """Return the full operator, the basis and the reduced operator. ``q`` and ``h`` are in cm^-1."""
    per_wavenumber = ENERGY_UNITS["cm^-1"] / ENERGY_UNITS[unit]
    q = full_operator() if q is None else q
    return {
        "full": operator(q * per_wavenumber, FULL_AXES, unit),
        "basis": Tensor(
            "states", v, (FULL_AXES[1], SELECTED_AXES[1]), "dimensionless", "eigensolver"
        ),
        "reduced": operator(h * per_wavenumber, SELECTED_AXES, unit),
    }


def closure(tolerance=1e-6, **changes):
    return check_closure(**inputs(**changes), tolerance=tolerance).reduction


def plain_closure(q, v, h, tolerance):
    """Check small matrices without labels."""
    (many, few), v = np.shape(v), np.asarray(v)
    full, selected = Axis("full", many), Axis("selected", few)
    return check_closure(
        operator(np.asarray(q), (full, full)),
        Tensor("states", v, (full, selected), "dimensionless", "test"),
        operator(np.asarray(h), (selected, selected)),
        tolerance,
    ).reduction


def rejection(function, *args, **kwargs):
    with pytest.raises(TcsirError) as caught:
        function(*args, **kwargs)
    return caught.value.reason


# --- Values -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("coupling", "tolerance", "kind"), [(NO_COUPLING, 1e-6, "closed"), (COUPLING, 1, "leaky")]
)
def test_closure_declares_its_result(coupling, tolerance, kind):
    given = inputs(q=full_operator(coupling))
    given["reduced"] = replace(given["reduced"], reduction=Reduction("unknown", "not checked"))
    result = check_closure(**given, tolerance=tolerance)
    for field in fields(Tensor):
        if field.name not in ("data", "reduction"):
            assert getattr(result, field.name) == getattr(given["reduced"], field.name)
    assert result.data.dtype == BLOCK.dtype
    assert result.data.tobytes() == BLOCK.tobytes()
    declared = result.reduction
    assert (declared.kind, declared.reason) == (kind, "")
    assert (declared.tolerance, declared.unit) == (tolerance, "cm^-1")
    assert type(declared.tolerance) is type(declared.leakage) is float
    assert declared.model == tensor_id(given["full"])
    assert declared.projection == tensor_id(given["basis"])
    assert declared.matrix == tensor_id(given["reduced"])
    assert given["reduced"].reduction.kind == "unknown"


def test_leakage_matches_the_singular_values():
    expected = np.linalg.svd(COUPLING, compute_uv=False)
    assert expected[0] > 100 and expected[1] > 0.1 * expected[0]  # other norms differ
    leaky = closure(q=full_operator(COUPLING))
    assert leaky.kind == "leaky"
    assert leaky.leakage == pytest.approx(expected[0], rel=1e-10, abs=0)
    closed = closure()
    assert closed.kind == "closed"
    assert closed.leakage < 1e-10


def test_closure_rejects_another_operator():
    """The leakage does not depend on the reduced operator, so it cannot show this mistake."""
    couplings = one_element(0, 1, 5.0) + one_element(1, 0, 5.0)
    assert rejection(closure, h=BLOCK + couplings) == "source_mismatch"


@pytest.mark.parametrize("dtype", [bool, np.uint8])
def test_closure_accepts_integer_and_boolean_data(dtype):
    q = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=dtype)
    states = np.eye(3, 2, dtype=dtype)
    result = plain_closure(q, states, q[:2, :2], 0.5)
    assert (result.kind, result.leakage) == ("leaky", pytest.approx(1.0, rel=1e-14))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_closure_rejects_an_overflow():
    q = [[0.0, 0.0, 1.5e308], [0.0, 0.0, 1.5e308], [1.5e308, 1.5e308, 0.0]]
    state = [[0.5**0.5], [0.5**0.5], [0.0]]
    # The third row of the product is infinite, and zero times infinity is NaN.
    assert np.isnan(np.transpose(state) @ q @ state).all()
    assert rejection(plain_closure, q, state, [[0.0]], 1e-6) == "source_mismatch"


# --- Thresholds -------------------------------------------------------------------------------
# Below each threshold, every element deviates, so that a matrix norm is above the threshold. Above
# it, one imaginary element deviates.


def test_isometry_threshold():
    below = V @ (np.eye(3) + 0.99e-10 / 2 * ONES)
    above = V @ (np.eye(3) + one_element(0, 2, -1.01e-10j))
    assert closure(1e-3, v=below).kind == "closed"
    assert rejection(closure, 1e-3, v=above) == "invalid_projection"


@pytest.mark.parametrize("unit", ENERGY_UNITS)
def test_hermitian_threshold(unit):
    """The limit is 1e-6 cm^-1 in every unit. The tolerance of the caller has no effect."""
    tolerance = 1e-3 * ENERGY_UNITS["cm^-1"] / ENERGY_UNITS[unit]
    below = full_operator() + 0.99e-6 / 2 * 1j * np.ones((7, 7))
    above = full_operator() + one_element(4, 1, -1.01e-6j, size=7)
    assert closure(tolerance, q=below, unit=unit).kind == "closed"
    assert rejection(closure, tolerance, q=above, unit=unit) == "invalid_projection"


@pytest.mark.parametrize("tolerance", [1e-6, 1e-3])
def test_element_threshold(tolerance):
    below = closure(tolerance, h=BLOCK - 0.99 * tolerance * ONES)
    assert below.kind == "closed"
    assert below.leakage < 1e-3 * tolerance  # it belongs to the projected operator
    above = BLOCK + one_element(0, 2, -1.01j * tolerance)
    assert rejection(closure, tolerance, h=above) == "source_mismatch"


@pytest.mark.parametrize("tolerance", [1e-6, 1e-3])
def test_leakage_threshold(tolerance):
    below = 0.99 * tolerance * np.linalg.qr(COUPLING)[0]  # three equal singular values
    above = 1.01 * tolerance * np.ones((4, 3)) / 12**0.5  # one singular value, equal elements
    assert closure(tolerance, q=full_operator(below)).kind == "closed"
    assert closure(tolerance, q=full_operator(above)).kind == "leaky"


@pytest.mark.parametrize(
    ("q", "v", "h", "tolerance"),
    [
        ([[0.0, 0.0], [0.0, 0.0]], [[1.0, 1e-10], [0.0, 1.0]], np.zeros((2, 2)), 1e-3),
        ([[0.0, 1e-6], [0.0, 0.0]], np.eye(2), np.zeros((2, 2)), 1e-3),
        ([[1.0, 0.0], [0.0, 5.0]], np.eye(2), [[1.0, 0.5], [0.0, 5.0]], 0.5),
        ([[1.0, 0.0, 2.0], [0.0, 5.0, 0.0], [2.0, 0.0, 3.0]], np.eye(3, 2), np.diag([1, 5]), 2.0),
    ],
    ids=["isometry", "hermitian", "element", "leakage"],
)
def test_closure_accepts_the_exact_limits(q, v, h, tolerance):
    assert plain_closure(q, v, h, tolerance).kind == "closed"


@pytest.mark.parametrize("tolerance", [np.nan, np.inf, -np.inf], ids=str)
def test_closure_rejects_a_non_finite_tolerance(tolerance):
    assert rejection(closure, tolerance) == "non_finite"


@pytest.mark.parametrize("many, few", [(3, 0), (0, 0), (0, 2)])
def test_closure_needs_a_selected_state(many, few):
    """Nothing leads out of no states, but this says nothing about a model."""
    q, h = np.zeros((many, many)), np.zeros((few, few))
    assert rejection(plain_closure, q, np.zeros((many, few)), h, 1.0) == "invalid_projection"


@pytest.mark.parametrize("few", [1, 3])
def test_closure_accepts_one_state_and_all_states(few):
    q = np.diag([1.0, 5.0, 7.0])
    found = plain_closure(q, np.eye(3, few), q[:few, :few], 1e-9)
    assert (found.kind, found.leakage) == ("closed", 0.0)


# --- Declarations -----------------------------------------------------------------------------


def with_axis(tensor, position, name):
    """Change one field of one axis. The labels keep their names and change their order."""
    axis = tensor.axes[position]
    change = {"size": axis.size + 1, "labels": axis.labels[::-1]}.get(name, "another")
    axis = replace(axis, **{name: change}, **({"labels": ()} if name == "size" else {}))
    axes = [*tensor.axes]
    axes[position] = axis
    data = np.zeros([a.size for a in axes]) if name == "size" else tensor.data
    return replace(tensor, axes=tuple(axes), data=data)


@pytest.mark.parametrize("position", [0, 1])
@pytest.mark.parametrize("name", [field.name for field in fields(Axis)])
def test_closure_compares_the_axes_of_the_basis(name, position):
    given = inputs()
    given["basis"] = with_axis(given["basis"], position, name)
    assert rejection(check_closure, **given, tolerance=1e-6) == f"axis_{name}"


@pytest.mark.parametrize("operand", ["full", "reduced"])
@pytest.mark.parametrize("name", [f.name for f in fields(Axis) if f.name != "basis"])
def test_closure_compares_bra_and_ket(name, operand):
    """With two orders of the states, the diagonal holds couplings."""
    given = inputs()
    given[operand] = with_axis(given[operand], 0, name)
    assert rejection(check_closure, **given, tolerance=1e-6) == f"axis_{name}"


def test_closure_ignores_the_basis_name_of_the_bra():
    for bra, ket in (FULL_AXES, SELECTED_AXES):
        assert bra.basis != ket.basis
    assert closure().kind == "closed"


@pytest.mark.parametrize("operand", ["full", "basis", "reduced"])
@pytest.mark.parametrize("dimensions", [1, 3])
def test_closure_needs_matrices(operand, dimensions):
    given = inputs()
    tensor = given[operand]
    axes = (*tensor.axes, Axis("extra", 1))[:dimensions]
    data = tensor.data[:, 0] if dimensions == 1 else tensor.data[..., None]
    given[operand] = replace(tensor, axes=axes, data=data)
    assert rejection(check_closure, **given, tolerance=1e-6) == "shape"


@pytest.mark.parametrize(
    "units",
    [
        {"full": "eV"},
        {"reduced": "hartree"},
        {"basis": "cm^-1"},
        {"full": "fs", "reduced": "fs"},
        {"full": "dimensionless", "reduced": "dimensionless"},
    ],
    ids=str,
)
def test_closure_compares_units(units):
    given = inputs()
    for operand, unit in units.items():
        given[operand] = replace(given[operand], unit=unit, zero=ZERO)
    assert rejection(check_closure, **given, tolerance=1e-6) == "unit"


FAULTS = {
    "tolerance": "non_finite",
    "basis axis": "axis_space",
    "unit": "unit",
    "bra order": "axis_labels",
    "isometry": "invalid_projection",
    "hermitian": "invalid_projection",
    "element": "source_mismatch",
}


@pytest.mark.parametrize("first", range(len(FAULTS)))
def test_closure_reports_the_first_failed_check(first):
    """All later checks fail too."""
    present = list(FAULTS)[first:]
    given = inputs(
        q=full_operator() + ("hermitian" in present) * one_element(4, 1, 50.0, size=7),
        v=V * (1.1 if "isometry" in present else 1.0),
        h=BLOCK + 500.0,
    )
    if "bra order" in present:
        given["full"] = with_axis(given["full"], 0, "labels")
    if "unit" in present:
        given["reduced"] = replace(given["reduced"], unit="eV")
    if "basis axis" in present:
        given["basis"] = with_axis(given["basis"], 0, "space")
    tolerance = np.nan if "tolerance" in present else 1e-6
    assert rejection(check_closure, **given, tolerance=tolerance) == FAULTS[present[0]]


# --- merge_reductions -------------------------------------------------------------------------


def part(leakage, tolerance, model="m1", projection="states", unit="cm^-1"):
    """Declaration of one operator. It is ``leaky`` when the leakage exceeds the tolerance."""
    kind = "closed" if leakage <= tolerance else "leaky"
    return Reduction(kind, "", leakage, tolerance, unit, model, projection, f"operator {leakage}")


CLOSED = [part(1e-9, 2e-6), part(4e-9, 1e-6), part(2e-9, 5e-6), part(3e-9, 3e-6)]
UNCHECKED = [Reduction("unknown", "sites moved"), Reduction("unknown", "couplings replaced")]


@pytest.mark.parametrize(
    ("parts", "kind", "leakage", "tolerance"),
    [
        (CLOSED, "closed", 4e-9, 5e-6),
        ([part(1.0, 3.0), part(7.0, 2.0), part(5.0, 1.0), part(1.0, 4.0)], "leaky", 7.0, 1.0),
        ([part(7.0, 2.0), part(1.0, 3.0)], "leaky", 7.0, 2.0),
        ([part(1.0, 3.0), part(7.0, 2.0)], "leaky", 7.0, 2.0),
        ([part(1.0, 3.0)], "closed", 1.0, 3.0),
    ],
    ids=["closed", "mixed", "first leaks", "last leaks", "one"],
)
def test_merge_value(parts, kind, leakage, tolerance):
    expected = Reduction(kind, "", leakage, tolerance, "cm^-1", "m1", "states")
    assert merge_reductions(parts) == expected
    assert merge_reductions(iter(parts)) == expected


def test_merge_names_the_models_in_order():
    parts = [part(1e-9, 1e-6, model) for model in ("m2", "m1", "m2")]
    assert merge_reductions(parts).model == recipe_id("models", ["m2", "m1", "m2"])


def test_merge_reports_unknown_parts():
    """An unknown part comes before a difference of the units or of the projection bases."""
    others = [part(1.0, 3.0), part(1.0, 3.0, projection="rotated", unit="eV")]
    merged = merge_reductions([others[0], UNCHECKED[0], others[1], UNCHECKED[1]])
    assert merged == Reduction("unknown", merged.reason)
    assert "2 of 4" in merged.reason
    assert "sites moved" in merged.reason and "couplings" not in merged.reason


@pytest.mark.parametrize("position", range(4))
def test_merge_of_two_projection_bases_is_unknown(position):
    """Each step can be exact while the sequence is not: the coefficients need the same basis."""
    parts = list(CLOSED)
    parts[position] = replace(parts[position], projection="rotated states")
    merged = merge_reductions(parts)
    assert merged.kind == "unknown"
    assert merged == Reduction("unknown", merged.reason)
    assert "projection bases" in merged.reason


@pytest.mark.parametrize("position", range(4))
def test_merge_rejects_two_units(position):
    parts = list(CLOSED)
    parts[position] = replace(parts[position], unit="hartree")
    assert rejection(merge_reductions, parts) == "unit"


@pytest.mark.parametrize("empty", [[], (), iter(())], ids=["list", "tuple", "iterator"])
def test_merge_rejects_an_empty_sequence(empty):
    assert rejection(merge_reductions, empty) == "missing_reduction"


def test_merged_declaration_does_not_fit_a_tensor():
    tensor = check_closure(**inputs(), tolerance=1e-6)
    merged = merge_reductions([tensor.reduction])
    assert rejection(replace, tensor, reduction=merged) == "missing_evidence"
