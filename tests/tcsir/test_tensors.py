"""Declarations decide whether two arrays can be used together.

Arrays of equal shape can hold different quantities. Each check must reject such a pair with the
code of the declaration that differs, before a number is computed.
"""

import hashlib
import struct
from copy import deepcopy
from dataclasses import FrozenInstanceError, fields, replace
from itertools import permutations, product

import numpy as np
import pytest
import scipy.constants

import q2m3.tcsir as core
from q2m3.tcsir import reductions, tensors
from q2m3.tcsir.errors import TcsirError
from q2m3.tcsir.sealed import read_sealed, write_sealed
from q2m3.tcsir.tensors import (
    ENERGY_UNITS,
    Axis,
    EnergyZero,
    Reduction,
    SourceRecord,
    Tensor,
    absolute_energies,
    array_id,
    check_axes,
    check_source,
    contract,
    read_tensor,
    tensor_id,
    write_tensor,
)

ROWS = Axis("orbital", 2, "canonical", "alpha", ("a", "b"))
COLUMNS = Axis("virtual", 3, "natural", "beta", ("x", "y", "z"))
AXES = (ROWS, COLUMNS)
VALUES = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 7.0]])
WEIGHTS = np.array([[0.5, -1.0, 2.0], [3.0, 0.25, -2.0]])

REFERENCE = EnergyZero("reference", "separated electrons and nuclei")
UNKNOWN = EnergyZero("unknown", "the source declares no zero")
DIFFERENCE = EnergyZero("difference", "a coupling does not depend on the zero")
ZEROS = [REFERENCE, UNKNOWN, DIFFERENCE]
OTHER_UNITS = ["dimensionless", "fs", "ps", "e*bohr"]

EVIDENCE = {
    "leakage": 0.25,
    "tolerance": 0.5,
    "unit": "hartree",
    "model": "full model",
    "projection": "selected states",
}
NOT_CHECKED = Reduction("unknown", "nobody compared it with a full model")

# Another value for each axis field, in the order of the checks.
CHANGED = {
    "space": "auxiliary",
    "sector": "gamma",
    "basis": "atomic",
    "size": 4,
    "labels": (),
}

NUMPY_TYPES = sorted(set(np.sctypeDict.values()), key=lambda t: t.__name__)
NUMPY_NUMBERS = {
    t
    for t in NUMPY_TYPES
    if t.__module__ == "numpy"  # JAX registers more floating types
    and issubclass(t, np.bool_ | np.number)
    and not issubclass(t, np.longdouble | np.clongdouble | np.timedelta64)
}


def coefficient(**changes):
    declared = {
        "quantity": "one_body",
        "data": VALUES,
        "axes": AXES,
        "unit": "hartree",
        "source": "integral file",
        "convention": "chemist",
        "zero": REFERENCE,
    }
    return Tensor(**declared | changes)


def moment(**changes):
    declared = {
        "quantity": "density",
        "data": WEIGHTS,
        "unit": "dimensionless",
        "source": "solver",
        "zero": None,
    }
    return coefficient(**declared | changes)


def energy(first, second, unit="hartree"):
    return contract(first, second, unit=unit, quantity="total_energy")


def changed_axis(axis, name):
    """Change one field. An axis of another size cannot keep its labels."""
    change = {name: CHANGED[name]}
    if name == "size":
        change["labels"] = ()
    return replace(axis, **change)


def rejection(function, *args, **kwargs):
    with pytest.raises(TcsirError) as caught:
        function(*args, **kwargs)
    return caught.value.reason


# --- Axis and EnergyZero ----------------------------------------------------------------------


def test_axis_keeps_its_declaration():
    axis = Axis(space="orbital", size=2, basis="canonical", sector="alpha", labels=("a", "b"))
    assert axis == ROWS
    assert (axis.space, axis.size, axis.basis) == ("orbital", 2, "canonical")
    assert (axis.sector, axis.labels) == ("alpha", ("a", "b"))
    plain = Axis("orbital", 2)
    assert (plain.basis, plain.sector, plain.labels) == ("", "", ())


@pytest.mark.parametrize("labels", [("a",), ("a", "b", "c"), ("a", "a"), ("a", "b", "a")], ids=str)
def test_axis_rejects_labels_that_do_not_name_each_position(labels):
    assert rejection(Axis, "orbital", 2, labels=labels) == "axis_labels"


@pytest.mark.parametrize("labels", ["abc", "ab", ""])
def test_axis_rejects_a_single_string(labels):
    """Python would split the string into labels of one letter."""
    with pytest.raises(TypeError, match="single string"):
        Axis("site", 3, labels=labels)


@pytest.mark.parametrize("form", [list, tuple, iter, dict.fromkeys])
def test_axis_accepts_collections_of_labels(form):
    for labels in (("abc",), ("a", "b", "c"), ()):
        made = Axis("site", len(labels), labels=form(labels))
        assert type(made.labels) is tuple and made.labels == labels


def test_sequences_become_tuples():
    labels, axes = ["a", "b"], [ROWS, COLUMNS]
    axis, tensor = Axis("orbital", 2, labels=labels), coefficient(axes=axes)
    labels[0] = "c"
    axes.pop()
    assert type(axis.labels) is tuple and axis.labels == ("a", "b")
    assert type(tensor.axes) is tuple and tensor.axes == AXES


@pytest.mark.parametrize("kind", ["reference", "unknown", "difference"])
def test_energy_zero_keeps_its_declaration(kind):
    zero = EnergyZero(kind, "a text")
    assert (zero.kind, zero.text) == (kind, "a text")


@pytest.mark.parametrize("kind", ["", "Reference", "absolute", None])
def test_energy_zero_rejects_other_kinds(kind):
    assert rejection(EnergyZero, kind, "a text") == "missing_zero"


@pytest.mark.parametrize("text", ["", " \n", None])
@pytest.mark.parametrize("kind", ["reference", "unknown", "difference"])
def test_energy_zero_needs_a_text(kind, text):
    assert rejection(EnergyZero, kind, text) == "missing_reason"


# --- Tensor -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data",
    [VALUES, VALUES * (1 - 2j), VALUES.astype(">f4"), np.asfortranarray(VALUES)],
    ids=["real", "complex", "big endian", "column order"],
)
def test_tensor_keeps_its_declarations(data):
    tensor = coefficient(data=data)
    assert (tensor.quantity, tensor.axes, tensor.unit) == ("one_body", AXES, "hartree")
    assert (tensor.source, tensor.convention) == ("integral file", "chemist")
    assert tensor.zero == REFERENCE
    assert type(tensor.data) is np.ndarray
    assert (tensor.data.dtype, tensor.data.shape) == (data.dtype, data.shape)
    assert tensor.data.tobytes() == data.tobytes()
    plain = Tensor("time", 1.5, (), "fs", "clock")
    assert (plain.convention, plain.zero, plain.data.shape) == ("", None, ())


def test_tensor_holds_a_read_only_copy():
    base = np.arange(12.0).reshape(4, 3)
    tensor = coefficient(data=base[::2])
    expected = base[::2].copy()
    base[:] = -1.0
    np.testing.assert_array_equal(tensor.data, expected)
    with pytest.raises(ValueError, match="read-only"):
        tensor.data[0, 0] = 9.0


@pytest.mark.parametrize(
    "record",
    [
        ROWS,
        REFERENCE,
        NOT_CHECKED,
        coefficient(),
        SourceRecord("one_body", AXES, "hartree", "chemist", REFERENCE, "0" * 64),
    ],
    ids=lambda r: type(r).__name__,
)
def test_records_are_immutable(record):
    for field in fields(record):
        with pytest.raises(FrozenInstanceError):
            setattr(record, field.name, getattr(record, field.name))


@pytest.mark.parametrize("shape", [(3, 2), (6,), (1, 3), (2, 3, 1), ()], ids=str)
def test_tensor_rejects_another_shape(shape):
    assert rejection(coefficient, data=np.ones(shape)) == "shape"


@pytest.mark.parametrize("number", [np.nan, np.inf, -np.inf], ids=str)
@pytest.mark.parametrize("part", ["real", "imag"])
def test_tensor_rejects_non_finite(number, part):
    data = VALUES.astype(complex)
    getattr(data, part)[-1, -1] = number
    assert rejection(coefficient, data=data) == "non_finite"
    if part == "real":
        assert rejection(coefficient, data=data.real) == "non_finite"


@pytest.mark.parametrize("unit", ["", "atomic units", "Hartree", " eV", "cm-1", "kcal/mol"])
def test_tensor_rejects_other_units(unit):
    assert rejection(coefficient, unit=unit) == "unknown_unit"


@pytest.mark.parametrize("unit", ENERGY_UNITS)
@pytest.mark.parametrize("zero", [None, "reference"])
def test_every_energy_unit_needs_a_zero(unit, zero):
    assert rejection(coefficient, unit=unit, zero=zero) == "missing_zero"
    assert coefficient(unit=unit).unit == unit


@pytest.mark.parametrize("unit", OTHER_UNITS)
def test_other_units_need_no_zero(unit):
    tensor = coefficient(unit=unit, zero=None)
    assert (tensor.unit, tensor.zero) == (unit, None)


def test_tensor_accepts_only_listed_dtypes():
    accepted = set()
    for numpy_type in NUMPY_TYPES:
        try:
            coefficient(data=np.zeros((2, 3), dtype=numpy_type))
            accepted.add(numpy_type)
        except TypeError:
            pass
    assert accepted == NUMPY_NUMBERS


@pytest.mark.parametrize(
    "data",
    [np.ma.masked_array(VALUES, VALUES > 6), VALUES.view(np.matrix)],
    ids=["masked", "matrix"],
)
def test_tensor_rejects_array_subclasses(data):
    with pytest.raises(TypeError):
        coefficient(data=data)


# --- Identities -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "content"),
    [
        (VALUES, b"<f8(2, 3)\0" + struct.pack("<6d", 1, 2, 3, 4, 5, 7)),
        (np.array([1 - 2j]), b"<c16(1,)\0" + struct.pack("<2d", 1, -2)),
        (np.array([[7], [-8]]), b"<i8(2, 1)\0" + struct.pack("<2q", 7, -8)),
        (np.array(0.5), b"<f8()\0" + struct.pack("<d", 0.5)),
    ],
    ids=["real", "complex", "integer", "scalar"],
)
def test_array_id_is_the_tagged_digest(values, content):
    """Files store this identity, so its form cannot change."""
    assert array_id(values) == hashlib.sha256(content).hexdigest()


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (VALUES, np.asfortranarray(VALUES)),
        (VALUES, np.repeat(VALUES, 2, axis=1)[:, ::2]),
        (VALUES, VALUES.astype(">f8")),
        (VALUES, VALUES.astype(np.float32)),
        (VALUES, VALUES.astype(np.float16)),
        (np.array([0.0, 1.0]), np.array([-0.0, 1.0])),
        (np.array([0j]), np.array([complex(-0.0, -0.0)])),
        (VALUES * (1 - 2j), (VALUES * (1 - 2j)).astype(np.complex64)),
        (np.array([1, 0]), np.array([True, False])),
        (np.array([1, 200]), np.array([1, 200], dtype=np.uint8)),
    ],
    ids="columns view bytes float32 float16 zero complex_zero complex64 bool uint8".split(),
)
def test_array_id_joins_equal_numbers(first, second):
    assert array_id(first) == array_id(second)


@pytest.mark.parametrize(
    "other",
    [
        VALUES.T,
        VALUES.reshape(3, 2),
        VALUES.ravel(),
        np.nextafter(VALUES, 9),
        VALUES + 0j,
        VALUES.astype(int),
    ],
    ids=["transpose", "shape", "vector", "last bit", "complex", "integer"],
)
def test_array_id_separates_different_arrays(other):
    assert array_id(other) != array_id(VALUES)


def test_array_id_accepts_only_listed_dtypes():
    accepted = set()
    for numpy_type in NUMPY_TYPES:
        try:
            array_id(np.zeros(2, dtype=numpy_type))
            accepted.add(numpy_type)
        except TypeError:
            pass
    assert accepted == NUMPY_NUMBERS


def test_array_id_rejects_integers_beyond_int64():
    """2**63 has the bytes of the smallest int64."""
    limit = np.array([0, 2**63 - 1], dtype=np.uint64)
    assert array_id(limit) == array_id(limit.astype(np.int64))
    with pytest.raises(TypeError):
        array_id(limit + np.uint64(1))


@pytest.mark.parametrize(
    "values",
    [[1.0], 1.0, np.float64(1), np.ma.masked_array(VALUES, VALUES > 6)],
    ids=["list", "float", "scalar", "masked"],
)
def test_array_id_rejects_other_containers(values):
    with pytest.raises(TypeError):
        array_id(values)


@pytest.mark.parametrize("zero", [None, UNKNOWN], ids=["no zero", "zero"])
def test_tensor_id_is_the_identity_of_its_recipe(zero):
    """Files and registrations store this identity, so the names in the recipe cannot change."""
    axis = '{"basis":"b","labels":["x"],"record":"Axis","sector":"s","size":1,"space":"o"}'
    declared = f'{{"kind":"unknown","record":"EnergyZero","text":"{UNKNOWN.text}"}}'
    recipe = (
        f'tcsir.tensor.v1\0{{"axes":[{axis}],"convention":"c","quantity":"q","unit":"fs",'
        f'"values":"{array_id(np.array([2.5]))}","zero":{declared if zero else "null"}}}'
    )
    tensor = Tensor("q", np.array([2.5]), (Axis("o", 1, "b", "s", ("x",)),), "fs", "", "c", zero)
    assert tensor_id(tensor) == hashlib.sha256(recipe.encode()).hexdigest()


# Another value for each field of a tensor. A field of FREE does not change what the numbers mean.
OTHER = {
    "quantity": ["two_body"],
    "data": [np.nextafter(VALUES, 9)],
    "axes": [(ROWS, changed_axis(COLUMNS, name)) for name in CHANGED if name != "size"],
    "unit": ["eV"],
    "convention": ["physicist"],
    "zero": [UNKNOWN, EnergyZero("reference", "another state")],
    "source": ["another file"],
    "reduction": [None, NOT_CHECKED],
}
FREE = {"source", "reduction"}
ONE_CHANGE = [(field.name, value) for field in fields(Tensor) for value in OTHER[field.name]]


@pytest.mark.parametrize(("name", "value"), ONE_CHANGE)
def test_tensor_id_covers_the_meaning_of_the_values(name, value):
    same = tensor_id(coefficient(**{name: value})) == tensor_id(coefficient())
    assert same is (name in FREE)


# --- Reduction --------------------------------------------------------------------------------


def checked(kind="closed"):
    """Declare ``coefficient()`` as checked."""
    evidence = EVIDENCE | {"tolerance": 0.5 if kind == "closed" else 0.125}
    matrix = tensor_id(coefficient())
    return coefficient(reduction=Reduction(kind, **evidence, matrix=matrix))


@pytest.mark.parametrize(
    ("kind", "leakage", "tolerance"), [("closed", 0.0, 0.5), ("leaky", 0.25, 0.125)]
)
def test_reduction_keeps_its_declaration(kind, leakage, tolerance):
    made = Reduction(kind, "", leakage, tolerance, "eV", "full model", "states", "operator")
    assert (made.kind, made.reason, made.leakage, made.tolerance) == (kind, "", leakage, tolerance)
    assert (made.unit, made.model, made.projection) == ("eV", "full model", "states")
    assert made.matrix == "operator"
    assert Reduction(kind, "", leakage, tolerance, "eV", "full model", "states").matrix is None
    values = [getattr(NOT_CHECKED, field.name) for field in fields(Reduction)]
    assert values == ["unknown", "nobody compared it with a full model", *[None] * 6]


@pytest.mark.parametrize("kind", ["", "Closed", "open", None])
def test_reduction_rejects_other_kinds(kind):
    assert rejection(Reduction, kind, "a reason", **EVIDENCE) == "missing_reduction"


@pytest.mark.parametrize("reason", ["", " \n", None])
def test_unknown_reduction_needs_a_reason(reason):
    assert rejection(Reduction, "unknown", reason) == "missing_reason"


@pytest.mark.parametrize("name", [*EVIDENCE, "matrix"])
def test_unknown_reduction_has_no_evidence(name):
    change = {name: EVIDENCE.get(name, "operator")}
    assert rejection(Reduction, "unknown", "a reason", **change) == "missing_evidence"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        *((f.name, None) for f in fields(Reduction) if f.name not in ("kind", "reason", "matrix")),
        ("model", ""),
        ("projection", ""),
        ("unit", "fs"),
    ],
)
@pytest.mark.parametrize("kind", ["closed", "leaky"])
def test_checked_reduction_needs_every_evidence_field(kind, name, value):
    assert rejection(replace, checked(kind).reduction, **{name: value}) == "missing_evidence"


@pytest.mark.parametrize(
    ("kind", "leakage", "tolerance"),
    [
        ("leaky", np.nan, 0.5),
        ("leaky", 0.25, np.nan),
        ("leaky", np.inf, 0.5),
        ("leaky", 0.25, -np.inf),
        ("closed", 0.25, np.inf),
        ("closed", -0.25, 0.5),
    ],
)
def test_reduction_rejects_impossible_numbers(kind, leakage, tolerance):
    evidence = EVIDENCE | {"leakage": leakage, "tolerance": tolerance}
    assert rejection(Reduction, kind, **evidence) == "missing_evidence"


@pytest.mark.parametrize(
    ("leakage", "agrees"), [(0.4, "closed"), (0.5, "closed"), (np.nextafter(0.5, 1), "leaky")]
)
def test_reduction_kind_agrees_with_its_numbers(leakage, agrees):
    evidence = EVIDENCE | {"leakage": leakage}
    assert Reduction(agrees, **evidence).kind == agrees
    (other,) = {"closed", "leaky"} - {agrees}
    assert rejection(Reduction, other, **evidence) == "missing_evidence"


@pytest.mark.parametrize("kind", ["closed", "leaky"])
@pytest.mark.parametrize(("name", "value"), ONE_CHANGE)
def test_declaration_belongs_to_one_tensor(name, value, kind):
    """Without this, changed couplings keep the declaration ``closed``."""
    tensor = checked(kind)
    if name in FREE:
        assert getattr(replace(tensor, **{name: value}), name) == value
    else:
        assert rejection(replace, tensor, **{name: value}) == "missing_evidence"


@pytest.mark.parametrize("unit", ["cm^-1", "eV"])
def test_declaration_has_the_unit_of_its_tensor(unit):
    """The same tolerance is another energy in another unit."""
    tensor = checked()
    other = replace(tensor.reduction, unit=unit)
    assert rejection(replace, tensor, reduction=other) == "missing_evidence"


@pytest.mark.parametrize("copy", [lambda tensor: tensor, deepcopy], ids=["original", "deep copy"])
def test_declaration_does_not_survive_a_forced_change(copy):
    tensor = copy(checked())
    assert tensor_id(tensor) == tensor.reduction.matrix
    tensor.data.flags.writeable = True
    tensor.data[0, 1] += 5.0
    assert tensor_id(tensor) != tensor.reduction.matrix
    assert rejection(replace, tensor) == "missing_evidence"


def test_deep_copy_stays_read_only():
    """An array that NumPy copies is writeable, and a change would keep the declaration."""
    tensor = checked()
    copied = deepcopy({"operator": tensor})["operator"]
    with pytest.raises(ValueError, match="read-only"):
        copied.data[0, 1] += 5.0
    assert copied is tensor


# --- check_axes -------------------------------------------------------------------------------


def test_check_axes_accepts_equal_axes():
    assert check_axes(AXES, tuple(replace(axis) for axis in AXES)) is None
    assert check_axes((), ()) is None


@pytest.mark.parametrize("position", [0, 1])
@pytest.mark.parametrize("name", [field.name for field in fields(Axis)])
def test_check_axes_names_the_field_that_differs(name, position):
    other = list(AXES)
    other[position] = changed_axis(AXES[position], name)
    assert rejection(check_axes, AXES, tuple(other)) == f"axis_{name}"
    assert rejection(check_axes, tuple(other), AXES) == f"axis_{name}"


@pytest.mark.parametrize("first", range(len(CHANGED)))
def test_check_axes_reports_the_first_field(first):
    names = list(CHANGED)[first:]
    other = replace(COLUMNS, **{name: CHANGED[name] for name in names})
    assert rejection(check_axes, AXES, (ROWS, other)) == f"axis_{names[0]}"


@pytest.mark.parametrize("shorter", [(), (ROWS,)], ids=len)
def test_check_axes_rejects_another_number_of_axes(shorter):
    assert rejection(check_axes, AXES, shorter) == "shape"
    assert rejection(check_axes, shorter, AXES) == "shape"


# --- contract ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("first", "second"),
    [(VALUES, WEIGHTS), (VALUES * (1 - 2j), WEIGHTS + 1j * VALUES)],
    ids=["real", "complex"],
)
def test_contract_value(first, second):
    result = energy(coefficient(data=first), moment(data=second)).data
    terms = [first[i, j].item() * second[i, j].item() for i in range(2) for j in range(3)]
    assert result == pytest.approx(sum(terms), rel=1e-14, abs=0)


@pytest.mark.parametrize("unit", ENERGY_UNITS)
@pytest.mark.parametrize("zero", ZEROS, ids=lambda zero: zero.kind)
def test_contract_declares_its_result(unit, zero):
    result = energy(coefficient(unit=unit, zero=zero, reduction=NOT_CHECKED), moment(), unit)
    assert type(result) is Tensor
    assert result.reduction is None  # it describes the operator, not the energy
    assert (result.quantity, result.axes, result.data.shape) == ("total_energy", (), ())
    assert (result.unit, result.zero) == (unit, zero)
    assert (result.source, result.convention) == ("integral file", "")


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (np.int8([100, 100]), np.int8([2, 2]), 400),
        (np.array([True, True]), np.array([True, True]), 2),
        (np.float32([2**24, 1]), np.float32([1, 1]), 2**24 + 1),
    ],
    ids=["int8", "bool", "float32"],
)
def test_contract_does_not_lose_precision(first, second, expected):
    axes = (Axis("orbital", 2),)
    result = energy(coefficient(data=first, axes=axes), moment(data=second, axes=axes))
    assert result.data.item() == expected  # a float32 array would round the expected value too


@pytest.mark.filterwarnings("ignore:overflow")
def test_contract_rejects_an_overflow():
    large = coefficient(data=np.full((2, 3), 1e308))
    assert rejection(energy, large, moment(data=np.full((2, 3), 10.0))) == "non_finite"


@pytest.mark.parametrize("changed", [0, 1], ids=["coefficient", "moment"])
@pytest.mark.parametrize("name", ["space", "sector", "basis", "labels", "convention"])
def test_contract_rejects_one_changed_declaration(name, changed):
    """The shapes are equal, so only the declaration can show the mistake."""
    if name == "convention":
        change, reason = {"convention": "physicist"}, "convention"
    else:
        change, reason = {"axes": (ROWS, changed_axis(COLUMNS, name))}, f"axis_{name}"
    pair = [coefficient(), moment()]
    pair[changed] = replace(pair[changed], **change)
    assert pair[0].data.shape == pair[1].data.shape
    assert rejection(energy, *pair) == reason


@pytest.mark.parametrize(("declared", "expected"), permutations(ENERGY_UNITS, 2))
def test_contract_rejects_another_energy_unit(declared, expected):
    assert rejection(energy, coefficient(unit=declared), moment(), expected) == "unit"


@pytest.mark.parametrize("change", [{"unit": "fs"}, {"unit": "hartree", "zero": REFERENCE}])
def test_contract_rejects_a_moment_with_a_unit(change):
    assert rejection(energy, coefficient(), moment(**change)) == "unit"


# --- Energies ---------------------------------------------------------------------------------


def test_absolute_energies_returns_the_data():
    energies = absolute_energies(coefficient(unit="cm^-1"))
    np.testing.assert_array_equal(energies, VALUES)
    assert not energies.flags.writeable


@pytest.mark.parametrize(
    ("zero", "contracted"), [*product([UNKNOWN, DIFFERENCE], [False, True]), (None, False)]
)
def test_absolute_energies_needs_a_reference(zero, contracted):
    tensor = coefficient(zero=zero, unit="hartree" if zero else "dimensionless")
    if contracted:
        tensor = energy(tensor, moment())
    assert rejection(absolute_energies, tensor) == "unknown_zero"


def test_energy_units_match_scipy():
    constants = scipy.constants.physical_constants
    per_hartree = {
        "hartree": 1.0,
        "eV": constants["Hartree energy in eV"][0],
        "cm^-1": constants["hartree-inverse meter relationship"][0] / 100,
    }
    assert set(ENERGY_UNITS) == set(per_hartree)
    for unit, number in per_hartree.items():
        assert ENERGY_UNITS[unit] * number == pytest.approx(1.0, rel=1e-9, abs=0)


def test_energy_units_cannot_change():
    with pytest.raises(TypeError):
        ENERGY_UNITS["eV"] = 1.0


# --- Sources ----------------------------------------------------------------------------------

SITES = ("s1", "s2", "s3")
SITE_AXES = (Axis("site", 3, "local", "", SITES),) * 2
SITE_VALUES = np.array([[200.0, -87.75, 5.5], [-87.75, 320.0, 30.75], [5.5, 30.75, 0.0]])
# A second reading of the same source. It finds each number by its labels, not by its position.
READING = {
    ("s3", "s2"): 30.75,
    ("s1", "s1"): 200.0,
    ("s2", "s1"): -87.75,
    ("s3", "s3"): 0.0,
    ("s3", "s1"): 5.5,
    ("s2", "s2"): 320.0,
}
FIVE = ("leaky", "full model", "selected states", 0.125, "hartree")


def site_matrix(data=SITE_VALUES, **changes):
    declared = {"axes": SITE_AXES, "unit": "cm^-1", "source": "table 4", "zero": UNKNOWN}
    return Tensor("site_hamiltonian", data, **declared | changes)


def registration():
    read = [[READING.get((a, b), READING.get((b, a))) for b in SITES] for a in SITES]
    values = array_id(np.array(read))
    return SourceRecord("site_hamiltonian", SITE_AXES, "cm^-1", "", UNKNOWN, values)


def moved(*pairs):
    """Exchange elements. A pair of couplings moves on both sides of the diagonal."""
    data = SITE_VALUES.copy()
    for first, second in pairs:
        data[first], data[second] = SITE_VALUES[second], SITE_VALUES[first]
    return data


def test_source_record_holds_the_declarations():
    declared = ("one_body", AXES, "hartree", "chemist", REFERENCE, array_id(VALUES))
    assert SourceRecord.of(coefficient()) == SourceRecord(*declared, reduction=None)
    assert SourceRecord(*declared).reduction is None
    assert SourceRecord.of(checked("leaky")) == SourceRecord(*declared, reduction=FIVE)
    unknown = SourceRecord.of(coefficient(reduction=NOT_CHECKED)).reduction
    assert unknown == ("unknown", None, None, None, None)
    names = [field.name for field in fields(SourceRecord)]
    assert names == "quantity axes unit convention zero values_id reduction".split()


@pytest.mark.parametrize(
    "data",
    [SITE_VALUES, SITE_VALUES.astype(np.float32), np.asfortranarray(SITE_VALUES)],
    ids=["same", "float32", "column order"],
)
def test_check_source_accepts_the_registered_values(data):
    assert check_source(site_matrix(data), registration()) is None


@pytest.mark.parametrize(("name", "value"), ONE_CHANGE)
def test_check_source_compares_every_declaration(name, value):
    record, tensor = SourceRecord.of(coefficient()), coefficient(**{name: value})
    if name == "source" or value is None:
        assert check_source(tensor, record) is None
        return
    reasons = {"unit": "unit", "convention": "convention"}
    if name == "axes":
        (reasons["axes"],) = (
            f"axis_{n}" for n in CHANGED if value == (ROWS, changed_axis(COLUMNS, n))
        )
    assert rejection(check_source, tensor, record) == reasons.get(name, "source_mismatch")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"data": moved([(0, 0), (2, 2)])}, "source_mismatch"),
        ({"data": moved([(0, 1), (1, 2)], [(1, 0), (2, 1)])}, "source_mismatch"),
        ({"data": np.abs(SITE_VALUES)}, "source_mismatch"),
        ({"zero": EnergyZero("reference", UNKNOWN.text)}, "source_mismatch"),
        ({"axes": (Axis("site", 3, "local", "", ("s3", "s2", "s1")),) * 2}, "axis_labels"),
        ({"unit": "eV"}, "unit"),
    ],
    ids=["energies", "couplings", "sign", "zero", "labels", "unit"],
)
def test_check_source_finds_moved_numbers(change, reason):
    """Each wrong matrix has the right shape, and most of them have the right labels."""
    tensor = site_matrix(**change)
    if "data" in change:
        np.testing.assert_array_equal(tensor.data, tensor.data.T)
        assert sorted(np.abs(tensor.data).flat) == sorted(np.abs(SITE_VALUES).flat)
    assert rejection(check_source, tensor, registration()) == reason


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "closed", "leakage": 0.1},
        {"model": "another model"},
        {"projection": "other states"},
        {"tolerance": 0.2},
        None,
    ],
    ids=["kind", "model", "projection", "tolerance", "no reduction"],
)
def test_check_source_compares_the_registered_reduction(change):
    """The numbers are equal, so only the declaration can show that the source says otherwise."""
    tensor = checked("leaky")
    other = replace(tensor, reduction=change and replace(tensor.reduction, **change))
    for given, registered in [(tensor, other), (other, tensor)]:
        with pytest.raises(TcsirError, match="The reduction of") as caught:
            check_source(given, SourceRecord.of(registered))
        assert caught.value.reason == "source_mismatch"
        assert check_source(given, SourceRecord.of(given)) is None


def test_check_source_ignores_what_a_registration_cannot_know():
    """Another BLAS gives another last digit of the leakage."""
    tensor = checked("leaky")
    rounded = replace(tensor.reduction, leakage=float(np.nextafter(0.25, 1)))
    assert rounded != tensor.reduction
    record = SourceRecord.of(tensor)
    assert check_source(replace(tensor, reduction=rounded), record) is None
    record = SourceRecord.of(coefficient(reduction=NOT_CHECKED))
    other = Reduction("unknown", "the full model is not published")
    assert check_source(coefficient(reduction=other), record) is None


ORDER = [
    ("axes", (ROWS, changed_axis(COLUMNS, "labels")), "axis_labels", "Axis 1 has labels"),
    ("unit", "eV", "unit", "The unit of"),
    ("convention", "physicist", "convention", "The convention of"),
    ("quantity", "two_body", "source_mismatch", "The quantity of"),
    ("zero", UNKNOWN, "source_mismatch", "The zero of"),
    ("reduction", NOT_CHECKED, "source_mismatch", "The reduction of"),
    ("data", WEIGHTS, "source_mismatch", "The values_id of"),
]


@pytest.mark.parametrize("first", range(len(ORDER)))
def test_check_source_reports_the_first_difference(first):
    tensor = coefficient(**{name: value for name, value, _, _ in ORDER[first:]})
    _, _, reason, text = ORDER[first]
    with pytest.raises(TcsirError, match=text) as caught:
        check_source(tensor, SourceRecord.of(coefficient()))
    assert caught.value.reason == reason


# --- Files ------------------------------------------------------------------------------------

FILE_VERSION = "tcsir.tensor.v1"


@pytest.fixture
def path(tmp_path):
    return tmp_path / "h.tensor"


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("swapped", [False, True], ids=["native", "swapped"])
@pytest.mark.parametrize("number", sorted(NUMPY_NUMBERS, key=lambda t: t.__name__))
def test_file_keeps_the_array(path, number, swapped, order):
    dtype = np.dtype(number).newbyteorder("S" if swapped else "=")
    data = np.array([[-0.0, 1, 2], [3, 4, 7]])
    if issubclass(number, np.complexfloating):
        data = data * (1 - 2j)
        data[0, 0] = complex(-0.0, -0.0)
    data = np.array(data, dtype=dtype, order=order)
    write_tensor(path, coefficient(data=data))
    found = read_tensor(path).data
    assert (type(found), found.dtype, found.shape) == (np.ndarray, dtype, (2, 3))
    assert found.tobytes() == data.tobytes()
    assert not found.flags.writeable


@pytest.mark.parametrize(
    "make",
    [
        lambda: coefficient(source="table 4\nof γ"),
        lambda: coefficient(reduction=NOT_CHECKED, zero=UNKNOWN),
        lambda: checked("closed"),
        lambda: checked("leaky"),
        lambda: coefficient(unit="eV", zero=DIFFERENCE, convention=""),
        lambda: Tensor("time", 1.5, (), "fs", ""),
        lambda: Tensor("mask", [True, False], (Axis("site", 2),), "dimensionless", "user"),
    ],
    ids=["text", "unknown", "closed", "leaky", "difference", "scalar", "no labels"],
)
def test_file_keeps_every_declaration(path, make):
    tensor = make()
    write_tensor(path, tensor)
    found = read_tensor(path)
    assert type(found) is Tensor
    for field in fields(Tensor):
        again, before = getattr(found, field.name), getattr(tensor, field.name)
        assert repr(again) == repr(before), field.name  # 1 and 1.0 are equal, their texts are not
    assert tensor_id(found) == tensor_id(tensor)


def test_file_form_is_fixed(path):
    """Later versions of the program read these names."""
    tensor = checked("leaky")
    write_tensor(path, tensor)
    meta, arrays = read_sealed(path, FILE_VERSION)
    axes = [
        {
            "space": "orbital",
            "size": 2,
            "basis": "canonical",
            "sector": "alpha",
            "labels": ["a", "b"],
        },
        {"space": "virtual", "size": 3, "basis": "natural", "sector": "beta", "labels": [*"xyz"]},
    ]
    evidence = EVIDENCE | {"tolerance": 0.125, "matrix": tensor_id(tensor)}
    assert meta == {
        "quantity": "one_body",
        "axes": axes,
        "unit": "hartree",
        "source": "integral file",
        "convention": "chemist",
        "zero": {"kind": "reference", "text": REFERENCE.text},
        "reduction": {"kind": "leaky", "reason": ""} | evidence,
    }
    assert list(arrays) == ["data"]


def test_every_changed_byte_is_corrupt(path):
    write_tensor(path, checked())
    content = path.read_bytes()
    assert len(content) > 1000
    for position in range(len(content)):
        damaged = bytearray(content)
        damaged[position] ^= 1
        path.write_bytes(damaged)
        assert rejection(read_tensor, path) == "corrupt", position


@pytest.mark.parametrize("version", ["tcsir.tensor.v2", "tcsir.step.v1", ""])
def test_read_tensor_rejects_another_version(path, version):
    write_tensor(path, coefficient())
    write_sealed(path, version, *read_sealed(path, FILE_VERSION))
    assert rejection(read_tensor, path) == "unknown_version"


FILE_FIELDS = [
    *(((), field.name) for field in fields(Tensor)),
    *((("axes", 1), field.name) for field in fields(Axis)),
    *((("zero",), field.name) for field in fields(EnergyZero)),
    *((("reduction",), field.name) for field in fields(Reduction)),
]


@pytest.mark.parametrize(("place", "name"), FILE_FIELDS)
def test_read_tensor_needs_every_field(path, place, name):
    """A default value would hide that the file declares nothing."""
    write_tensor(path, checked())
    meta, arrays = read_sealed(path, FILE_VERSION)
    record = meta
    for step in place:
        record = record[step]
    del (arrays if name == "data" else record)[name]
    write_sealed(path, FILE_VERSION, meta, arrays)
    with pytest.raises(TcsirError, match=f"'{name}'") as caught:
        read_tensor(path)
    assert caught.value.reason == "missing_field"


def test_read_tensor_checks_the_reduction(path):
    """The digest is valid, but the declaration belongs to other numbers."""
    write_tensor(path, checked())
    meta, _ = read_sealed(path, FILE_VERSION)
    write_sealed(path, FILE_VERSION, meta, {"data": np.nextafter(VALUES, 9)})
    assert rejection(read_tensor, path) == "missing_evidence"


def test_write_tensor_replaces_a_file(path):
    write_tensor(path, coefficient())
    write_tensor(path, moment())
    np.testing.assert_array_equal(read_tensor(path).data, WEIGHTS)


# --- Package ----------------------------------------------------------------------------------


def test_core_exports_the_tensor_interface():
    defined = {
        name
        for module in (tensors, reductions)
        for name, value in vars(module).items()
        if not name.startswith("_") and getattr(value, "__module__", None) == module.__name__
    }
    assert len(defined) == 15
    assert defined | {"ENERGY_UNITS"} <= set(core.__all__)
