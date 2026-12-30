"""Identities decide whether a stored result is reused.

Two recipes that give different results must not share an identity. Two spellings of the same
recipe must share one, or the calculation runs again.
"""

import copy
import hashlib
import json
import pickle
import struct
from collections import Counter, OrderedDict, defaultdict, namedtuple
from dataclasses import dataclass, field, make_dataclass
from datetime import date
from enum import IntEnum
from types import MappingProxyType

import numpy as np
import pytest

from q2m3.tcsir.errors import REASONS, TcsirError
from q2m3.tcsir.recipes import canonical, recipe_id, typed

SPECIFIED_REASONS = """
corrupt unknown_version missing_step missing_field state_mismatch request_mismatch
software_mismatch locked not_converged batch_conflict duplicate_key duplicate_time non_finite
shape unknown_unit unit convention axis_space axis_sector axis_basis axis_size axis_labels
missing_zero missing_reason unknown_zero source_mismatch method_conflict missing_reduction
missing_evidence not_closed invalid_projection
""".split()
KINDS = ("problem", "request", "task", "function", "needs", "tensor", "models")
NON_FINITE = (float("nan"), float("inf"), float("-inf"))
MATRIX = np.array([[1.0, 2.0], [3.0, 4.0]])

NUMPY_TYPES = sorted(set(np.sctypeDict.values()), key=lambda t: t.__name__)
NUMPY_REALS = {
    t
    for t in NUMPY_TYPES
    if t.__module__ == "numpy"  # JAX registers more floating types, for example float8_e5m2
    and issubclass(t, np.bool_ | np.integer | np.floating)
    and not issubclass(t, np.longdouble | np.timedelta64)
}


@dataclass
class Atom:
    symbol: str
    position: tuple
    name: object = "label"


@dataclass
class Cage:
    name: str
    atoms: list


@dataclass
class Record:
    a: int = 1


Site = make_dataclass("Site", ["symbol", "position", "name"])


def text(value, omit=None):
    """JSON text, because ``==`` joins 1, 1.0 and True."""
    return json.dumps(canonical(value, omit))


def task_id(value):
    return recipe_id("task", typed(value))


# --- Errors -----------------------------------------------------------------------------------


def test_reasons_match_the_specification():
    assert len(SPECIFIED_REASONS) == 31
    assert set(REASONS) == set(SPECIFIED_REASONS)
    assert isinstance(REASONS, frozenset)


@pytest.mark.parametrize("reason", SPECIFIED_REASONS)
def test_error_carries_reason_and_message(reason):
    error = TcsirError(reason, "the file is short")
    assert isinstance(error, ValueError)
    assert error.reason == reason
    assert str(error) == f"{reason}: the file is short"


@pytest.mark.parametrize(
    "duplicate",
    [copy.copy, copy.deepcopy, lambda e: pickle.loads(pickle.dumps(e))],
    ids=["copy", "deepcopy", "pickle"],
)
def test_error_survives_copy_and_pickle(duplicate):
    error = TcsirError("corrupt", "a: b: c")
    again = duplicate(error)
    assert (type(again), again.reason, str(again)) == (TcsirError, "corrupt", "corrupt: a: b: c")


@pytest.mark.parametrize("reason", ["other", "", "Corrupt"])
def test_unregistered_reason_is_rejected(reason):
    with pytest.raises(ValueError) as caught:
        TcsirError(reason, "text")
    assert type(caught.value) is ValueError


# --- canonical --------------------------------------------------------------------------------

EQUAL = {
    "int, float": (1, 1.0),
    "negative int, float": (-3, -3.0),
    "signed zeros": (0.0, -0.0),
    "zero, negative zero": (0, -0.0),
    "signed zeros in arrays": (np.array([0.0, 1.0]), np.array([-0.0, 1.0])),
    "memory order": (MATRIX, np.asfortranarray(MATRIX)),
    "strided view": (MATRIX, np.repeat(MATRIX, 2, axis=1)[:, ::2]),
    "byte order": (MATRIX, MATRIX.astype(">f8")),
    "byte order of integers": (np.array([1, 258]), np.array([1, 258], dtype=">i4")),
    "array, list": (MATRIX, [[1, 2], [3, 4]]),
    "tuple, list": ((1, 2), [1, 2]),
    "numpy scalar, number": (np.float64(0.1), 0.1),
    "numpy integer, number": (np.int32(7), 7),
    "numpy bool, bool": (np.True_, True),
    "numpy string, string": (np.array(["O", "H"]), ["O", "H"]),
    "0-d array, number": (np.array(2.5), 2.5),
    "insertion order": ({"b": 1, "a": 2}, {"a": 2, "b": 1}),
    "mapping type": ({"a": 1}, MappingProxyType({"a": 1})),
}

DIFFERENT = {
    "transposed": (MATRIX, MATRIX.T),
    "shape": (np.arange(6).reshape(2, 3), np.arange(6).reshape(3, 2)),
    "seed 2**53, 2**53 + 1": (2**53, 2**53 + 1),
    "last bit": (0.1, np.nextafter(0.1, 1.0)),
    "bool, int": (True, 1),
    "None, False": (None, False),
    "string, int": ("1", 1),
    "order of a list": ([1, 2], [2, 1]),
    "key": ({"a": 1}, {"b": 1}),
    "record type": (Atom("O", ()), Site("O", (), "label")),
}


@pytest.mark.parametrize("pair", EQUAL.values(), ids=EQUAL)
def test_canonical_joins_equal_values(pair):
    first, second = pair
    assert text(first) == text(second)


@pytest.mark.parametrize("pair", DIFFERENT.values(), ids=DIFFERENT)
def test_canonical_separates_different_values(pair):
    first, second = pair
    assert text(first) != text(second)


@pytest.mark.parametrize("sign", [1, -1])
def test_canonical_joins_whole_floats_only_below_2_to_53(sign):
    below, limit = canonical(sign * float(2**53 - 1)), canonical(sign * float(2**53))
    assert type(below) is int and below == sign * (2**53 - 1)
    assert type(limit) is float and limit == sign * 2**53


def test_canonical_form():
    value = {
        9: [None, True, np.array([[1, 2]])],
        10: Atom("O", (0.0, -0.0, 1.5)),
        "b": {"y": "é", "x": 2.0},
    }
    assert text(value) == (
        '{"10": {"name": "label", "position": [0, 0, 1.5], "record": "Atom", "symbol": "O"}, '
        '"9": [null, true, [[1, 2]]], "b": {"x": 2, "y": "\\u00e9"}}'
    )


def test_canonical_includes_every_field():
    """A field that is added later must change the identity without a second edit."""
    cls = make_dataclass(
        "Settings",
        [
            ("required", int),
            ("default", int, 1),
            ("hidden", int, field(default=1, repr=False, compare=False)),
            ("computed", int, field(default=1, init=False)),
        ],
    )
    reference = text(cls(1))
    for name in cls.__dataclass_fields__:
        changed = cls(1)
        setattr(changed, name, 2)
        assert text(changed) != reference, name


def test_canonical_omits_only_registered_fields():
    unsupported = object()  # an omitted value must not even be converted
    atom = Atom("O", (1,), unsupported)
    record = '{"position": [1], "record": "Atom", "symbol": "O"}'
    omit = {"Atom": ("name",)}
    assert text(atom, omit) == record
    assert text([atom], omit) == f"[{record}]"
    assert text((atom,), omit) == f"[{record}]"
    assert text({"k": atom}, omit) == f'{{"k": {record}}}'
    # Cage.name is not registered, so it stays.
    cage = Cage("c", [atom])
    assert text(cage, omit) == f'{{"atoms": [{record}], "name": "c", "record": "Cage"}}'


@pytest.mark.parametrize("names", ["label", "labels", ""])
def test_canonical_rejects_a_single_string_in_omit(names):
    """``in`` finds ``lab`` inside ``label``, and two recipes would share an identity."""
    atoms = [make_dataclass("Site", ["lab", "label"])(number, "x") for number in (1, 2)]
    for value in (atoms[0], atoms, {"a": (atoms[1],)}):
        with pytest.raises(TypeError, match=f"fields of Site.* not the single string '{names}'"):
            canonical(value, {"Site": names})
    assert text(atoms[0], {"Site": ("label",)}) != text(atoms[1], {"Site": ("label",)})


@pytest.mark.parametrize("kind", [tuple, list, set, frozenset, dict.fromkeys])
def test_canonical_accepts_collections_in_omit(kind):
    atom = make_dataclass("Site", ["lab", "label"])(1, "x")
    assert text(atom, {"Site": kind(["label"])}) == '{"lab": 1, "record": "Site"}'
    assert text(atom, {"Site": kind([])}) == text(atom)
    assert text(Record(), {"Site": kind(["label"])}) == text(Record())


@pytest.mark.parametrize("number", NON_FINITE, ids=str)
def test_canonical_rejects_non_finite(number):
    values = (
        number,
        np.float32(number),
        np.array([1.0, number]),
        [1.0, [number]],
        {"a": {"b": number}},
        Atom("O", (number,)),
    )
    for value in values:
        with pytest.raises(TcsirError) as caught:
            canonical(value)
        assert caught.value.reason == "non_finite"


def accepted_numpy_types(function):
    """Types that ``function`` accepts. Every other type must raise TypeError in both forms."""
    accepted = set()
    for numpy_type in NUMPY_TYPES:
        array = np.zeros(1, dtype=numpy_type)
        forms = [array] + ([array[0]] if isinstance(array[0], np.generic) else [])
        outcomes = set()
        for form in forms:
            try:
                function(form)
                outcomes.add("accepted")
            except TypeError:
                outcomes.add("TypeError")
        assert len(outcomes) == 1, numpy_type
        if outcomes == {"accepted"}:
            accepted.add(numpy_type)
    return accepted


OTHER_ARRAYS = {
    "nanoseconds": np.array(["2026-01-01"], dtype="datetime64[ns]"),
    "nanosecond scalar": np.datetime64(1, "ns"),
    "duration": np.array([1], dtype="timedelta64[ns]"),
    "structured": np.zeros(1, dtype=[("a", "f8")]),
    "objects": np.array([1, "a"], dtype=object),
}


@pytest.mark.parametrize("value", OTHER_ARRAYS.values(), ids=OTHER_ARRAYS)
@pytest.mark.parametrize("function", [canonical, typed])
def test_other_arrays_are_rejected(function, value):
    with pytest.raises(TypeError):
        function(value)


def test_canonical_accepts_only_listed_numpy_types():
    assert accepted_numpy_types(canonical) == NUMPY_REALS | {np.str_}


OTHER_VALUES = {
    "bytes": b"a",
    "set": {1},
    "object": object(),
    "class": int,
    "record class": Atom,
    "function": text,
    "date": date(2026, 1, 1),
    "iterator": iter([1]),
}


@pytest.mark.parametrize(
    "value", [*OTHER_VALUES.values(), 1j], ids=[*OTHER_VALUES, "complex number"]
)
def test_canonical_rejects_other_types(value):
    for form in (value, [value], {"a": value}):
        with pytest.raises(TypeError):
            canonical(form)


def test_canonical_rejects_keys_that_merge():
    with pytest.raises(TypeError):
        canonical({1: "a", "1": "b"})


NAMED_RECORD = {
    "first": ["record", "x"],
    "last": ["x", "record"],
    "not compared": ["x", ("record", str, field(compare=False, repr=False))],
}


@pytest.mark.parametrize("name", NAMED_RECORD)
def test_canonical_rejects_a_field_named_record(name):
    """Its value would replace the name of the class, and two classes would share an identity."""
    value = make_dataclass("Run", NAMED_RECORD[name])(**{"record": "Atom", "x": 1})
    for form in (value, [value], {"a": value}):
        with pytest.raises(TypeError, match="Run cannot have a field with the name 'record'"):
            canonical(form)


def test_similar_names_are_accepted():
    value = make_dataclass("Run", ["records", "Record"])("r", 1)
    expected = {"record": "Run", "records": "r", "Record": 1}
    assert canonical(value) == canonical(expected) == expected
    first, second = (make_dataclass(name, ["record"])("r") for name in ("First", "Second"))
    assert typed(first) != typed(second)
    assert recipe_id("task", typed(first)) != recipe_id("task", typed(second))


# --- typed ------------------------------------------------------------------------------------


def twin_of(module):
    cls = make_dataclass("Twin", ["a"])
    cls.__module__ = module
    return cls(1)


OBSERVABLE = {
    # The nine pairs of the acceptance criterion.
    "tuple, list": ((0, 1), [0, 1]),
    "list, array": ([1, 2], np.array([1, 2])),
    "int, float": (1, 1.0),
    "float64, float32": (np.zeros(2), np.zeros(2, dtype=np.float32)),
    "signed zeros": (0.0, -0.0),
    "type of a key": ({1: 0}, {"1": 0}),
    "order of a mapping": ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
    "record, its mapping": (Record(), {"record": "Record", "a": 1}),
    "shape": (np.zeros((2, 3)), np.zeros((3, 2))),
    # Signed zeros in every place that can hold one.
    "real part": (complex(0.0, 1.0), complex(-0.0, 1.0)),
    "imaginary part": (complex(1.0, 0.0), complex(1.0, -0.0)),
    "both parts": (complex(0.0, -0.0), complex(-0.0, -0.0)),
    "numpy scalar zeros": (np.float64(0.0), np.float64(-0.0)),
    "array zeros": (np.zeros(2), -np.zeros(2)),
    "nested zeros": ({"a": [(0.0,)]}, {"a": [(-0.0,)]}),
    # Other types and values.
    "bool, int": (True, 1),
    "float, numpy float": (1.0, np.float64(1.0)),
    "numpy scalar, 0-d array": (np.float64(1.0), np.array(1.0)),
    "byte order of zeros": (np.zeros(2, dtype="<f8"), np.zeros(2, dtype=">f8")),
    "empty shapes": (np.zeros((0, 2)), np.zeros((0, 3))),
    "dict, proxy": ({"a": 1}, MappingProxyType({"a": 1})),
    "last element": (np.array([1.0, 2.0]), np.array([1.0, 3.0])),
    "transposed": (MATRIX, MATRIX.T),
    "field value": (Record(1), Record(2)),
    "module of a record": (twin_of("first"), twin_of("second")),
}


@pytest.mark.parametrize("pair", OBSERVABLE.values(), ids=OBSERVABLE)
def test_typed_separates_what_a_function_can_observe(pair):
    first, second = pair
    assert task_id(first) != task_id(second)


SAME = {
    "memory order": (MATRIX, np.asfortranarray(MATRIX)),
    "strided view": (MATRIX, np.repeat(MATRIX, 2, axis=1)[:, ::2]),
    "record": (Record(5), Record(5)),
    "nested": tuple({"a": [(1.5, np.arange(3))], 2: "s"} for _ in range(2)),
}


@pytest.mark.parametrize("pair", SAME.values(), ids=SAME)
def test_typed_joins_equal_values(pair):
    first, second = pair
    assert task_id(first) == task_id(second)


def test_typed_form():
    def digest(layout, *numbers):
        return hashlib.sha256(struct.pack(layout, *numbers)).hexdigest()

    value = {
        "z": [None, True, 2**60, "s", 0.1, complex(1.0, -0.0)],
        1: (np.array([[1.0, 2.0]]), np.float32(0.5), MappingProxyType({2.0: Atom("O", ())})),
    }
    numbers = [None, True, 2**60, "s", {"float": "0.1"}, {"complex": ["1.0", "-0.0"]}]
    fields = [["symbol", "O"], ["position", {"tuple": []}], ["name", "label"]]
    others = [
        {"ndarray": ["<f8", [1, 2], digest("<2d", 1.0, 2.0)]},
        {"float32": ["<f4", [], digest("<f", 0.5)]},
        {"mappingproxy": [[{"float": "2.0"}, {f"{__name__}.Atom": fields}]]},
    ]
    assert typed(value) == {"dict": [["z", {"list": numbers}], [1, {"tuple": others}]]}
    assert json.loads(json.dumps(typed(value))) == typed(value)


EXACT_BASES = (int, float, complex, str, dict, tuple, list, np.ndarray)
SEALED_BASES = (type(None), bool, MappingProxyType)
NUMPY_NUMBERS = NUMPY_REALS | {np.complex64, np.complex128}


def instance(cls):
    if issubclass(cls, np.ndarray):
        return np.zeros(1).view(cls)
    # Without an argument, NumPy returns the plain scalar for a subclass.
    made = cls(1) if issubclass(cls, np.generic) else cls()
    assert type(made) is cls
    return made


@pytest.mark.parametrize(
    "base",
    [*EXACT_BASES, *sorted(NUMPY_NUMBERS - {np.bool_}, key=lambda t: t.__name__)],
    ids=lambda t: t.__name__,
)
def test_typed_rejects_every_subclass(base):
    """A subclass can hold content that the JSON form does not show."""
    # np.bool_ is left out: a call of its subclass returns a plain np.bool_.
    typed(instance(base))
    plain = type("Sub", (base,), {})
    record = dataclass(eq=False)(type("Sub", (base,), {}))
    for cls in (plain, record):
        with pytest.raises(TypeError):
            typed(instance(cls))


@pytest.mark.parametrize("base", SEALED_BASES, ids=lambda t: t.__name__)
def test_types_without_a_subclass_test_cannot_have_one(base):
    with pytest.raises(TypeError):
        type("Sub", (base,), {})


Point = namedtuple("Point", "x y")
Level = IntEnum("Level", "LOW")
LIBRARY_SUBCLASSES = {
    "namedtuple": Point(1, 2),
    "masked array": np.ma.array([1.0, 3.0], mask=[0, 1]),
    "defaultdict": defaultdict(int),
    "Counter": Counter(),
    "OrderedDict": OrderedDict(),
    "IntEnum": Level.LOW,
    "longdouble": np.longdouble(1),
    "longdouble array": np.zeros(1, dtype=np.longdouble),
}


@pytest.mark.parametrize("value", LIBRARY_SUBCLASSES.values(), ids=LIBRARY_SUBCLASSES)
def test_typed_rejects_library_subclasses(value):
    for form in (value, [value], {"a": (value,)}, Atom("O", (), value)):
        with pytest.raises(TypeError):
            typed(form)


@pytest.mark.parametrize(
    "mapping",
    [defaultdict(int), Counter(), OrderedDict()],
    ids=lambda m: type(m).__name__,
)
def test_typed_rejects_a_proxy_of_a_subclass(mapping):
    """The proxy type is exact, but a default factory behind it still changes lookups."""
    with pytest.raises(TypeError):
        typed(MappingProxyType(mapping))


def test_typed_accepts_only_exact_numpy_numbers():
    assert accepted_numpy_types(typed) == NUMPY_NUMBERS


@pytest.mark.parametrize("number", NON_FINITE, ids=str)
def test_typed_rejects_non_finite(number):
    values = (
        number,
        complex(1.0, number),
        np.float32(number),
        np.array([1.0, number]),
        np.array([1.0, complex(1.0, number)]),
        [1.0, (number,)],
        {number: 1},
        Atom("O", (), number),
    )
    for value in values:
        with pytest.raises(TcsirError) as caught:
            typed(value)
        assert caught.value.reason == "non_finite"


@pytest.mark.parametrize("value", OTHER_VALUES.values(), ids=OTHER_VALUES)
def test_typed_rejects_other_types(value):
    for form in (value, [value], {"a": value}):
        with pytest.raises(TypeError):
            typed(form)


# --- recipe_id --------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_recipe_id_is_the_tagged_digest(kind):
    """The expected JSON is written by hand: a changed form makes every stored result unusable."""
    line = f'tcsir.{kind}.v1\0{{"a":[1,0.5],"b":"\\u00e9"}}'
    expected = hashlib.sha256(line.encode("ascii")).hexdigest()
    assert recipe_id(kind, {"b": "é", "a": (1.0, 0.5)}) == expected


def test_recipe_id_separates_adjacent_large_seeds():
    assert recipe_id("request", {"seed": 2**53}) != recipe_id("request", {"seed": 2**53 + 1})


@pytest.mark.parametrize("kind", ["array", "Problem", ""])
def test_recipe_id_accepts_only_the_seven_kinds(kind):
    with pytest.raises(ValueError):
        recipe_id(kind, {})
