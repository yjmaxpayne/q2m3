"""Import of site matrices, the changes that the exciton model makes to them, and their propagation.

The registered values come from ``exciton_sources``, which does not use the import. The matrices of
the closure tests are built from their blocks, so the leakage is known without the check. The
expected populations come from matrix exponentials with their own constants.
"""

import csv
import inspect
import json
import os
import pickle
import re
import subprocess
import sys
from collections import Counter
from dataclasses import fields, replace
from functools import partial
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import physical_constants
from scipy.linalg import eigh, expm

from q2m3 import exciton, tcsir
from q2m3.exciton import (
    assemble,
    controlled_phase,
    declare,
    import_site_matrix,
    operators_id,
    propagate,
    sequence_reduction,
    shift_sites,
    site_axes,
)
from q2m3.tcsir import (
    ENERGY_UNITS,
    Axis,
    EnergyZero,
    Execution,
    Reduction,
    Result,
    Snapshot,
    SourceRecord,
    Task,
    TaskStore,
    TcsirError,
    Tensor,
    check_closure,
    check_source,
    tensor_id,
)

from . import exciton_sources as sources
from .tcsir.test_import_rules import allowed, targets

FMO_2013 = Path(__file__).parent / "data" / "fmo_2013.csv"
EV = physical_constants["Hartree energy in eV"][0]
CM = physical_constants["hartree-inverse meter relationship"][0] / 100
PER_HARTREE = {"hartree": 1.0, "eV": EV, "cm^-1": CM}


def rejection(function, *args, **kwargs):
    with pytest.raises(TcsirError) as caught:
        function(*args, **kwargs)
    return caught.value


# --- Data of the 2013 paper -------------------------------------------------------------------


def read_table(path):
    """Read the energies and the couplings of a long table, each with its unit."""
    if not path.exists():
        pytest.skip(f"{path.name} is missing")
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    labels = [row["bra"] for row in rows if row["bra"] == row["ket"]]
    parts = {}
    for name, diagonal in (("site_energies", True), ("site_couplings", False)):
        part = [row for row in rows if (row["bra"] == row["ket"]) is diagonal]
        matrix = np.zeros((len(labels), len(labels)))
        for row in part:
            i, j = labels.index(row["bra"]), labels.index(row["ket"])
            matrix[i, j] = matrix[j, i] = float(row["value"])
        (unit,) = {row["unit"] for row in part}
        parts[name] = matrix, labels, unit
    return parts


REGISTERED = {
    "site_energies": sources.fmo_2013_energies(),
    "site_couplings": sources.fmo_2013_couplings(),
}
ZEROS = {"site_energies": sources.GROUND_STATE, "site_couplings": sources.COUPLING_ZERO}


@pytest.fixture
def fmo_2013():
    """Return the import arguments of both quantities."""
    return {
        name: {
            "matrix": matrix,
            "labels": labels,
            "unit": unit,
            "zero": ZEROS[name],
            "source": f"2013 paper, {name}",
            "record": REGISTERED[name],
            "quantity": name,
        }
        for name, (matrix, labels, unit) in read_table(FMO_2013).items()
    }


def test_missing_table_is_a_skip(tmp_path):
    """A run without the data must not count as passed."""
    with pytest.raises(pytest.skip.Exception, match="absent.csv is missing"):
        read_table(tmp_path / "absent.csv")


def test_registration_does_not_use_the_import():
    """A registration that the import computes would repeat each mistake of the import."""
    found = list(targets(Path(sources.__file__).read_text(), sources.__package__))
    assert "q2m3.tcsir.SourceRecord" in found
    assert [target for target in found if not allowed(target)] == []


@pytest.mark.parametrize("name", REGISTERED)
def test_fmo_2013_import_keeps_the_source(fmo_2013, name):
    given = fmo_2013[name]
    tensor = import_site_matrix(**given)
    assert SourceRecord.of(tensor) == REGISTERED[name]
    assert np.array_equal(tensor.data, given["matrix"])
    assert (tensor.source, tensor.reduction) == (given["source"], None)


def exchanged(items, i, j):
    items = list(items)
    items[i], items[j] = items[j], items[i]
    return items


@pytest.mark.parametrize("name", REGISTERED)
@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda given: {"labels": exchanged(given["labels"], 0, 7)}, "axis_labels"),
        (lambda given: {"unit": "hartree"}, "unit"),
        (lambda given: {"zero": EnergyZero("unknown", given["zero"].text)}, "source_mismatch"),
        (lambda given: {"zero": EnergyZero(given["zero"].kind, "vacuum")}, "source_mismatch"),
        (lambda given: {"zero": None}, "missing_zero"),
        (lambda given: {"quantity": "effective_hamiltonian"}, "source_mismatch"),
        (lambda given: {"reason": "no full model"}, "source_mismatch"),
    ],
    ids=["labels", "unit", "zero kind", "zero text", "no zero", "quantity", "reduction"],
)
def test_fmo_2013_rejects_a_changed_declaration(fmo_2013, name, change, reason):
    given = fmo_2013[name]
    assert rejection(import_site_matrix, **given | change(given)).reason == reason


def test_fmo_2013_rejects_moved_values(fmo_2013):
    """The labels stay correct, so only a comparison of the values can find these mistakes."""
    unseen = []
    for name, given in fmo_2013.items():
        matrix = given["matrix"]
        for i, j in combinations(range(8), 2):
            order = exchanged(range(8), i, j)
            moved = matrix[np.ix_(order, order)]
            if np.array_equal(moved, matrix):
                unseen.append((name, i, j))
                continue
            error = rejection(import_site_matrix, **given | {"matrix": moved})
            assert error.reason == "source_mismatch"
    assert unseen == [("site_energies", 1, 3)]  # both energies are 1.510 eV

    given = fmo_2013["site_couplings"]
    changed = 0
    for a, b in combinations(combinations(range(8), 2), 2):
        moved = given["matrix"].copy()
        moved[a], moved[b] = moved[b], moved[a]
        moved[a[::-1]], moved[b[::-1]] = moved[a], moved[b]
        if moved[a] != moved[b]:
            changed += 1
            error = rejection(import_site_matrix, **given | {"matrix": moved})
            assert error.reason == "source_mismatch"
    assert changed > 300


# --- Closure check of an import ---------------------------------------------------------------

LABELS = ("left", "middle", "right")
UNKNOWN_ZERO = EnergyZero("unknown", "random numbers")
RNG = np.random.default_rng(20261230)


def random_complex(*shape):
    return RNG.normal(size=shape) + 1j * RNG.normal(size=shape)


UNITARY = np.linalg.qr(random_complex(5, 5))[0]
SELECTED, OTHERS = UNITARY[:, [0, 2, 3]], UNITARY[:, [1, 4]]
SITES = np.array([[120, 30 - 40j, 5j], [30 + 40j, -70, 11], [-5j, 11, 260]])
FULL_AXES = tuple(Axis("full", 5, f"full-{side}") for side in ("bra", "ket"))


def model(leakage, unit="cm^-1"):
    """Return the sites, the full operator and the projection. ``leakage`` is in cm^-1."""
    out = leakage * np.outer(OTHERS[:, 0], SELECTED[:, 1].conj())
    full = SELECTED @ SITES @ SELECTED.conj().T + 90 * OTHERS @ OTHERS.conj().T + out + out.conj().T
    scale = PER_HARTREE[unit] / CM
    basis_axes = (FULL_AXES[1], Axis("single-excitation", 3, "site-ket", "", LABELS))
    return (
        SITES * scale,
        Tensor("full_hamiltonian", full * scale, FULL_AXES, unit, "test", zero=UNKNOWN_ZERO),
        Tensor("projection", SELECTED, basis_axes, "dimensionless", "test"),
    )


def import_model(leakage, declared, unit="cm^-1", **changes):
    """Import the sites of ``model``. ``declared`` is the registered reduction."""
    sites, full, basis = model(leakage, unit)
    table = {pair: sites[LABELS.index(pair[0]), LABELS.index(pair[1])] for pair in PAIRS}
    record = sources.register("effective_hamiltonian", table, LABELS, unit, UNKNOWN_ZERO, declared)
    given = {"full": full, "basis": basis, "quantity": "effective_hamiltonian"} | changes
    return import_site_matrix(sites, LABELS, unit, UNKNOWN_ZERO, "test", record, **given)


PAIRS = list(product(LABELS, repeat=2))


def evidence(kind, leakage=0.0, tolerance=None, unit="cm^-1"):
    """Return the registered reduction. The default tolerance is compared bit by bit."""
    _, full, basis = model(leakage, unit)
    if tolerance is None:
        tolerance = 1e-6 * (ENERGY_UNITS["cm^-1"] / ENERGY_UNITS[unit])
    return (kind, tensor_id(full), tensor_id(basis), tolerance, unit)


def test_site_axes_name_every_position():
    axes = site_axes(label for label in LABELS)
    assert axes == tuple(
        Axis("single-excitation", 3, basis, "", LABELS) for basis in ("site-bra", "site-ket")
    )


def import_with_labels(labels):
    record = SourceRecord.of(energies())
    return import_site_matrix(ENERGIES, labels, "eV", UNKNOWN_ZERO, "test", record, "h")


@pytest.mark.parametrize("labels", ["abc", "ab", "a", ""])
@pytest.mark.parametrize("function", [site_axes, import_with_labels])
def test_site_labels_cannot_be_a_single_string(function, labels):
    """The letters would become the names of the sites."""
    with pytest.raises(TypeError, match=f"not the single string '{labels}'"):
        function(labels)


def compare_with_reduction(reduction):
    tensor = energies()
    check_source(tensor, replace(SourceRecord.of(tensor), reduction=reduction))


def task(reads=()):
    return Task("kind", "method", "1", None, None, reads)


# Each parameter that takes several names, with a call that gives it one value.
NAMES = {
    "Axis.labels": lambda names: Axis("site", 3, labels=names),
    "SourceRecord.reduction": compare_with_reduction,
    "Task.reads": lambda names: task(((task(), names),)),
    "TaskStore.plan.needs": lambda names: TaskStore().plan(task(), names),
    "TaskStore.run.needs": lambda names: TaskStore().run(task(), names),
    "canonical.omit": lambda names: tcsir.canonical(UNKNOWN_ZERO, {"EnergyZero": names}),
    "import_site_matrix.labels": import_with_labels,
    "site_axes.labels": site_axes,
}


def public_calls():
    """Return the public functions, classes and methods of the core and of this model by name."""
    found = {name: getattr(tcsir, name) for name in tcsir.__all__}
    for name, value in vars(exciton).items():
        if getattr(value, "__module__", None) == exciton.__name__ and name[0] != "_":
            found[name] = value
    for name, value in list(found.items()):
        if inspect.isclass(value):
            found |= {f"{name}.{n}": getattr(value, n) for n in vars(value) if n[0] != "_"}
    return {name: value for name, value in found.items() if callable(value)}


def test_parameters_for_names_are_registered():
    """A new parameter of this kind must also say what it does with one string."""
    several = re.compile(r"\b(Iterable|Sequence|Collection|Set|tuple|list|set|frozenset)\[str\b")
    found = {
        f"{name}.{parameter.name}"
        for name, value in public_calls().items()
        for parameter in inspect.signature(value).parameters.values()
        if several.search(str(parameter.annotation))
    }
    # ``plan`` makes the records ``Planned``. A caller only reads them.
    assert found == {*NAMES, "Planned.needs"}


@pytest.mark.parametrize("name", NAMES)
def test_one_string_is_not_a_collection_of_names(name):
    with pytest.raises((TypeError, TcsirError)) as caught:
        NAMES[name]("abc")
    if name == "SourceRecord.reduction":  # a comparison, so another value is a mismatch
        assert caught.value.reason == "source_mismatch"
    else:
        assert "not the single string 'abc'" in str(caught.value)


@pytest.mark.parametrize("kind, leakage", [("closed", 0.0), ("leaky", 12.5)])
def test_import_declares_the_closure(kind, leakage):
    tensor = import_model(leakage, evidence(kind, leakage))
    _, full, basis = model(leakage)
    found = tensor.reduction
    assert found.leakage == pytest.approx(leakage, rel=1e-12, abs=1e-10)
    assert found == Reduction(
        kind,
        leakage=found.leakage,
        tolerance=1e-6,
        unit="cm^-1",
        model=tensor_id(full),
        projection=tensor_id(basis),
        matrix=tensor_id(tensor),
    )
    assert np.array_equal(tensor.data, SITES)


@pytest.mark.parametrize("unit", PER_HARTREE)
@pytest.mark.parametrize("kind, leakage", [("closed", 0.5e-6), ("leaky", 2e-6)])
def test_default_tolerance_does_not_depend_on_the_unit(unit, kind, leakage):
    found = import_model(leakage, evidence(kind, leakage, unit=unit), unit).reduction
    assert found.kind == kind
    assert found.tolerance == pytest.approx(1e-6 * PER_HARTREE[unit] / CM, rel=1e-9, abs=0)


def test_import_uses_the_given_tolerance():
    assert import_model(12.5, evidence("closed", 12.5, 13.0), tolerance=13.0).reduction.leakage > 12
    # A tolerance of zero is a value. The rounding of the projection is then a leakage or an error.
    error = rejection(import_model, 0.0, evidence("closed", 0.0, 0.0), tolerance=0.0)
    assert error.reason == "source_mismatch" and "projected operator" in str(error)


def test_import_with_a_reason_only():
    nothing = {"full": None, "basis": None}
    unknown = ("unknown", None, None, None, None)
    tensor = import_model(0.0, unknown, **nothing, reason="no full model")
    assert tensor.reduction == Reduction("unknown", "no full model")
    assert rejection(import_model, 0.0, unknown, **nothing, reason="").reason == "missing_reason"


def test_closure_check_has_priority_over_a_reason():
    tensor = import_model(12.5, evidence("leaky", 12.5), reason="nobody checked it")
    assert (tensor.reduction.kind, tensor.reduction.reason) == ("leaky", "")


@pytest.mark.parametrize("missing", ["full", "basis"])
def test_import_needs_both_parts_of_the_evidence(missing):
    """The registration has no reduction, so nothing else finds the forgotten check."""
    error = rejection(import_model, 0.0, None, **{missing: None})
    assert error.reason == "missing_evidence"


def test_import_compares_the_source_before_the_closure():
    """A wrong source must not be reported as a wrong projection."""
    _, _, basis = model(0.0)
    stretched = {"basis": replace(basis, data=2 * basis.data)}
    assert rejection(import_model, 0.0, None, **stretched).reason == "invalid_projection"
    error = rejection(import_model, 0.0, None, **stretched, quantity="other")
    assert error.reason == "source_mismatch"


def test_import_compares_the_registered_reduction():
    correct = evidence("leaky", 12.5)
    others = ("closed", "0" * 64, "1" * 64, 2e-6, "eV")
    wrong = [(*correct[:i], other, *correct[i + 1 :]) for i, other in enumerate(others)]
    assert import_model(12.5, correct).reduction.kind == "leaky"
    for registered in [*wrong, None]:
        error = rejection(import_model, 12.5, registered)
        assert error.reason == "source_mismatch"
        assert "The reduction of" in str(error)


# --- Changes of the operators -----------------------------------------------------------------


def site_tensor(quantity, data, unit, zero, source="test", labels=LABELS):
    return Tensor(quantity, data, site_axes(labels), unit, source, zero=zero)


ENERGIES = np.array([[1.5, 0.25, 0], [0.25, 1.75, 0.5], [0, 0.5, 2.25]])
COUPLINGS = np.array([[8, -87.5, 4], [-87.5, 16, 29.5], [4, 29.5, 32]])


def energies(unit="eV", data=ENERGIES, **changes):
    return site_tensor("site_energies", data, unit, sources.GROUND_STATE, "figure", **changes)


def couplings(unit="cm^-1", data=COUPLINGS, zero=sources.COUPLING_ZERO):
    return site_tensor("site_couplings", data, unit, zero, "table")


@pytest.mark.parametrize("units", product(PER_HARTREE, repeat=2))
def test_assemble_converts_each_unit_once(units):
    found = assemble(energies(units[0]), couplings(units[1])).data
    expected = ENERGIES / PER_HARTREE[units[0]] + COUPLINGS / PER_HARTREE[units[1]]
    np.testing.assert_allclose(found, expected, rtol=1e-12, atol=0)


def test_assemble_fmo_2013(fmo_2013):
    found = assemble(*(import_site_matrix(**given) for given in fmo_2013.values())).data
    sites = [sources.FMO_2013_ENERGIES[label] for label in sources.FMO_2013_LABELS]
    table = np.array([sources.FMO_2013_COUPLINGS[label] for label in sources.FMO_2013_LABELS])
    np.testing.assert_allclose(found, np.diag(sites) / EV + table / CM, rtol=1e-12, atol=0)


def test_assemble_declares_its_result():
    found = assemble(energies(), couplings())
    assert found.quantity == "effective_hamiltonian"
    assert (found.axes, found.unit, found.convention) == (site_axes(LABELS), "hartree", "")
    assert found.zero == sources.GROUND_STATE
    assert found.source == "figure; table"
    assert found.reduction is not None
    assert found.reduction.kind == "unknown" and found.reduction.reason


def test_conversion_does_not_lose_precision():
    exact = assemble(energies(), couplings()).data
    small = assemble(
        energies(data=ENERGIES.astype(np.float32)), couplings(data=COUPLINGS.astype(np.float32))
    ).data
    np.testing.assert_allclose(small, exact, rtol=1e-15, atol=0)
    integers = assemble(energies(), couplings(data=(2 * COUPLINGS).astype(np.int16))).data
    np.testing.assert_allclose(
        integers, assemble(energies(), couplings(data=2 * COUPLINGS)).data, rtol=1e-15, atol=0
    )


@pytest.mark.parametrize(
    "arguments, reason",
    [
        (lambda: (energies(labels=LABELS[::-1]), couplings()), "axis_labels"),
        (lambda: (energies("dimensionless"), couplings()), "unit"),
        (lambda: (energies(), couplings("dimensionless")), "unit"),
        (lambda: (energies(), couplings(zero=UNKNOWN_ZERO)), "unknown_zero"),
        (lambda: (energies(), couplings(zero=sources.GROUND_STATE)), "unknown_zero"),
        (lambda: (couplings(), energies()), "unknown_zero"),
    ],
    ids=["axes", "energy unit", "coupling unit", "unknown zero", "second zero", "exchanged"],
)
def test_assemble_rejects_other_declarations(arguments, reason):
    """The diagonal of the couplings would change the zero, unless it does not depend on one."""
    assert rejection(assemble, *arguments()).reason == reason


@pytest.mark.parametrize("unit", ["cm^-1", "hartree"])
def test_shift_adds_each_site_energy(unit):
    closed = import_model(0.0, evidence("closed", unit=unit), unit)
    before = closed.data.copy()
    shifted = shift_sites(closed, np.array([1.0, -2.0, 4.0]))
    expected = before.copy()
    expected[0, 0] += 1.0
    expected[1, 1] -= 2.0
    expected[2, 2] += 4.0
    assert np.array_equal(shifted.data, expected)
    assert np.array_equal(closed.data, before) and closed.reduction.kind == "closed"
    assert shifted.reduction.kind == "unknown" and shifted.reduction.reason
    same = {field.name for field in fields(Tensor)} - {"data", "reduction"}
    assert {name for name in same if getattr(shifted, name) != getattr(closed, name)} == set()


@pytest.mark.parametrize(
    "shape", [(), (1,), (2,), (4,), (1, 3), (3, 1), (3, 3)], ids=lambda shape: str(shape)
)
def test_shift_rejects_other_shapes(shape):
    """NumPy would add most of these shapes to the wrong elements."""
    tensor = site_tensor("effective_hamiltonian", SITES, "cm^-1", UNKNOWN_ZERO)
    assert rejection(shift_sites, tensor, np.ones(shape)).reason == "shape"


def test_known_shift_changes_the_phase(fmo_2013):
    known = assemble(*(import_site_matrix(**given) for given in fmo_2013.values()))
    delta, tau = 100 / CM, 1000.0
    before = controlled_phase(known, tau)
    after = controlled_phase(shift_sites(known, np.full(8, delta)), tau)
    assert before.shape == after.shape == (8,)
    expected = 2 * np.sin(delta * tau / 2)
    assert expected == pytest.approx(0.452, abs=1e-3)
    np.testing.assert_allclose(abs(after - before), expected, rtol=0, atol=1e-10)
    # The modulus is the same for the opposite sign of the phase.
    np.testing.assert_allclose(after / before, np.exp(-1j * delta * tau), rtol=0, atol=1e-10)


@pytest.mark.parametrize("unit", PER_HARTREE)
def test_controlled_phase_does_not_depend_on_the_unit(unit):
    data = ENERGIES / EV * PER_HARTREE[unit]
    found = controlled_phase(energies(unit, data), 1000.0)
    expected = np.exp(-1j * np.array([1.5, 1.75, 2.25]) / EV * 1000.0)
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("zero", [UNKNOWN_ZERO, sources.COUPLING_ZERO])
def test_controlled_phase_needs_a_known_zero(zero):
    tensor = site_tensor("effective_hamiltonian", SITES, "cm^-1", zero)
    assert rejection(controlled_phase, tensor, 1000.0).reason == "unknown_zero"


def test_controlled_phase_needs_an_energy():
    assert rejection(controlled_phase, energies("dimensionless"), 1000.0).reason == "unit"


def tensor_of_shape(shape):
    axes = tuple(Axis("site", size) for size in shape)
    return Tensor("h", np.ones(shape), axes, "eV", "test", zero=sources.GROUND_STATE)


@pytest.mark.parametrize("shape", [(2,), (2, 3), (3, 2), (), (2, 2, 2)], ids=str)
def test_controlled_phase_needs_a_square_matrix(shape):
    """``np.diag`` makes a matrix from a vector, and the answer would have two axes."""
    assert rejection(controlled_phase, tensor_of_shape(shape), 1000.0).reason == "shape"
    assert controlled_phase(tensor_of_shape((1, 1)), 1000.0).shape == (1,)


@pytest.mark.parametrize("shape", [(2, 2), (1, 1)], ids=str)
def test_shift_needs_one_axis_of_energies(shape):
    """The shapes (2, 2) and (2, 2, 2, 2) are in the same ratio as (2,) and (2, 2)."""
    assert rejection(shift_sites, tensor_of_shape(2 * shape), np.ones(shape)).reason == "shape"
    assert shift_sites(tensor_of_shape((1, 1)), np.ones(1)).data.tolist() == [[2.0]]


# --- Propagation ------------------------------------------------------------------------------


def propagated(matrices, start, step):
    """Return the populations after each matrix in cm^-1 acted for ``step`` ps."""
    phase = 2 * np.pi * 2.99792458e-2 * step  # the speed of light in cm/ps, exact
    state, populations = np.asarray(start, dtype=complex), []
    for matrix in matrices:
        state = expm(-1j * phase * np.asarray(matrix)) @ state
        populations.append(np.abs(state) ** 2)
    return np.array(populations)


def test_reference_does_not_use_the_package():
    """A constant or a function of the package would repeat its mistakes in the expected values."""
    found = targets(Path(__file__).read_text(), __package__)
    package = {target.rpartition(".")[2] for target in found if target.startswith("q2m3.")}
    names = set(propagated.__code__.co_names)
    assert {"propagate", "ENERGY_UNITS"} <= package and "expm" in names
    assert names & package == set()


SIGNS = {"alternating": np.tile([1, -1], 40), "blocked": np.repeat([1, -1], 40)}
# Mean, largest and last population of BChl1, as fmo_2013_check.py of the project plan prints them.
STATISTICS = {
    "alternating": (0.03068615103448526, 0.057606397119449725, 0.0318927774384184),
    "blocked": (0.03998247803538825, 0.1146056253142823, 0.0315380191620821),
}
BCHL8 = np.eye(8)[7]


@pytest.fixture
def paper(fmo_2013):
    """Return the Hamiltonian of the 2013 paper."""
    return assemble(*(import_site_matrix(**given) for given in fmo_2013.values()))


def synthetic_sequence(hamiltonian, signs):
    """Move BChl8 by 10 meV with each sign. Neither the keys nor the arrival follow the time."""
    rng = np.random.default_rng(0)
    keys = rng.permutation(80)
    frames = [
        Snapshot(int(key), 5.0 * k, shift_sites(hamiltonian, sign * 0.010 / EV * BCHL8))
        for k, (key, sign) in enumerate(zip(keys, signs, strict=True))
    ]
    return [frames[i] for i in rng.permutation(80)]


@pytest.mark.parametrize("name", SIGNS)
def test_sequence_follows_the_physical_time(paper, name):
    found = propagate(iter(synthetic_sequence(paper, SIGNS[name])), BCHL8, 5.0, "fs")
    expected = propagated(sources.fmo_2013_sequence(SIGNS[name]), BCHL8, 0.005)
    assert found.populations.shape == (80, 8)
    np.testing.assert_allclose(found.populations, expected, rtol=0, atol=1e-10)
    first = found.populations[:, 0]
    statistics = (first.mean(), first.max(), first[-1])
    np.testing.assert_allclose(statistics, STATISTICS[name], rtol=0, atol=1e-10)
    assert found.reduction.kind == "unknown"


def test_sequences_of_the_same_mean_differ(paper):
    assert [sum(signs) for signs in SIGNS.values()] == [0, 0]
    alternating, blocked, mean = (
        propagate(synthetic_sequence(paper, signs), BCHL8, 5.0, "fs").populations[:, 0]
        for signs in (*SIGNS.values(), np.zeros(80))
    )
    assert abs(alternating - blocked).max() >= 0.05
    assert abs(alternating - mean).max() < 1e-3  # the limit above excludes the mean matrix


START = np.array([0.6, 0.48j, -0.64])  # complex, so the direction of time has an effect
FRAMES = [SITES, 1.5 * SITES.conj() + np.diag([0, 40, 90]), np.diag([10.0, 20, 60]) - SITES]
UNCHECKED = Reduction("unknown", "no full model")


def frame(data, unit="cm^-1", labels=LABELS):
    """Return an operator without a check. ``data`` is in cm^-1."""
    data = np.asarray(data) * PER_HARTREE.get(unit, CM) / CM
    tensor = site_tensor("tunnel_matrix", data, unit, UNKNOWN_ZERO, labels=labels)
    return replace(tensor, reduction=UNCHECKED)


def sequence(*values):
    """Return the operators at irregular times. The keys are not in the order of time."""
    places = zip(["m", "z", "a"], [-1.0, 0.5, 7.0], strict=True)
    return [Snapshot(*place, value) for place, value in zip(places, values, strict=False)]


@pytest.mark.parametrize("time_unit, scale", [("fs", 1000.0), ("ps", 1.0)])
@pytest.mark.parametrize("unit", PER_HARTREE)
def test_propagation_of_another_application(unit, time_unit, scale):
    """Three sites with complex couplings and another quantity use the same functions."""
    frames = []
    for data in FRAMES:
        data = data * PER_HARTREE[unit] / CM
        table = {pair: data[LABELS.index(pair[0]), LABELS.index(pair[1])] for pair in PAIRS}
        declared = ("unknown", None, None, None, None)
        record = sources.register("tunnel_matrix", table, LABELS, unit, UNKNOWN_ZERO, declared)
        frames.append(
            import_site_matrix(
                data,
                LABELS,
                unit,
                UNKNOWN_ZERO,
                "synthetic",
                record,
                "tunnel_matrix",
                reason="none",
            )
        )
    found = propagate(sequence(*frames)[::-1], START, 0.07 * scale, time_unit).populations
    np.testing.assert_allclose(found, propagated(FRAMES, START, 0.07), rtol=0, atol=1e-10)


def test_frames_can_have_different_units():
    frames = [frame(data, unit) for data, unit in zip(FRAMES, PER_HARTREE, strict=True)]
    found = propagate(sequence(*frames), START, 0.07, "ps").populations
    np.testing.assert_allclose(found, propagated(FRAMES, START, 0.07), rtol=0, atol=1e-10)


def changed(place, value):
    data = SITES.copy()
    data[place] += value
    return data


def last(value):
    """Put the wrong operator at the last time, so a check inside the steps comes too late."""
    return lambda: {"snapshots": sequence(frame(SITES), frame(SITES), value())}


def mixed_axes():
    tensor = frame(SITES)
    axes = (tensor.axes[0], site_axes(LABELS[::-1])[1])
    return {"snapshots": sequence(replace(tensor, axes=axes))}


def one_axis():
    vector = Tensor("vector", np.ones(3), site_axes(LABELS)[:1], "eV", "test", zero=UNKNOWN_ZERO)
    return {"snapshots": sequence(replace(vector, reduction=UNCHECKED))}


def repeated(**change):
    first, second = sequence(frame(SITES), frame(SITES))
    return {"snapshots": [first, replace(second, **change)]}


WRONG_INPUT = {
    "upper triangle": (last(lambda: frame(changed((0, 1), 1))), "convention"),
    "lower triangle": (last(lambda: frame(changed((2, 1), 1))), "convention"),
    "symmetric": (last(lambda: frame(SITES + SITES.T * 1j)), "convention"),
    "complex energy": (last(lambda: frame(changed((1, 1), 1j))), "convention"),
    "labels": (last(lambda: frame(SITES, labels=LABELS[::-1])), "axis_labels"),
    "bra and ket": (mixed_axes, "axis_labels"),
    "one axis": (one_axis, "shape"),
    "no energy": (last(lambda: frame(SITES, "dimensionless")), "unit"),
    "no reduction": (last(lambda: replace(frame(SITES), reduction=None)), "missing_reduction"),
    "no snapshots": (lambda: {"snapshots": []}, "missing_reduction"),
    "same key": (lambda: repeated(key="m"), "duplicate_key"),
    "same time": (lambda: repeated(time=-1.0), "duplicate_time"),
    "short start": (lambda: {"start": START[:2]}, "shape"),
    "start column": (lambda: {"start": START[:, None]}, "shape"),
    "start NaN": (lambda: {"start": START * np.nan}, "non_finite"),
    "endless step": (lambda: {"dt": np.inf}, "non_finite"),
    "time unit": (lambda: {"time_unit": "hartree"}, "unit"),
}


@pytest.mark.parametrize("change, reason", WRONG_INPUT.values(), ids=WRONG_INPUT)
def test_propagation_rejects_before_the_first_step(change, reason):
    execution = Execution()
    correct = {
        "snapshots": sequence(frame(SITES)),
        "start": START,
        "dt": 1.0,
        "time_unit": "fs",
        "execution": execution,
    }
    assert rejection(propagate, **correct | change()).reason == reason
    assert execution.stages == ()
    propagate(**correct)
    assert len(execution.stages) == 1


def test_start_is_not_normalized():
    given = sequence(*(frame(data) for data in FRAMES))
    single, double = (propagate(given, k * START, 0.07, "ps").populations for k in (1, 2))
    np.testing.assert_allclose(double, 4 * single, rtol=1e-12)
    np.testing.assert_allclose(double.sum(axis=1), 4, rtol=1e-12)


@pytest.mark.parametrize("site", [0, 2])
@pytest.mark.parametrize("value", [np.nan, np.inf, complex(0, np.nan), complex(0, -np.inf)])
def test_start_needs_finite_parts(value, site):
    start = START.copy()
    start[site] = value
    found = rejection(propagate, sequence(frame(SITES)), start, 1.0, "fs")
    assert found.reason == "non_finite"


@pytest.mark.parametrize("unit", PER_HARTREE)
def test_hermitian_limit_does_not_depend_on_the_unit(unit):
    def run(deviation):
        return propagate(sequence(frame(changed((0, 1), deviation), unit)), START, 1.0, "fs")

    assert run(0.9e-6).populations.shape == (1, 3)
    assert rejection(run, 1.1e-6).reason == "convention"


# --- Declarations of a sequence ---------------------------------------------------------------


def checked(leakage=0.0, unit="cm^-1", tolerance=1e-6, signs=(1, 1, 1), outside=0.0):
    """Return a checked operator. ``outside`` changes the full model only. Energies are in cm^-1."""
    sites, full, basis = model(leakage, unit)
    scale = ENERGY_UNITS["cm^-1"] / ENERGY_UNITS[unit]
    others = outside * scale * OTHERS @ OTHERS.conj().T
    data = np.diag(signs) @ sites @ np.diag(signs)
    return check_closure(
        replace(full, data=full.data + others),
        replace(basis, data=basis.data @ np.diag(signs)),
        site_tensor("effective_hamiltonian", data, unit, UNKNOWN_ZERO),
        tolerance * scale,
    )


def modified():
    """Return a closed operator whose data was changed in place."""
    tensor = checked()
    tensor.data.flags.writeable = True
    tensor.data[0, 0] += 5
    return tensor


def models(*tensors):
    return dict(zip("mza", (tensor.reduction.model for tensor in tensors), strict=False))


@pytest.mark.parametrize(
    "others, kind",
    [
        (lambda: [checked(), checked(outside=7.0)], "closed"),
        (lambda: [checked(), checked(12.5)], "leaky"),
        (lambda: [checked(12.5), frame(SITES)], "unknown"),
        (lambda: [checked(), checked(signs=(1, 1, -1))], "unknown"),
    ],
    ids=["closed", "leaky", "unknown", "other projection"],
)
def test_sequence_reduction_without_a_full_model(others, kind):
    frames = sequence(*others())
    found = sequence_reduction(frames[::-1])
    assert (found.kind, found.matrix) == (kind, None)
    assert propagate(frames, START, 1.0, "fs").reduction == found
    if kind != "unknown":
        parts = [part.value.reduction for part in frames]
        assert found.projection == parts[0].projection == parts[1].projection
        assert found.leakage == max(part.leakage for part in parts)
        assert found.model not in {part.model for part in parts}


@pytest.mark.parametrize("unit", PER_HARTREE)
def test_sequence_reduction_for_a_full_model(unit):
    same = checked(unit=unit)
    found = sequence_reduction(sequence(same, same), same.reduction.model)
    assert (found.kind, found.model) == ("closed", same.reduction.model)
    pair = same, checked(unit=unit, outside=7.0)
    assert sequence_reduction(sequence(*pair)[::-1], models(*pair)).kind == "closed"


def with_model(*tensors, asked=None):
    """Return the arguments. ``asked`` changes the identities that the request names."""
    return sequence(*tensors), models(*tensors) | (asked or {})


WRONG_CLAIM = {
    "no operators": (lambda: ([], "model"), "missing_reduction"),
    "changed, no model": (lambda: (sequence(checked(), modified()), None), "missing_evidence"),
    # The first operator is leaky. All declarations are checked before the full model.
    "no reduction": (
        lambda: (sequence(checked(12.5), replace(checked(), reduction=None)), "model"),
        "missing_reduction",
    ),
    "changed": (lambda: (sequence(checked(12.5), modified()), "model"), "missing_evidence"),
    "leaky": (lambda: with_model(checked(), checked(12.5)), "not_closed"),
    "unknown": (lambda: with_model(checked(), frame(SITES)), "not_closed"),
    "large tolerance in cm^-1": (lambda: with_model(checked(tolerance=1.1e-6)), "not_closed"),
    "large tolerance in eV": (
        lambda: with_model(checked(unit="eV", tolerance=1.1e-6)),
        "not_closed",
    ),
    "1e-6 hartree": (
        lambda: with_model(checked(unit="hartree", tolerance=1e-6 * CM)),
        "not_closed",
    ),
    "other model": (lambda: (sequence(checked()), "0" * 64), "source_mismatch"),
    "empty model": (lambda: (sequence(checked()), ""), "source_mismatch"),
    "one name, two models": (
        lambda: (sequence(checked(), checked(outside=7.0)), checked().reduction.model),
        "source_mismatch",
    ),
    "model of one frame missing": (
        lambda: (sequence(checked(), checked()), models(checked())),
        "source_mismatch",
    ),
    "model before units": (
        lambda: with_model(checked(), checked(unit="eV"), asked={"z": "0" * 64}),
        "source_mismatch",
    ),
    "units": (lambda: with_model(checked(), checked(unit="eV")), "unit"),
    "projection": (lambda: with_model(checked(), checked(signs=(1, 1, -1))), "not_closed"),
}


@pytest.mark.parametrize("arguments, reason", WRONG_CLAIM.values(), ids=WRONG_CLAIM)
def test_sequence_reduction_rejects(arguments, reason):
    assert rejection(sequence_reduction, *arguments()).reason == reason


def test_propagation_for_a_full_model():
    closed, leaky = checked(), checked(12.5)
    execution = Execution()
    found = propagate(
        sequence(closed), START, 1.0, "fs", execution, full_model=closed.reduction.model
    )
    assert found.reduction == sequence_reduction(sequence(closed), closed.reduction.model)
    assert found.reduction.kind == "closed" and len(execution.stages) == 1
    given = sequence(leaky), START, 1.0, "fs", execution, leaky.reduction.model
    assert rejection(propagate, *given).reason == "not_closed"
    assert len(execution.stages) == 1


def test_operators_identity():
    frames = sequence(*(frame(data) for data in FRAMES))
    values = [part.value for part in frames]
    expected = operators_id(frames)
    # Neither the arrival, the keys nor the declarations change the operators.
    assert operators_id(iter(frames[::-1])) == expected
    assert operators_id([replace(part, key=k) for k, part in enumerate(frames)]) == expected
    other = Reduction("unknown", "another reason")
    assert (
        operators_id(sequence(*(replace(value, reduction=other) for value in values))) == expected
    )
    different = {
        operators_id([*frames[:2], replace(frames[2], time=8.0)]),
        operators_id(sequence(values[1], values[0], values[2])),
        operators_id(sequence(*values[:2], frame(FRAMES[2] + 1e-9 * np.eye(3)))),
        operators_id(frames[:2]),
    }
    assert len(different | {expected}) == 5


@pytest.mark.parametrize("time", [7.0001, np.nextafter(7.0, 8.0)])
def test_operators_identity_keeps_each_time(time):
    first, *others = sequence(*(frame(data) for data in FRAMES))[::-1]
    assert first.time == 7.0
    changed = [replace(first, time=time), *others]
    assert operators_id(changed) != operators_id([first, *others])


def test_declare_uses_the_current_reduction():
    leaky = checked(12.5)
    before = sequence(replace(leaky, reduction=UNCHECKED), frame(FRAMES[1]))
    stored = propagate(before, START, 1.0, "fs")
    assert stored.reduction.kind == "unknown" and stored.operators == operators_id(before)
    _, full, basis = model(0.0)
    full = replace(full, data=SELECTED @ FRAMES[1] @ SELECTED.conj().T)
    after = sequence(leaky, check_closure(full, basis, frame(FRAMES[1]), 1e-6))
    found = declare(stored.populations, stored.operators, iter(after))
    assert found.reduction == sequence_reduction(after) and found.reduction.kind == "leaky"
    assert found.populations is stored.populations and found.operators == stored.operators

    given = stored.populations, stored.operators
    later = [after[0], replace(after[1], time=0.75)]
    assert rejection(declare, *given, later).reason == "source_mismatch"
    assert rejection(declare, *given, sequence(leaky, leaky)).reason == "source_mismatch"
    error = rejection(declare, *given, after, models(*(part.value for part in after)))
    assert error.reason == "not_closed"


# --- Propagation as a part of a program -------------------------------------------------------


class StateCodec:
    """Save the state after each step. ``limit`` stops the program before that step is saved."""

    version = "exciton.state.v1"

    def __init__(self, limit=None):
        self.limit, self.count = limit, 0

    def encode(self, output):
        if self.count == self.limit:
            raise InterruptedError
        self.count += 1
        return None, {"state": output}

    def decode(self, meta, arrays):
        return arrays["state"]


def test_propagation_continues_from_a_directory(tmp_path):
    frames = sequence(*(frame(data) for data in FRAMES))
    expected = propagate(frames, START, 1.0, "fs").populations

    def run(codec):
        problem = {"operators": operators_id(frames), "dt": 1.0}
        execution = Execution.open(tmp_path, problem=problem, request={}, codec=codec, software={})
        try:
            return execution, propagate(frames, START, 1.0, "fs", execution).populations
        finally:
            execution.close()

    with pytest.raises(InterruptedError):
        run(StateCodec(limit=2))
    execution, found = run(StateCodec())
    assert execution.replayed == 2
    assert np.array_equal(found, expected)
    (stage,) = execution.stages
    assert (len(stage.steps), stage.status) == (3, "converged")
    assert all(step.state.keys() == {"k", "psi"} for step in stage.steps)


def electronic(config, needs):
    return Result("electronic", "converged", {"matrix": config["scale"] * SITES})


def spread(config, needs, upstream):
    frames = [Snapshot(k, float(k), frame(upstream["matrix"])) for k in range(config["steps"])]
    found = propagate(frames, START, config["dt"], "fs")
    values = {"populations": found.populations, "operators": found.operators}
    return Result("propagation", "converged", values)


def test_new_output_grid_repeats_only_the_propagation():
    store = TaskStore()

    def run(dt, steps):
        source = Task("electronic", "given", "1", {"scale": 2.0}, electronic)
        grid = {"dt": dt, "steps": steps}
        target = Task("propagation", "exact", "1", grid, spread, ((source, ("matrix",)),))
        return store.run(target, ("populations", "operators"))["populations"]

    coarse = run(10.0, 2)
    assert store.computed == {"electronic": 1, "propagation": 1}
    fine = run(5.0, 4)
    assert store.computed == {"electronic": 1, "propagation": 2}
    np.testing.assert_allclose(fine[1::2], coarse, rtol=0, atol=1e-12)
    assert np.array_equal(run(10.0, 2), coarse)
    assert store.computed == {"electronic": 1, "propagation": 2}


# --- 3ENI sample ------------------------------------------------------------------------------

FMO_3ENI = FMO_2013.parent / "fmo_3eni"
ARCHIVES = {"A": "unitary", "image": "imageU"}


def read_sample(name, directory=FMO_3ENI):
    path = directory / name
    if not path.exists():
        pytest.skip(f"{name} is missing")
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    with np.load(path) as file:
        return dict(file)


def sample_labels(name):
    """Return the labels of a model file. The list of the manifest does not fit ``image``."""
    labels = read_sample("manifest.json")["site_order"]
    return labels if name == "A" else [*labels[:7], "A378_BIOMT2"]


@pytest.fixture(params=ARCHIVES, scope="module")
def sample(request):
    """Return the name of a model and its import arguments."""
    arrays, labels = read_sample(f"{request.param}.npz"), sample_labels(request.param)
    zero = sources.FMO_3ENI_ZERO
    states = tuple(Axis("occupation", 256, side) for side in ("bra", "ket"))
    full = Tensor("full_hamiltonian", arrays["full"], states, "cm^-1", "3ENI", zero=zero)
    # In the state with only site m excited, only bit m of the index is set.
    projection = np.eye(256)[:, 2 ** np.arange(8)]
    axes = (states[1], site_axes(labels)[1])
    basis = Tensor("projection", projection, axes, "dimensionless", "3ENI")
    reduction = ("leaky", tensor_id(full), tensor_id(basis), 1e-6, "cm^-1")
    return request.param, {
        "matrix": arrays["H"],
        "labels": labels,
        "unit": "cm^-1",
        "zero": zero,
        "source": "3ENI sample",
        "record": sources.fmo_3eni(request.param, reduction),
        "quantity": "effective_hamiltonian",
        "full": full,
        "basis": basis,
    }


def test_missing_sample_is_a_skip(tmp_path):
    """A run without the data must not count as passed."""
    for name in ("A.npz", "manifest.json"):
        with pytest.raises(pytest.skip.Exception, match=f"{name} is missing"):
            read_sample(name, tmp_path)


def test_sample_import_finds_the_leakage(sample):
    name, given = sample
    tensor = import_site_matrix(**given)
    assert SourceRecord.of(tensor) == given["record"]
    assert np.array_equal(tensor.data, given["matrix"])
    assert tensor.reduction.kind == "leaky"
    assert tensor.reduction.leakage == pytest.approx({"A": 414.0, "image": 442.5}[name], abs=0.05)


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda given: {"labels": exchanged(given["labels"], 0, 7)}, "axis_labels"),
        (lambda given: {"labels": [*given["labels"][:7], "other"]}, "axis_labels"),
        (lambda given: {"unit": "hartree"}, "unit"),
        (lambda given: {"zero": sources.FMO_3ENI_ARCHIVE_ZERO}, "source_mismatch"),
        (lambda given: {"quantity": "site_couplings"}, "source_mismatch"),
        (lambda given: {"full": None, "basis": None, "reason": "none"}, "source_mismatch"),
        (
            lambda given: {
                "record": replace(
                    given["record"], reduction=("closed", *given["record"].reduction[1:])
                )
            },
            "source_mismatch",
        ),
    ],
    ids=["labels", "eighth label", "unit", "zero", "quantity", "reduction", "closed"],
)
def test_sample_rejects_a_changed_declaration(sample, change, reason):
    _, given = sample
    assert rejection(import_site_matrix, **given | change(given)).reason == reason


def test_sample_rejects_moved_values(sample):
    """The comparison with the registration finds them. The closure check has the same code."""
    name, given = sample
    matrix = given["matrix"]
    orders = [exchanged(range(8), i, j) for i, j in combinations(range(8), 2)]
    (other,) = ARCHIVES.keys() - {name}
    wrong = [matrix[np.ix_(order, order)] for order in orders] + [read_sample(f"{other}.npz")["H"]]
    assert len(wrong) == 29
    for values in wrong:
        error = rejection(import_site_matrix, **given | {"matrix": values})
        assert error.reason == "source_mismatch" and "values_id" in str(error)


def populations_at(tensor, times):
    """Return the populations for each time in ps and each start site."""
    frames = [Snapshot(0, 0.0, tensor)]
    return np.array(
        [
            [propagate(frames, start, time, "ps").populations[0] for start in np.eye(8)]
            for time in times
        ]
    )


def test_sample_populations_match_the_archive(sample):
    """The archive holds populations of the model with eight states, not of the full model."""
    name, given = sample
    archive = read_sample(f"evolution_{ARCHIVES[name]}.npz")
    assert archive["t"].tolist() == [0, 0.1, 1, 5]
    tensor = import_site_matrix(**given)
    found = populations_at(tensor, archive["t"])
    assert found.shape == (4, 8, 8)
    np.testing.assert_allclose(found, archive["p"], rtol=0, atol=1e-10)

    given = [Snapshot(0, 0.0, tensor)], np.eye(8)[0], 1.0, "ps"
    assert propagate(*given).reduction.kind == "leaky"
    error = rejection(propagate, *given, full_model=tensor.reduction.model)
    assert error.reason == "not_closed"


def test_archive_has_its_own_energy_zero(sample):
    """The operators of the two files differ by a constant, so the populations are the same."""
    name, given = sample
    archive = read_sample(f"evolution_{ARCHIVES[name]}.npz")
    shift = read_sample("manifest.json")["qubits"][name]["zero"]
    np.testing.assert_allclose(archive["H"] + shift * np.eye(8), given["matrix"], rtol=0, atol=1e-9)
    tensor = Tensor(
        given["quantity"],
        archive["H"],
        site_axes(given["labels"]),
        "cm^-1",
        "3ENI archive",
        zero=sources.FMO_3ENI_ARCHIVE_ZERO,
        reduction=UNCHECKED,
    )
    found = populations_at(tensor, archive["t"])
    np.testing.assert_allclose(found, archive["p"], rtol=0, atol=1e-10)


# --- Replacement of a method, a frame or a function -------------------------------------------

CALLS = []  # number of the frame for the electrons, name of the kind for the others


@pytest.fixture
def calls():
    CALLS.clear()
    return CALLS


def site_energies(moved=None):
    """Return the energies of the sites in 80 frames, in cm^-1.

    The change of a moved frame differs between the sites. An equal change of all sites would not
    change the populations.
    """
    waves = 80 * np.sin(np.arange(80)[:, None] / 7 + np.arange(8))
    values = np.diag(read_sample("A.npz")["H"]) + waves
    if moved is not None:
        values[moved] += 200 * np.cos(np.arange(8))
    return values


def electrons(config, needs):
    CALLS.append(config["frame"])
    return Result("electrons", "converged", {name: config["found"][name] for name in needs})


def dipole_coupling(config, needs, frame):
    CALLS.append("coupling")
    return Result("coupling", "converged", {"J": frame["dipole"]})


def doubled_dipole_coupling(config, needs, frame):
    CALLS.append("coupling")
    return Result("coupling", "converged", {"J": 2 * frame["dipole"]})


def density_coupling(config, needs, frame):
    CALLS.append("coupling")
    return Result("coupling", "converged", {"J": frame["density"]})


def any_coupling(config, needs, frame):
    CALLS.append("coupling")
    (value,) = frame.values.values()
    return Result("coupling", "converged", {"J": value})


def evolution(config, needs, coupling, *frames):
    """Propagate from each of the eight sites. The axes are time, site and start site."""
    CALLS.append("propagation")
    labels = [f"site {n}" for n in range(1, 9)]
    interaction = site_tensor(
        "site_couplings", coupling["J"], "cm^-1", sources.COUPLING_ZERO, labels=labels
    )
    operators = []
    for k, found in enumerate(frames):
        diagonal = np.diag(found["energy"])
        energy = site_tensor("site_energies", diagonal, "cm^-1", UNKNOWN_ZERO, labels=labels)
        operators.append(Snapshot(k, float(k), assemble(energy, interaction)))
    runs = [propagate(operators, start, config["dt"], "fs").populations for start in np.eye(8)]
    return Result("propagation", "converged", {"populations": np.stack(runs, axis=2)})


def block_means(config, needs, run):
    CALLS.append("statistics")
    blocks = run["populations"].reshape(-1, config["block"], 8, 8)
    return Result("statistics", "converged", {"mean": blocks.mean(axis=1)})


FUNCTIONS = {
    "electrons": electrons,
    "coupling": dipole_coupling,
    "propagation": evolution,
    "statistics": block_means,
}


def workflow(
    moved=None, order=1, method="dipole", version="1", quantity="dipole", dt=5.0, block=10, **other
):
    """Return the statistics. Only the first frame has an effect on the coupling."""
    functions = FUNCTIONS | other
    arrays = read_sample("A.npz")
    fixed = {"dipole": arrays["dipole"], "density": arrays["J"]}
    # The values stand for the geometry: a real calculation would find them.
    frames = [
        Task(
            "electrons",
            "given",
            "1",
            {"frame": k, "found": {"energy": energy, **fixed}},
            functions["electrons"],
        )
        for k, energy in enumerate(site_energies(moved))
    ]
    coupling = Task(
        "coupling", method, version, {}, functions["coupling"], ((frames[0], (quantity,)),)
    )
    reads = ((coupling, ("J",)), *((frame, ("energy",)) for frame in frames[::order]))
    run = Task("propagation", "exact", "1", {"dt": dt}, functions["propagation"], reads)
    return Task(
        "statistics",
        "mean",
        "1",
        {"block": block},
        functions["statistics"],
        ((run, ("populations",)),),
    )


def first_frame(target):
    return target.reads[0][0].reads[1][0]


def expected_populations(moved=None, order=1, coupling="dipole", dt=5.0, wrong=None):
    energies = site_energies(moved)[::order]
    if wrong is not None:
        energies[wrong] = 0
    arrays = read_sample("A.npz")
    matrix = {"dipole": arrays["dipole"], "doubled": 2 * arrays["dipole"], "density": arrays["J"]}
    frames = [np.diag(energy) + matrix[coupling] for energy in energies]
    return propagated(frames, np.eye(8), dt / 1000)


def save_all_quantities(store):
    """An earlier calculation also asked for the transition density of the first frame."""
    store.run(first_frame(workflow()), ("energy", "dipole", "density"))


def lose_energy(store):
    """The store has only a result without the energy, for example from an old file."""
    task = workflow().reads[0][0].reads[6][0]
    assert task.config["frame"] == 5
    store._results[task.id] = [Result("old", "converged", {"dipole": np.eye(8)})]


DENSITY = {"method": "density", "quantity": "density", "coupling": density_coupling}
ANY = {"method": "any", "coupling": any_coupling}
AFTER_COUPLING = ["propagation", "statistics"]
AFTER_ELECTRONS = ["coupling", *AFTER_COUPLING]
# First workflow, second workflow, what the second one calculates, how it calculates the electrons,
# input of the reference, largest change of the populations and an earlier use of the store.
REPLACED = {
    "density stored": (
        {},
        DENSITY,
        AFTER_ELECTRONS,
        "compute",
        {"coupling": "density"},
        0.638,
        save_all_quantities,
    ),
    "density missing": (
        {},
        DENSITY,
        [0, *AFTER_ELECTRONS],
        "backfill",
        {"coupling": "density"},
        0.638,
        None,
    ),
    "blocks": ({}, {"block": 20}, ["statistics"], "compute", {}, 0, None),
    "frame 41": ({}, {"moved": 40}, [40, *AFTER_COUPLING], "compute", {"moved": 40}, 0.0935, None),
    "frame 1": ({}, {"moved": 0}, [0, *AFTER_ELECTRONS], "compute", {"moved": 0}, 0.00863, None),
    "time step": ({}, {"dt": 4.0}, AFTER_COUPLING, "compute", {"dt": 4.0}, 0.709, None),
    "version": (
        {},
        {"version": "2", "coupling": doubled_dipole_coupling},
        AFTER_ELECTRONS,
        "compute",
        {"coupling": "doubled"},
        0.809,
        None,
    ),
    "lost energy": ({}, {"block": 20}, ["statistics"], "compute", {}, 0, lose_energy),
    "quantity": (
        ANY,
        ANY | {"quantity": "density"},
        [0, *AFTER_ELECTRONS],
        "backfill",
        {"coupling": "density"},
        0.638,
        None,
    ),
    "reversed": ({}, {"order": -1}, AFTER_COUPLING, "compute", {"order": -1}, 0.537, None),
}


@pytest.mark.parametrize("name", REPLACED)
def test_replacement_repeats_only_what_changed(calls, name):
    first, second, repeated, electronic_action, content, change, earlier = REPLACED[name]
    old, new = expected_populations(), expected_populations(**content)
    # Without a change of the populations, the test cannot find an old result.
    assert abs(new - old).max() == pytest.approx(change, rel=1e-2, abs=1e-12)
    store = TaskStore()

    def check(changes, populations):
        target = workflow(**changes)
        found = store.run(target, ("mean",))["mean"]
        done = list(calls)
        values = store.run(target.reads[0][0], ("populations",))["populations"]
        assert calls == done
        assert values.shape == (80, 8, 8)
        np.testing.assert_allclose(values, populations, rtol=0, atol=1e-10)
        blocks = populations.reshape(-1, changes.get("block", 10), 8, 8)
        np.testing.assert_allclose(found, blocks.mean(axis=1), rtol=0, atol=1e-10)

    check(first, old)
    assert calls == [0, "coupling", *range(1, 80), *AFTER_COUPLING]
    if earlier:
        earlier(store)
    calls.clear()
    before = store.computed.copy()

    lines = store.plan(workflow(**second), ("mean",))
    assert calls == [] and store.computed == before
    assert len(lines) == 83
    listed = [
        (
            (line.task.config["frame"], line.action)
            if line.task.kind == "electrons"
            else (line.task.kind, line.action)
        )
        for line in lines
        if line.action != "reuse"
    ]
    assert listed == [
        (item, electronic_action if isinstance(item, int) else "compute") for item in repeated
    ]

    check(second, new)
    assert calls == repeated
    kinds = ["electrons" if isinstance(item, int) else item for item in repeated]
    assert store.computed - before == Counter(kinds)

    check(first, old)  # the store keeps the results of the first workflow
    assert calls == repeated


def scaled_coupling(scale):
    def coupling(config, needs, frame, factor=scale):
        CALLS.append("coupling")
        return Result("coupling", "converged", {"J": factor * frame["dipole"]})

    return coupling


def scaled_coupling_by_keyword(scale):
    def coupling(config, needs, frame, *, factor=scale):
        CALLS.append("coupling")
        return Result("coupling", "converged", {"J": factor * frame["dipole"]})

    return coupling


def refusal(store, target):
    """Return the reason. ``plan`` and ``run`` agree and calculate nothing."""
    before = list(CALLS)
    planned, run = (
        rejection(method, target, ("mean",)).reason for method in (store.plan, store.run)
    )
    assert planned == run and before == CALLS
    return planned


def test_function_defined_again_gives_the_old_result(calls):
    first, again = scaled_coupling(1.0), scaled_coupling(1.0)
    assert first is not again
    store = TaskStore()
    old = store.run(workflow(coupling=first), ("mean",))["mean"]
    calls.clear()
    assert np.array_equal(store.run(workflow(coupling=again), ("mean",))["mean"], old)
    assert calls == []


def another_function(config, needs, *inputs):
    return Result("other", "converged", {})


CHANGED = {
    **{kind: ({}, {kind: another_function}) for kind in FUNCTIONS},
    "default": ({"coupling": scaled_coupling(1.0)}, {"coupling": scaled_coupling(2.0)}),
    "keyword default": (
        {"coupling": scaled_coupling_by_keyword(1.0)},
        {"coupling": scaled_coupling_by_keyword(2.0)},
    ),
}


@pytest.mark.parametrize("name", CHANGED)
def test_changed_function_needs_a_new_version(calls, name):
    """The program cannot know which of the two functions the user wants."""
    first, second = CHANGED[name]
    store = TaskStore()
    store.run(workflow(**first), ("mean",))
    assert refusal(store, workflow(**second)) == "method_conflict"
    calls.clear()
    store.run(workflow(**first), ("mean",))
    assert calls == []


def coupling_change(config, needs, first, second):
    CALLS.append("change")
    return Result("change", "converged", {"mean": second["J"] - first["J"]})


def test_two_functions_in_one_workflow(calls):
    frame = first_frame(workflow())
    couplings_of_frame = [
        (Task("coupling", "dipole", "1", {"i": i}, function, ((frame, ("dipole",)),)), ("J",))
        for i, function in enumerate([dipole_coupling, doubled_dipole_coupling])
    ]
    target = Task("change", "exact", "1", {}, coupling_change, tuple(couplings_of_frame))
    assert refusal(TaskStore(), target) == "method_conflict"
    assert calls == []


def test_partial_function_is_rejected():
    """Its arguments have no place in the declaration."""
    with pytest.raises(TypeError, match="plain Python function"):
        workflow(propagation=partial(evolution, needs=("populations",)))


def test_coupling_cannot_read_an_undeclared_quantity(calls):
    store = TaskStore()
    store.run(workflow(), ("mean",))
    save_all_quantities(store)
    calls.clear()
    target = workflow(**DENSITY | {"quantity": "dipole"})
    assert rejection(store.run, target, ("mean",)).reason == "missing_field"
    assert calls == ["coupling"]


@pytest.mark.parametrize("last", [0, 5, 79])
def test_unconverged_frame_stops_the_run(calls, last):
    change = expected_populations(wrong=last) - expected_populations()
    assert abs(change).max() > 1e-3  # a program that uses the energy gives wrong populations

    def electrons_that_stop(config, needs):
        found = electrons(config, needs)
        if config["frame"] != last:
            return found
        return Result("electrons", "max_steps", {**found.values, "energy": np.zeros(8)})

    store, target = TaskStore(), workflow(electrons=electrons_that_stop)
    assert rejection(store.run, target, ("mean",)).reason == "not_converged"
    order = [0, "coupling", *range(1, 80)]
    assert calls == order[: order.index(last) + 1]
    calls.clear()
    assert rejection(store.run, target, ("mean",)).reason == "not_converged"
    assert calls == [last]


def test_program_without_the_electronic_function(calls):
    """Such a program can use the stored quantities. It cannot calculate another one."""
    store = TaskStore()
    store.run(workflow(), ("mean",))
    calls.clear()
    assert refusal(store, workflow(**DENSITY, electrons=None)) == "missing_field"
    target = workflow(dt=4.0, electrons=None)
    store.run(target, ("mean",))
    assert calls == AFTER_COUPLING
    found = store.run(target.reads[0][0], ("populations",))["populations"]
    np.testing.assert_allclose(found, expected_populations(dt=4.0), rtol=0, atol=1e-10)


# A program of a user. pytest does not rewrite its functions. The recipe of the execution does not
# show the functions, so only the store can find that one changed.
PROGRAM = """
import json
import sys

import numpy as np

from q2m3 import tcsir
from q2m3.exciton import propagate, site_axes
from q2m3.tcsir import Execution, Reduction, Result, Snapshot, Task, TaskStore, TcsirError, Tensor


class States:
    version = "states.v1"

    def __init__(self, limit):
        self.limit, self.count = limit, 0

    def encode(self, output):
        if self.count == self.limit:
            raise InterruptedError
        self.count += 1
        return None, {"state": output}

    def decode(self, meta, arrays):
        return arrays["state"]


def coupling(config, needs):
    return Result("coupling", "converged", {"J": COUPLING_SCALE * config["J"]})


def propagation(config, needs, coupling):
    zero = tcsir.EnergyZero("unknown", "random numbers")
    unchecked = Reduction("unknown", "no full model")
    axes = site_axes(("a", "b", "c"))
    operators = []
    for k, row in enumerate(config["energies"]):
        matrix = np.diag(row) + coupling["J"]
        tensor = Tensor("h", matrix, axes, "cm^-1", "test", zero=zero, reduction=unchecked)
        operators.append(Snapshot(k, float(k), tensor))
    place = tcsir.checkpoint_directory()
    run = Execution.open(place, problem=config, request=needs, codec=codec, software={})
    try:
        start = np.array([1.0, 0, 0])
        found = propagate(operators, start, TIME_SCALE * config["dt"], "fs", run)
        run.finish("converged")
    finally:
        run.close()
    return Result(run.id, "converged", {"populations": found.populations})


J = np.array([[0, 90.0, -20], [90, 0, 60], [-20, 60, 0]])
ENERGIES = np.array([[0, 100.0, 300], [50, 80, 200], [90, 20, 250], [10, 10, 400]])
first = Task("coupling", "given", "1", {"J": J}, coupling)
config = {"energies": ENERGIES, "dt": 5.0}
target = Task("propagation", "exact", "1", config, propagation, ((first, ("J",)),))
found = []
for root, limit in json.loads(sys.argv[1]):
    store, codec, outcome = TaskStore(root), States(limit), {}
    try:
        outcome["plan"] = [line.action for line in store.plan(target, ("populations",))]
    except TcsirError as error:
        outcome["plan"] = error.reason
    try:
        outcome["run"] = store.run(target, ("populations",))["populations"].tolist()
    except TcsirError as error:
        outcome["run"] = error.reason
    except InterruptedError:
        outcome["run"] = "interrupted"
    found.append(outcome | {"steps": codec.count, "calls": store.computed.total()})
print(json.dumps({"source": tcsir.__file__, "found": found}))
"""


def run_program(folder, jobs, seed, coupling="1", time="1"):
    """Run the program in a new process. Each job is a directory and a limit of the steps."""
    path = folder / f"program_{coupling}_{time}.py"
    path.write_text(PROGRAM.replace("COUPLING_SCALE", coupling).replace("TIME_SCALE", time))
    done = subprocess.run(
        [sys.executable, str(path), json.dumps([[str(root), limit] for root, limit in jobs])],
        env=os.environ | {"PYTHONHASHSEED": seed},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr
    output = json.loads(done.stdout.splitlines()[-1])
    assert output["source"] == tcsir.__file__
    return output["found"]


def files_below(*roots):
    return {path: path.read_bytes() for root in roots for path in root.rglob("*") if path.is_file()}


def test_changed_program_does_not_use_old_steps(tmp_path):
    complete, partly = tmp_path / "complete", tmp_path / "partly"
    first, stopped = run_program(tmp_path, [(complete, None), (partly, 2)], "1")
    assert first["plan"] == stopped["plan"] == ["compute", "compute"]
    assert (first["steps"], stopped["steps"]) == (4, 2)
    assert np.shape(first["run"]) == (4, 3) and stopped["run"] == "interrupted"
    before = files_below(complete, partly)
    assert before

    refused = {"plan": "method_conflict", "run": "method_conflict", "steps": 0, "calls": 0}
    for i, change in enumerate([{"coupling": "2"}, {"time": "2"}]):
        jobs = [(complete, None), (partly, None), (tmp_path / f"new {i}", None)]
        *others, right = run_program(tmp_path, jobs, "7", **change)
        assert others == [refused, refused]
        assert right["steps"] == 4
        assert abs(np.subtract(right["run"], first["run"])).max() > 0.01  # old steps are wrong
    assert files_below(complete, partly) == before

    again, continued = run_program(tmp_path, [(complete, None), (partly, None)], "7")
    assert (again["steps"], continued["steps"]) == (0, 2)
    assert again["run"] == continued["run"] == first["run"]


# --- Full model of the 3ENI sample ------------------------------------------------------------

# Bit m of the index of a state tells whether site m is excited.
ONE_SITE = 2 ** np.arange(8)
OTHER_STATES = np.setdiff1d(np.arange(256), ONE_SITE)
OCCUPIED = np.arange(256)[:, None] >> np.arange(8) & 1
LEAK = np.ix_(OTHER_STATES, ONE_SITE)
TURN = np.linalg.qr(np.random.default_rng(8).normal(size=(8, 8)))[0]
STEP = 0.005  # ps


def exponential(matrix, step):
    """Return the evolution for ``step`` ps. The mean energy does not change a population."""
    phase = 2 * np.pi * 2.99792458e-2 * step  # exact speed of light in cm/ps
    return expm(-1j * phase * (matrix - np.trace(matrix) / len(matrix) * np.eye(len(matrix))))


def observed(evolutions, states):
    """Return the populations of the full model for each time, selected state and start state.

    The columns of ``states`` are the selected states at each step.
    """
    vectors, found = states[0].astype(complex), []
    for evolution, columns in zip(evolutions, states, strict=True):
        vectors = evolution @ vectors
        found.append(np.abs(columns.conj().T @ vectors) ** 2)
    return np.array(found)


def test_full_reference_does_not_use_the_package():
    found = targets(Path(__file__).read_text(), __package__)
    package = {target.rpartition(".")[2] for target in found if target.startswith("q2m3.")}
    assert "expm" in exponential.__code__.co_names
    for function in (exponential, observed):
        assert set(function.__code__.co_names) & package == set()


def evolved(tensors, step, full_model=None):
    """Propagate one tensor for each step. Return the populations as ``observed`` and a run."""
    frames = [Snapshot(k, float(k), tensor) for k, tensor in enumerate(tensors)]
    runs = [propagate(frames, start, step, "ps", full_model=full_model) for start in np.eye(8)]
    return np.stack([run.populations for run in runs], axis=-1), runs[0]


def largest(difference):
    return np.abs(difference).max()


def with_leak(full, block):
    """Replace the elements between the sites and all other states of a real operator."""
    data = full.data.copy()
    data[LEAK] = data.T[LEAK] = block
    return replace(full, data=data)


def eight_states(matrix, labels):
    zero = sources.FMO_3ENI_ZERO
    return site_tensor("effective_hamiltonian", matrix, "cm^-1", zero, labels=labels)


@pytest.fixture(scope="module")
def operators(sample):
    """Return the full operator, a control without leakage, the projection and the site matrix."""
    _, given = sample
    full = given["full"]
    hamiltonian = eight_states(given["matrix"], given["labels"])
    return full, with_leak(full, 0), given["basis"], hamiltonian


def test_leakage_is_the_coupling_to_the_other_states(sample, operators):
    name, _ = sample
    full, _, basis, hamiltonian = operators
    # Neither the projected elements nor the other populations show the leakage.
    assert largest(full.data[np.ix_(ONE_SITE, ONE_SITE)] - hamiltonian.data) <= 1e-9
    inside = observed([exponential(full.data, 0.01)] * 500, [basis.data] * 500).sum(axis=1)
    assert 1e-4 < largest(1 - inside) < 1e-3

    found = check_closure(full, basis, hamiltonian, 1e-6)
    assert found.reduction.kind == "leaky"
    leakage = np.linalg.svd(full.data[LEAK], compute_uv=False)[0]
    assert leakage == pytest.approx({"A": 414.0, "image": 442.5}[name], abs=0.05)
    assert found.reduction == Reduction(
        "leaky",
        leakage=found.reduction.leakage,
        tolerance=1e-6,
        unit="cm^-1",
        model=tensor_id(full),
        projection=tensor_id(basis),
        matrix=tensor_id(hamiltonian),
    )
    assert abs(found.reduction.leakage - leakage) <= 1e-6
    assert np.array_equal(found.data, hamiltonian.data)


@pytest.mark.parametrize("turn", [np.eye(8), TURN], ids=["sites", "rotated"])
def test_closed_control_matches_the_full_model(operators, turn):
    _, control, basis, hamiltonian = operators
    states = replace(basis, data=basis.data @ turn)
    rotated = replace(hamiltonian, data=turn.T @ hamiltonian.data @ turn)
    closed = check_closure(control, states, rotated, 1e-6)
    assert closed.reduction.kind == "closed"
    model = tensor_id(control)
    found, run = evolved([closed] * 500, 0.01, model)
    assert (run.reduction.kind, run.reduction.model) == ("closed", model)
    expected = observed([exponential(control.data, 0.01)] * 500, [states.data] * 500)
    assert largest(found - expected) <= 1e-9
    assert largest(evolved([closed], 0.0, model)[0] - np.eye(8)) <= 1e-9


@pytest.fixture(scope="module")
def trajectory(operators):
    """Return the full matrix, its evolution and the checked site matrix for 80 frames.

    The energies of the sites change by different amounts. An equal change of all sites would not
    change a population.
    """
    _, control, basis, hamiltonian = operators
    matrices, evolutions, tensors = [], [], []
    for k in range(80):
        shift = 90 * np.cos(0.3 * k + 2.1 * np.arange(8))
        full = replace(control, data=control.data + np.diag(OCCUPIED @ shift))
        small = replace(hamiltonian, data=hamiltonian.data + np.diag(shift))
        matrices.append(full.data)
        evolutions.append(exponential(full.data, STEP))
        tensors.append(check_closure(full, basis, small, 1e-6))
    return matrices, evolutions, tensors


def named_models(tensors):
    return {k: tensor.reduction.model for k, tensor in enumerate(tensors)}


def test_closed_trajectory_matches_the_full_model(operators, trajectory):
    basis = operators[2]
    _, evolutions, tensors = trajectory
    parts = [tensor.reduction for tensor in tensors]
    assert {part.kind for part in parts} == {"closed"}
    assert len({part.model for part in parts}) == 80
    found, run = evolved(tensors, STEP, named_models(tensors))
    assert largest(found - observed(evolutions, [basis.data] * 80)) <= 1e-9
    assert largest(found - evolved(tensors[:1] * 80, STEP)[0]) > 0.1
    assert run.reduction == replace(
        parts[0],
        leakage=max(part.leakage for part in parts),
        model=run.reduction.model,
        matrix=None,
    )
    assert run.reduction.model not in {part.model for part in parts}


def limits(name, size, operators):
    """Return the operators of a closure check with an error of ``size``."""
    full, control, basis, hamiltonian = operators
    if name == "leakage":
        # The 2-norm of this block is ``size``. Its Frobenius norm is twice as large.
        block = full.data[LEAK]
        return with_leak(control, size * block / np.linalg.norm(block, 2)), basis, hamiltonian
    states, q = basis.data.copy(), control.data.copy()
    if name == "isometry":
        states[:, 3] *= np.sqrt(1 + size)
    elif name == "Hermitian":
        q[OTHER_STATES[5], OTHER_STATES[9]] += size
    small = states.T @ control.data @ states
    if name == "element":
        small[1, 2] += size
    return (
        replace(control, data=q),
        replace(basis, data=states),
        replace(hamiltonian, data=small),
    )


@pytest.mark.parametrize(
    "name, size, expected",
    [
        ("leakage", 0.99e-6, "closed"),
        ("leakage", 1.01e-6, "leaky"),
        ("element", 0.99e-6, "closed"),
        ("element", 1.01e-6, "source_mismatch"),
        ("element", 5.0, "source_mismatch"),
        # The energies are 2.5e4 cm^-1, so this error of the basis is a leakage of 2.5e-6 cm^-1.
        ("isometry", 0.99e-10, "leaky"),
        ("isometry", 1.01e-10, "invalid_projection"),
        ("isometry", 1.001**2 - 1, "invalid_projection"),
        ("Hermitian", 0.99e-6, "closed"),
        ("Hermitian", 1.01e-6, "invalid_projection"),
    ],
)
def test_closure_limits_of_the_sample(operators, name, size, expected):
    given = *limits(name, size, operators), 1e-6
    if expected in ("closed", "leaky"):
        assert check_closure(*given).reduction.kind == expected
    else:
        assert rejection(check_closure, *given).reason == expected


def test_declaration_decides_about_a_full_model(operators):
    """The operator is the same. Without a request, each declaration allows a propagation."""
    full, control, basis, hamiltonian = operators
    closed = check_closure(control, basis, hamiltonian, 1e-6)
    leaky = check_closure(full, basis, hamiltonian, 1e-6)
    unknown = replace(hamiltonian, reduction=UNCHECKED)
    expected, _ = evolved([closed], 1.0, tensor_id(control))
    for tensor, model in ((leaky, tensor_id(full)), (unknown, tensor_id(full))):
        assert rejection(evolved, [tensor], 1.0, model).reason == "not_closed"
    for tensor, kind in ((closed, "closed"), (leaky, "leaky"), (unknown, "unknown")):
        found, run = evolved([tensor], 1.0)
        assert np.array_equal(found, expected)
        assert run.reduction.kind == kind
        if kind == "unknown":
            assert UNCHECKED.reason in run.reduction.reason
        else:
            assert run.reduction == replace(tensor.reduction, matrix=None)


def test_request_names_another_full_model(operators):
    """The two full models have the same site matrix, but not the same populations."""
    full, control, basis, hamiltonian = operators
    closed = check_closure(control, basis, hamiltonian, 1e-6)
    sites = np.ix_(ONE_SITE, ONE_SITE)
    assert np.array_equal(full.data[sites], control.data[sites])
    states = [basis.data] * 500
    pair = [observed([exponential(q.data, 0.01)] * 500, states) for q in (full, control)]
    assert largest(pair[0] - pair[1]) > 0.1
    assert rejection(evolved, [closed], 1.0, tensor_id(full)).reason == "source_mismatch"


def test_large_tolerance_does_not_make_a_full_model(sample, operators):
    name, _ = sample
    full, _, basis, hamiltonian = operators
    loose = check_closure(full, basis, hamiltonian, 500.0)
    assert loose.reduction.kind == "closed"
    error = rejection(evolved, [loose], 0.01, tensor_id(full))
    assert error.reason == "not_closed" and "500.0 cm^-1" in str(error)
    found, _ = evolved([loose] * 500, 0.01)
    expected = observed([exponential(full.data, 0.01)] * 500, [basis.data] * 500)
    wrong = {"A": 0.184, "image": 0.209}[name]
    assert largest(found - expected) == pytest.approx(wrong, abs=1e-3)


BY_HAND = {
    "leaky renamed": (
        lambda: replace(checked(12.5).reduction, kind="closed"),
        "missing_evidence",
    ),
    "closed": (lambda: Reduction("closed"), "missing_evidence"),
    "leaky": (lambda: Reduction("leaky"), "missing_evidence"),
    "unknown": (lambda: Reduction("unknown"), "missing_reason"),
    "blank reason": (lambda: Reduction("unknown", " "), "missing_reason"),
    "none": (
        lambda: propagate(sequence(replace(checked(), reduction=None)), START, 1.0, "fs"),
        "missing_reduction",
    ),
}


@pytest.mark.parametrize("make, reason", BY_HAND.values(), ids=BY_HAND)
def test_declaration_needs_a_check(make, reason):
    assert rejection(make).reason == reason


@pytest.mark.parametrize("change", ["energies", "couplings", "assembled again"])
def test_changed_operator_loses_its_declaration(operators, change):
    _, control, basis, hamiltonian = operators
    closed = check_closure(control, basis, hamiltonian, 1e-6)
    labels, zero = hamiltonian.axes[0].labels, sources.COUPLING_ZERO
    if change == "energies":
        new = shift_sites(closed, 5.0 * np.arange(8))
    else:
        size = 5.0 if change == "couplings" else 0.0
        extra = size * (np.eye(8, k=1) + np.eye(8, k=-1))
        new = assemble(closed, site_tensor("site_couplings", extra, "cm^-1", zero, labels=labels))
    assert new.reduction.kind == "unknown" and new.reduction.reason
    assert closed.reduction.kind == "closed"
    found, run = evolved([new] * 100, 0.05)
    assert run.reduction.kind == "unknown"
    difference = largest(found - evolved([closed] * 100, 0.05)[0])
    assert difference <= 1e-9 if change == "assembled again" else difference > 0.1
    assert rejection(evolved, [new], 1.0, tensor_id(control)).reason == "not_closed"


def evolution_of_sites(config, needs):
    tensor = replace(eight_states(config["matrix"], config["labels"]), reduction=UNCHECKED)
    found = propagate([Snapshot(0, 0.0, tensor)], np.eye(8)[0], config["dt"], "ps")
    values = {"populations": found.populations, "operators": found.operators}
    return Result("propagation", "converged", values)


def test_stored_populations_get_the_current_declaration(sample, operators):
    _, given = sample
    full, control, basis, hamiltonian = operators
    nothing = {"full": None, "basis": None, "reason": "not checked yet"}
    record = replace(given["record"], reduction=("unknown", None, None, None, None))
    unknown = import_site_matrix(**given | nothing | {"record": record})
    leaky = import_site_matrix(**given)
    closed = check_closure(control, basis, hamiltonian, 1e-6)

    store = TaskStore()
    config = {"matrix": given["matrix"], "labels": list(given["labels"]), "dt": 1.0}
    expected = observed([exponential(control.data, 1.0)], [basis.data])[:, :, 0]
    for tensor, kind in ((unknown, "unknown"), (leaky, "leaky"), (closed, "closed")):
        task = Task("propagation", "exact", "1", config, evolution_of_sites)
        stored = store.run(task, ("populations", "operators"))
        given = stored["populations"], stored["operators"]
        assert store.computed == {"propagation": 1}
        # The caller propagated the same operator before with the declaration of that time.
        found = declare(*given, [Snapshot(0, 0.0, tensor)])
        assert found.reduction.kind == kind
        assert found.populations is stored["populations"]
        assert largest(found.populations - expected) <= 1e-9
    frames = [Snapshot(0, 0.0, closed)]
    assert declare(*given, frames, tensor_id(control)).reduction.kind == "closed"
    error = rejection(declare, *given, [Snapshot(0, 0.0, leaky)], tensor_id(full))
    assert error.reason == "not_closed"
    shifted = replace(shift_sites(closed, np.arange(8)), reduction=UNCHECKED)
    for other in (Snapshot(0, 0.0, shifted), Snapshot(0, 1.0, closed)):
        assert rejection(declare, *given, [other]).reason == "source_mismatch"


@pytest.mark.parametrize("at", [0, 40, 79])
def test_one_leaky_frame_is_found(operators, trajectory, at):
    full, _, basis, _ = operators
    matrices, _, tensors = trajectory
    leaking = with_leak(replace(full, data=matrices[at]), full.data[LEAK])
    frames = list(tensors)
    frames[at] = check_closure(leaking, basis, tensors[at], 1e-6)
    assert frames[at].reduction.kind == "leaky"
    error = rejection(evolved, frames, STEP, named_models(frames))
    assert error.reason == "not_closed" and f"Snapshot {at} is leaky" in str(error)
    assert evolved(frames, STEP)[1].reduction.kind == "leaky"


def another_axis(**change):
    """Declare another full basis for the same numbers. The states do not change."""

    def make(matrix, states):
        return matrix, states, states, change

    return make


def other_states(function):
    def make(matrix, states):
        states = function(matrix, states)
        return matrix, states, states, {}

    return make


def turned_full_basis(matrix, states):
    """Turn the basis of the full model. The projection has the same numbers as before."""
    turn = np.eye(256)
    turn[np.ix_(ONE_SITE, ONE_SITE)] = TURN
    return turn @ matrix @ turn.T, states, turn.T @ states, {"basis": "turned"}


def invariant_states(matrix, states):
    found = np.zeros((256, 8))
    block = matrix[np.ix_(OTHER_STATES, OTHER_STATES)]
    found[OTHER_STATES] = eigh(block, subset_by_index=[100, 107])[1]
    return found


# Each function returns the full matrix and the projection in the declared basis, the same states
# in the basis of the other frames, and the change of the declared axes.
PROJECTIONS = {
    "sign": other_states(lambda _, states: states * [1, 1, -1, 1, 1, 1, 1, 1]),
    "exchange": other_states(lambda _, states: states[:, exchanged(range(8), 3, 4)]),
    "rotation": other_states(lambda _, states: states @ TURN),
    "other subspace": other_states(invariant_states),
    "full basis": turned_full_basis,
    "sector": another_axis(sector="singlet"),
    "labels": another_axis(labels=tuple(f"{state:08b}" for state in range(256))),
}


@pytest.mark.parametrize("at", [0, 40, 79])
@pytest.mark.parametrize("kind", PROJECTIONS)
def test_one_frame_with_another_projection(operators, trajectory, kind, at):
    """Each frame is closed, but the amplitudes of one frame belong to other states."""
    _, control, basis, hamiltonian = operators
    matrices, evolutions, tensors = trajectory
    matrix, columns, states, change = PROJECTIONS[kind](matrices[at], basis.data)
    axes = tuple(replace(axis, **change) for axis in control.axes)
    full = replace(control, data=(matrix + matrix.T) / 2, axes=axes)
    projection = replace(basis, data=columns, axes=(axes[1], basis.axes[1]))
    small = replace(hamiltonian, data=columns.T @ matrix @ columns)
    frames = list(tensors)
    frames[at] = check_closure(full, projection, small, 1e-6)
    assert {tensor.reduction.kind for tensor in frames} == {"closed"}
    refused = rejection(evolved, frames, STEP, named_models(frames))
    assert refused.reason == "not_closed" and "projection bases" in str(refused)

    found, run = evolved(frames, STEP)
    assert run.reduction.kind == "unknown" and "projection bases" in run.reduction.reason
    all_states = [basis.data] * 80
    all_states[at] = states
    error = largest(found - observed(evolutions, all_states))
    assert error <= 1e-9 if kind in ("sector", "labels") else error > 0.01


def test_equal_projections_in_another_memory_layout(operators, trajectory):
    _, control, basis, _ = operators
    matrices, evolutions, tensors = trajectory
    data = np.where(basis.data == 0, -0.0, basis.data)
    projection = replace(basis, data=np.array(data, order="C"))
    assert np.array_equal(projection.data, basis.data)
    assert projection.data.tobytes() != basis.data.tobytes()  # negative zeros
    assert projection.data.flags.c_contiguous and basis.data.flags.f_contiguous
    frames = list(tensors)
    full = replace(control, data=matrices[40])
    frames[40] = check_closure(full, projection, tensors[40], 1e-6)
    found, run = evolved(frames, STEP, named_models(frames))
    assert run.reduction.kind == "closed"
    assert largest(found - observed(evolutions, [basis.data] * 80)) <= 1e-9


def test_bra_and_ket_of_the_sample_have_the_same_order(operators):
    _, control, basis, hamiltonian = operators
    labels = tuple(f"{state:08b}" for state in range(256))
    bra, ket = (replace(axis, labels=labels) for axis in control.axes)
    basis = replace(basis, axes=(ket, basis.axes[1]))
    full = replace(control, axes=(bra, ket))
    assert check_closure(full, basis, hamiltonian, 1e-6).reduction.kind == "closed"
    wrong_full = replace(full, axes=(replace(bra, labels=labels[::-1]), ket))
    assert rejection(check_closure, wrong_full, basis, hamiltonian, 1e-6).reason == "axis_labels"
    bra, ket = hamiltonian.axes
    wrong = replace(hamiltonian, axes=(replace(bra, labels=bra.labels[::-1]), ket))
    assert rejection(check_closure, full, basis, wrong, 1e-6).reason == "axis_labels"


OTHER_FIELDS = {
    "quantity": "tunnel_matrix",
    "data": SITES + 5 * np.eye(3),
    "axes": site_axes(LABELS[::-1]),
    "unit": "hartree",
    "convention": "ket bra",
    "zero": EnergyZero("unknown", "another source"),
}


def test_declaration_does_not_fit_another_tensor():
    closed = checked()
    # A new field of Tensor must be added here or to the fields that the declaration ignores.
    assert OTHER_FIELDS.keys() == {field.name for field in fields(Tensor)} - {"source", "reduction"}
    for name, value in OTHER_FIELDS.items():
        assert rejection(replace, closed, **{name: value}).reason == "missing_evidence", name
    assert replace(closed, source="another file").reduction == closed.reduction


def writeable(tensor):
    tensor.data.flags.writeable = True
    return tensor


IN_PLACE = {
    "as given": lambda tensor: tensor,
    "flag": writeable,
    "pickle": lambda tensor: writeable(pickle.loads(pickle.dumps(tensor))),
}


def checked_operator(config, needs):
    return Result("operator", "converged", {"operator": checked()})


def careless_evolution(config, needs, upstream):
    tensor = IN_PLACE[config["how"]](upstream["operator"])
    tensor.data[0, 0] += config["change"]
    model = tensor.reduction.model
    found = propagate([Snapshot(0, 0.0, tensor)], START, 1.0, "fs", full_model=model)
    return Result("propagation", "converged", {"kind": found.reduction.kind})


@pytest.mark.parametrize("how", IN_PLACE)
def test_operator_changed_in_a_stage(how):
    def run(change):
        source = Task("operator", "given", "1", {}, checked_operator)
        config, reads = {"how": how, "change": change}, ((source, ("operator",)),)
        task = Task("propagation", "exact", "1", config, careless_evolution, reads)
        return TaskStore().run(task, ("kind",))["kind"]

    if how == "as given":
        with pytest.raises(ValueError, match="read-only"):
            run(5.0)
        return
    assert run(0.0) == "closed"  # the refusal comes from the change, not from the flag
    assert rejection(run, 5.0).reason == "missing_evidence"


def test_limit_is_converted_from_hartree(operators):
    """The number 1e-6 is the limit in cm^-1. In hartree it is 0.22 cm^-1."""
    full, control, basis, hamiltonian = operators
    block = full.data[LEAK]
    leaking = with_leak(control, 0.2 * block / np.linalg.norm(block, 2))
    full, small = (
        replace(tensor, data=tensor.data / CM, unit="hartree") for tensor in (leaking, hamiltonian)
    )
    closed = check_closure(full, basis, small, 1e-6)
    assert (closed.reduction.kind, closed.reduction.tolerance) == ("closed", 1e-6)
    assert closed.reduction.leakage * CM == pytest.approx(0.2, rel=1e-6)
    error = rejection(evolved, [closed], 1.0, tensor_id(full))
    assert error.reason == "not_closed" and "1e-06 hartree" in str(error)
    strict = check_closure(replace(full, data=control.data / CM), basis, small, 1e-6 / CM)
    assert evolved([strict], 1.0, strict.reduction.model)[1].reduction.kind == "closed"


def test_registered_declaration_without_the_leakage(operators):
    """The last digits of the leakage depend on the computer. The tolerance does not."""
    full, _, basis, hamiltonian = operators
    tensor = check_closure(full, basis, hamiltonian, 1e-6)
    record, declared = SourceRecord.of(tensor), tensor.reduction
    other = replace(declared, leakage=np.nextafter(declared.leakage, np.inf))
    assert other != declared
    check_source(replace(tensor, reduction=other), record)
    other = check_closure(full, basis, hamiltonian, 2e-6)
    assert other.reduction.kind == "leaky"
    error = rejection(check_source, other, record)
    assert error.reason == "source_mismatch" and "The reduction of" in str(error)


@pytest.mark.parametrize("tolerance", [np.nan, np.inf, -np.inf])
def test_import_rejects_a_tolerance_without_a_limit(sample, tolerance):
    _, given = sample
    error = rejection(import_site_matrix, **given, tolerance=tolerance)
    assert error.reason == "non_finite"
