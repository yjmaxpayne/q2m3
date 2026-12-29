"""Import of site matrices, and the changes that the exciton model makes to them.

The registered values come from ``exciton_sources``, which does not use the import. The matrices of
the closure tests are built from their blocks, so the leakage is known without the check.
"""

import csv
from dataclasses import fields, replace
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import physical_constants

from q2m3.exciton import (
    assemble,
    controlled_phase,
    import_site_matrix,
    shift_sites,
    site_axes,
)
from q2m3.tcsir import (
    ENERGY_UNITS,
    Axis,
    EnergyZero,
    Reduction,
    SourceRecord,
    TcsirError,
    Tensor,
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
