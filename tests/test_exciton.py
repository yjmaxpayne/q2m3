"""Import of site matrices, the changes that the exciton model makes to them, and their propagation.

The registered values come from ``exciton_sources``, which does not use the import. The matrices of
the closure tests are built from their blocks, so the leakage is known without the check. The
expected populations come from matrix exponentials with their own constants.
"""

import csv
import json
from dataclasses import fields, replace
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import physical_constants
from scipy.linalg import expm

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


@pytest.fixture(params=ARCHIVES)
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
