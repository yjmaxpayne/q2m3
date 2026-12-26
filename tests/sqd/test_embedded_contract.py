"""Input record, resource domain, errors, versions and null reasons of embedded results."""

from __future__ import annotations

import copy
import dataclasses
import importlib.metadata
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from q2m3.environment import MMEnvironment, PEParams, PlacedMolecule, SolventSpecies
from q2m3.interfaces import embedded_frame, polarizable_embedding
from q2m3.interfaces.embedded_frame import ActiveSpaceSpec, IntegralSpec
from q2m3.interfaces.polarizable_embedding import InducedDipoleConvergenceError
from q2m3.molecule import MoleculeConfig
from q2m3.solvation.solvent import TIP3P_SPECIES
from q2m3.sqd import embedded, embedded_contract
from q2m3.sqd.config import LUCJConfig, ReferenceConfig
from q2m3.sqd.embedded import EmbeddedSQDResult, run_sqd_embedded
from q2m3.sqd.embedded_contract import (
    EmbeddedInput,
    check_embedded_document,
    embedded_document,
    read_embedded_result,
    write_embedded_result,
)
from tests.sqd.test_embedded import (
    FULL,
    H3O,
    EntryStep,
    _entry,
    _entry_with_problem,
    _h2,
    _pyscf_qmmm_rhf,
    _single_blas_thread,
)
from tests.sqd.test_embedded_resources import _count_scf

INPUT_FIELDS = {
    "schema_version",
    "qm",
    "active",
    "environment",
    "cell",
    "model",
    "frame",
    "solver",
    "integrals",
    "report_frame_loss",
    "pe_options",
    "lucj",
    "reference",
    "seed",
    "allow_partial_subspace",
}
ERROR_NAMES = {
    "solver",
    "active_space_correlation",
    "basis",
    "environment",
    "sampling",
    "integral_approximation",
}
SQD_INPUTS = {"lucj", "reference", "seed", "allow_partial_subspace"}
PARTIAL = ([1, 2], [2])
FITTED = IntegralSpec.density_fitting()


def _run(qm=None, **kw):
    """Run the entry on H2 in vacuum with HF, unless ``kw`` says otherwise."""
    args = dict(active=ActiveSpaceSpec.contiguous(2, 2), environment=None, model=None)
    args |= dict(frame="vacuum", solver="hf") | kw
    return run_sqd_embedded(_h2() if qm is None else qm, **args)


def _null_paths(result) -> set[str]:
    """Null values by dotted path, read from the result without the contract module."""
    groups = {
        "": {f.name: getattr(result, f.name) for f in dataclasses.fields(result)},
        "input.": {name: getattr(result.input, name) for name in INPUT_FIELDS},
        "errors.": result.errors,
        "timings_s.": result.timings_s,
    }
    return {p + name for p, group in groups.items() for name, v in group.items() if v is None}


def _assert_reasons(result) -> set[str]:
    """Each null value has a reason, and each reason has a null value."""
    nulls = _null_paths(result)
    assert set(result.null_reasons) == nulls
    for path, reason in result.null_reasons.items():
        assert isinstance(reason, str) and reason.strip(), path
    return nulls


def test_input_has_the_declared_fields() -> None:
    assert {f.name for f in dataclasses.fields(EmbeddedInput)} == INPUT_FIELDS
    assert len(INPUT_FIELDS) == 15


@pytest.mark.parametrize("version", ["embedded.input.v0", "embedded.input.v2", "", None])
def test_input_rejects_unknown_version(version) -> None:
    record = _run().input
    values = {f.name: getattr(record, f.name) for f in dataclasses.fields(record)}
    assert values["schema_version"] == "embedded.input.v1"
    EmbeddedInput(**values)
    with pytest.raises(ValueError, match="schema_version"):
        EmbeddedInput(**{**values, "schema_version": version})


@pytest.mark.parametrize("cell", [20.0 * np.eye(3), ()], ids=["box", "empty"])
def test_cell_is_rejected_before_any_scf(monkeypatch, cell) -> None:
    starts = _count_scf(monkeypatch, stop=False)
    with pytest.raises(NotImplementedError, match="periodic"):
        _run(cell=cell)
    assert starts == []


def test_run_without_cell_records_null_cell(monkeypatch) -> None:
    starts = _count_scf(monkeypatch, stop=False)
    result = _run(cell=None)
    assert starts == [1]
    assert np.isfinite(result.total_energy) and result.total_energy == _run().total_energy
    assert result.input.cell is None and result.null_reasons["input.cell"]


@pytest.mark.parametrize("explicit", [False, True], ids=["defaults", "explicit"])
def test_input_records_effective_sqd_values(monkeypatch, explicit) -> None:
    given, expected = {}, (0, LUCJConfig(), ReferenceConfig(), False)
    if explicit:
        expected = (7, LUCJConfig(shots=1234), ReferenceConfig(rss_budget_mb=5000.0), True)
        names = ("seed", "lucj", "reference", "allow_partial_subspace")
        given = dict(zip(names, expected, strict=True))
    record = _entry(monkeypatch, EntryStep(strings=FULL), solver="sqd", **given).input
    assert record.seed is not None
    got = (record.seed, record.lucj, record.reference, record.allow_partial_subspace)
    assert got == expected


@pytest.mark.sqd
@pytest.mark.parametrize("given", [{}, {"seed": 7, "lucj": LUCJConfig(shots=2000)}], ids=len)
def test_input_records_values_the_sampler_used(monkeypatch, given) -> None:
    """The record equals the arguments of the real sampling worker."""
    _single_blas_thread(monkeypatch)
    run, used = embedded._run, []

    def recording_run(function, arrays, kwargs, reference):
        used.append(kwargs)
        return run(function, arrays, kwargs, reference)

    monkeypatch.setattr(embedded, "_run", recording_run)
    result = _run(solver="sqd", allow_partial_subspace=True, **given)
    record = result.input
    (worker,) = used
    for name in ("seed", "lucj", "reference"):
        assert getattr(record, name) == worker[name] is not None, name
    assert record.seed == result.sqd_result.seed == given.get("seed", 0)
    assert result.errors["solver"] == result.residual is not None
    _assert_reasons(result)


@pytest.mark.parametrize(
    "integrals",
    [IntegralSpec.exact(), FITTED, IntegralSpec.density_fitting("weigend")],
    ids=["exact", "default-aux", "weigend"],
)
def test_input_records_integrals_of_the_run(monkeypatch, integrals) -> None:
    result, problem = _entry_with_problem(
        monkeypatch,
        _h2(),
        active=ActiveSpaceSpec.contiguous(2, 2),
        environment=None,
        model=None,
        frame="vacuum",
        solver="casci",
        integrals=integrals,
    )
    assert result.input.integrals == problem.frame_data.integrals == integrals


def _helium_grid() -> MoleculeConfig:
    """20 He atoms 3 Angstrom apart: 100 AO in 6-31G**."""
    coords = [[3.0 * i, 3.0 * j, 3.0 * k] for i in range(5) for j in range(2) for k in range(2)]
    return MoleculeConfig("he20", ["He"] * 20, coords, 0, 2, 2, "6-31g**")


@pytest.mark.parametrize(
    ("qm", "n_ao", "box"),
    [(_h2, 2, (96, 24)), (_helium_grid, 100, (112, 3))],
    ids=["first-box", "second-box"],
)
def test_resource_domain_is_the_matched_box(qm, n_ao, box) -> None:
    result = _run(qm())
    assert result.density_in.shape == (n_ao, n_ao)
    assert result.resource_domain == box


def _sodium_chloride() -> MMEnvironment:
    """One ion pair as custom sites. No solvent-solvent term is used, so the LJ values are 0."""
    species = SolventSpecies(
        name="nacl",
        symbols=("Na", "Cl"),
        local_coords=[[0.0, 0.0, 0.0], [2.36, 0.0, 0.0]],
        charges=[1.0, -1.0],
        lj_sigma=[0.0, 0.0],
        lj_epsilon=[0.0, 0.0],
        net_charge=0.0,
        source="unit charges at the gas-phase distance; electrostatics only",
    )
    return MMEnvironment((PlacedMolecule(species, np.eye(3), np.array([0.0, 0.0, 4.0])),))


def test_custom_sodium_chloride_sites(monkeypatch) -> None:
    qm = MoleculeConfig("h3o", ["O", "H", "H", "H"], H3O.tolist(), 1, 4, 4, "sto-3g")
    environment = _sodium_chloride()
    kw = dict(active=ActiveSpaceSpec.contiguous(4, 4), solver="hf")
    vacuum = _run(qm, **kw).total_energy
    result, problem = _entry_with_problem(
        monkeypatch, qm, environment=environment, model="point_charge", frame="relaxed", **kw
    )
    assert abs(result.total_energy - _pyscf_qmmm_rhf(problem, environment)) <= 1e-8
    assert abs(result.total_energy - vacuum) > 1e-4
    (placed,) = result.input.environment.molecules
    assert placed.species.symbols == ("Na", "Cl")
    assert placed.species.charges.tolist() == [1.0, -1.0]
    _assert_reasons(result)


@pytest.mark.parametrize("integrals", [IntegralSpec.exact(), FITTED], ids=["exact", "fitted"])
@pytest.mark.parametrize("solver", ["hf", "casci", "sqd"])
def test_errors_hold_only_the_solver_residual(monkeypatch, solver, integrals) -> None:
    step = EntryStep(strings=FULL)
    result = _entry(monkeypatch, step, solver=solver, integrals=integrals)
    assert set(result.errors) == ERROR_NAMES
    if solver == "sqd":
        assert result.residual is not None and result.residual != 0.0
        assert result.errors["solver"] == result.residual
    else:
        assert result.errors["solver"] is None and result.null_reasons["errors.solver"].strip()
    assert all(result.errors[name] is None for name in ERROR_NAMES - {"solver"})
    assert (
        result.null_reasons["errors.integral_approximation"]
        == {
            "exact": "the screening error of exact integrals is not estimated",
            "density_fitting": "not estimated in this run",
        }[integrals.method]
    )


class _FailingRerun(EntryStep):
    """The rerun on the last sampled set fails: 15 phase-1 and 3 phase-2 steps come first."""

    def __call__(self, problem, d_in, determinants=None):
        if len(self.calls) == 18:
            raise InducedDipoleConvergenceError("scripted")
        return super().__call__(problem, d_in, determinants)


# Energies and density shifts: phase 1 oscillates for 15 steps, phase 2 converges in 3.
FROZEN = (
    [-1.0, -1.1] * 7 + [-1.0] + [-2.0, -2.001, -2.001],
    [1e-2, 2e-2] * 7 + [1e-2] + [1e-2, 1e-3, 1e-3],
)
FREEZE = {"determinants_frozen_at", "freeze_sensitivity_ha", "freeze_sensitivity_reason"}
BASELINE = {"baseline_energy", "baseline_tier", "baseline_method"}


@pytest.mark.parametrize(
    ("model", "solver", "step", "null", "present"),
    [
        (None, "hf", None, {"residual", "input.model", "input.environment"}, set()),
        ("point_charge", "casci", None, {"residual", "input.pe_options"}, {"input.model"}),
        ("pe", "casci", None, {"input.pe_options"}, {"environment_polarization_ha"}),
        (None, "sqd", EntryStep(strings=FULL), BASELINE | FREEZE, {"residual"}),
        (None, "sqd", EntryStep(strings=PARTIAL), FREEZE, BASELINE | {"timings_s.baseline"}),
        (
            "pe",
            "sqd",
            EntryStep(*FROZEN, strings=FULL),
            {"freeze_sensitivity_reason"},
            FREEZE - {"freeze_sensitivity_reason"} | {"single_shot_energy"},
        ),
        (
            "pe",
            "sqd",
            _FailingRerun(*FROZEN, strings=FULL),
            {"freeze_sensitivity_ha"},
            FREEZE - {"freeze_sensitivity_ha"},
        ),
    ],
    ids=["hf", "casci", "casci-pe", "sqd-full", "sqd-partial", "sqd-frozen", "sqd-rerun-fails"],
)
def test_null_values_and_reasons_match(
    monkeypatch, water_env, model, solver, step, null, present
) -> None:
    if model == "pe":
        pytest.importorskip("cppe")
    kw = dict(model=model, solver=solver, environment=water_env if model else None)
    if step is None:
        result = _run(**kw)
    else:
        baseline = SimpleNamespace(energy=-7.0, tier="T0", method="exact_casci")
        monkeypatch.setattr(embedded, "run_reference", lambda *a, **k: baseline)
        monkeypatch.setattr(
            polarizable_embedding, "environment_polarization", lambda potential, options: -0.1
        )
        result = _entry(monkeypatch, step, allow_partial_subspace=True, **kw)
        assert result.full_subspace is (step.strings == FULL)
    nulls = _assert_reasons(result)
    assert null <= nulls and not present & nulls
    assert (solver != "sqd") is ({f"input.{name}" for name in SQD_INPUTS} <= nulls)
    if "freeze_sensitivity_ha" in nulls and result.freeze_sensitivity_reason:
        assert result.null_reasons["freeze_sensitivity_ha"] == result.freeze_sensitivity_reason


def test_declared_result_fields_match_the_class() -> None:
    declared = tuple(f.name for f in dataclasses.fields(EmbeddedSQDResult))
    assert embedded_contract.RESULT_FIELDS == declared


def test_versions_are_read_in_each_call(monkeypatch, water_env) -> None:
    """The metadata can differ between processes, so compare with a read at call time."""
    names = {"q2m3", "numpy", "scipy", "pyscf"}
    assert _run().versions == {name: importlib.metadata.version(name) for name in names}
    find = importlib.metadata.distribution

    def changed(name):
        return SimpleNamespace(version=f"99.{name}") if name in names else find(name)

    with monkeypatch.context() as patch:
        patch.setattr(importlib.metadata, "distribution", changed)
        assert _run().versions == {name: f"99.{name}" for name in names}
    pytest.importorskip("cppe")
    versions = _run(model="pe", environment=water_env).versions
    assert set(versions) == names | {"cppe"}
    assert versions["cppe"] == importlib.metadata.version("cppe")


def test_result_states_schema_and_units() -> None:
    result = _run()
    assert result.schema_version == "embedded.result.v1"
    assert result.units == {
        "energy": "hartree",
        "coordinates": "angstrom",
        "density": "atomic units",
        "time": "s",
    }


def test_input_record_is_independent_of_the_caller(water_env) -> None:
    pytest.importorskip("cppe")
    qm, options = _h2(), {"induced_thresh": 1e-9}
    coords = [list(xyz) for xyz in qm.coords]
    record = _run(qm, model="pe", environment=water_env, pe_options=options).input
    qm.coords[0][0] += 1.0
    qm.symbols[0] = "He"
    options["induced_thresh"] = 1.0
    assert record.qm.coords == coords and record.qm.symbols == ["H", "H"]
    assert record.pe_options == {"induced_thresh": 1e-9}
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.seed = 1
    with pytest.raises(TypeError):
        record.pe_options["induced_thresh"] = 1.0


def _polarizable_ions() -> MMEnvironment:
    """Two different ion pairs with PE parameters, one on each side of the origin.

    A record that loses a field, or takes it from the other molecule, must differ from
    this environment. So no field holds a default value, and no value occurs twice. The
    numbers are test values, not fitted parameters.
    """
    sodium_chloride = SolventSpecies(
        name="nacl",
        symbols=("Na", "Cl"),
        local_coords=[[0.1, -0.2, 0.3], [2.4, 0.15, -0.25]],
        charges=[0.9, -0.9],
        lj_sigma=[2.35, 4.4],
        lj_epsilon=[0.13, 0.11],
        net_charge=0.0,
        source="first test species",
        pe=PEParams(
            {
                0: np.array([1.0, -1.0]),
                1: np.array([[0.02, -0.03, 0.05], [0.07, 0.11, -0.13]]),
                2: np.array(
                    [[0.1, 0.02, -0.03, 0.2, 0.04, -0.3], [-0.15, 0.05, 0.06, 0.25, -0.07, -0.1]]
                ),
            },
            np.array([[1.1, 0.12, -0.08, 1.3, 0.05, 0.9], [2.1, -0.2, 0.15, 1.9, 0.1, 2.3]]),
            "first test multipoles",
        ),
    )
    magnesium_fluoride = SolventSpecies(
        name="mgf",
        symbols=("Mg", "F"),
        local_coords=[[-0.12, 0.22, 0.35], [0.4, 1.8, -0.45]],
        charges=[1.8, -0.8],
        lj_sigma=[2.1, 3.1],
        lj_epsilon=[0.015, 0.06],
        net_charge=1.0,
        source="second test species",
        pe=PEParams(
            {
                0: np.array([1.7, -0.7]),
                1: np.array([[-0.04, 0.06, 0.08], [0.09, -0.12, 0.14]]),
                2: np.array(
                    [[0.3, -0.01, 0.07, -0.1, 0.08, -0.2], [0.35, 0.09, -0.11, -0.4, 0.13, 0.05]]
                ),
            },
            np.array([[0.6, 0.03, 0.04, 0.7, -0.02, 0.8], [1.2, 0.06, -0.09, 1.4, 0.07, 1.6]]),
            "second test multipoles",
        ),
    )
    turns = Rotation.from_rotvec([[0.3, 0.5, 0.7], [-0.8, 0.4, 0.2]]).as_matrix()
    return MMEnvironment(
        (
            PlacedMolecule(sodium_chloride, turns[0], np.array([0.3, -0.4, 4.0])),
            PlacedMolecule(magnesium_fluoride, turns[1], np.array([-0.6, 0.5, -5.0])),
        )
    )


def _field_values(value, path: str = "") -> dict[str, object]:
    """Values of nested dataclasses and mappings, by dotted path."""
    if dataclasses.is_dataclass(value):
        value = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    if not isinstance(value, Mapping):
        return {path: value}
    nested = (_field_values(v, f"{path}.{name}".lstrip(".")) for name, v in value.items())
    return {k: v for group in nested for k, v in group.items()}


def test_ion_fixture_has_no_default_or_repeated_value() -> None:
    """The record tests need this fixture: a value equal to a default hides a lost field."""
    first, second = (_field_values(m) for m in _polarizable_ions().molecules)
    assert set(first) == set(second)
    assert {f"species.pe.multipoles.{order}" for order in (0, 1, 2)} <= set(first)
    for path in first:
        assert not np.array_equal(first[path], second[path]), path
        for value in (first[path], second[path]):
            if value is first[path] and path == "species.net_charge":
                continue  # The other net charge is not 0.
            assert value is not None and np.all(np.asarray(value).astype(bool)), path
            if np.ndim(value):
                assert len(np.unique(value, axis=0)) == len(value), path
    for values in (first, second):
        assert np.abs(values["rotation"] - values["rotation"].T).max() > 0.1
        assert not np.array_equal(values["species.charges"], values["species.pe.multipoles.0"])
        assert not np.array_equal(values["species.lj_sigma"], values["species.lj_epsilon"])


@pytest.mark.parametrize("model", ["pe", "point_charge"])
def test_record_and_document_ignore_later_changes(model) -> None:
    environment, options = _polarizable_ions(), None
    if model == "pe":
        pytest.importorskip("cppe")
        options = {"induced_thresh": 1e-9}
    result = _run(model=model, environment=environment, pe_options=options)
    before = embedded_document(result)
    for placed in environment.molecules:
        placed.species.pe.multipoles[0] = np.array([0.5, -0.5])
    if options:
        options["induced_thresh"] = 1.0
    assert embedded_document(result) == before
    pe = before["input"]["environment"]["molecules"][0]["species"]["pe"]
    assert pe["multipoles"]["0"] == [1.0, -1.0]


def test_record_copies_nested_containers() -> None:
    """The record shares no mutable object with the caller, at any depth."""
    given = dict(
        active=ActiveSpaceSpec("avas", ao_labels=["C 2p"]),
        environment=_polarizable_ions(),
        pe_options={"nested": [1]},
        lucj=LUCJConfig(shots=10),
        reference=ReferenceConfig(rss_budget_mb=5000.0),
    )
    record = EmbeddedInput(
        qm=_h2(),
        cell=None,
        model="pe",
        frame="vacuum",
        solver="sqd",
        integrals=FITTED,
        report_frame_loss=False,
        seed=0,
        allow_partial_subspace=False,
        **given,
    )
    given["active"].ao_labels.append("N 2p")
    given["pe_options"]["nested"].append(2)
    object.__setattr__(given["lucj"], "shots", 20)
    object.__setattr__(given["reference"], "rss_budget_mb", 1.0)
    for placed in given["environment"].molecules:
        placed.species.pe.multipoles.clear()
    assert record.active.ao_labels == ["C 2p"]
    assert record.pe_options == {"nested": [1]}
    assert (record.lucj.shots, record.reference.rss_budget_mb) == (10, 5000.0)
    m0 = ([1.0, -1.0], [1.7, -0.7])
    for placed, expected in zip(record.environment.molecules, m0, strict=True):
        pe = placed.species.pe
        assert pe.multipoles[0].tolist() == expected
        for array in (placed.origin, placed.species.charges, pe.multipoles[0], pe.polarizability):
            with pytest.raises(ValueError, match="read-only"):
                array[...] = 0.0


def _scaled_species(species: SolventSpecies, factor: float) -> SolventSpecies:
    """The species with each of its numbers multiplied by ``factor``."""
    names = ("local_coords", "charges", "lj_sigma", "lj_epsilon", "net_charge")
    orders = {order: value * factor for order, value in species.pe.multipoles.items()}
    pe = PEParams(orders, species.pe.polarizability * factor, species.pe.source)
    numbers = {name: getattr(species, name) * factor for name in names}
    return dataclasses.replace(species, pe=pe, **numbers)


def _diverse_environment(*extra: SolventSpecies) -> MMEnvironment:
    """Molecules of the species A, B, A, C and D, plus one molecule of each ``extra`` species.

    C has the name of A but other values. D has one site and only order-0 multipoles.
    The numbers have many decimal places.
    """
    first, second = _polarizable_ions().molecules
    a, b = _scaled_species(first.species, 5 / 7), _scaled_species(second.species, 9 / 11)
    c = _scaled_species(first.species, 10 / 13)
    d = SolventSpecies(
        name="na",
        symbols=("Na",),
        local_coords=[[1 / 7, -1 / 9, 1 / 3]],
        charges=[2 / 3],
        lj_sigma=[7 / 3],
        lj_epsilon=[1 / 9],
        net_charge=2 / 3,
        source="third test species",
        pe=PEParams(
            {0: np.array([2 / 3])},
            np.array([[1 / 3, 1 / 70, 1 / 90, 2 / 7, 1 / 60, 2 / 9]]),
            "third test multipoles",
        ),
    )
    thirds = [[1, 2, 13], [2, -1, -14], [13, 1, 4], [-14, 5, 7], [5, 16, -1], [8, -16, 1]]
    turns = (first.rotation, second.rotation) * 3
    placed = zip((a, b, a, c, d, *extra), turns, np.array(thirds) / 3, strict=False)
    return MMEnvironment(tuple(PlacedMolecule(*fields) for fields in placed))


def test_diverse_environment_breaks_each_regularity() -> None:
    """The record tests need this fixture: a regular input hides a wrong record."""
    molecules = _diverse_environment(TIP3P_SPECIES).molecules
    a, b, again, c, d, water = species = [m.species for m in molecules]
    assert again is a and a.name != b.name
    assert c.name == a.name and not np.array_equal(c.charges, a.charges)
    assert [len(s.symbols) for s in species] == [2, 2, 2, 2, 1, 3]
    assert [set(s.pe.multipoles) for s in (a, b, c, d)] == [{0, 1, 2}] * 3 + [{0}]
    assert water.pe is None
    for placed in molecules[:-1]:
        for path, value in _field_values(placed).items():
            if isinstance(value, np.ndarray):
                assert np.any(np.round(value, 6) != value), path


def _unequal_leaves(got, want, path: str = "") -> list[str]:
    """Paths where two nested values differ in type, keys, length, order or any bit."""
    if isinstance(want, Mapping):
        if not isinstance(got, Mapping) or {*map(repr, got)} != {*map(repr, want)}:
            return [path]
    elif type(got) is not type(want):
        return [path]
    elif dataclasses.is_dataclass(want):
        return _unequal_leaves(vars(got), vars(want), path)
    elif isinstance(want, np.ndarray):
        same = (got.dtype, got.shape, got.tobytes()) == (want.dtype, want.shape, want.tobytes())
        return [] if same else [path]
    elif isinstance(want, list | tuple):
        if len(got) != len(want):
            return [path]
        got, want = dict(enumerate(got)), dict(enumerate(want))
    else:
        return [] if repr(got) == repr(want) else [path]
    return [p for key in want for p in _unequal_leaves(got[key], want[key], f"{path}.{key}")]


def test_comparison_reports_each_changed_leaf() -> None:
    want = {"x": 0.0, "n": 1, "row": [1.0, 2.0], "array": np.array([[0.0, 0.1]])}
    assert _unequal_leaves(copy.deepcopy(want), want) == []
    for name, wrong in (
        ("x", -0.0),
        ("x", 5e-324),
        ("n", 1.0),
        ("n", True),
        ("n", None),
        ("row", (1.0, 2.0)),
        ("row", [1.0]),
        ("row", [1.0, 2.0, 3.0]),
        ("array", np.array([[-0.0, 0.1]])),
        ("array", np.array([0.0, 0.1])),
        ("array", np.array([[0.0, 0.1]], dtype=np.float32)),
    ):
        assert _unequal_leaves(want | {name: wrong}, want) == [f".{name}"], (name, wrong)
    assert _unequal_leaves(want | {"row": [2.0, 1.0]}, want) == [".row.0", ".row.1"]
    assert _unequal_leaves(want | {"extra": None}, want) == [""]
    assert _unequal_leaves({"x": 0.0}, want) == [""]
    changed = _h2()
    changed.extra = None
    assert _unequal_leaves({"qm": changed}, {"qm": _h2()}) == [".qm"]


# The cases together give each argument a value that is not its default.
GIVEN_INPUTS = {
    "casci": dict(
        qm=MoleculeConfig("long", ["H", "H"], [[0.0, 0, 0], [0.0, 0, 0.9]], 0, 2, 2, "6-31g"),
        active=ActiveSpaceSpec.contiguous(2, 1),
        environment=_diverse_environment(TIP3P_SPECIES),
        model="point_charge",
        frame="relaxed",
        solver="casci",
        integrals=IntegralSpec.density_fitting("weigend"),
        report_frame_loss=True,
    ),
    "casci-pe": dict(
        environment=_diverse_environment(),
        model="pe",
        solver="casci",
        pe_options={"induced_thresh": 1e-9, "maxiter": 77},
    ),
    "pe-no-options": dict(environment=_diverse_environment(), model="pe", pe_options={}),
    "sqd": dict(
        solver="sqd",
        lucj=LUCJConfig(shots=1234),
        reference=ReferenceConfig(rss_budget_mb=5000.0),
        seed=3,
        allow_partial_subspace=True,
    ),
}


@pytest.mark.parametrize("case", GIVEN_INPUTS)
def test_input_records_every_argument(monkeypatch, case) -> None:
    assert set().union(*GIVEN_INPUTS.values()) == INPUT_FIELDS - {"schema_version", "cell"}
    given = GIVEN_INPUTS[case]
    if given.get("model") == "pe":
        pytest.importorskip("cppe")
    if case == "sqd":
        monkeypatch.setattr(embedded, "embedded_step", EntryStep(strings=FULL))
    defaults = dict(
        schema_version="embedded.input.v1",
        qm=_h2(),
        active=ActiveSpaceSpec.contiguous(2, 2),
        frame="vacuum",
        solver="hf",
        integrals=IntegralSpec.exact(),
        report_frame_loss=False,
    )
    record = _run(**given).input
    expected = dict.fromkeys(INPUT_FIELDS) | defaults | given
    assert _unequal_leaves(vars(record), expected) == []
    for name, value in expected.items():
        got = getattr(record, name)
        if isinstance(value, MMEnvironment):
            np.testing.assert_equal(dataclasses.asdict(got), dataclasses.asdict(value))
        else:
            assert got == value, name
            assert isinstance(value, dict) or type(got) is type(value), name


SQD_ONLY = (
    "determinants determinants_frozen_at freeze_sensitivity_ha freeze_sensitivity_reason "
    "sampled_iteration subspace_dims full_subspace sqd_result e_t0 residual baseline_energy "
    "baseline_tier baseline_method input.lucj input.reference input.seed "
    "input.allow_partial_subspace errors.solver timings_s.exact_reference timings_s.baseline"
).split()
PE_ONLY = ["environment_polarization_ha", "timings_s.environment_polarization"]
OPTIONS = ["pe_options", "input.pe_options"]
NO_ENVIRONMENT = ["input.environment", "input.model"]
ONE_STEP = ["last_delta_e", "single_shot_energy", "single_shot_density"]
# Null reasons of an exact HF run in vacuum.
HF_REASONS = {
    **dict.fromkeys(SQD_ONLY, "applies only to solver='sqd'"),
    **dict.fromkeys(PE_ONLY + OPTIONS, "applies only to model='pe'"),
    **dict.fromkeys(NO_ENVIRONMENT, "the calculation has no environment"),
    **dict.fromkeys(ONE_STEP, "the loop ran only one step"),
    "frame_loss_ha": "report_frame_loss is False",
    "input.cell": "the calculation is not periodic",
    "errors.active_space_correlation": "not estimated in this run",
    "errors.basis": "not estimated in this run",
    "errors.environment": "not estimated in this run",
    "errors.sampling": "not estimated in this run",
    "errors.integral_approximation": "the screening error of exact integrals is not estimated",
}
SQD_CHANGES = {
    **dict.fromkeys(SQD_ONLY),
    **dict.fromkeys(FREEZE, "the loop did not freeze a determinant set"),
    "timings_s.solver": "the stage did not run",  # the stand-in step runs no stage
}
FULL_SPACE = dict.fromkeys(
    BASELINE | {"timings_s.baseline"}, "the baseline runs only for a partial subspace"
)


@pytest.mark.parametrize(
    ("solver", "model", "strings", "changes"),
    [
        ("hf", None, None, {}),
        ("casci", "point_charge", None, dict.fromkeys(NO_ENVIRONMENT)),
        (
            "casci",
            "pe",
            None,
            dict.fromkeys(NO_ENVIRONMENT + PE_ONLY + ONE_STEP)
            | dict.fromkeys(OPTIONS, "the run used the cppe defaults"),
        ),
        ("sqd", None, FULL, SQD_CHANGES | FULL_SPACE),
        ("sqd", None, PARTIAL, SQD_CHANGES),
    ],
    ids=["hf", "point-charge", "pe", "sqd-full", "sqd-partial"],
)
def test_null_reasons_state_the_cause(
    monkeypatch, water_env, solver, model, strings, changes
) -> None:
    """``changes`` holds the differences to an HF run in vacuum. None removes an entry."""
    if model == "pe":
        pytest.importorskip("cppe")
    if strings is not None:
        baseline = SimpleNamespace(energy=-7.0, tier="T0", method="exact_casci")
        monkeypatch.setattr(embedded, "run_reference", lambda *a, **k: baseline)
        monkeypatch.setattr(embedded, "embedded_step", EntryStep(strings=strings))
    environment = water_env if model else None
    partial = strings == PARTIAL
    result = _run(
        solver=solver, model=model, environment=environment, allow_partial_subspace=partial
    )
    expected = {path: why for path, why in (HF_REASONS | changes).items() if why is not None}
    assert result.null_reasons == expected


def test_point_charge_run_reads_no_cppe_version(water_env) -> None:
    """The point-charge model also runs without cppe."""
    versions = _run(model="point_charge", environment=water_env).versions
    assert set(versions) == {"q2m3", "numpy", "scipy", "pyscf"}


def test_input_holds_the_merged_molecule() -> None:
    first = _h2()
    shifted = [[x, y + 5.0, z] for x, y, z in first.coords]
    second = MoleculeConfig("h2_2", ["H", "H"], shifted, 0, 2, 2, "sto-3g")
    record = _run([first, second]).input
    assert record.qm.symbols == ["H"] * 4 and record.qm.charge == 0
    assert record.qm.coords == first.coords + shifted


def test_stage_names_have_one_source() -> None:
    assert embedded_contract.STAGES is embedded_frame._STAGES
    assert set(_run().timings_s) == set(embedded_contract.STAGES)


def test_contract_module_loads_without_the_workflow() -> None:
    """Also detects dynamic imports at load time, which a source scan does not see."""
    code = (
        "import sys, q2m3.sqd.embedded_contract as c\n"
        "print(sorted(n for n in sys.modules if n == 'q2m3.sqd.embedded'"
        " or n.startswith('q2m3.solvation.')), c.__file__)"
    )
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    assert process.stdout.split() == ["[]", embedded_contract.__file__]


def _differences(value, node, path: str = "result") -> list[str]:
    """Paths where the document ``node`` differs from ``value`` of the result object.

    The function does not use the converter of the package. Floats must agree bit by bit.
    """
    if dataclasses.is_dataclass(value):
        value = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        if not isinstance(node, dict) or set(node) != {str(key) for key in value}:
            return [path]
        pairs = [(key, item, node[str(key)]) for key, item in value.items()]
    elif isinstance(value, np.ndarray):
        value = value.tolist()
        return _differences(value, node, path)
    elif isinstance(value, list | tuple):
        if not isinstance(node, list) or len(node) != len(value):
            return [path]
        pairs = [(i, *pair) for i, pair in enumerate(zip(value, node, strict=True))]
    else:
        value = value.item() if isinstance(value, np.generic) else value
        same = type(node) is type(value) and node == value
        if isinstance(value, float):
            same = same and node.hex() == value.hex()
        return [] if same else [path]
    return [p for key, *pair in pairs for p in _differences(*pair, f"{path}.{key}")]


def _reject_constant(name: str):
    raise AssertionError(f"the file holds {name}")


def _assert_file_holds(result, path) -> dict:
    """Write ``result``, read it back and compare the document with the result object."""
    assert result.total_energy != round(result.total_energy, 8)
    write_embedded_result(result, path)
    document = read_embedded_result(path)
    assert _differences(result, document) == []
    text = path.read_text(encoding="utf-8")
    assert json.loads(text, parse_constant=_reject_constant) == document
    assert embedded_document(result) == document
    return document


def _assert_string_orders(result, document) -> None:
    """The multipoles of the PE environment have integer keys in the result only."""
    (placed,) = result.input.environment.molecules
    assert set(placed.species.pe.multipoles) == {0, 1, 2}
    (molecule,) = document["input"]["environment"]["molecules"]
    assert set(molecule["species"]["pe"]["multipoles"]) == {"0", "1", "2"}


@pytest.mark.parametrize("case", ["hf-ions", "hf-fitted", "casci-pe"])
def test_file_holds_every_field_of_the_result(tmp_path, water_env, case) -> None:
    if case == "casci-pe":
        pytest.importorskip("cppe")
    kw = {
        "hf-ions": dict(model="point_charge", environment=_sodium_chloride(), frame="relaxed"),
        "hf-fitted": dict(integrals=FITTED),
        "casci-pe": dict(solver="casci", model="pe", environment=water_env, report_frame_loss=True),
    }[case]
    result = _run(**kw)
    document = _assert_file_holds(result, tmp_path / "result.json")
    if case == "casci-pe":
        _assert_string_orders(result, document)


@pytest.mark.sqd
def test_sqd_file_holds_every_field_of_the_result(monkeypatch, tmp_path, water_env) -> None:
    pytest.importorskip("cppe")
    _single_blas_thread(monkeypatch)
    result = _run(solver="sqd", model="pe", environment=water_env, allow_partial_subspace=True)
    document = _assert_file_holds(result, tmp_path / "result.json")
    _assert_string_orders(result, document)
    assert document["sqd_result"]["schema_version"] == "sqd.result.v1"
    assert document["input"]["seed"] == 0


@pytest.fixture(scope="module")
def fitted_result() -> EmbeddedSQDResult:
    return _run(integrals=FITTED)


@pytest.fixture(scope="module")
def fitted_document(fitted_result) -> dict:
    return embedded_document(fitted_result)


@pytest.fixture
def document(fitted_document) -> dict:
    """A valid document of a fitted HF run. Each test edits its own copy."""
    check_embedded_document(fitted_document)
    return copy.deepcopy(fitted_document)


def _owner(document: dict, path: str) -> tuple[dict, str]:
    """Return the object that holds the last name of ``path``, and that name."""
    *parents, name = path.split(".")
    for parent in parents:
        document = document[parent]
    return document, name


def _assert_rejected_at(document, path: str) -> None:
    with pytest.raises(ValueError, match=rf"^{re.escape(path)}: "):
        check_embedded_document(document)


def _names(cls) -> list[str]:
    return [f.name for f in dataclasses.fields(cls)]


REQUIRED = [
    prefix + name
    for prefix, names in {
        "": _names(EmbeddedSQDResult),
        "input.": _names(EmbeddedInput),
        "input.qm.": _names(MoleculeConfig),
        "input.active.": _names(ActiveSpaceSpec),
        "input.integrals.": _names(IntegralSpec),
        "errors.": embedded_contract.ERROR_KEYS,
        "timings_s.": embedded_contract.STAGES,
    }.items()
    for name in names
]


@pytest.mark.parametrize("path", REQUIRED)
def test_check_names_the_missing_field(document, path) -> None:
    owner, name = _owner(document, path)
    del owner[name]
    _assert_rejected_at(document, path)


@pytest.mark.parametrize(
    "reason",
    ["missing", "", "  ", "\t\n", 1, None],
    ids=["missing", "empty", "spaces", "tab", "number", "null"],
)
def test_check_needs_a_reason_for_each_null_value(document, reason) -> None:
    reasons = dict(document["null_reasons"])
    assert {"frame_loss_ha", "input.cell", "errors.basis", "timings_s.baseline"} <= set(reasons)
    for path in reasons:
        edited = {**reasons, path: reason}
        if reason == "missing":
            del edited[path]
        _assert_rejected_at({**document, "null_reasons": edited}, path)


@pytest.mark.parametrize("path", ["extra", "input.extra", "errors.extra", "timings_s.extra"])
def test_extra_null_value_needs_a_reason(document, path) -> None:
    owner, name = _owner(document, path)
    owner[name] = None
    _assert_rejected_at(document, path)
    document["null_reasons"][path] = "a reason"
    check_embedded_document(document)


def test_version_is_checked_before_the_fields() -> None:
    """A document of another version can have other fields, so the message names the version."""
    _assert_rejected_at({"schema_version": "embedded.result.v2"}, "schema_version")
    with pytest.raises(ValueError, match="must be 'embedded.result.v1'"):
        check_embedded_document({"schema_version": "embedded.result.v2"})


def test_check_rejects_a_reason_for_a_present_value(document) -> None:
    reasons = document["null_reasons"]
    groups = {"": document} | {f"{n}.": document[n] for n in ("input", "errors", "timings_s")}
    present = [
        prefix + name
        for prefix, group in groups.items()
        for name, value in group.items()
        if value is not None
    ]
    assert {"total_energy", "input.qm", "timings_s.reference_scf"} <= set(present)
    for path in present:
        _assert_rejected_at({**document, "null_reasons": {**reasons, path: "a reason"}}, path)


@pytest.mark.parametrize("auxbasis", ["missing", None, "", " "], ids=repr)
def test_fitted_document_needs_its_auxiliary_basis(document, auxbasis) -> None:
    integrals = document["input"]["integrals"]
    assert integrals == {"method": "density_fitting", "auxbasis": "def2-universal-jkfit"}
    integrals["auxbasis"] = auxbasis
    if auxbasis == "missing":
        del integrals["auxbasis"]
    with pytest.raises(ValueError, match=r"^input\.integrals.*: .*"):
        check_embedded_document(document)


def test_sqd_document_needs_its_sampling_inputs(document) -> None:
    """The recorded reason names another solver, so a null value contradicts the run."""
    record, reasons = document["input"], document["null_reasons"]
    record["solver"] = "sqd"
    wrong = {name: reasons.pop(f"input.{name}") for name in SQD_INPUTS}
    record.update(dict.fromkeys(SQD_INPUTS, 1))
    check_embedded_document(document)
    for name, reason in wrong.items():
        edited = copy.deepcopy(document)
        edited["input"][name] = None
        edited["null_reasons"][f"input.{name}"] = reason
        _assert_rejected_at(edited, f"input.{name}")


def test_unexpected_null_value_is_rejected() -> None:
    result = dataclasses.replace(_run(), gamma=None)
    with pytest.raises(ValueError, match="^gamma: "):
        embedded_document(result)


def test_keys_that_collide_as_strings_are_rejected() -> None:
    result = _run()
    components = {1: -1.0, "1": -2.0}
    with pytest.raises(ValueError, match="duplicate"):
        embedded_document(dataclasses.replace(result, components=components))
    kept = embedded_document(dataclasses.replace(result, components={1: -1.0, "2": -2.0}))
    assert kept["components"] == {"1": -1.0, "2": -2.0}


def _with_extra(text: str, value: str) -> str:
    """Add the JSON text ``value`` as an extra field. The checks accept extra fields."""
    return '{"extra": ' + value + ", " + text[1:]


# Case: the edit of a valid JSON text, and the start of the error message.
MALFORMED = {
    "empty": (lambda text: "", "Expecting value: line 1 column 1"),
    "truncated": (lambda text: text[:-1], "Expecting ',' delimiter"),
    "two-documents": (lambda text: text + text, "Extra data"),
    **{
        value: (lambda text, v=value: _with_extra(text, v), f"the number {value} is not finite")
        for value in ("NaN", "Infinity", "-Infinity", "1e999", "-1e999")
    },
    "duplicate-key": (lambda text: _with_extra(text, '1, "extra": 1'), "duplicate key 'extra'"),
    "duplicate-key-in-input": (
        lambda text: text.replace('"input": {', '"input": {"model": 1, ', 1),
        "duplicate key 'model'",
    ),
    "integer-5000-digits": (lambda text: _with_extra(text, "9" * 5000), "Exceeds the limit"),
    "integer-1e400": (
        lambda text: _with_extra(text, str(10**400)),
        "an integer of 401 characters is outside the float range",
    ),
    "nested-arrays": (
        lambda text: _with_extra(text, "[" * 100_000 + "]" * 100_000),
        "the JSON text is nested too deeply",
    ),
    "nested-objects": (
        lambda text: _with_extra(text, '{"a":' * 100_000 + "1" + "}" * 100_000),
        "the JSON text is nested too deeply",
    ),
    "array": (lambda text: "[]", "document: must be an object, got list"),
    "null": (lambda text: "null", "document: must be an object, got NoneType"),
    "string": (lambda text: '"x"', "document: must be an object, got str"),
    "number": (lambda text: "1", "document: must be an object, got int"),
    "latin-1": (
        lambda text: _with_extra(text, '"\u00e4"').encode("latin-1"),
        "'utf-8' codec can't decode byte 0xe4",
    ),
    "utf-16": (lambda text: text.encode("utf-16"), "'utf-8' codec can't decode byte 0xf"),
}


@pytest.mark.parametrize("case", MALFORMED)
def test_reader_rejects_malformed_text(document, tmp_path, case) -> None:
    edit, message = MALFORMED[case]
    content = edit(json.dumps(document))
    path = tmp_path / "result.json"
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    with pytest.raises(ValueError, match=f"^{re.escape(message)}"):
        read_embedded_result(path)


MISSING = object()
NO_REASON = "frame_loss_ha: the null value needs a reason in null_reasons"
NO_BASIS = "input.integrals: density fitting needs an auxiliary basis name, got "
# Case: the path to edit, its new value, and the error message.
INCONSISTENT = {
    **{
        f"{path}={value!r}": (path, value, f"{path}: must be {expected!r}, got {value!r}")
        for path, expected in (
            ("schema_version", "embedded.result.v1"),
            ("input.schema_version", "embedded.input.v1"),
        )
        for value in (expected[:-1] + "2", expected + "0", None, 1, [], {})
    },
    "missing-frame": ("input.frame", MISSING, "input.frame: the field is missing"),
    **{
        f"{path}={value!r}": (path, value, f"{path}: must be an object, got {type(value).__name__}")
        for path in (
            *("input", "errors", "timings_s", "null_reasons"),
            *("input.qm", "input.active", "input.integrals"),
        )
        for value in ([], None, "x")
    },
    "reason-missing": ("null_reasons.frame_loss_ha", MISSING, NO_REASON),
    "reason-blank": ("null_reasons.frame_loss_ha", " ", NO_REASON),
    "reason-number": ("null_reasons.frame_loss_ha", 1, NO_REASON),
    "reason-for-a-value": (
        "null_reasons.total_energy",
        "a reason",
        "total_energy: null_reasons has a reason, but the value is not null",
    ),
    **{
        f"method={method!r}": (
            "input.integrals",
            {"method": method, "auxbasis": None},
            f"input.integrals: unknown integral method {method!r}",
        )
        for method in ("cholesky", None, [])
    },
    "exact-with-basis": (
        "input.integrals.method",
        "exact",
        "input.integrals: exact integrals take no auxiliary basis, got 'def2-universal-jkfit'",
    ),
    "fitted-without-basis": ("input.integrals.auxbasis", None, NO_BASIS + "None"),
    "fitted-with-blank-basis": ("input.integrals.auxbasis", " ", NO_BASIS + "' '"),
    **{
        f"{name}={value!r}": (name, value, f"{name}: must be a finite number, got {value!r}")
        for name in ("total_energy", "e_solver", "reference_scf_energy", "wall_s")
        for value in ("-1.0", True, [1.0], None)
    },
}


@pytest.mark.parametrize("case", INCONSISTENT)
def test_reader_rejects_an_inconsistent_document(document, tmp_path, case) -> None:
    path, value, message = INCONSISTENT[case]
    owner, name = _owner(document, path)
    if value is MISSING:
        del owner[name]
    else:
        owner[name] = value
    file = tmp_path / "result.json"
    file.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        read_embedded_result(file)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("extra", "\u00e4"),
        ("input.extra", 10**300),
        ("gamma", "x"),
        ("input.frame", 1),
    ],
    ids=["extra-key", "extra-key-in-input", "gamma-string", "frame-number"],
)
def test_reader_accepts_what_it_does_not_check(document, tmp_path, path, value) -> None:
    owner, name = _owner(document, path)
    owner[name] = value
    file = tmp_path / "result.json"
    file.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    assert read_embedded_result(file) == document


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 10**400], ids=["nan", "inf", "huge"])
def test_check_rejects_numbers_that_no_file_can_hold(document, value) -> None:
    _assert_rejected_at({**document, "total_energy": value}, "total_energy")


def _nested_list(depth: int) -> list:
    nested: list = []
    for _ in range(depth):
        nested = [nested]
    return nested


NO_FORM = "the result has no JSON form: "
# Case: the changed fields of a valid result, and the start of the error message.
REJECTED_RESULTS = {
    # Only the parser can reject this one. The checker does not read ``components``.
    "nan-component": (lambda: {"components": {"qm": float("nan")}}, "the number NaN is not finite"),
    "nan-total-energy": (lambda: {"total_energy": float("nan")}, "the number NaN is not finite"),
    "infinite-wall-time": (lambda: {"wall_s": float("inf")}, "the number Infinity is not finite"),
    "huge-integer": (lambda: {"versions": {"q2m3": 10**400}}, "an integer of 401 characters"),
    "no-json-form": (lambda: {"versions": {"q2m3": object()}}, NO_FORM + "Object of type object"),
    "nested-too-deeply": (lambda: {"versions": _nested_list(100_000)}, NO_FORM + "maximum"),
    "null-without-reason": (lambda: {"gamma": None}, "gamma: the null value needs a reason"),
    "no-input-record": (lambda: {"input": None}, "input: must be an object, got NoneType"),
}


def _target(folder, existing: str | None):
    """Return an output path and the files that must be there after a failed write."""
    path = folder / "result.json"
    if existing is not None:
        path.write_text(existing)
    return path, {} if existing is None else {path.name: existing}


def _files(folder) -> dict[str, str]:
    return {path.name: path.read_text() for path in folder.iterdir()}


@pytest.mark.parametrize("existing", [None, "old content"], ids=["new", "existing"])
@pytest.mark.parametrize("case", REJECTED_RESULTS)
def test_rejected_result_leaves_the_target_unchanged(
    fitted_result, tmp_path, case, existing
) -> None:
    changes, message = REJECTED_RESULTS[case]
    result = dataclasses.replace(fitted_result, **changes())
    path, files = _target(tmp_path, existing)
    with pytest.raises(ValueError, match=f"^{re.escape(message)}"):
        write_embedded_result(result, path)
    assert _files(tmp_path) == files


@pytest.mark.parametrize("existing", [None, "old content"], ids=["new", "existing"])
def test_interrupted_write_leaves_the_target_unchanged(
    fitted_result, fitted_document, tmp_path, existing
) -> None:
    """The size limit of the process stops the write after 1000 bytes, like a full disk."""
    resource = pytest.importorskip("resource")
    assert len(json.dumps(fitted_document)) > 1000
    path, files = _target(tmp_path, existing)
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (1000, hard))
    try:
        with pytest.raises(OSError, match="File too large"):
            write_embedded_result(fitted_result, path)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    assert _files(tmp_path) == files


def test_write_to_a_directory_leaves_no_file(fitted_result, tmp_path) -> None:
    target = tmp_path / "result.json"
    target.mkdir()
    with pytest.raises(OSError):
        write_embedded_result(fitted_result, target)
    assert list(tmp_path.rglob("*")) == [target]


def test_write_replaces_the_file(monkeypatch, fitted_result, tmp_path) -> None:
    """A reader of the old file keeps the old content. The rename stays in one directory."""
    path, _ = _target(tmp_path, "old content")
    folders, replace = [], os.replace

    def recording_replace(source, target):
        folders.append(Path(source).parent)
        return replace(source, target)

    monkeypatch.setattr(os, "replace", recording_replace)
    with path.open() as reader:
        write_embedded_result(fitted_result, path)
        assert reader.read() == "old content"
    assert folders == [tmp_path]


def test_write_creates_parents_and_replaces_the_target(
    fitted_result, fitted_document, tmp_path
) -> None:
    path = tmp_path / "a" / "b" / "result.json"
    for result in (fitted_result, dataclasses.replace(fitted_result, wall_s=1.5)):
        write_embedded_result(result, path)
        assert read_embedded_result(path) == {**fitted_document, "wall_s": result.wall_s}
        assert list(path.parent.iterdir()) == [path]
