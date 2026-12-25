# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Contract of embedded results: input record, field names, null reasons, JSON documents.

``q2m3.sqd.embedded`` imports this module. This module must not import it.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from functools import reduce
from importlib.metadata import version
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from q2m3.environment import MMEnvironment
from q2m3.interfaces.embedded_frame import _STAGES as STAGES
from q2m3.interfaces.embedded_frame import ActiveSpaceSpec, IntegralSpec
from q2m3.molecule import MoleculeConfig
from q2m3.sqd.config import LUCJConfig, ReferenceConfig
from q2m3.utils.io import _make_json_serializable
from q2m3.version import get_version

RESULT_SCHEMA = "embedded.result.v1"
INPUT_SCHEMA = "embedded.input.v1"
UNITS = MappingProxyType(
    {"energy": "hartree", "coordinates": "angstrom", "density": "atomic units", "time": "s"}
)
# Fields of ``EmbeddedSQDResult``, in order.
RESULT_FIELDS = (
    "total_energy",
    "components",
    "density_in",
    "density_out",
    "gamma",
    "e_solver",
    "determinants",
    "determinants_frozen_at",
    "freeze_sensitivity_ha",
    "freeze_sensitivity_reason",
    "sampled_iteration",
    "environment_polarization_ha",
    "frame",
    "frame_source",
    "frame_loss_ha",
    "solver",
    "history",
    "last_delta_e",
    "last_delta_d",
    "single_shot_energy",
    "single_shot_density",
    "reference_scf_energy",
    "active_space",
    "subspace_dims",
    "full_subspace",
    "sqd_result",
    "parameter_sources",
    "pe_options",
    "wall_s",
    "e_t0",
    "residual",
    "baseline_energy",
    "baseline_tier",
    "baseline_method",
    "active_orbitals_lowdin",
    "timings_s",
    "schema_version",
    "units",
    "input",
    "resource_domain",
    "errors",
    "versions",
    "null_reasons",
)
ERROR_KEYS = (
    "solver",
    "active_space_correlation",
    "basis",
    "environment",
    "sampling",
    "integral_approximation",
)

_SQD_RESULT_FIELDS = (
    "determinants",
    "determinants_frozen_at",
    "freeze_sensitivity_ha",
    "freeze_sensitivity_reason",
    "sampled_iteration",
    "subspace_dims",
    "full_subspace",
    "sqd_result",
    "e_t0",
    "residual",
    "baseline_energy",
    "baseline_tier",
    "baseline_method",
)
_SQD_INPUT_FIELDS = ("lucj", "reference", "seed", "allow_partial_subspace")
_SQD_ONLY = "applies only to solver='sqd'"
_PE_ONLY = "applies only to model='pe'"
_ONE_STEP = "the loop ran only one step"
_NOT_FROZEN = "the loop did not freeze a determinant set"
_PARTIAL_ONLY = "the baseline runs only for a partial subspace"
_NOT_ESTIMATED = "not estimated in this run"


@dataclass(frozen=True, kw_only=True)
class EmbeddedInput:
    """Inputs of one ``run_sqd_embedded`` call, with the values that took effect.

    The record holds copies, so later changes to the arguments do not change it. Do not
    change the arguments while the call runs, for example from another thread. The
    calculation uses the arguments themselves, so the record can then differ from it.

    Attributes:
        qm: Merged QM region, coordinates in Angstrom.
        active: Active-space choice.
        environment: MM environment, or None for ``model=None``.
        cell: Unit cell. Only None is supported.
        model: ``"point_charge"``, ``"pe"`` or None (vacuum).
        frame: ``"vacuum"`` or ``"relaxed"``.
        solver: ``"hf"``, ``"casci"`` or ``"sqd"``.
        integrals: Exact or fitted two-electron integrals.
        report_frame_loss: Whether the call also solved the other frame.
        pe_options: cppe options. None selects the cppe defaults.
        lucj: LUCJ configuration. None for other solvers than SQD.
        reference: Reference configuration. None for other solvers than SQD.
        seed: Sampling seed. None for other solvers than SQD.
        allow_partial_subspace: None for other solvers than SQD.
        schema_version: ``"embedded.input.v1"``.

    Raises:
        ValueError: ``schema_version`` is unknown.
        NotImplementedError: ``cell`` is not None.
    """

    schema_version: str = INPUT_SCHEMA
    qm: MoleculeConfig
    active: ActiveSpaceSpec
    environment: MMEnvironment | None
    cell: Any
    model: Literal["point_charge", "pe"] | None
    frame: Literal["vacuum", "relaxed"]
    solver: Literal["hf", "casci", "sqd"]
    integrals: IntegralSpec
    report_frame_loss: bool
    pe_options: Mapping[str, Any] | None
    lucj: LUCJConfig | None
    reference: ReferenceConfig | None
    seed: int | None
    allow_partial_subspace: bool | None

    def __post_init__(self) -> None:
        if self.schema_version != INPUT_SCHEMA:
            raise ValueError(
                f"schema_version must be {INPUT_SCHEMA!r}, got {self.schema_version!r}"
            )
        if self.cell is not None:
            raise NotImplementedError(
                "periodic boundary conditions are not supported; cell must be None"
            )
        copies = {n: deepcopy(getattr(self, n)) for n in ("qm", "active", "lucj", "reference")}
        if self.environment is not None:
            # The constructors copy the arrays and make them read-only. ``deepcopy`` would
            # make them writable.
            copies["environment"] = MMEnvironment(
                tuple(replace(m, species=replace(m.species)) for m in self.environment.molecules)
            )
        if self.pe_options is not None:
            copies["pe_options"] = MappingProxyType(deepcopy(dict(self.pe_options)))
        for name, value in copies.items():
            object.__setattr__(self, name, value)


def error_terms(residual: float | None) -> Mapping[str, float | None]:
    """Return the error terms (Hartree). Only the solver error of SQD has an estimate."""
    return MappingProxyType({**dict.fromkeys(ERROR_KEYS), "solver": residual})


def package_versions(model: str | None) -> Mapping[str, str]:
    """Read the package versions now. A process can see more than one q2m3 installation."""
    names = ("numpy", "scipy", "pyscf", *(("cppe",) if model == "pe" else ()))
    return MappingProxyType({"q2m3": get_version(), **{name: version(name) for name in names}})


def null_reasons(values: Mapping[str, Any]) -> Mapping[str, str]:
    """Return the reason of each null value, by dotted path such as ``errors.basis``.

    The rule covers the result fields and the entries of ``input``, ``errors`` and
    ``timings_s``. A null value that no run should have gets no reason.

    Args:
        values: Fields of ``EmbeddedSQDResult`` by name, without ``null_reasons``.
    """
    record: EmbeddedInput = values["input"]
    reasons = _result_reasons(values, record) | _input_reasons(record)
    reasons |= {f"errors.{name}": _NOT_ESTIMATED for name in ERROR_KEYS}
    reasons["errors.solver"] = _SQD_ONLY
    if record.integrals.method == "exact":
        reasons["errors.integral_approximation"] = (
            "the screening error of exact integrals is not estimated"
        )
    reasons |= _timing_reasons(record)
    groups = {
        "": values,
        "input.": vars(record),
        "errors.": values["errors"],
        "timings_s.": values["timings_s"],
    }
    paths = (p + name for p, group in groups.items() for name, v in group.items() if v is None)
    return MappingProxyType({path: reasons[path] for path in paths if path in reasons})


def _pe_options_reason(record: EmbeddedInput) -> str:
    return "the run used the cppe defaults" if record.model == "pe" else _PE_ONLY


def _result_reasons(values: Mapping[str, Any], record: EmbeddedInput) -> dict[str, str]:
    reasons = {
        "environment_polarization_ha": _PE_ONLY,
        "frame_loss_ha": "report_frame_loss is False",
        "last_delta_e": _ONE_STEP,
        "single_shot_energy": _ONE_STEP,
        "single_shot_density": _ONE_STEP,
        "pe_options": _pe_options_reason(record),
    }
    if record.solver != "sqd":
        return reasons | dict.fromkeys(_SQD_RESULT_FIELDS, _SQD_ONLY)
    frozen = values["determinants_frozen_at"] is not None
    return reasons | {
        "determinants_frozen_at": _NOT_FROZEN,
        "freeze_sensitivity_ha": values["freeze_sensitivity_reason"] or _NOT_FROZEN,
        "freeze_sensitivity_reason": (
            "freeze_sensitivity_ha has a value" if frozen else _NOT_FROZEN
        ),
        "baseline_energy": _PARTIAL_ONLY,
        "baseline_tier": _PARTIAL_ONLY,
        "baseline_method": _PARTIAL_ONLY,
    }


def _input_reasons(record: EmbeddedInput) -> dict[str, str]:
    vacuum = "the calculation has no environment"
    return {
        "input.cell": "the calculation is not periodic",
        "input.environment": vacuum,
        "input.model": vacuum,
        "input.pe_options": _pe_options_reason(record),
        **{f"input.{name}": _SQD_ONLY for name in _SQD_INPUT_FIELDS},
    }


def _timing_reasons(record: EmbeddedInput) -> dict[str, str]:
    is_sqd = record.solver == "sqd"
    return {f"timings_s.{name}": "the stage did not run" for name in STAGES} | {
        "timings_s.exact_reference": _SQD_ONLY,
        "timings_s.baseline": _PARTIAL_ONLY if is_sqd else _SQD_ONLY,
        "timings_s.environment_polarization": _PE_ONLY,
    }


def _names(record: type) -> tuple[str, ...]:
    return tuple(field.name for field in fields(record))


# Objects of a result document and their required fields. The first one is the document.
_REQUIRED_FIELDS = {
    "": RESULT_FIELDS,
    "input": _names(EmbeddedInput),
    "input.qm": _names(MoleculeConfig),
    "input.active": _names(ActiveSpaceSpec),
    "input.integrals": _names(IntegralSpec),
    "errors": ERROR_KEYS,
    "timings_s": STAGES,
    "null_reasons": (),
}
_REQUIRED_NUMBERS = ("total_energy", "e_solver", "reference_scf_energy", "wall_s")


def embedded_document(result: Any) -> dict[str, Any]:
    """Convert a result to a checked document of JSON objects, arrays and scalars.

    Object keys are strings: multipole order 0 becomes ``"0"``. Arrays become nested lists.

    Args:
        result: ``EmbeddedSQDResult`` of ``run_sqd_embedded``.

    Raises:
        ValueError: A value has no JSON form, a number is not finite, two keys are equal
            as strings, or ``check_embedded_document`` rejects the document.
    """
    return _checked_document(_json_text(result))


def check_embedded_document(document: Any) -> None:
    """Check the fields, versions, required numbers and null reasons of a document.

    Extra fields are accepted. An extra null value at the top level, or directly in
    ``input``, ``errors`` or ``timings_s``, also needs a reason. The types of other
    values are not checked. Fields that occur at the top level and in ``input``, such as
    ``solver``, are not compared.

    Args:
        document: Content of an ``embedded.result.v1`` file.

    Raises:
        ValueError: A required field is missing, a version is unknown, a required number
            is not finite, the integral choice is invalid, an SQD input is null for
            ``solver='sqd'``, or the null values and their reasons do not match. The
            message starts with the path of the field, such as ``input.integrals``.
    """
    # A document of another version can have other fields, so read the version first.
    if isinstance(document, dict) and "schema_version" in document:
        _check_version("schema_version", document["schema_version"], RESULT_SCHEMA)
    for path, names in _REQUIRED_FIELDS.items():
        node = reduce(lambda parent, name: parent[name], path.split(".") if path else (), document)
        if not isinstance(node, dict):
            raise ValueError(f"{path or 'document'}: must be an object, got {type(node).__name__}")
        for name in names:
            if name not in node:
                raise ValueError(f"{path + '.' if path else ''}{name}: the field is missing")
    for name in _REQUIRED_NUMBERS:
        if not _is_finite_number(document[name]):
            raise ValueError(f"{name}: must be a finite number, got {document[name]!r}")
    _check_input(document["input"])
    _check_null_reasons(document)


def write_embedded_result(result: Any, path: str | Path) -> None:
    """Write the document of ``result`` as JSON. An exception leaves ``path`` unchanged.

    The function writes a temporary file in the same directory and renames it to ``path``.
    A symbolic link at ``path`` is replaced itself, and its target keeps the old content.
    The new file has the default permissions. The content can be lost after a power
    failure. Two threads of one process must not write the same ``path`` at the same
    time: a call can then raise ``OSError``.

    Args:
        result: ``EmbeddedSQDResult`` of ``run_sqd_embedded``.
        path: Output file. Missing parent directories are created.

    Raises:
        ValueError: See ``embedded_document``.
        OSError: The file cannot be written.
    """
    text = _json_text(result)
    _checked_document(text)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_embedded_result(path: str | Path) -> dict[str, Any]:
    """Read a file of ``write_embedded_result`` and return its checked document.

    Raises:
        ValueError: The file is not UTF-8, is not strict JSON, has a duplicate key or a
            number outside the float range, is nested too deeply, or
            ``check_embedded_document`` rejects its document.
        OSError: The file cannot be read.
    """
    return _checked_document(Path(path).read_text(encoding="utf-8"))


def _json_text(result: Any) -> str:
    """Return the JSON text. ``_checked_document`` rejects its non-finite numbers."""
    try:
        return json.dumps(_make_json_serializable(result))
    except (TypeError, RecursionError) as error:
        raise ValueError(f"the result has no JSON form: {error}") from error


def _checked_document(text: str) -> dict[str, Any]:
    """Parse and check a document. The writer uses it too, so each written file is readable."""
    try:
        document = json.loads(
            text,
            object_pairs_hook=_unique_keys,
            parse_constant=_finite_float,
            parse_float=_finite_float,
            parse_int=_bounded_int,
        )
    except RecursionError as error:
        raise ValueError("the JSON text is nested too deeply") from error
    check_embedded_document(document)
    return document


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    node: dict[str, Any] = {}
    for key, value in pairs:
        if key in node:
            raise ValueError(f"duplicate key {key!r}")
        node[key] = value
    return node


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"the number {text} is not finite")
    return value


def _bounded_int(text: str) -> int:
    value = int(text)
    if not _is_finite_number(value):
        raise ValueError(f"an integer of {len(text)} characters is outside the float range")
    return value


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _check_version(path: str, value: Any, expected: str) -> None:
    if value != expected:
        raise ValueError(f"{path}: must be {expected!r}, got {value!r}")


def _check_input(record: Mapping[str, Any]) -> None:
    _check_version("input.schema_version", record["schema_version"], INPUT_SCHEMA)
    integrals = record["integrals"]
    try:
        IntegralSpec(integrals["method"], integrals["auxbasis"])
    except ValueError as error:
        raise ValueError(f"input.integrals: {error}") from error
    # ``null_reasons`` gives these fields the reason of the other solvers.
    for name in _SQD_INPUT_FIELDS if record["solver"] == "sqd" else ():
        if record[name] is None:
            raise ValueError(f"input.{name}: must not be null for solver='sqd'")


def _check_null_reasons(document: Mapping[str, Any]) -> None:
    reasons = document["null_reasons"]
    groups = {"": document} | {f"{n}.": document[n] for n in ("input", "errors", "timings_s")}
    nulls = [p + name for p, group in groups.items() for name, v in group.items() if v is None]
    for path in nulls:
        reason = reasons.get(path)
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"{path}: the null value needs a reason in null_reasons")
    for path in reasons:
        if path not in nulls:
            raise ValueError(f"{path}: null_reasons has a reason, but the value is not null")
