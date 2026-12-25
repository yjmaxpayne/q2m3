# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Contract of embedded results: input record, field names, errors, versions, null reasons.

``q2m3.sqd.embedded`` imports this module. This module must not import it.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from importlib.metadata import version
from types import MappingProxyType
from typing import Any, Literal

from q2m3.environment import MMEnvironment
from q2m3.interfaces.embedded_frame import _STAGES as STAGES
from q2m3.interfaces.embedded_frame import ActiveSpaceSpec, IntegralSpec
from q2m3.molecule import MoleculeConfig
from q2m3.sqd.config import LUCJConfig, ReferenceConfig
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

    Attributes:
        qm: Merged QM region, coordinates in Angstrom. The record holds a copy.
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
        object.__setattr__(self, "qm", deepcopy(self.qm))
        if self.pe_options is not None:
            object.__setattr__(self, "pe_options", MappingProxyType(dict(self.pe_options)))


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
