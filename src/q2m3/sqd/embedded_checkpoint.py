# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Embedded calculations that a later process can resume.

``run_sqd_embedded_checkpointed`` saves each step of ``run_sqd_embedded`` in a directory, one
execution for each reference frame.

A checkpoint belongs to one calculation and one software. The recipes hold every argument that can
change a result, with its default value. They do not hold the settings of PySCF. The software
identity holds the versions of the packages that ``_software`` lists. It also holds a digest of the
``q2m3`` source, because an edited source keeps its version.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import fields
from importlib.metadata import version
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from q2m3 import tcsir
from q2m3.environment import MMEnvironment
from q2m3.interfaces.embedded_frame import FrameData, IntegralSpec, VacuumIntegrals
from q2m3.interfaces.polarizable_embedding import _pol_embed, check_pe_environment
from q2m3.molecule import MoleculeConfig
from q2m3.sqd import embedded
from q2m3.sqd.config import LUCJConfig, ReferenceConfig
from q2m3.sqd.embedded_contract import _SQD_INPUT_FIELDS, package_versions, read_embedded_result
from q2m3.sqd.result import ReferenceAttempt, SQDResult, T1Residual, T2Diagnostics
from q2m3.tcsir.execution import _has_head

# Fields that cannot change an embedded result, by record: labels, sources, solvent-solvent terms,
# a checked sum, and the active space of other workflows. All other fields are in the recipe.
NOT_IN_RECIPE = {
    "MoleculeConfig": ("name", "active_electrons", "active_orbitals"),
    "SolventSpecies": ("name", "source", "lj_sigma", "lj_epsilon", "net_charge"),
    "PEParams": ("source",),
}


def _check_basis(name: str | None) -> None:
    """Reject a basis that PySCF reads from a file, because a recipe cannot show its content.

    The configuration file of PySCF can give such a file a name.
    """
    if name is None:
        return
    from pyscf.gto import basis

    # PySCF removes the prefix "unc" and the contraction after "@" before it looks for a file.
    file = (name[3:] if name.lower().startswith("unc") else name).split("@")[0]
    if os.path.isfile(file):
        raise ValueError(f"A checkpoint cannot use the basis file {file!r}. Give a basis name.")
    # PySCF has no public function for the key of a name. Version 2.14.0 has this private one. With
    # a version that does not have it, each checkpointed call ends here with AttributeError.
    key = basis._format_basis_name(file)
    # ``basis.load`` uses the first table that holds the key. The tables of the user name files.
    order = (basis.ALIAS, basis.USER_BASIS_ALIAS, basis.GTH_ALIAS, basis.USER_GTH_ALIAS)
    used = next((table for table in order if key in table), None)
    if used is basis.USER_BASIS_ALIAS or used is basis.USER_GTH_ALIAS:
        raise ValueError(
            f"A checkpoint cannot use the basis alias {file!r}, because it names a file. "
            "Give a basis name of PySCF."
        )


def _effective_pe_options(
    environment: MMEnvironment, options: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Return all options with the values that take effect."""
    from pyscf import gto

    # cppe shows its defaults only on a constructed state. The molecule does not change them.
    helium = gto.M(atom=[["He", (0.0, 0.0, 0.0)]], basis="sto-3g", verbose=0)
    embedding = _pol_embed(helium, environment.pe_potential(), options)
    effective = dict(embedding.cppe_state.options)
    del effective["potfile"]  # a temporary file with the environment
    # PySCF removes these two options before cppe receives the others.
    return {**effective, "ecp": bool(embedding.do_ecp), "eef": bool(embedding.eef)}


def _checked_arguments(qm: Any, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the defaults of ``run_sqd_embedded`` and repeat its argument checks in their order."""
    bound = inspect.signature(embedded.run_sqd_embedded).bind(qm, **arguments)
    bound.apply_defaults()
    values = bound.arguments
    if values["model"] == "pe":
        check_pe_environment()
    if values["report_frame_loss"] and values["model"] is None:
        raise ValueError("report_frame_loss=True needs an environment model, got model=None")
    if not isinstance(qm, MoleculeConfig):
        values["qm"] = embedded._merge_qm(list(qm))
    if values["cell"] is not None:
        raise NotImplementedError(
            "periodic boundary conditions are not supported; cell must be None"
        )
    sqd_only = {name: values[name] for name in _SQD_INPUT_FIELDS}
    choices = (values[name] for name in ("model", "environment", "frame", "solver"))
    embedded._check_combination(*choices, sqd_only)
    _check_basis(values["qm"].basis)
    _check_basis(values["integrals"].auxbasis)
    return values


def _recipes(qm: Any, **arguments: Any) -> tuple[dict[str, Any], Any]:
    """Return the problem recipe of each reference frame, main frame first, and the request recipe.

    Args:
        qm: QM region of ``run_sqd_embedded``.
        **arguments: Keyword arguments of ``run_sqd_embedded``.

    Raises:
        ValueError: The basis or the auxiliary basis names a file, or an alias for one in the
            configuration of PySCF.
        Exception: The argument checks of ``run_sqd_embedded`` raise the same errors here.
    """
    values = _checked_arguments(qm, arguments)
    frame, frame_loss = values["frame"], values["report_frame_loss"]
    if values["model"] == "pe":
        values["pe_options"] = _effective_pe_options(values["environment"], values["pe_options"])
    inputs = ("qm", "active", "environment", "model", "pe_options", "integrals", "cell")
    problem = tcsir.canonical({name: values[name] for name in inputs}, NOT_IN_RECIPE)
    sampling = dict.fromkeys(_SQD_INPUT_FIELDS)
    if values["solver"] == "sqd":
        sampling = {
            "lucj": values["lucj"] or LUCJConfig(),
            "reference": values["reference"] or ReferenceConfig(),
            "seed": values["seed"] or 0,
            "allow_partial_subspace": values["allow_partial_subspace"],
        }
    observables = ["total_energy", "components", "gamma", "density"]
    request = {
        "observables": observables + ["frame_loss"] * bool(frame_loss),
        "solver": values["solver"],
        **sampling,
        # Read at each call, because a caller can change the module values.
        "stop": {
            "energy_ha": embedded._LOOP_TOL_HA,
            "density": embedded._LOOP_TOL_DENSITY,
            "max_steps": embedded._LOOP_MAX_ITER,
        },
    }
    frames = [frame]
    if frame_loss:
        frames.append("relaxed" if frame == "vacuum" else "vacuum")
    problems = {name: {**problem, "frame": name} for name in frames}
    return problems, tcsir.canonical(request, NOT_IN_RECIPE)


def _source_digest() -> str:
    """Return the digest of the names and contents of the source and data files of ``q2m3``."""
    package = Path(__file__).parents[1]
    files = (p for p in package.rglob("*") if p.suffix in (".py", ".json") and p.is_file())
    digests = {
        path.relative_to(package).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }
    return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


_SOURCE_AT_IMPORT = _source_digest()


def _software(model: str | None, solver: str) -> dict[str, str]:
    """Return the identity of the software that calculates the steps.

    Raises:
        TcsirError: ``software_mismatch`` when a source file changed after the import of this
            module. The process then runs another source than the files show.
    """
    if _source_digest() != _SOURCE_AT_IMPORT:
        raise tcsir.TcsirError(
            "software_mismatch",
            "A source file of q2m3 changed after this process imported it. Start a new process.",
        )
    sampling = ("ffsim", "qiskit-addon-sqd") if solver == "sqd" else ()
    return {
        **package_versions(model),
        **{name: version(name) for name in sampling},
        "q2m3_source": _SOURCE_AT_IMPORT,
    }


def read_v1_result(path: str | Path) -> tcsir.Result:
    """Read a file of ``write_embedded_result`` as a TCSIR result.

    The values are the entries of the document, so arrays are nested lists.

    Args:
        path: File with an ``embedded.result.v1`` document.

    Returns:
        The result. Such a file does not hold ``active_integrals``, ``step_densities`` and
        ``step_outputs``. ``missing`` names them. Access to one of them raises ``TcsirError``
        with the reason ``missing_field``.

    Raises:
        ValueError: The file is not a valid ``embedded.result.v1`` document.
        OSError: The file cannot be read.
    """
    document = read_embedded_result(path)
    reason = f"A file of schema {document['schema_version']} does not hold it."
    missing = dict.fromkeys(("active_integrals", "step_densities", "step_outputs"), reason)
    # ``run_sqd_embedded`` returns a result only when its loop converged.
    return tcsir.Result(f"file:{path}", "converged", document, missing)


_RECORDS = {cls.__name__: cls for cls in (SQDResult, ReferenceAttempt, T1Residual, T2Diagnostics)}


def _to_json(value: Any) -> Any:
    """Return a JSON form that ``_from_json`` reads back with the same types and bits.

    A tuple and a list have the same form. ``SQDResult`` turns both into tuples.
    """
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, np.generic) and type(value.item()) in (bool, int, float, str):
        return {"scalar": [value.dtype.str, value.item()]}
    if _RECORDS.get(type(value).__name__) is type(value):
        content = {field.name: _to_json(getattr(value, field.name)) for field in fields(value)}
        return {"record": [type(value).__name__, content]}
    if isinstance(value, Mapping) and all(type(key) is str for key in value):
        return {"mapping": {key: _to_json(item) for key, item in value.items()}}
    if isinstance(value, tuple | list):
        return [_to_json(item) for item in value]
    raise TypeError(f"A {type(value).__name__} in a step has no checkpoint form.")


def _from_json(form: Any) -> Any:
    if isinstance(form, list):
        return tuple(_from_json(item) for item in form)
    if not isinstance(form, dict):
        return form
    ((kind, content),) = form.items()
    if kind == "scalar":
        return np.dtype(content[0]).type(content[1])
    if kind == "record":
        name, values = content
        return _RECORDS[name](**{key: _from_json(item) for key, item in values.items()})
    return {key: _from_json(item) for key, item in content.items()}


class StepCodec:
    """File form of ``StepOutput`` with its complete ``SQDResult``.

    Give it a new ``version`` when a field of one of these records changes.
    """

    version = "embedded.step.v1"

    @staticmethod
    def encode(output: embedded.StepOutput) -> tuple[Any, dict[str, np.ndarray]]:
        """Return the JSON values and the arrays of ``output``.

        Raises:
            TypeError: The result holds a value that ``decode`` could not restore.
        """
        arrays = {"gamma": output.gamma, "d_out": output.d_out}
        if output.determinants is not None:
            arrays["alpha"], arrays["beta"] = output.determinants
        meta = {name: _to_json(getattr(output, name)) for name in ("e_solver", "e_total")}
        meta |= {name: _to_json(getattr(output, name)) for name in ("components", "sqd_result")}
        if output.sqd_result is not None:
            # The curve has one point for each shot, so it is an array.
            curve = meta["sqd_result"]["record"][1].pop("unique_dets_vs_shots")
            if curve is not None:
                arrays["curve"] = np.array(curve)
        return meta, arrays

    @staticmethod
    def decode(meta: Any, arrays: dict[str, np.ndarray]) -> embedded.StepOutput:
        """Return the output that ``encode`` received.

        Raises:
            ValueError: The stored ``SQDResult`` is not valid.
        """
        sqd_result = meta["sqd_result"]
        if sqd_result is not None:
            name, values = sqd_result["record"]
            curve = arrays["curve"].tolist() if "curve" in arrays else None
            values = {**values, "unique_dets_vs_shots": curve}
            sqd_result = _from_json({"record": [name, values]}).validate()
        return embedded.StepOutput(
            e_solver=_from_json(meta["e_solver"]),
            determinants=(arrays["alpha"], arrays["beta"]) if "alpha" in arrays else None,
            gamma=arrays["gamma"],
            d_out=arrays["d_out"],
            e_total=_from_json(meta["e_total"]),
            components=MappingProxyType(_from_json(meta["components"])),
            sqd_result=sqd_result,
        )


class FrameCodec:
    """File form of ``FrameData`` with its vacuum integrals.

    Give it a new ``version`` when a field of one of these records changes.
    """

    version = "embedded.frame.v1"

    @staticmethod
    def encode(frame: FrameData) -> tuple[Any, dict[str, np.ndarray]]:
        """Return the JSON values and the arrays of ``frame``."""
        vacuum = frame.vacuum
        meta = {
            "active_indices": frame.active_indices,
            "n_core": frame.n_core,
            "frame_source": frame.frame_source,
            "scf_energy": frame.scf_energy,
            "core_energy": vacuum.core_energy,
            "integrals": [frame.integrals.method, frame.integrals.auxbasis],
        }
        return meta, {"mo_coeff": frame.mo_coeff, "f_core": vacuum.f_core, "h2": vacuum.h2}

    @staticmethod
    def decode(meta: Any, arrays: dict[str, np.ndarray], mol: Any) -> FrameData:
        """Return the frame that ``encode`` received, for the PySCF molecule ``mol``."""
        for array in arrays.values():
            array.flags.writeable = False  # all steps share them
        common = {
            "mo_coeff": arrays["mo_coeff"],
            "active_indices": tuple(meta["active_indices"]),
            "n_core": meta["n_core"],
            "integrals": IntegralSpec(*meta["integrals"]),
        }
        vacuum = VacuumIntegrals(
            mol=mol,
            f_core=arrays["f_core"],
            h2=arrays["h2"],
            core_energy=meta["core_energy"],
            **common,
        )
        return FrameData(
            frame_source=meta["frame_source"],
            scf_energy=meta["scf_energy"],
            vacuum=vacuum,
            **common,
        )


def _held_frames(checkpoint: Path) -> list[str]:
    """Return the reference frames that have an execution in the directory."""
    return [frame for frame in ("vacuum", "relaxed") if _has_head(checkpoint / frame)]


def _open(
    checkpoint: Path, problems: Mapping[str, Any], request: Any, software: Mapping[str, str]
) -> dict[str, tcsir.Execution]:
    """Open the execution of each reference frame. A rejected call changes no file."""
    held = _held_frames(checkpoint)
    if not set(held) <= set(problems):
        text = f"{checkpoint} holds the frames {held}, but this call uses {list(problems)}."
        raise tcsir.TcsirError("request_mismatch", text)
    executions: dict[str, tcsir.Execution] = {}
    try:
        # A held execution can reject the call. Open it before a new one makes its directory.
        for frame in sorted(problems, key=lambda frame: frame not in held):
            executions[frame] = tcsir.Execution.open(
                checkpoint / frame,
                problem=problems[frame],
                request=request,
                codec=StepCodec,
                software=software,
                prepared={"reference_frame": FrameCodec},
            )
    except BaseException:
        _close(executions)
        raise
    return executions


def _close(executions: Mapping[str, tcsir.Execution]) -> None:
    for execution in executions.values():
        execution.close()


def _check_use(
    executions: Mapping[str, tcsir.Execution], result: embedded.EmbeddedSQDResult
) -> None:
    """Reject a result whose steps are not all in the checkpoint."""
    statuses = {frame: execution.status for frame, execution in executions.items()}
    saved = [len(stage.steps) for stage in executions[result.frame].stages]
    used = [len(stage.energies) for stage in result.history]
    # A diagnostic stage can follow the stages of the history.
    if set(statuses.values()) != {"converged"} or saved[: len(used)] != used:
        raise RuntimeError(
            "The embedded program did not use its checkpoint for every step. "
            f"Status: {statuses}. Saved steps: {saved}. Steps of the result: {used}."
        )


def _record_rejection(executions: Mapping[str, tcsir.Execution], error: Exception) -> None:
    """Write why a converged calculation gave no result."""
    detail = f"The workflow rejected the result: {type(error).__name__}: {error}"
    for execution in executions.values():
        if execution.status == "converged":
            try:
                execution.finish("converged", detail)
            except (OSError, tcsir.TcsirError) as failure:
                error.add_note(f"The rejection was not recorded: {failure}")


def run_sqd_embedded_checkpointed(
    checkpoint: str | Path, qm: Any, **arguments: Any
) -> embedded.EmbeddedSQDResult:
    """Run ``run_sqd_embedded`` and save each step, or resume the run that a directory holds.

    A resume reads the reference frames and the saved steps, and calculates only the missing steps.
    It needs the same arguments and the same software. The number of BLAS threads can change for HF
    and CASCI, but SQD needs one thread. ``timings_s`` and ``wall_s`` of the result cover only this
    call. The times in ``sqd_result`` belong to the call that calculated the step. Simultaneous
    calls in different threads were tested only for polarizable HF and CASCI runs, with a different
    directory for each checkpointed call.

    Args:
        checkpoint: Directory of the run. It is made when it does not exist. One directory holds
            one run, with a subdirectory for each reference frame.
        qm: QM region, as in ``run_sqd_embedded``.
        **arguments: Keyword arguments of ``run_sqd_embedded``.

    Returns:
        The result of ``run_sqd_embedded``.

    Raises:
        TcsirError: ``non_finite`` when an argument contains NaN or an infinite number.
            ``request_mismatch`` when the directory holds a run with other arguments.
            ``software_mismatch`` when the version of a compared package or the source of ``q2m3``
            changed. ``locked`` when another run has the directory open. ``state_mismatch`` when a
            saved step does not follow from the steps before it. ``missing_step``,
            ``missing_field``, ``unknown_version`` or ``corrupt`` when the files are not complete or
            not readable.
        ValueError: The basis or the auxiliary basis names a file, or an alias for one in the
            configuration of PySCF.
        RuntimeError: The steps of the result are not all in the checkpoint.
        OSError: The directory cannot be read or written.
        Exception: All errors of ``run_sqd_embedded``. After its loop has started, read the
            status, the detail and the steps with ``read_embedded_checkpoint``.
    """
    # The recipe and the workflow both read the region. An iterator gives its molecules only once.
    if isinstance(qm, Iterable):
        qm = list(qm)
    problems, request = _recipes(qm, **arguments)
    software = _software(arguments["model"], arguments["solver"])
    executions = _open(Path(checkpoint), problems, request, software)

    def execution_of(subject: Any) -> tcsir.Execution:
        """Return the execution of a problem, or of the name of a reference frame."""
        return executions[subject if isinstance(subject, str) else subject.frame]

    try:
        with tcsir.execution_factory(execution_of):
            result = embedded.run_sqd_embedded(qm, **arguments)
        _check_use(executions, result)
        return result
    except tcsir.TcsirError:
        raise
    except Exception as error:
        _record_rejection(executions, error)
        raise
    finally:
        _close(executions)


def read_embedded_checkpoint(checkpoint: str | Path) -> dict[str, tcsir.ExecutionRecord]:
    """Read the runs in a directory of ``run_sqd_embedded_checkpointed``.

    This takes no lock, writes no file and calculates nothing.

    Args:
        checkpoint: Directory of the run.

    Returns:
        The record of each reference frame, ``vacuum`` before ``relaxed``. Its stages hold the
        ``StepOutput`` of each saved step. ``head["detail"]`` is not None when the program or the
        workflow gave no valid result, also with the status ``converged``.

    Raises:
        FileNotFoundError: The directory holds no run.
        TcsirError: The files are not complete, not readable or do not belong together.
        OSError: The directory cannot be read.
    """
    checkpoint = Path(checkpoint)
    held = _held_frames(checkpoint)
    if not held:
        raise FileNotFoundError(f"{checkpoint} holds no embedded execution.")
    return {frame: tcsir.read_execution(checkpoint / frame, StepCodec) for frame in held}
