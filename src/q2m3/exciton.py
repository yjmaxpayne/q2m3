# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT
"""Single-excitation models of site energies and couplings, on the TCSIR core.

An import compares the matrix with a registration of its source, in the unit of the source. Only
``assemble`` changes the unit of an operator. A change of the operator removes the result of its
closure check. Populations belong to the reduced model, unless the caller names a full model.
"""

import math
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np

from q2m3.tcsir import (
    ENERGY_UNITS,
    Axis,
    EnergyZero,
    Execution,
    Reduction,
    Snapshot,
    SourceRecord,
    TcsirError,
    Tensor,
    absolute_energies,
    check_axes,
    check_closure,
    check_source,
    merge_reductions,
    merge_snapshots,
    recipe_id,
    tensor_id,
)

_CLOSURE_LIMIT = 1e-6  # cm^-1
_LIMIT = _CLOSURE_LIMIT * ENERGY_UNITS["cm^-1"]  # hartree
_ATOMIC_TIMES = {"fs": 1 / 2.4188843265864e-2, "ps": 1 / 2.4188843265864e-5}  # CODATA 2022


def _hartree_per_unit(tensor: Tensor) -> float:
    if tensor.unit not in ENERGY_UNITS:
        raise TcsirError("unit", f"{tensor.quantity} is in {tensor.unit}, which is not an energy.")
    return ENERGY_UNITS[tensor.unit]


def _in_hartree(tensor: Tensor) -> np.ndarray:
    # NumPy keeps float32 when it multiplies by a Python number.
    dtype = np.result_type(tensor.data, np.float64)
    return tensor.data.astype(dtype) * _hartree_per_unit(tensor)


def site_axes(labels: Iterable[str]) -> tuple[Axis, Axis]:
    """Return the bra axis and the ket axis of a single-excitation matrix.

    Args:
        labels: One distinct label for each site, in the order of the matrix.

    Returns:
        Two axes that differ only in the name of the basis.

    Raises:
        TcsirError: ``axis_labels`` when a label occurs twice.
        TypeError: ``labels`` is a single string.
    """
    if isinstance(labels, str):
        raise TypeError(f"Give a collection of labels, not the single string {labels!r}.")
    names = tuple(labels)
    bra, ket = (
        Axis("single-excitation", len(names), basis, labels=names)
        for basis in ("site-bra", "site-ket")
    )
    return bra, ket


def import_site_matrix(
    matrix: np.ndarray,
    labels: Iterable[str],
    unit: str,
    zero: EnergyZero,
    source: str,
    record: SourceRecord,
    quantity: str,
    *,
    full: Tensor | None = None,
    basis: Tensor | None = None,
    tolerance: float | None = None,
    reason: str | None = None,
) -> Tensor:
    """Return a site matrix as a tensor after a comparison with the registration of its source.

    The declarations and the values are compared first. The closure check is next. The comparison of
    the reduction is last. This function does not check that the matrix is Hermitian.

    Args:
        matrix: Values in ``unit``, one row and one column for each label.
        labels: Label of each site, as the source of the matrix gives them.
        unit: Energy unit of the source.
        zero: Zero of the energy.
        source: Origin of the values.
        record: Registration from a separate reading of the source.
        quantity: Name of the quantity.
        full: Operator of the full model for ``check_closure``. It needs ``basis``.
        basis: Projection basis for ``check_closure``. It needs ``full``.
        tolerance: Limit for ``check_closure`` in ``unit``. The default is 1e-6 cm^-1.
        reason: Why there is no closure check. It has no effect when ``full`` is given.

    Returns:
        The tensor in ``unit``. Its reduction is the result of the closure check, ``unknown`` with
        ``reason``, or None when there is neither.

    Raises:
        TcsirError: The code of ``Tensor``, ``check_source`` or ``check_closure``.
            ``missing_evidence`` when only one of ``full`` and ``basis`` is given.
            ``missing_reason`` when ``reason`` is empty.
        TypeError: ``labels`` is a single string.
    """
    tensor = Tensor(quantity, matrix, site_axes(labels), unit, source, zero=zero)
    check_source(tensor, replace(record, reduction=None))
    if (full is None) != (basis is None):
        raise TcsirError(
            "missing_evidence", "A closure check needs the full operator and the projection basis."
        )
    if full is not None:
        if tolerance is None:
            tolerance = _CLOSURE_LIMIT * (ENERGY_UNITS["cm^-1"] / _hartree_per_unit(tensor))
        tensor = check_closure(full, basis, tensor, tolerance)
    elif reason is not None:
        tensor = replace(tensor, reduction=Reduction("unknown", reason))
    check_source(tensor, record)
    return tensor


def assemble(energies: Tensor, couplings: Tensor) -> Tensor:
    """Return the Hamiltonian of site energies and couplings in hartree.

    Args:
        energies: Matrix with the site energies on its diagonal, in an energy unit.
        couplings: Matrix of the couplings with the same axes, in an energy unit. Its energy zero
            must be of kind ``difference``, because the result has the zero of ``energies``.

    Returns:
        The sum. Its reduction is ``unknown``.

    Raises:
        TcsirError: The code of ``check_axes``. ``unknown_zero`` when the couplings depend on an
            energy zero. ``unit`` when a unit is not an energy.
    """
    check_axes(couplings.axes, energies.axes)
    if couplings.zero is not None and couplings.zero.kind != "difference":
        raise TcsirError(
            "unknown_zero", f"{couplings.quantity} depends on an energy zero: {couplings.zero}."
        )
    return Tensor(
        "effective_hamiltonian",
        _in_hartree(energies) + _in_hartree(couplings),
        energies.axes,
        "hartree",
        f"{energies.source}; {couplings.source}",
        zero=energies.zero,
        reduction=Reduction("unknown", "The operator was assembled from energies and couplings."),
    )


def shift_sites(hamiltonian: Tensor, energies: np.ndarray) -> Tensor:
    """Add an energy to each site. The energy zero does not change.

    Args:
        hamiltonian: Site matrix.
        energies: One value for each site, in the unit of ``hamiltonian``.

    Returns:
        The new operator. Its reduction is ``unknown``, also when ``hamiltonian`` was checked.

    Raises:
        TcsirError: ``shape`` when there is not one value for each site. ``non_finite`` when a value
            is NaN or infinity.
    """
    energies = np.asarray(energies)
    if energies.ndim != 1 or hamiltonian.data.shape != 2 * energies.shape:
        raise TcsirError(
            "shape",
            f"Energies of shape {energies.shape} do not fit a matrix of shape "
            f"{hamiltonian.data.shape}.",
        )
    return replace(
        hamiltonian,
        data=hamiltonian.data + np.diag(energies),
        reduction=Reduction("unknown", "The site energies were changed."),
    )


def controlled_phase(tensor: Tensor, tau: float) -> np.ndarray:
    """Return the phase factor exp(-i E tau) of each site energy E.

    A controlled evolution makes this phase observable, so it depends on the energy zero.

    Args:
        tensor: Site matrix with a known energy zero.
        tau: Time in atomic units.

    Returns:
        One complex number for each site.

    Raises:
        TcsirError: ``unknown_zero`` when the zero is not of kind ``reference``. ``unit`` when the
            unit is not an energy. ``shape`` when the tensor is not a square matrix.
    """
    shape = tensor.data.shape
    if len(shape) != 2 or shape[0] != shape[1]:
        raise TcsirError("shape", f"{tensor.quantity} has shape {shape}. It must be square.")
    energies = np.diag(absolute_energies(tensor)).astype(complex)
    return np.exp(-1j * energies * _hartree_per_unit(tensor) * tau)


@dataclass(frozen=True, eq=False)
class Propagation:
    """Populations and the declaration of the operators that made them.

    Args:
        populations: One row for each snapshot in the order of time, one column for each site.
        reduction: Reduction of the sequence of operators.
        operators: Identity of the operators and their times, from ``operators_id``.
    """

    populations: np.ndarray
    reduction: Reduction
    operators: str


def operators_id(snapshots: Iterable[Snapshot]) -> str:
    """Return the identity of the operators and their times.

    The order of arrival, the keys and the reductions have no effect. The identity does not cover
    the start state or the time step.

    Args:
        snapshots: Operators.

    Returns:
        64 hexadecimal digits.

    Raises:
        TcsirError: The code of ``merge_snapshots``.
    """
    ordered = merge_snapshots(snapshots)
    return recipe_id("models", [[part.time, tensor_id(part.value)] for part in ordered])


def _check_full_model(part: Snapshot, asked: str | None) -> None:
    reduction = part.value.reduction
    if reduction.kind != "closed" or reduction.tolerance * ENERGY_UNITS[reduction.unit] > _LIMIT:
        raise TcsirError(
            "not_closed",
            f"Snapshot {part.key!r} is {reduction.kind} with the tolerance {reduction.tolerance} "
            f"{reduction.unit}. A full model needs closed operators within {_CLOSURE_LIMIT} cm^-1.",
        )
    if reduction.model != asked:
        raise TcsirError(
            "source_mismatch",
            f"Snapshot {part.key!r} belongs to the full model {reduction.model}, not {asked}.",
        )


def sequence_reduction(
    snapshots: Iterable[Snapshot], full_model: str | Mapping[Hashable, str] | None = None
) -> Reduction:
    """Return the reduction of a sequence of operators.

    Args:
        snapshots: Operators with their reductions.
        full_model: Identity of the full operator that the caller asks for, or one identity for each
            snapshot key. None: the sequence stands for the reduced model only.

    Returns:
        The result of ``merge_reductions``.

    Raises:
        TcsirError: The code of ``merge_snapshots``. ``missing_reduction`` when an operator has no
            reduction, or there are no operators. ``missing_evidence`` when an operator changed
            after its closure check. ``not_closed``, ``source_mismatch`` or ``unit`` when the
            operators cannot stand for ``full_model``. Each must be ``closed`` within 1e-6 cm^-1 and
            belong to the model that ``full_model`` names, and all must use one projection basis and
            one unit. ``unit`` also when operators with a closure check have different units and
            none is ``unknown``.
    """
    ordered = merge_snapshots(snapshots)
    for part in ordered:
        reduction = part.value.reduction
        if reduction is None:
            raise TcsirError("missing_reduction", f"Snapshot {part.key!r} has no reduction.")
        if reduction.kind != "unknown" and reduction.matrix != tensor_id(part.value):
            raise TcsirError(
                "missing_evidence", f"Snapshot {part.key!r} changed after its closure check."
            )
    if full_model is not None:
        for part in ordered:
            named = full_model.get(part.key) if isinstance(full_model, Mapping) else full_model
            _check_full_model(part, named)
    merged = merge_reductions(part.value.reduction for part in ordered)
    if full_model is not None and merged.kind != "closed":
        raise TcsirError("not_closed", merged.reason)
    return merged


def _hamiltonian(part: Snapshot, axes: tuple[Axis, ...]) -> np.ndarray:
    """Return the matrix in hartree after a check of its axes and its symmetry."""
    if len(part.value.axes) != 2:
        raise TcsirError("shape", f"Snapshot {part.key!r} is not a matrix.")
    check_axes(part.value.axes, axes)
    bra, ket = axes
    check_axes((replace(bra, basis=ket.basis),), (ket,))
    matrix = _in_hartree(part.value)
    # The eigen decomposition reads one triangle and does not find this mistake.
    if not np.abs(matrix - matrix.conj().T).max() <= _LIMIT:
        raise TcsirError("convention", f"Snapshot {part.key!r} is not Hermitian.")
    return matrix


def propagate(
    snapshots: Iterable[Snapshot],
    start: np.ndarray,
    dt: float,
    time_unit: str,
    execution: Execution | None = None,
    full_model: str | Mapping[Hashable, str] | None = None,
) -> Propagation:
    """Propagate a state while each operator acts for ``dt``, in the order of time.

    The times of the snapshots give the order only. All checks come before the first step.

    Args:
        snapshots: Hermitian site matrices with their reductions, in any order of arrival.
        start: Amplitude of each site. The program does not normalize it.
        dt: Time for which each operator acts.
        time_unit: Unit of ``dt``, ``fs`` or ``ps``.
        execution: Execution that receives one stage. The caller ends it. None: no step is saved.
            The recipes of an execution on disk must cover ``operators_id``, ``start``, ``dt`` and
            ``time_unit``.
        full_model: See ``sequence_reduction``. None: the populations belong to the reduced model.

    Returns:
        The populations after each operator, with the reduction of the sequence.

    Raises:
        TcsirError: The code of ``sequence_reduction``, or of ``check_axes`` when the operators do
            not have the same sites. ``convention`` when an element of an operator differs from its
            Hermitian conjugate by more than 1e-6 cm^-1. ``unit`` when an operator is not an energy
            or ``time_unit`` is unknown. ``shape`` when an operator is not a matrix or ``start`` has
            not one amplitude for each site. ``non_finite`` when ``start`` or ``dt`` is not finite.
            The code of ``Execution.iterate``.
    """
    ordered = merge_snapshots(snapshots)
    reduction = sequence_reduction(ordered, full_model)
    matrices = [_hamiltonian(part, ordered[0].value.axes) for part in ordered]
    psi = np.asarray(start, dtype=complex)
    if psi.shape != matrices[0].shape[:1]:
        raise TcsirError(
            "shape", f"The start state has shape {psi.shape} for {len(matrices[0])} sites."
        )
    if not (np.isfinite(psi).all() and math.isfinite(dt)):
        raise TcsirError("non_finite", "The start state or the time step is not finite.")
    if time_unit not in _ATOMIC_TIMES:
        raise TcsirError("unit", f"{time_unit!r} is not one of {sorted(_ATOMIC_TIMES)}.")
    tau = dt * _ATOMIC_TIMES[time_unit]

    def step(state: Mapping[str, np.ndarray]) -> np.ndarray:
        energies, vectors = np.linalg.eigh(matrices[int(state["k"])])
        return vectors @ (np.exp(-1j * energies * tau) * (vectors.conj().T @ state["psi"]))

    steps, _ = (execution or Execution()).iterate(
        "propagate",
        {"k": np.array(0), "psi": psi},
        step,
        lambda state, output: {"k": state["k"] + 1, "psi": output},
        lambda done: len(done) == len(matrices),
        len(matrices),
    )
    populations = np.array([np.abs(done.output) ** 2 for done in steps])
    return Propagation(populations, reduction, operators_id(ordered))


def declare(
    populations: np.ndarray,
    operators: str,
    snapshots: Iterable[Snapshot],
    full_model: str | Mapping[Hashable, str] | None = None,
) -> Propagation:
    """Give stored populations the current reduction of the operators that made them.

    Args:
        populations: Populations of an earlier propagation.
        operators: Identity of the operators that this propagation returned.
        snapshots: The same operators at the same times, with their current reductions.
        full_model: See ``sequence_reduction``.

    Returns:
        The same populations with the current reduction.

    Raises:
        TcsirError: ``source_mismatch`` when ``snapshots`` are other operators or have other times.
            The code of ``sequence_reduction``.
    """
    snapshots = tuple(snapshots)
    if operators != operators_id(snapshots):
        raise TcsirError(
            "source_mismatch", "The populations come from other operators or other times."
        )
    return Propagation(populations, sequence_reduction(snapshots, full_model), operators)
