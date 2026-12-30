# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT
"""Check of a reduced operator against its full model."""

import math
from collections.abc import Iterable
from dataclasses import replace

import numpy as np

from .errors import TcsirError
from .recipes import recipe_id
from .tensors import ENERGY_UNITS, Reduction, Tensor, check_axes, tensor_id

_ISOMETRY_LIMIT = 1e-10
_HERMITIAN_LIMIT = 1e-6 * ENERGY_UNITS["cm^-1"]  # hartree


def _check_declarations(full: Tensor, basis: Tensor, reduced: Tensor) -> None:
    for tensor in (full, basis, reduced):
        if len(tensor.axes) != 2:
            raise TcsirError("shape", f"{tensor.quantity} has {len(tensor.axes)} axes, not 2.")
    check_axes(basis.axes, (full.axes[1], reduced.axes[1]))
    if full.unit not in ENERGY_UNITS or basis.unit != "dimensionless" or reduced.unit != full.unit:
        raise TcsirError(
            "unit",
            f"The full operator is in {full.unit}, the reduced operator in {reduced.unit} and the "
            f"basis in {basis.unit}. Use one energy unit and a dimensionless basis.",
        )
    for bra, ket in (full.axes, reduced.axes):
        check_axes((replace(bra, basis=ket.basis),), (ket,))


def _deviation(matrix: np.ndarray) -> float:
    return float(np.abs(matrix).max())


def check_closure(full: Tensor, basis: Tensor, reduced: Tensor, tolerance: float) -> Tensor:
    """Check whether a reduced operator is the full operator on a closed set of states.

    With the full operator Q and the selected states V, the reduced operator must be V†QV. The
    leakage is the 2-norm of QV - V(V†QV). It is not an error bound of a population.

    Args:
        full: Hermitian operator Q of the full model, in an energy unit.
        basis: Matrix V with one selected state in each column. Its axes are the ket axis of
            ``full`` and the ket axis of ``reduced``.
        reduced: Operator on the selected states, in the unit of ``full``.
        tolerance: Absolute limit of the leakage and of each element of ``reduced`` - V†QV, in the
            unit of ``full``.

    Returns:
        ``reduced`` with a new reduction. The reduction is ``closed`` when the leakage is within
        the tolerance, otherwise ``leaky``.

    Raises:
        TcsirError: The first of these checks that fails. ``non_finite`` for the tolerance. The code
            of ``check_axes`` or ``unit`` for the declarations. The bra axis and the ket axis of an
            operator can have different basis names only. ``invalid_projection`` when V has no
            column, an element of V†V - 1 exceeds 1e-10, or an element of Q - Q† exceeds 1e-6 cm^-1.
            ``source_mismatch`` when ``reduced`` is not V†QV.
    """
    if not math.isfinite(tolerance):
        raise TcsirError("non_finite", f"The tolerance is {tolerance}.")
    _check_declarations(full, basis, reduced)
    # Boolean arrays have no difference, and small integer types wrap around.
    q, v, h = (t.data.astype(np.result_type(t.data, np.float64)) for t in (full, basis, reduced))
    if not v.shape[1]:
        raise TcsirError("invalid_projection", f"{basis.quantity} selects no state.")
    # Each comparison is false for NaN, so NaN is rejected.
    if not _deviation(v.conj().T @ v - np.eye(v.shape[1])) <= _ISOMETRY_LIMIT:
        raise TcsirError(
            "invalid_projection", f"The columns of {basis.quantity} are not orthonormal."
        )
    if not _deviation(q - q.conj().T) * ENERGY_UNITS[full.unit] <= _HERMITIAN_LIMIT:
        raise TcsirError("invalid_projection", f"{full.quantity} is not Hermitian.")
    image = q @ v
    block = v.conj().T @ image
    difference = _deviation(block - h)
    if not difference <= tolerance:
        raise TcsirError(
            "source_mismatch",
            f"{reduced.quantity} differs from the projected operator by {difference} {full.unit}.",
        )
    leakage = float(np.linalg.norm(image - v @ block, 2))
    reduction = Reduction(
        "closed" if leakage <= tolerance else "leaky",
        leakage=leakage,
        tolerance=float(tolerance),
        unit=full.unit,
        model=tensor_id(full),
        projection=tensor_id(basis),
        matrix=tensor_id(reduced),
    )
    return replace(reduced, reduction=reduction)


def merge_reductions(parts: Iterable[Reduction]) -> Reduction:
    """Return the reduction of a sequence of operators.

    Args:
        parts: Reduction of each operator, in the order of time.

    Returns:
        ``unknown`` when a part is ``unknown`` or the parts use different projection bases.
        Otherwise ``leaky`` when a part is ``leaky``, and ``closed`` when all parts are ``closed``.
        The leakage is the largest one. The tolerance is the largest one of a ``closed`` sequence
        and the smallest one of a ``leaky`` sequence. There is no ``matrix``, so the result does not
        fit a tensor.

    Raises:
        TcsirError: ``missing_reduction`` when there are no parts. ``unit`` when the parts have
            different units.
    """
    parts = tuple(parts)
    if not parts:
        raise TcsirError("missing_reduction", "A sequence without operators has no reduction.")
    unknown = [part.reason for part in parts if part.kind == "unknown"]
    if unknown:
        reason = f"{len(unknown)} of {len(parts)} operators are unknown. First reason: {unknown[0]}"
        return Reduction("unknown", reason)
    units = {part.unit for part in parts}
    if len(units) > 1:
        raise TcsirError("unit", f"The reductions use the units {sorted(units)}.")
    if len({part.projection for part in parts}) > 1:
        return Reduction("unknown", "The operators use different projection bases.")
    closed = all(part.kind == "closed" for part in parts)
    models = [part.model for part in parts]
    return Reduction(
        "closed" if closed else "leaky",
        leakage=max(part.leakage for part in parts),
        tolerance=(max if closed else min)(part.tolerance for part in parts),
        unit=parts[0].unit,
        model=models[0] if len(set(models)) == 1 else recipe_id("models", models),
        projection=parts[0].projection,
    )
