# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT
"""Single-excitation models of site energies and couplings, on the TCSIR core.

An import compares the matrix with a registration of its source, in the unit of the source. Only
``assemble`` converts units. A change of the operator removes the result of its closure check.
"""

from collections.abc import Iterable
from dataclasses import replace

import numpy as np

from q2m3.tcsir import (
    ENERGY_UNITS,
    Axis,
    EnergyZero,
    Reduction,
    SourceRecord,
    TcsirError,
    Tensor,
    absolute_energies,
    check_axes,
    check_closure,
    check_source,
)

_CLOSURE_LIMIT = 1e-6  # cm^-1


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
    """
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
    if hamiltonian.data.shape != 2 * energies.shape:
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
            unit is not an energy.
    """
    energies = np.diag(absolute_energies(tensor)).astype(complex)
    return np.exp(-1j * energies * _hartree_per_unit(tensor) * tau)
