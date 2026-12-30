# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT
"""Arrays with declared axes, unit, convention, energy zero, source and reduction."""

import hashlib
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from .errors import TcsirError
from .recipes import _NUMBER_TYPES, recipe_id
from .sealed import read_sealed, write_sealed

# Hartree per unit, CODATA 2022
ENERGY_UNITS: Mapping[str, float] = MappingProxyType(
    {"hartree": 1.0, "cm^-1": 1 / 219474.63136314, "eV": 1 / 27.211386245981}
)
_UNITS = frozenset({*ENERGY_UNITS, "dimensionless", "fs", "ps", "e*bohr"})
_AXIS_CHECKS = ("space", "sector", "basis", "size", "labels")
_REGISTERED_REDUCTION = ("kind", "model", "projection", "tolerance", "unit")
_SOURCE_CHECKS = (
    ("unit", "unit"),
    ("convention", "convention"),
    ("quantity", "source_mismatch"),
    ("zero", "source_mismatch"),
    ("reduction", "source_mismatch"),
    ("values_id", "source_mismatch"),
)
_FILE_VERSION = "tcsir.tensor.v1"


@dataclass(frozen=True)
class Axis:
    """One axis of a tensor.

    Args:
        space: Set that the positions enumerate, for example ``orbital``.
        size: Number of positions.
        basis: Basis of the space.
        sector: Symmetry or spin sector.
        labels: One distinct label for each position, or empty.

    Raises:
        TcsirError: ``axis_labels`` when the labels do not name each position once.
        TypeError: ``labels`` is a single string.
    """

    space: str
    size: int
    basis: str = ""
    sector: str = ""
    labels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.labels, str):
            raise TypeError(f"Give a collection of labels, not the single string {self.labels!r}.")
        labels = tuple(self.labels)
        object.__setattr__(self, "labels", labels)
        if labels and not len(labels) == len(set(labels)) == self.size:
            raise TcsirError(
                "axis_labels",
                f"Axis {self.space!r} needs {self.size} distinct labels, not {labels}.",
            )


@dataclass(frozen=True)
class EnergyZero:
    """Zero of an energy.

    Args:
        kind: ``reference`` when the zero is known. ``unknown`` when the source declares no zero.
            ``difference`` when the values do not depend on the zero, for example a coupling.
        text: The reference state, or the reason for the two other kinds.

    Raises:
        TcsirError: ``missing_zero`` when ``kind`` has another value. ``missing_reason`` when
            ``text`` is empty.
    """

    kind: Literal["reference", "unknown", "difference"]
    text: str

    def __post_init__(self) -> None:
        if self.kind not in ("reference", "unknown", "difference"):
            raise TcsirError("missing_zero", f"{self.kind!r} is not a kind of energy zero.")
        if not self.text or not self.text.strip():
            raise TcsirError("missing_reason", f"The energy zero {self.kind!r} needs a text.")


@dataclass(frozen=True)
class Reduction:
    """Relation of a reduced operator to a full model.

    Only ``check_closure`` finds the evidence for ``closed`` and ``leaky``. This record checks that
    the evidence is complete and consistent. It cannot check that somebody did the calculation.

    Args:
        kind: ``closed`` when the full operator does not lead out of the selected states, within the
            tolerance. ``leaky`` when it does. ``unknown`` when nobody checked it.
        reason: Why there was no check. ``unknown`` requires it.
        leakage: 2-norm of the part that leads out of the selected states. It is not an error bound
            of a population.
        tolerance: Absolute limit of the leakage.
        unit: Energy unit of ``leakage`` and ``tolerance``.
        model: Identity of the full operator.
        projection: Identity of the projection basis.
        matrix: Identity of the operator that was checked. The declaration of a sequence has none.

    Raises:
        TcsirError: ``missing_reduction`` when ``kind`` has another value. ``missing_reason`` when
            an ``unknown`` reduction has no reason. ``missing_evidence`` when an ``unknown``
            reduction has evidence, or when the evidence of another kind is incomplete or
            contradicts it.
    """

    kind: Literal["closed", "leaky", "unknown"]
    reason: str = ""
    leakage: float | None = None
    tolerance: float | None = None
    unit: str | None = None
    model: str | None = None
    projection: str | None = None
    matrix: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("closed", "leaky", "unknown"):
            raise TcsirError("missing_reduction", f"{self.kind!r} is not a kind of reduction.")
        if self.kind != "unknown":
            self._check_evidence()
            return
        if not self.reason or not self.reason.strip():
            raise TcsirError("missing_reason", "An unknown reduction needs a reason.")
        numbers = (self.leakage, self.tolerance, self.unit)
        if any(v is not None for v in (*numbers, self.model, self.projection, self.matrix)):
            raise TcsirError("missing_evidence", "An unknown reduction cannot have evidence.")

    def _check_evidence(self) -> None:
        names = self.unit in ENERGY_UNITS and self.model and self.projection
        if not names or self.leakage is None or self.tolerance is None:
            raise TcsirError(
                "missing_evidence",
                f"A {self.kind} reduction needs a leakage, a tolerance, an energy unit, a model "
                "and a projection. Use check_closure.",
            )
        possible = 0 <= self.leakage < math.inf and math.isfinite(self.tolerance)
        if not possible or (self.leakage <= self.tolerance) != (self.kind == "closed"):
            raise TcsirError(
                "missing_evidence",
                f"The leakage {self.leakage} and the tolerance {self.tolerance} do not show that "
                f"the reduction is {self.kind}.",
            )


@dataclass(frozen=True, eq=False)
class Tensor:
    """An array and its declarations. ``data`` becomes a read-only copy.

    Args:
        quantity: Name of the quantity.
        data: Real or complex numbers.
        axes: One axis for each dimension of ``data``.
        unit: A key of ``ENERGY_UNITS``, or ``dimensionless``, ``fs``, ``ps`` or ``e*bohr``.
        source: Origin of the values.
        convention: Order of the indices, for example the notation of two-electron integrals.
        zero: Zero of the energy. An energy unit requires it.
        reduction: Relation to a full model. A tensor that is not used for a propagation needs none.

    Raises:
        TcsirError: ``shape``, ``non_finite``, ``unknown_unit`` or ``missing_zero``.
            ``missing_evidence`` when ``reduction`` belongs to another tensor.
        TypeError: ``data`` is a subclass of ``ndarray``, or its dtype is not a boolean, integer,
            real or complex type. Extended precision is not supported.
    """

    quantity: str
    data: np.ndarray
    axes: tuple[Axis, ...]
    unit: str
    source: str
    convention: str = ""
    zero: EnergyZero | None = None
    reduction: Reduction | None = None

    def __post_init__(self) -> None:
        # A copy of a subclass drops content, for example the mask of a masked array.
        if isinstance(self.data, np.ndarray) and type(self.data) is not np.ndarray:
            raise TypeError(f"{self.quantity} needs a plain array, not {type(self.data).__name__}.")
        data = np.array(self.data)
        if data.dtype.type not in _NUMBER_TYPES:
            raise TypeError(f"{self.quantity} has the unsupported dtype {data.dtype}.")
        data.flags.writeable = False
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "axes", tuple(self.axes))
        sizes = tuple(axis.size for axis in self.axes)
        if data.shape != sizes:
            raise TcsirError("shape", f"{self.quantity} has shape {data.shape}, its axes {sizes}.")
        if not np.isfinite(data).all():
            raise TcsirError("non_finite", f"{self.quantity} contains NaN or infinity.")
        if self.unit not in _UNITS:
            raise TcsirError("unknown_unit", f"{self.unit!r} is not one of {sorted(_UNITS)}.")
        if self.unit in ENERGY_UNITS and not isinstance(self.zero, EnergyZero):
            raise TcsirError(
                "missing_zero", f"{self.quantity} has the unit {self.unit} and needs an EnergyZero."
            )
        if self.reduction is not None and self.reduction.kind != "unknown":
            if (self.reduction.unit, self.reduction.matrix) != (self.unit, tensor_id(self)):
                raise TcsirError(
                    "missing_evidence", f"The reduction of {self.quantity} is for another operator."
                )

    def __deepcopy__(self, memo: dict) -> "Tensor":
        return self  # NumPy would make a writeable copy of the data


def array_id(values: np.ndarray) -> str:
    """Return the SHA-256 identity of the shape and the numbers of an array.

    Memory layout, byte order, precision and negative zeros have no effect. Integers, real numbers
    and complex numbers have different identities.

    Args:
        values: Boolean, integer, real or complex array.

    Returns:
        64 hexadecimal digits.

    Raises:
        TypeError: ``values`` is not a plain array, has another dtype, or has an integer beyond
            int64.
    """
    if type(values) is not np.ndarray or values.dtype.type not in _NUMBER_TYPES:
        detail = f" of dtype {values.dtype}" if isinstance(values, np.ndarray) else ""
        raise TypeError(f"There is no identity for a {type(values).__name__}{detail}.")
    number = values.dtype.type
    form = "<i8"
    if issubclass(number, np.inexact):
        form = "<c16" if issubclass(number, np.complexfloating) else "<f8"
    if form == "<i8" and (values > np.iinfo(np.int64).max).any():
        raise TypeError("There is no identity for an integer beyond int64.")
    numbers = (values.astype(form) + 0).astype(form)  # adding zero removes negative zeros
    return hashlib.sha256(f"{form}{values.shape}\0".encode() + numbers.tobytes()).hexdigest()


def tensor_id(tensor: Tensor) -> str:
    """Return the identity of the values and of the declarations that give them a meaning.

    Args:
        tensor: The source text and the reduction of the tensor have no effect.

    Returns:
        64 hexadecimal digits. Each call reads the data again.

    Raises:
        TypeError: The data has an integer beyond int64.
    """
    names = ("quantity", "axes", "unit", "convention", "zero")
    declared = {name: getattr(tensor, name) for name in names}
    return recipe_id("tensor", declared | {"values": array_id(tensor.data)})


def check_axes(a: tuple[Axis, ...], b: tuple[Axis, ...]) -> None:
    """Compare two groups of axes in order.

    Args:
        a: Axes to check.
        b: Expected axes.

    Raises:
        TcsirError: ``shape`` when the number of axes differs. Otherwise the code names the first
            field that differs: ``axis_space``, ``axis_sector``, ``axis_basis``, ``axis_size`` or
            ``axis_labels``.
    """
    if len(a) != len(b):
        raise TcsirError("shape", f"There are {len(a)} axes, but {len(b)} are expected.")
    for position, (axis, expected) in enumerate(zip(a, b, strict=True)):
        for name in _AXIS_CHECKS:
            found, wanted = getattr(axis, name), getattr(expected, name)
            if found != wanted:
                raise TcsirError(
                    f"axis_{name}", f"Axis {position} has {name} {found!r}, not {wanted!r}."
                )


def contract(coefficient: Tensor, moment: Tensor, *, unit: str, quantity: str) -> Tensor:
    """Sum the products of equal positions over all axes. No factor is conjugated.

    Args:
        coefficient: Tensor in ``unit``, for example integrals.
        moment: Dimensionless tensor with the same axes and convention.
        unit: Unit that the caller expects of ``coefficient``. There is no conversion.
        quantity: Name of the result.

    Returns:
        A tensor without axes. It has the unit, the energy zero and the source of ``coefficient``.

    Raises:
        TcsirError: The code of ``check_axes``, ``convention`` or ``unit`` when the declarations do
            not match. ``non_finite`` when the sum overflows.
    """
    check_axes(coefficient.axes, moment.axes)
    if coefficient.convention != moment.convention:
        raise TcsirError(
            "convention",
            f"{coefficient.quantity} has the convention {coefficient.convention!r}, "
            f"{moment.quantity} has {moment.convention!r}.",
        )
    for tensor, expected in ((coefficient, unit), (moment, "dimensionless")):
        if tensor.unit != expected:
            raise TcsirError("unit", f"{tensor.quantity} is in {tensor.unit}, not {expected}.")
    # Small integer types wrap around, and float32 rounds.
    dtype = np.result_type(coefficient.data, moment.data, np.float64)
    total = np.multiply(coefficient.data, moment.data, dtype=dtype).sum()
    return Tensor(quantity, total, (), unit, coefficient.source, zero=coefficient.zero)


def absolute_energies(tensor: Tensor) -> np.ndarray:
    """Return the data for a use that depends on the energy zero, for example a controlled phase.

    Args:
        tensor: Tensor with a known energy zero.

    Returns:
        The read-only data in the unit of the tensor.

    Raises:
        TcsirError: ``unknown_zero`` when the zero is not of kind ``reference``.
    """
    if tensor.zero is None or tensor.zero.kind != "reference":
        raise TcsirError("unknown_zero", f"{tensor.quantity} has no known zero: {tensor.zero}.")
    return tensor.data


@dataclass(frozen=True)
class SourceRecord:
    """Registered declarations of a source and the identity of its values.

    Make it from a separate reading of the source, before any import. A record that ``of`` makes
    from the imported tensor cannot find a mistake of the import.

    Args:
        quantity: Name of the quantity.
        axes: Axes with the labels of the source.
        unit: Unit of the source, without a conversion.
        convention: Order of the indices.
        zero: Zero of the energy.
        values_id: ``array_id`` of the values.
        reduction: ``kind``, ``model``, ``projection``, ``tolerance`` and ``unit`` of the reduction,
            or None. The leakage is not registered, because its last digits depend on the computer.
    """

    quantity: str
    axes: tuple[Axis, ...]
    unit: str
    convention: str
    zero: EnergyZero | None
    values_id: str
    reduction: tuple[str | float | None, ...] | None = None

    @classmethod
    def of(cls, tensor: Tensor) -> "SourceRecord":
        """Return the record of a tensor.

        Args:
            tensor: Its source text has no effect.

        Returns:
            The declarations and the identity of the values.

        Raises:
            TypeError: The data has an integer beyond int64.
        """
        reduction = tensor.reduction
        return cls(
            tensor.quantity,
            tensor.axes,
            tensor.unit,
            tensor.convention,
            tensor.zero,
            array_id(tensor.data),
            reduction and tuple(getattr(reduction, name) for name in _REGISTERED_REDUCTION),
        )


def check_source(tensor: Tensor, record: SourceRecord) -> None:
    """Compare a tensor with the registration of its source.

    The order is: axes, unit, convention, quantity, energy zero, reduction, values. This check finds
    values at a wrong position. It cannot find an error of the source.

    Args:
        tensor: Tensor in the unit of the source.
        record: Registration from a separate reading.

    Raises:
        TcsirError: The first difference: the code of ``check_axes``, ``unit``, ``convention``, or
            ``source_mismatch`` for the others.
        TypeError: The data has an integer beyond int64.
    """
    found = SourceRecord.of(tensor)
    check_axes(found.axes, record.axes)
    for name, reason in _SOURCE_CHECKS:
        value, registered = getattr(found, name), getattr(record, name)
        if value != registered:
            raise TcsirError(
                reason,
                f"The {name} of {tensor.quantity!r} is {value!r}, but {registered!r} is registered "
                "for the source.",
            )


def write_tensor(path: Path, t: Tensor) -> None:
    """Write a tensor and all its declarations to one sealed file. An existing file is replaced.

    Args:
        path: File to write. Its directory must exist.
        t: Tensor to write.

    Raises:
        OSError: The file cannot be written. An existing file does not change.
        TypeError: A declaration contains a value that is not JSON, for example a NumPy integer.
    """
    meta = {
        "quantity": t.quantity,
        "axes": [asdict(axis) for axis in t.axes],
        "unit": t.unit,
        "source": t.source,
        "convention": t.convention,
        "zero": t.zero and asdict(t.zero),
        "reduction": t.reduction and asdict(t.reduction),
    }
    write_sealed(path, _FILE_VERSION, meta, {"data": t.data})


def _restore(kind: type, content: dict[str, Any] | None) -> Any:
    """Build a record. A missing name is an error here, also when the record has a default."""
    return (
        None
        if content is None
        else kind(**{field.name: content[field.name] for field in fields(kind)})
    )


def read_tensor(path: Path) -> Tensor:
    """Read a file of ``write_tensor``. All checks of the records run again.

    Args:
        path: File to read.

    Returns:
        The tensor with the same numbers, dtype and declarations.

    Raises:
        TcsirError: ``corrupt`` or ``unknown_version`` as in ``read_sealed``. ``missing_field`` when
            the file lacks the data or a declaration. The code of ``Tensor`` or another record when
            the content is not valid, for example ``missing_evidence``.
        OSError: The file cannot be opened.
    """
    meta, arrays = read_sealed(path, _FILE_VERSION)
    try:
        axes = tuple(_restore(Axis, axis) for axis in meta["axes"])
        zero = _restore(EnergyZero, meta["zero"])
        reduction = _restore(Reduction, meta["reduction"])
        declared = meta | {"axes": axes, "zero": zero, "reduction": reduction}
        return _restore(Tensor, declared | arrays)
    except KeyError as error:
        raise TcsirError("missing_field", f"{path} does not declare {error}.") from error
