# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT
"""Results, sample batches and snapshots.

A summary built from these records counts each item once, and only items that are complete.
"""

import copy
import math
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .errors import TcsirError
from .recipes import _NUMBER_TYPES


def _frozen_copy(name: str, values: Any) -> np.ndarray:
    """Copy numbers into a read-only array with the same memory layout."""
    if isinstance(values, np.ndarray) and type(values) is not np.ndarray:
        raise TypeError(f"{name} needs a plain array, not {type(values).__name__}.")
    array = np.array(values)
    if array.dtype.type not in _NUMBER_TYPES:
        raise TypeError(f"{name} has the unsupported dtype {array.dtype}.")
    array.flags.writeable = False
    return array


def _same_array(a: np.ndarray, b: np.ndarray) -> bool:
    """Compare dtype, shape and bytes. Equal NaN are equal here, and 0.0 differs from -0.0."""
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@dataclass(frozen=True, eq=False)
class Result:
    """Values that one execution returned.

    The record holds a deep copy of ``values``, and the arrays at its top level are read-only. A
    quantity with the value None is missing.

    Args:
        execution_id: Identity of the execution.
        status: Terminal status of the execution. None when it has none.
        values: Value of each quantity.
        missing: Reason for each quantity that the execution did not store.

    Raises:
        TypeError: A value has no deep copy. Convert a ``MappingProxyType`` to a ``dict`` first.
    """

    execution_id: str
    status: str | None
    values: Mapping[str, Any]
    missing: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        values = copy.deepcopy(dict(self.values))
        for value in values.values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
        object.__setattr__(self, "values", MappingProxyType(values))
        object.__setattr__(self, "missing", MappingProxyType(dict(self.missing)))

    def __getitem__(self, name: str) -> Any:
        """Return one quantity.

        Raises:
            TcsirError: ``missing_field`` when the quantity is missing.
        """
        value = self.values.get(name)
        if value is None:
            reason = self.missing.get(name, "The execution did not store it.")
            raise TcsirError("missing_field", f"The result has no {name!r}. Reason: {reason}")
        return value


def collect(results: Iterable[Result]) -> tuple[Result, ...]:
    """Return the results of a summary in their order.

    Raises:
        TcsirError: ``not_converged`` when the status of a result is not ``converged``.
    """
    results = tuple(results)
    wrong = {
        result.execution_id: result.status for result in results if result.status != "converged"
    }
    if wrong:
        raise TcsirError("not_converged", f"A summary cannot use these executions: {wrong}.")
    return results


class Batches:
    """Samples in batches. A batch that is added again counts once."""

    def __init__(self) -> None:
        self._batches: dict[Hashable, np.ndarray] = {}

    def add(self, batch: Hashable, values: Any) -> None:
        """Add the samples of one batch.

        Args:
            batch: Identity of the batch.
            values: Array of numbers. The first axis enumerates the samples.

        Raises:
            TcsirError: ``batch_conflict`` when the same batch has other content. The comparison
                includes the dtype, the shape and every bit. The first content stays.
            TypeError: ``values`` is a scalar, a subclass of an array, or not an array of numbers.
        """
        samples = _frozen_copy(f"Batch {batch!r}", values)
        if samples.ndim == 0:
            raise TypeError(f"Batch {batch!r} needs an axis of samples, not a scalar.")
        if not _same_array(self._batches.setdefault(batch, samples), samples):
            raise TcsirError("batch_conflict", f"Batch {batch!r} already has other content.")

    @property
    def count(self) -> int:
        """Number of samples."""
        return sum(len(samples) for samples in self._batches.values())

    @property
    def mean(self) -> Any:
        """Mean over all samples, in double precision at least.

        Raises:
            ValueError: There are no samples.
        """
        if not self.count:
            raise ValueError("There are no samples.")
        samples = np.concatenate(list(self._batches.values()))
        return samples.mean(axis=0, dtype=np.result_type(samples, np.float64))


@dataclass(frozen=True, eq=False)
class Snapshot:
    """Value at one physical time.

    Args:
        key: Identity of the configuration.
        time: Physical time. All snapshots of a sequence use the same unit.
        value: Any value.
    """

    key: Hashable
    time: float
    value: Any


def merge_snapshots(parts: Iterable[Snapshot]) -> tuple[Snapshot, ...]:
    """Return the snapshots in the order of physical time. The order of arrival has no effect.

    Raises:
        TcsirError: ``non_finite`` when a time is NaN or infinite. ``duplicate_key`` when two
            snapshots have the same key. ``duplicate_time`` when two have the same time.
    """
    parts = tuple(parts)
    for part in parts:
        if not math.isfinite(part.time):
            raise TcsirError("non_finite", f"Snapshot {part.key!r} has the time {part.time}.")
    for name, reason in (("key", "duplicate_key"), ("time", "duplicate_time")):
        seen = set()
        for value in (getattr(part, name) for part in parts):
            if value in seen:
                raise TcsirError(reason, f"Two snapshots have the {name} {value!r}.")
            seen.add(value)
    return tuple(sorted(parts, key=lambda part: part.time))
