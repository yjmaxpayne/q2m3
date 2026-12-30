# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT
"""Identities of input recipes.

``canonical`` joins the spellings of one recipe, for example ``1`` and ``1.0``. Use it when a fixed
program reads the recipe. ``typed`` keeps every difference that a user function can observe. Use it
for values that go to a user function.
"""

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from .errors import TcsirError

KINDS = frozenset({"problem", "request", "task", "function", "needs", "tensor", "models"})

_EXACT_FLOAT_LIMIT = 2**53  # from here on, two integers can have the same float
_EXACT_TYPES = (int, float, complex, str, dict, tuple, list, np.ndarray, np.generic)

# Listed by type. Other packages register dtypes with the same kinds and characters. Extended
# precision is not listed: it has padding bytes and no exact JSON number.
_REAL_TYPES = frozenset(np.dtype(char).type for char in "?bhilqBHILQefd")
_NUMBER_TYPES = _REAL_TYPES | {np.complex64, np.complex128}


def _unsupported(value: Any) -> TypeError:
    detail = f" of dtype {value.dtype}" if isinstance(value, np.ndarray | np.generic) else ""
    return TypeError(f"A recipe cannot contain a value of type {type(value).__name__}{detail}.")


def _non_finite() -> TcsirError:
    return TcsirError("non_finite", "A recipe number is NaN or infinite.")


def _canonical_number(value: int | float) -> int | float:
    if isinstance(value, int):
        return value
    if not math.isfinite(value):
        raise _non_finite()
    if value.is_integer() and abs(value) < _EXACT_FLOAT_LIMIT:
        return int(value)
    return float(value)


def _canonical_mapping(value: Mapping, omit: Mapping[str, tuple[str, ...]]) -> dict[str, Any]:
    names = {str(key): key for key in value}
    if len(names) != len(value):
        raise TypeError("Two keys of a recipe mapping are the same string.")
    return {name: canonical(value[names[name]], omit) for name in sorted(names)}


def _omitted(omit: Mapping[str, tuple[str, ...]], record: str) -> tuple[str, ...]:
    names = omit.get(record, ())
    # ``in`` would also find a field whose name is a part of this string.
    if isinstance(names, str):
        raise TypeError(
            f"Give a collection of the omitted fields of {record}, not the single string {names!r}."
        )
    return names


def canonical(value: Any, omit: Mapping[str, tuple[str, ...]] | None = None) -> Any:
    """Return the JSON value that defines equality of two recipes.

    A whole float below 2**53 becomes an integer, and a negative zero becomes zero. An array becomes
    nested lists. Mapping keys become sorted strings. A dataclass becomes a mapping of its fields
    and its class name under ``record``.

    Args:
        value: Recipe of numbers, strings, None, sequences, mappings, arrays and dataclasses.
        omit: Fields that do not change a result, by dataclass name. All other fields are included.

    Returns:
        A value that ``json.dumps`` accepts.

    Raises:
        TcsirError: ``non_finite`` when a number is NaN or infinite.
        TypeError: The recipe contains another type, two mapping keys are the same string, a
            dataclass has a field with the name ``record``, or the omitted fields of a dataclass in
            the recipe are a single string.
    """
    omit = omit or {}
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, np.ndarray | np.generic):
        if value.dtype.type not in _REAL_TYPES | {np.str_}:
            raise _unsupported(value)
        return canonical(value.tolist())
    if isinstance(value, int | float):
        return _canonical_number(value)
    if is_dataclass(value) and not isinstance(value, type):
        name = type(value).__name__
        if any(f.name == "record" for f in fields(value)):
            raise TypeError(f"{name} cannot have a field with the name 'record'.")
        omitted = _omitted(omit, name)
        kept = (f.name for f in fields(value) if f.name not in omitted)
        return _canonical_mapping({"record": name, **{n: getattr(value, n) for n in kept}}, omit)
    if isinstance(value, Mapping):
        return _canonical_mapping(value, omit)
    if isinstance(value, tuple | list):
        return [canonical(item, omit) for item in value]
    raise _unsupported(value)


def _typed_numpy(value: np.ndarray | np.generic) -> dict[str, list]:
    number = value.dtype.type
    if number not in _NUMBER_TYPES or type(value) not in (np.ndarray, number):
        raise _unsupported(value)
    if not np.isfinite(value).all():
        raise _non_finite()
    # tobytes() writes in C order for every memory layout.
    digest = hashlib.sha256(value.tobytes()).hexdigest()
    return {type(value).__name__: [value.dtype.str, list(value.shape), digest]}


def _typed_mapping(value: dict | MappingProxyType) -> dict[str, list]:
    # copy() shows the mapping behind a proxy. A default factory there changes lookups.
    if type(value.copy()) is not dict:
        raise _unsupported(value)
    return {type(value).__name__: [[typed(key), typed(item)] for key, item in value.items()]}


def typed(value: Any) -> Any:
    """Return a JSON value that keeps what a function can observe in ``value``.

    It keeps the type of each number and container, negative zeros, the order and the key types of a
    mapping, the dtype, shape and bytes of an array, and the module and name of a dataclass. The
    memory layout of an array has no effect.

    Args:
        value: Value that is given to a user function.

    Returns:
        A value that ``json.dumps`` accepts and that ``canonical`` does not change.

    Raises:
        TcsirError: ``non_finite`` when a number is NaN or infinite.
        TypeError: The value contains another type. A subclass of a supported number, container or
            array is another type, because it can hold content that this form does not show.
    """
    kind = type(value)
    if value is None or kind in (bool, int, str):
        return value
    if kind is float:
        if not math.isfinite(value):
            raise _non_finite()
        return {"float": repr(value)}
    if kind is complex:
        return {"complex": [typed(part)["float"] for part in (value.real, value.imag)]}
    if isinstance(value, np.ndarray | np.generic):
        return _typed_numpy(value)
    if kind in (dict, MappingProxyType):
        return _typed_mapping(value)
    if kind in (tuple, list):
        return {kind.__name__: [typed(item) for item in value]}
    if is_dataclass(value) and not isinstance(value, (type, *_EXACT_TYPES)):
        content = [[f.name, typed(getattr(value, f.name))] for f in fields(value)]
        return {f"{kind.__module__}.{kind.__qualname__}": content}
    raise _unsupported(value)


def recipe_id(kind: str, recipe: Any) -> str:
    """Return the SHA-256 identity of a recipe.

    Args:
        kind: One of ``problem``, ``request``, ``task``, ``function``, ``needs``, ``tensor`` and
            ``models``. Equal recipes of two kinds have different identities.
        recipe: Any value that ``canonical`` accepts.

    Returns:
        64 hexadecimal digits.

    Raises:
        TcsirError: ``non_finite`` when a number is NaN or infinite.
        TypeError: The recipe contains an unsupported type.
        ValueError: ``kind`` is unknown.
    """
    if kind not in KINDS:
        raise ValueError(f"Unknown recipe kind {kind!r}. Use one of {sorted(KINDS)}.")
    text = json.dumps(canonical(recipe), separators=(",", ":"))
    return hashlib.sha256(f"tcsir.{kind}.v1\0{text}".encode()).hexdigest()
