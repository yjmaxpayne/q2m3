# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT
"""TCSIR core. It depends only on the standard library and NumPy."""

from .errors import REASONS, TcsirError
from .recipes import canonical, recipe_id, typed
from .reductions import check_closure, merge_reductions
from .sealed import read_sealed, write_sealed
from .tensors import (
    ENERGY_UNITS,
    Axis,
    EnergyZero,
    Reduction,
    SourceRecord,
    Tensor,
    absolute_energies,
    array_id,
    check_axes,
    check_source,
    contract,
    read_tensor,
    tensor_id,
    write_tensor,
)

__all__ = [
    "Axis",
    "ENERGY_UNITS",
    "EnergyZero",
    "REASONS",
    "Reduction",
    "SourceRecord",
    "TcsirError",
    "Tensor",
    "absolute_energies",
    "array_id",
    "canonical",
    "check_axes",
    "check_closure",
    "check_source",
    "contract",
    "merge_reductions",
    "read_sealed",
    "read_tensor",
    "recipe_id",
    "tensor_id",
    "typed",
    "write_sealed",
    "write_tensor",
]
