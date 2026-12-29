# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT
"""TCSIR core. It depends only on the standard library and NumPy."""

from .errors import REASONS, TcsirError
from .recipes import canonical, recipe_id, typed
from .sealed import read_sealed, write_sealed

__all__ = [
    "REASONS",
    "TcsirError",
    "canonical",
    "read_sealed",
    "recipe_id",
    "typed",
    "write_sealed",
]
