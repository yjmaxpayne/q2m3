# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT
"""TCSIR core. It depends only on the standard library and NumPy."""

from .errors import REASONS, TcsirError
from .execution import (
    Codec,
    Execution,
    ExecutionRecord,
    Stage,
    Step,
    current_execution,
    execution_factory,
    execution_scope,
    prepare,
    read_execution,
)
from .recipes import canonical, recipe_id, typed
from .records import Batches, Result, Snapshot, collect, merge_snapshots
from .reductions import check_closure, merge_reductions
from .sealed import read_sealed, write_sealed
from .tasks import Planned, Task, TaskStore, checkpoint_directory, function_id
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
    "Batches",
    "Codec",
    "ENERGY_UNITS",
    "EnergyZero",
    "Execution",
    "ExecutionRecord",
    "Planned",
    "REASONS",
    "Reduction",
    "Result",
    "Snapshot",
    "SourceRecord",
    "Stage",
    "Step",
    "Task",
    "TaskStore",
    "TcsirError",
    "Tensor",
    "absolute_energies",
    "array_id",
    "canonical",
    "check_axes",
    "check_closure",
    "check_source",
    "checkpoint_directory",
    "collect",
    "contract",
    "current_execution",
    "execution_factory",
    "execution_scope",
    "function_id",
    "merge_reductions",
    "merge_snapshots",
    "prepare",
    "read_execution",
    "read_sealed",
    "read_tensor",
    "recipe_id",
    "tensor_id",
    "typed",
    "write_sealed",
    "write_tensor",
]
