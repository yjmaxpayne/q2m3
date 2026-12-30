# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT
"""Calculations that can be reused.

A ``Task`` declares one calculation. Its identity includes the identities of the tasks that it
reads, so a change of any input gives new identities to all tasks that depend on it. The identity
does not include the calculation function. ``function_id`` gives a digest to compare functions.
``TaskStore`` keeps the results, lists what it must calculate and calculates only that.

A calculation function can save its steps in ``checkpoint_directory()``. The store keeps the digests
of all functions that the steps depend on in the same place:

- ``<task>/task.tcsir``: declarations and digests of the task and of all tasks upstream of it
- ``<task>/<quantities>/``: directory for the executions of the function
"""

import copy
import importlib.util
from collections import Counter
from collections.abc import Callable, Iterable
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from types import CodeType, FunctionType
from typing import Any

from .errors import TcsirError
from .execution import _decoding
from .recipes import recipe_id, typed
from .records import Result
from .sealed import read_sealed, write_sealed

_TASK = "task.tcsir"
_TASK_VERSION = "tcsir.task.v1"
# Digests of two versions of the bytecode cannot be compared.
_BYTECODE = importlib.util.MAGIC_NUMBER.hex()

_Declaration = tuple[str, str, str]
_Functions = dict[_Declaration, str]  # digest of the function of each declaration

# File name, line numbers and the names of the code objects do not change a result.
_CODE_PARTS = (
    "co_argcount",
    "co_posonlyargcount",
    "co_kwonlyargcount",
    "co_flags",
    "co_names",
    "co_varnames",
    "co_freevars",
    "co_cellvars",
)


def _constant(value: Any) -> Any:
    if isinstance(value, CodeType):
        return _code(value)
    if isinstance(value, frozenset):  # its order changes with PYTHONHASHSEED
        return {"set": sorted(map(repr, value))}
    return repr(value)


def _code(code: CodeType) -> dict[str, Any]:
    return {name: getattr(code, name) for name in _CODE_PARTS} | {
        "co_code": code.co_code.hex(),
        "co_exceptiontable": code.co_exceptiontable.hex(),
        "co_consts": [_constant(value) for value in code.co_consts],
    }


def function_id(function: Any) -> str:
    """Return a digest of a plain Python function.

    The digest covers the bytecode, the constants, the names of the variables and the default
    values, also in nested functions. Comments, line numbers and the file name have no effect.
    A docstring and the name of a local variable have an effect.

    The digest does not cover the global variables and the other functions that the function reads,
    or the values in its closure. The function inside a decorator is such a value. Two versions of
    Python give different digests.

    Args:
        function: Function made by ``def`` or ``lambda``.

    Returns:
        64 hexadecimal digits.

    Raises:
        TcsirError: ``non_finite`` when a default value contains NaN or an infinite number.
        TypeError: ``function`` is another callable, or ``typed`` rejects a default value.
    """
    if not isinstance(function, FunctionType):
        raise TypeError(f"A task needs a plain Python function, not {type(function).__name__}.")
    recipe = {
        "code": _code(function.__code__),
        "defaults": typed(function.__defaults__),
        "keyword_defaults": typed(function.__kwdefaults__),
    }
    return recipe_id("function", recipe)


def _names(names: Iterable[str]) -> tuple[str, ...]:
    if isinstance(names, str):
        raise TypeError(f"Give a collection of quantity names, not the single string {names!r}.")
    return tuple(names)


@dataclass(frozen=True, eq=False)
class Task:
    """One calculation that can be reused.

    Change ``version`` when a helper function or another value outside ``compute`` changes. The
    program cannot find such a change.

    Args:
        kind: Kind of the calculation.
        method: Name of the method.
        version: Version of the method.
        config: All input of the function, except the results of other tasks. ``typed`` defines
            which values are possible. The task keeps a deep copy.
        compute: Plain Python function ``compute(config, needs, *inputs)`` that returns a
            ``Result``. None when this program does not have the function.
        reads: Pairs of an upstream task and the names of the quantities that are read from it.
            Their order is the order of ``inputs``. The order of the names has no effect: each
            input holds its quantities in the order of their sorted names.

    Attributes:
        id: Identity of the task. It covers all arguments except ``compute``.

    Raises:
        TcsirError: ``non_finite`` when ``config`` or a default value of ``compute`` contains NaN
            or an infinite number.
        TypeError: ``kind``, ``method`` or ``version`` is not a string, ``compute`` is not a plain
            function, ``typed`` rejects ``config`` or a default value, or the names of the
            quantities are a single string. A ``MappingProxyType`` in ``config`` has no deep copy.
            Convert it to a ``dict`` first.
    """

    kind: str
    method: str
    version: str
    config: Any
    compute: FunctionType | None
    reads: "tuple[tuple[Task, tuple[str, ...]], ...]" = ()
    id: str = field(init=False)

    def __post_init__(self) -> None:
        for name in ("kind", "method", "version"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(
                    f"The {name} of a task must be a string, not {type(value).__name__}."
                )
        if self.compute is not None:
            function_id(self.compute)
        object.__setattr__(self, "config", copy.deepcopy(self.config))
        reads = tuple((task, _names(names)) for task, names in self.reads)
        object.__setattr__(self, "reads", reads)
        object.__setattr__(self, "id", self._identity())

    @property
    def declaration(self) -> _Declaration:
        """Kind, method and version. One declaration belongs to one function."""
        return self.kind, self.method, self.version

    def _identity(self) -> str:
        recipe = {
            "declaration": self.declaration,
            "config": typed(self.config),
            "reads": [[task.id, sorted(names)] for task, names in self.reads],
        }
        return recipe_id("task", recipe)

    def _check_config(self) -> None:
        """Raise ``state_mismatch`` when ``config`` changed after the construction."""
        try:
            same = self._identity() == self.id
        except (TcsirError, TypeError):  # the new content has no identity
            same = False
        if not same:
            raise TcsirError(
                "state_mismatch",
                f"The config of task {self.declaration} changed after its construction. "
                "Make a new task for the new config.",
            )


def _upstream_first(target: Task) -> list[Task]:
    """Return all task objects of a workflow. Equal tasks can be different objects."""
    order, seen, stack = [], set(), [(target, False)]
    while stack:  # a long chain of tasks exceeds the recursion limit of Python
        task, upstream_done = stack.pop()
        if upstream_done:
            order.append(task)
        elif id(task) not in seen:
            seen.add(id(task))
            stack.append((task, True))
            stack.extend((upstream, False) for upstream, _ in reversed(task.reads))
    return order


@dataclass(frozen=True, eq=False)
class Planned:
    """What ``TaskStore.run`` does with one task.

    Args:
        task: The task.
        action: ``reuse``: the store has the result, or no calculation reads this task.
            ``backfill``: a converged result exists, but it does not have all necessary
            quantities, so the task runs again. ``compute``: no converged result exists.
        needs: Sorted names of the necessary quantities. Empty when no calculation reads the task.
    """

    task: Task
    action: str
    needs: tuple[str, ...]


def _register(functions: _Functions, declaration: _Declaration, digest: str, place: str) -> None:
    """Add a digest. One declaration has one function."""
    if functions.setdefault(declaration, digest) != digest:
        raise TcsirError(
            "method_conflict",
            f"The declaration {declaration} belongs to two different functions{place}. "
            "Change the version of the method.",
        )


def _read_task(path: Path) -> tuple[str, _Functions]:
    """Return the version of the bytecode and the digests of a task file."""
    meta, _ = read_sealed(path, _TASK_VERSION)
    with _decoding(path):
        return meta["bytecode"], {tuple(name): digest for name, digest in meta["functions"]}


def _check_bytecode(path: Path, bytecode: str) -> None:
    if bytecode != _BYTECODE:
        raise TcsirError(
            "software_mismatch",
            f"{path} belongs to another version of Python: its bytecode version is {bytecode}, but "
            f"this process has {_BYTECODE}. Use the earlier version of Python.",
        )


# The directory of the running calculation. The first call makes it.
_PLACE: ContextVar[Callable[[], Path] | None] = ContextVar("place", default=None)


def checkpoint_directory() -> Path | None:
    """Return the directory where the running calculation function can save its steps.

    The directory belongs to the task and to its necessary quantities, so a later process finds the
    same one. The first call makes it. A function can keep one execution there, or one in each of
    several subdirectories.

    Returns:
        The directory. None when the ``TaskStore`` has no directory for checkpoints, outside a
        calculation function, and in a thread that the function started. Use ``Execution()``, which
        stays in memory, for None.

    Raises:
        TcsirError: ``method_conflict`` when another process started the same task with another
            function after ``plan``. ``software_mismatch``, ``corrupt``, ``unknown_version`` or
            ``missing_field`` when this process cannot use the task file of the other process.
        OSError: The directory cannot be made, or its file system has no hard links.
    """
    place = _PLACE.get()
    return None if place is None else place()


class TaskStore:
    """Results of tasks in the memory of this process, and the directory for their checkpoints.

    The store reuses a result when the identity of the task is the same, the status is
    ``converged`` and all necessary quantities are present. It keeps all results of a task.

    The results are not saved. A new process calls the functions again, and each function continues
    from the steps that it saved in ``checkpoint_directory()``. The store compares the functions
    with those of all earlier processes before it calls one.

    Args:
        checkpoints: Directory for the checkpoints of all tasks. It is made when a function asks for
            its directory. None: ``checkpoint_directory()`` returns None.

    Attributes:
        computed: Number of calls of the calculation functions for each task kind. Calls that
            failed count too.
    """

    def __init__(self, checkpoints: str | Path | None = None) -> None:
        self._results: dict[str, list[Result]] = {}
        self._functions: _Functions = {}  # of the tasks that have a result
        self._root = None if checkpoints is None else Path(checkpoints).resolve()
        self.computed: Counter[str] = Counter()

    def plan(self, target: Task, needs: Iterable[str]) -> tuple[Planned, ...]:
        """List what ``run`` will do. This calls no calculation function and changes no file.

        ``compute`` and ``backfill`` do not tell how many steps a checkpoint holds.

        Args:
            target: Task whose result is necessary.
            needs: Names of the necessary quantities.

        Returns:
            One line for each task of the workflow. Upstream tasks come first.

        Raises:
            TcsirError: ``state_mismatch`` when the config of a task changed after its construction.
                ``corrupt`` or ``unknown_version`` when a task file in the directory for the
                checkpoints cannot be read, also that of an unrelated task. ``software_mismatch``
                when such a file names a method of the workflow, but belongs to another version of
                Python. ``missing_field`` when a task has a checkpoint but no task file.
                ``method_conflict`` when one kind, method and version has two different functions,
                in the workflow, the store or the task files. For a task that must run but has no
                function: ``not_converged`` when the store has only results that did not converge,
                and ``missing_field`` in all other cases.
            TypeError: ``needs`` is a single string.
            OSError: The directory for the checkpoints cannot be read.
        """
        wanted = {target.id: set(_names(needs))}
        order = _upstream_first(target)
        for task in order:
            task._check_config()
        self._check_functions(order, self._read_root(order))
        tasks: dict[str, Task] = {}
        for task in order:  # of equal tasks, use one that has a function
            if tasks.setdefault(task.id, task).compute is None:
                tasks[task.id] = task
        lines = []
        for task in reversed(tasks.values()):
            names = wanted.get(task.id)  # None when no calculation reads the task
            action = "reuse" if names is None else self._action(task, names)
            lines.append(Planned(task, action, tuple(sorted(names or ()))))
            if action != "reuse":
                for upstream, read in task.reads:
                    wanted.setdefault(upstream.id, set()).update(read)
        return tuple(reversed(lines))

    def run(self, target: Task, needs: Iterable[str]) -> Result:
        """Calculate the tasks that ``plan`` lists, and return the result of ``target``.

        A failure stops the run. The store keeps the results of the tasks before it.

        Args:
            target: Task whose result is necessary.
            needs: Names of the necessary quantities.

        Returns:
            A copy of a converged result that has all necessary quantities.

        Raises:
            TcsirError: See ``plan``. Also ``not_converged`` when a new result did not converge,
                ``missing_field`` when a new result does not have a necessary quantity or a
                function reads a quantity that its task does not declare, and
                ``method_conflict`` when a function changed its own default values.
            TypeError: ``needs`` is a single string, or a function did not return a ``Result``.
            Exception: Any exception of a calculation function.
        """
        lines = self.plan(target, needs)
        for line in lines:
            if line.action != "reuse":
                self._calculate(line)
        return replace(self._find(target, lines[-1].needs))

    def _calculate(self, line: Planned) -> None:
        task = line.task
        functions = self._check_functions([task])
        inputs = []
        for upstream, names in task.reads:
            found = self._find(upstream, names)
            # The identity does not show the order in ``reads``, so the function must not see it.
            values = {name: found[name] for name in sorted(names)}
            inputs.append(Result(found.execution_id, found.status, values))
        self.computed[task.kind] += 1
        place = None if self._root is None else partial(self._directory, line, functions)
        token = _PLACE.set(place)
        try:
            result = task.compute(copy.deepcopy(task.config), line.needs, *inputs)
        finally:
            _PLACE.reset(token)
        if not isinstance(result, Result):
            raise TypeError(
                f"The function of task {task.declaration} must return a Result, "
                f"not {type(result).__name__}."
            )
        self._results.setdefault(task.id, []).append(replace(result))
        self._functions.update(functions)
        if result.status != "converged":
            raise TcsirError(
                "not_converged",
                f"Execution {result.execution_id!r} of task {task.declaration} has the status "
                f"{result.status!r}.",
            )
        for name in line.needs:
            try:
                result[name]
            except TcsirError as error:
                message = f"Task {task.declaration}: {error.message}"
                raise TcsirError(error.reason, message) from None

    def _find(self, task: Task, needs: Iterable[str]) -> Result | None:
        """Return the newest converged result that has all quantities."""
        for result in reversed(self._results.get(task.id, [])):
            present = all(result.values.get(name) is not None for name in needs)
            if result.status == "converged" and present:
                return result
        return None

    def _action(self, task: Task, needs: set[str]) -> str:
        if self._find(task, needs) is not None:
            return "reuse"
        converged = self._find(task, ()) is not None
        if task.compute is None:
            text = f"Task {task.declaration} has no function, and the store has no "
            if self._results.get(task.id) and not converged:
                raise TcsirError("not_converged", text + "converged result.")
            raise TcsirError("missing_field", text + f"result with {sorted(needs)}.")
        return "backfill" if converged else "compute"

    def _check_functions(
        self, tasks: Iterable[Task], files: Iterable[tuple[Path, _Functions]] = ()
    ) -> _Functions:
        """Return the digests of the store and of ``tasks``. One declaration has one function."""
        functions = dict(self._functions)
        for task in tasks:
            if task.compute is not None:
                _register(functions, task.declaration, function_id(task.compute), "")
        for path, saved in files:
            for declaration, digest in saved.items():
                _register(functions, declaration, digest, f", one of them in {path}")
        return functions

    def _read_root(self, tasks: list[Task]) -> list[tuple[Path, _Functions]]:
        """Return the task files of the directory, with the declarations that ``tasks`` use."""
        if self._root is None or not self._root.exists():
            return []
        # Another process writes the task file first, then it makes the directory for the steps.
        # Look for the directories first, so that such a process causes no rejection.
        homes = dict.fromkeys(self._root / task.id for task in tasks)
        used = [h for h in homes if h.is_dir() and any(path.is_dir() for path in h.iterdir())]
        files = {}
        for home in sorted(self._root.iterdir()):
            with suppress(FileNotFoundError, NotADirectoryError):
                files[home / _TASK] = _read_task(home / _TASK)
        declarations = {task.declaration for task in tasks}
        found = []
        for path, (bytecode, functions) in files.items():
            common = {name: functions[name] for name in functions.keys() & declarations}
            if common:
                _check_bytecode(path, bytecode)
                found.append((path, common))
        for home in used:
            if home / _TASK not in files:
                raise TcsirError(
                    "missing_field",
                    f"{home} holds a checkpoint but no {_TASK}, so its functions are unknown. "
                    "Restore the file or remove the directory.",
                )
        return found

    def _directory(self, line: Planned, functions: _Functions) -> Path:
        """Make the directory of a calculation. Its task file names the functions of the steps."""
        home = self._root / line.task.id
        path = home / _TASK
        own = {task.declaration: functions[task.declaration] for task in _upstream_first(line.task)}
        home.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            meta = {"bytecode": _BYTECODE, "functions": list(own.items())}
            with suppress(FileExistsError):  # another process was faster
                write_sealed(path, _TASK_VERSION, meta, {}, exclusive=True)
        bytecode, saved = _read_task(path)
        _check_bytecode(path, bytecode)
        for declaration, digest in saved.items():
            _register(own, declaration, digest, f", one of them in {path}")
        place = home / recipe_id("needs", line.needs)
        place.mkdir(exist_ok=True)
        return place
