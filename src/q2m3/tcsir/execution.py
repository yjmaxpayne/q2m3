# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT
"""Serial iteration with a record of each step.

A program calls ``current_execution().iterate`` for each of its stages. Its caller selects the
execution with ``execution_factory``. Without a factory the execution stays in memory.

``Execution.open`` keeps the execution in a directory:

- ``execution.tcsir``: identity, recipes, sessions, stages and terminal status
- ``000000.step`` and so on: one file for each completed step
- ``<name>.prepared``: one file for each value that all steps share
- ``lock``: an empty file. The process that runs the execution holds a POSIX lock on it

``read_execution`` reads the directory without the lock.
"""

import fcntl
import os
import uuid
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from time import perf_counter
from types import MappingProxyType
from typing import IO, Any, Protocol

import numpy as np

from .errors import TcsirError
from .recipes import canonical, recipe_id
from .records import _frozen_copy, _same_array
from .sealed import read_sealed, write_sealed

_STATUSES = ("converged", "max_steps", "failed")
_HEAD = "execution.tcsir"
_HEAD_VERSION = "tcsir.execution.v1"
_STEP_VERSION = "tcsir.step.v1"
_HEAD_KEYS = ("execution_id", "problem_id", "request_id", "problem", "request", "codec", "prepared")
_HEAD_KEYS += ("sessions", "stages", "status", "detail")
_SESSION_KEYS = ("software", "threads")
_STAGE_KEYS = ("label", "steps", "status")
_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")

_Place = tuple[int, str, int]  # stage number, label, and number of the step in the stage

# A POSIX lock does not exclude a second open in the same process, so these are the open executions.
_OPEN: dict[Path, "Execution"] = {}
_MUTEX = Lock()


class Codec(Protocol):
    """Converts a step output to a JSON value and arrays, and back.

    ``version`` names the set of fields. Change it when a field changes. For a shared value,
    ``decode`` receives the ``context`` of ``prepare`` as a third argument.
    """

    version: str

    def encode(self, output: Any) -> tuple[Any, dict[str, np.ndarray]]:
        """Return the declarations and the arrays of ``output``."""
        ...

    def decode(self, meta: Any, arrays: dict[str, np.ndarray]) -> Any:
        """Return the output that ``encode`` received."""
        ...


@dataclass(frozen=True, eq=False)
class Step:
    """One completed step.

    Args:
        state: Complete input of the step, read-only.
        output: The object that the step returned.
        wall_s: Duration of the step function.
        session: Number of the session that calculated the step, from 0. Each ``Execution.open`` of
            the directory that writes a file is one session, also in the same process.
    """

    state: Mapping[str, np.ndarray]
    output: Any
    wall_s: float
    session: int


@dataclass(frozen=True, eq=False)
class Stage:
    """The steps of one ``iterate`` call.

    Args:
        label: Text for the reader. Two stages can have the same label.
        steps: Completed steps.
        status: ``converged``, ``max_steps`` or ``failed``. None while the stage runs, and after an
            interrupt.
    """

    label: str
    steps: tuple[Step, ...]
    status: str | None


@contextmanager
def _decoding(path: Path) -> Iterator[None]:
    """Convert the errors of a decoder into rejections."""
    try:
        yield
    except TcsirError:
        raise
    except KeyError as error:
        raise TcsirError("missing_field", f"{path} has no {error}.") from error
    except Exception as error:
        text = f"{path} cannot be decoded: {type(error).__name__}: {error}"
        raise TcsirError("corrupt", text) from error


def _has_head(root: Path) -> bool:
    """Return whether the directory holds a record. Reject values without a record."""
    if (root / _HEAD).exists():
        return True
    if any(root.glob("*.step")) or any(root.glob("*.prepared")):
        raise TcsirError("missing_field", f"{root} holds saved values but no {_HEAD}.")
    return False


def _read_head(root: Path) -> dict[str, Any]:
    """Read the record. It holds all keys that this module uses, and one session or more."""
    head, _ = read_sealed(root / _HEAD, _HEAD_VERSION)
    with _decoding(root / _HEAD):
        head = {key: head[key] for key in _HEAD_KEYS}
        if not head["sessions"]:
            raise ValueError("no session")
        head["prepared"] = dict(head["prepared"])
        for name, keys in (("sessions", _SESSION_KEYS), ("stages", _STAGE_KEYS)):
            for item in head[name]:
                for key in keys:
                    item[key]
        return head


def _read_saved(root: Path, head: dict[str, Any], codec: Codec) -> list[tuple[_Place, Step]]:
    """Read all steps, and check the files of the shared values."""
    steps = _read_steps(root, head, codec)
    for name in head["prepared"]:
        path = _prepared_path(root, name)
        if path.exists():
            _read_prepared(root, head["execution_id"], name)
        elif steps:
            raise TcsirError("missing_field", f"{root} holds steps but no {path.name}.")
    return steps


def _prepared_path(root: Path, name: str) -> Path:
    return root / f"{name}.prepared"


def _read_prepared(root: Path, owner: str, name: str) -> tuple[Any, dict[str, np.ndarray]]:
    path = _prepared_path(root, name)
    meta, arrays = read_sealed(path, _STEP_VERSION)
    with _decoding(path):
        if (meta["execution_id"], meta["name"]) != (owner, name):
            text = f"{path} holds {meta['name']!r} of the execution {meta['execution_id']}."
            raise TcsirError("state_mismatch", text)
        return meta["output"], arrays


def _read_steps(root: Path, head: dict[str, Any], codec: Codec) -> list[tuple[_Place, Step]]:
    """Read and check all steps. Only a missing last step stays undetected here."""
    if head["codec"] != codec.version:
        text = (
            f"The steps in {root} use {head['codec']!r}, but this program reads {codec.version!r}."
        )
        raise TcsirError("unknown_version", text)
    names = {path.name for path in root.glob("*.step")}
    paths = [root / f"{number:06d}.step" for number in range(len(names))]
    for path in paths:
        if path.name not in names:
            raise TcsirError("missing_step", f"{path} is missing, but a later step exists.")
    return [_read_step(path, head["execution_id"], i, codec) for i, path in enumerate(paths)]


def _read_step(path: Path, owner: str, number: int, codec: Codec) -> tuple[_Place, Step]:
    meta, arrays = read_sealed(path, _STEP_VERSION)
    parts: dict[str, dict[str, np.ndarray]] = {"state": {}, "output": {}}
    with _decoding(path):
        if (meta["execution_id"], meta["sequence"]) != (owner, number):
            text = f"{path} holds step {meta['sequence']} of the execution {meta['execution_id']}."
            raise TcsirError("state_mismatch", text)
        for name, array in arrays.items():
            array.flags.writeable = False
            part, _, key = name.partition(".")
            parts[part][key] = array
        output = codec.decode(meta["output"], parts["output"])
        step = Step(MappingProxyType(parts["state"]), output, meta["wall_s"], meta["session"])
        return (meta["stage"], meta["label"], meta["step"]), step


def _join(root: Path, head: dict[str, Any], saved: list[tuple[_Place, Step]]) -> tuple[Stage, ...]:
    """Assign the steps to the stages of the record. A running stage may not be in the record."""
    stages = [Stage(item["label"], (), item["status"]) for item in head["stages"]]
    current = 0
    for (index, label, number), step in saved:
        if index == len(stages):
            stages.append(Stage(label, (), None))
        if not current <= index < len(stages) or (label, number) != (
            stages[index].label,
            len(stages[index].steps),
        ):
            text = f"{root} holds step {number} of stage {index} ({label!r}) in another place."
            raise TcsirError("state_mismatch", text)
        current = index
        stages[index] = replace(stages[index], steps=(*stages[index].steps, step))
    for index, item in enumerate(head["stages"]):
        found = len(stages[index].steps)
        if item["status"] is not None and found != item["steps"]:
            text = f"Stage {index} of {root} ended with {item['steps']} steps, but {found} exist."
            raise TcsirError("missing_step", text)
    return tuple(stages)


def _same_state(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> bool:
    return a.keys() == b.keys() and all(_same_array(a[name], b[name]) for name in a)


class Execution:
    """One run of a program.

    ``Execution()`` stays in memory and writes no file. ``Execution.open`` writes each completed
    step to a directory, and a later process can continue from there. The directory stays locked
    until ``close`` or the end of the process. Do not copy the directory during the run: a copy
    releases the lock until the next write.

    Attributes:
        id: Identity of this run. Another run of the same request has another identity. A resume
            keeps it.
        status: ``converged``, ``max_steps`` or ``failed``. None before the program ends.
        detail: Text about the status.
        replayed: Number of steps that were read and not calculated.
    """

    def __init__(self) -> None:
        self.id = uuid.uuid4().hex
        self.status: str | None = None
        self.detail: str | None = None
        self.replayed = 0
        self._stages: list[Stage] = []
        self._closed = False
        self._iterating = False
        # The rest has a use only on disk.
        self._root: Path | None = None
        self._lock: IO[bytes] | None = None
        self._codec: Codec | None = None
        self._prepared: dict[str, Any] = {}
        self._head: dict[str, Any] = {"sessions": [None]}
        self._saved: deque[tuple[_Place, Step]] = deque()  # steps that wait for their replay
        self._committed = 0
        self._session_written = False

    @classmethod
    def open(
        cls,
        root: str | Path,
        *,
        problem: Any,
        request: Any,
        codec: Codec,
        software: Mapping[str, str],
        prepared: Mapping[str, Codec] | None = None,
    ) -> "Execution":
        """Start an execution in a directory, or resume the one that the directory holds.

        All saved steps are read and checked here, before the program calculates anything. The
        program then runs again from its start. ``iterate`` returns the saved steps while each input
        state is the same, bit for bit, and calculates only the missing ones. A rejected resume
        changes no file: the files change at the first new step or value, or when the program ends.

        Args:
            root: Directory of the execution. It is made when it does not exist.
            problem: Recipe of the problem.
            request: Recipe of the method and its settings.
            codec: Converts the step outputs.
            software: Identity of the software that calculates the steps. The names and the values
                must be strings. JSON does not keep some other types, for example a tuple, and the
                next process is then rejected.
            prepared: A codec for each value that the program gets from ``prepare``. Its ``decode``
                also receives the ``context``. Each name is a string that becomes the name of a
                file, so it cannot contain ``/``.

        Raises:
            TcsirError: ``locked`` when another execution, in this process or in another one, has
                the directory open. ``request_mismatch`` or ``software_mismatch`` when the directory
                holds another request or software. ``missing_step``, ``missing_field``,
                ``state_mismatch``, ``unknown_version`` or ``corrupt`` when its files are not
                complete or do not belong together.
            TypeError: A recipe holds a value without a canonical form.
            OSError: The directory cannot be read or written.
        """
        self = cls()
        self._root, self._codec = Path(root).resolve(), codec
        self._prepared = dict(prepared or {})
        problem_id = recipe_id("problem", problem)
        head = {
            "execution_id": self.id,
            "problem_id": problem_id,
            "request_id": recipe_id("request", {"problem": problem_id, "request": request}),
            "problem": canonical(problem),
            "request": canonical(request),
            "codec": codec.version,
            "prepared": {name: item.version for name, item in self._prepared.items()},
            "sessions": [],
        }
        self._root.mkdir(parents=True, exist_ok=True)
        self._acquire()
        try:
            self._start(head, dict(software))
        except BaseException:
            self.close()
            raise
        return self

    def _acquire(self) -> None:
        """Lock the directory for this execution."""
        with _MUTEX:
            # Look here first. To close another descriptor of the file would release the lock.
            if self._root in _OPEN:
                text = f"This process already has an open execution in {self._root}."
                raise TcsirError("locked", text)
            self._lock = (self._root / "lock").open("ab")
            try:
                self._take_lock()
            except BaseException:
                self._lock.close()
                raise
            _OPEN[self._root] = self

    def _take_lock(self) -> None:
        """Take the lock, or take it again. A lock file that was replaced does not count."""
        try:
            # flock() is not a substitute: a child process would inherit it and keep it.
            fcntl.lockf(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if os.path.samestat(os.fstat(self._lock.fileno()), os.stat(self._root / "lock")):
                return
        except (BlockingIOError, PermissionError, FileNotFoundError):
            pass
        text = f"Another process has {self._root} open, or its lock file was removed."
        raise TcsirError("locked", text)

    def _start(self, head: dict[str, Any], software: dict[str, str]) -> None:
        """Load the execution of the directory, or write the record of a new one."""
        new = not _has_head(self._root)
        if new:
            self._head = head
        else:
            self._load(head, software)
        session = {
            "software": software,
            "started": datetime.now(UTC).isoformat(),
            "threads": {name: os.environ.get(name) for name in _THREADS},
        }
        self._head["sessions"].append(session)
        if new:
            self._write_head()

    def _load(self, expected: dict[str, Any], software: dict[str, str]) -> None:
        """Read the execution in the directory. Reject it when it is not the expected one."""
        head = _read_head(self._root)
        if head["request_id"] != expected["request_id"]:
            text = f"{self._root} holds an execution of another problem or request."
            raise TcsirError("request_mismatch", text)
        saved = head["sessions"][-1]["software"]
        if saved != software:
            text = f"{self._root} was calculated with {saved}, but this process has {software}."
            raise TcsirError("software_mismatch", text)
        if head["prepared"] != expected["prepared"]:
            text = f"{self._root} holds the values {head['prepared']}, not {expected['prepared']}."
            raise TcsirError("unknown_version", text)
        self._head, self.id = head, head["execution_id"]
        self._saved.extend(_read_saved(self._root, head, self._codec))

    def _write(self, name: str, version: str, meta: Any, arrays: Mapping[str, np.ndarray]) -> None:
        """Write one file while this execution holds the lock."""
        with _MUTEX:
            if _OPEN.get(self._root) is not self:
                raise RuntimeError("The execution is closed.")
            self._take_lock()
        write_sealed(self._root / name, version, meta, arrays)

    def _write_head(self, status: str | None = None, detail: str | None = None) -> None:
        stages = [
            {"label": s.label, "steps": len(s.steps), "status": s.status} for s in self._stages
        ]
        head = self._head | {"stages": stages, "status": status, "detail": detail}
        self._write(_HEAD, _HEAD_VERSION, head, {})
        self._head, self._session_written = head, True

    def _write_session(self) -> None:
        """Record this process before its first new file. The old terminal status is removed.

        Also record each earlier stage. One that failed at its first step has no file.
        """
        if not self._session_written or len(self._head["stages"]) < len(self._stages) - 1:
            self._write_head()

    @property
    def stages(self) -> tuple[Stage, ...]:
        """Stages in the order of their calls."""
        return tuple(self._stages)

    def _has_step(self) -> bool:
        return any(stage.steps for stage in self._stages)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("The execution is closed.")

    def _check_running(self) -> None:
        self._check_open()
        if self.status is not None:
            raise RuntimeError(f"The execution has ended with the status {self.status!r}.")

    def _run_step(
        self,
        place: _Place,
        state: Mapping[str, np.ndarray],
        step: Callable[[Mapping[str, np.ndarray]], Any],
    ) -> Step:
        """Return the saved step of this place. Without saved steps, calculate and commit one."""
        if self._saved:
            return self._replay(place, state)
        start = perf_counter()
        output = step(state)
        wall_s = perf_counter() - start
        done = Step(state, output, wall_s, len(self._head["sessions"]) - 1)
        if self._root is not None:
            self._commit(place, done)
        return done

    def _replay(self, place: _Place, state: Mapping[str, np.ndarray]) -> Step:
        saved_place, saved = self._saved[0]
        if saved_place != place or not _same_state(saved.state, state):
            *before, now = [session["threads"] for session in self._head["sessions"]]
            raise TcsirError(
                "state_mismatch",
                f"The program does not repeat step {self.replayed} of {self._root}. Saved: "
                f"{saved_place}. Now: {place}. Use the machine and the thread settings of the "
                f"earlier processes. Earlier: {before}. Now: {now}.",
            )
        self._saved.popleft()
        self.replayed += 1
        # The new state is the same and also has the memory layout of the first run.
        return Step(state, saved.output, saved.wall_s, saved.session)

    def _commit(self, place: _Place, step: Step) -> None:
        output, arrays = self._codec.encode(step.output)
        self._write_session()
        sequence = self.replayed + self._committed
        meta = {
            "execution_id": self.id,
            "sequence": sequence,
            "stage": place[0],
            "label": place[1],
            "step": place[2],
            "wall_s": step.wall_s,
            "session": step.session,
            "output": output,
        }
        content = {f"state.{name}": array for name, array in step.state.items()}
        content |= {f"output.{name}": array for name, array in arrays.items()}
        self._write(f"{sequence:06d}.step", _STEP_VERSION, meta, content)
        self._committed += 1

    def _check_start(self, max_steps: int) -> None:
        """Raise an error when a stage cannot start now."""
        self._check_running()
        if self._iterating:
            raise RuntimeError("A function of a running stage cannot start another stage.")
        if max_steps < 1:
            raise ValueError(f"max_steps must be 1 or more, not {max_steps}.")
        missing = [n for n in self._prepared if not _prepared_path(self._root, n).exists()]
        if missing:
            raise RuntimeError(f"Call prepare() for {missing} before the first step.")

    def iterate(
        self,
        label: str,
        state: Mapping[str, np.ndarray],
        step: Callable[[Mapping[str, np.ndarray]], Any],
        advance: Callable[[Mapping[str, np.ndarray], Any], Mapping[str, np.ndarray]],
        stop: Callable[[tuple[Step, ...]], bool],
        max_steps: int,
    ) -> tuple[tuple[Step, ...], str]:
        """Run one stage in the calling thread.

        On disk each step is saved before ``stop`` receives it. A saved step is returned and not
        calculated. The program must then call all stages again with the same input.

        ``step``, ``advance`` and ``stop`` cannot start another stage of the same execution, and
        they cannot call its ``finish``. They can use another execution.

        Args:
            label: Text for the reader. On disk it must be a string, or a resume can be rejected.
            state: Input of the first step: arrays of numbers by name. It must hold everything that
                changes between steps. The functions receive a read-only copy. On disk the names
                must be strings, or a resume is rejected.
            step: Returns the output of one step.
            advance: Returns the state of the next step. It does not run after the last step.
            stop: Receives the completed steps of this stage. A true value ends the stage.
            max_steps: Largest number of steps, 1 or more.

        Returns:
            The steps, and ``converged`` when ``stop`` ended the stage or ``max_steps``.

        Raises:
            RuntimeError: The execution has ended or is closed, a stage of it is running, or a value
                of ``prepared`` was not saved with ``prepare`` before the first step.
            TcsirError: ``state_mismatch`` when a saved step has another place or input state.
                ``locked`` when this execution lost its lock before a write.
            TypeError: A value of the state is not an array of numbers.
            ValueError: ``max_steps`` is less than 1.
            OSError: A step cannot be written.
            Exception: Any exception of the three functions or of the codec. The stage keeps its
                completed steps.
        """
        self._check_start(max_steps)
        index, steps, status = len(self._stages), (), "max_steps"
        self._stages.append(Stage(label, steps, None))
        self._iterating = True
        try:
            for number in range(max_steps):
                if steps:
                    state = advance(steps[-1].state, steps[-1].output)
                state = MappingProxyType(
                    {name: _frozen_copy(f"State {name!r}", value) for name, value in state.items()}
                )
                steps += (self._run_step((index, label, number), state, step),)
                self._stages[index] = Stage(label, steps, None)
                if stop(steps):
                    status = "converged"
                    break
        except Exception:
            self._stages[index] = Stage(label, steps, "failed")
            raise
        finally:
            self._iterating = False
        self._stages[index] = Stage(label, steps, status)
        if self._session_written:
            self._write_head()
        return steps, status

    def prepare(self, name: str, compute: Callable[[], Any], context: Any = None) -> Any:
        """Return a value that all steps share.

        On disk the first call saves the value, and later calls read it. Call it before the first
        step, because a resume cannot always calculate the same bits again.

        Args:
            name: Name of the value. On disk ``prepared`` must hold a codec for it.
            compute: Calculates the value.
            context: Object that a codec needs to read the value. In memory it has no effect.

        Raises:
            RuntimeError: The execution has ended or is closed.
            TcsirError: ``missing_field`` or ``corrupt`` when the saved value cannot be decoded.
                ``locked`` when this execution lost its lock before a write.
            ValueError: ``prepared`` holds no codec for ``name``.
            OSError: The value cannot be written.
        """
        self._check_running()
        if self._root is None:
            return compute()
        if name not in self._prepared:
            raise ValueError(f"{name!r} has no codec. Give one to Execution.open(prepared=...).")
        codec, path = self._prepared[name], _prepared_path(self._root, name)
        if path.exists():
            output, arrays = _read_prepared(self._root, self.id, name)
            with _decoding(path):
                return codec.decode(output, arrays, context)
        value = compute()
        output, arrays = codec.encode(value)
        self._write_session()
        meta = {"execution_id": self.id, "name": name, "output": output}
        self._write(path.name, _STEP_VERSION, meta, arrays)
        return value

    def finish(self, status: str, detail: str | None = None) -> None:
        """Record the terminal status. A second call can only change the detail.

        After a replay without a new step, ``failed`` does not replace a status on disk, and
        ``max_steps`` replaces only ``failed``.

        Args:
            status: ``converged``, ``max_steps`` or ``failed``.
            detail: Text about the status.

        Raises:
            RuntimeError: The execution is closed or has another terminal status, a stage of it is
                running, or it has no step and ``status`` is ``converged``.
            TcsirError: ``state_mismatch`` when the program ended before it used all saved steps.
                ``locked`` when this execution lost its lock before the write.
            ValueError: ``status`` has another value.
            OSError: The status cannot be written. The execution then has no status.
        """
        self._check_open()
        if self._iterating:
            raise RuntimeError("A function of a running stage cannot end the execution.")
        if status not in _STATUSES:
            raise ValueError(f"{status!r} is not a terminal status. Use one of {_STATUSES}.")
        if self.status not in (None, status):
            raise RuntimeError(f"The execution has ended with the status {self.status!r}.")
        if self._saved:
            text = f"The program ended before it used {len(self._saved)} steps of {self._root}."
            raise TcsirError("state_mismatch", text)
        if status == "converged" and not self._has_step():
            raise RuntimeError("An execution without a step cannot be converged.")
        if self._root is not None and self._is_news(status):
            self._write_head(status, detail)
        self.status, self.detail = status, detail

    def _is_news(self, status: str) -> bool:
        """Return whether ``status`` replaces the status on disk."""
        old = self._head["status"]
        if self._session_written or status == "converged" or old is None:
            return True
        return old == "failed" and status == "max_steps"

    def close(self) -> None:
        """End the use of this execution and release its lock. Its record stays readable."""
        self._closed = True
        with _MUTEX:
            if _OPEN.get(self._root) is self:
                self._lock.close()  # before another execution can take the directory
                del _OPEN[self._root]


@dataclass(frozen=True, eq=False)
class ExecutionRecord:
    """The execution that a directory holds.

    Args:
        head: Content of ``execution.tcsir``. Read ``detail`` too: the caller of a converged program
            can reject its result and say so there.
        stages: Stages with all their saved steps.
    """

    head: dict[str, Any]
    stages: tuple[Stage, ...]

    @property
    def status(self) -> str | None:
        """Terminal status. None when the program did not end."""
        return self.head["status"]


def read_execution(root: str | Path, codec: Codec) -> ExecutionRecord:
    """Read the execution in a directory. This takes no lock, writes no file and calculates nothing.

    Args:
        root: Directory of the execution.
        codec: Converts the step outputs.

    Raises:
        TcsirError: ``missing_step`` when a stage that ended does not have its number of steps, or
            when a step before the last one is missing. ``missing_field``, ``state_mismatch``,
            ``unknown_version`` or ``corrupt`` when the files are not complete or do not belong
            together.
        OSError: The directory holds no execution or cannot be read.
    """
    root = Path(root)
    _has_head(root)
    head = _read_head(root)
    saved = _read_saved(root, head, codec)
    with _decoding(root):
        return ExecutionRecord(head, _join(root, head, saved))


_FACTORY: ContextVar[Callable[[Any], Execution] | None] = ContextVar("factory", default=None)
_CURRENT: ContextVar[Execution | None] = ContextVar("current", default=None)


@contextmanager
def execution_factory(factory: Callable[[Any], Execution]) -> Iterator[None]:
    """Take the executions of the programs in this block from ``factory``.

    Args:
        factory: Returns the execution of a subject. ``prepare`` and ``execution_scope`` both call
            it, so it must return the same execution for the same subject.
    """
    token = _FACTORY.set(factory)
    try:
        yield
    finally:
        _FACTORY.reset(token)


@contextmanager
def execution_scope(subject: Any, max_steps_error: type[Exception]) -> Iterator[Execution]:
    """Make an execution current for one program run, and record how the program ends.

    A normal end records ``converged``. ``max_steps_error`` records ``max_steps``, and another
    exception records ``failed``. A ``TcsirError`` and an interrupt record nothing. A program
    without a step records nothing in memory. On disk it is an error, because the program did not
    use its directory.

    Args:
        subject: Input of the program. The factory receives it.
        max_steps_error: Exception that the program raises at its step limit.

    Raises:
        RuntimeError: The program ended normally while a stage of the execution is running, or
            without a step when the execution is on disk.
        TcsirError: ``state_mismatch`` when the program ended before it used all saved steps.
        OSError: The status of a normal end cannot be written.
    """
    factory = _FACTORY.get()
    execution = Execution() if factory is None else factory(subject)
    token = _CURRENT.set(execution)
    try:
        yield execution
        if execution._root is not None or execution._has_step():
            execution.finish("converged")
    except TcsirError:
        raise
    except Exception as error:
        status = "max_steps" if isinstance(error, max_steps_error) else "failed"
        try:
            execution.finish(status, f"{type(error).__name__}: {error}")
        except (OSError, RuntimeError, TcsirError) as failure:
            error.add_note(f"The terminal status was not recorded: {failure}")
        raise
    finally:
        _CURRENT.reset(token)


def current_execution() -> Execution:
    """Return the execution of the running program, or a new one in memory."""
    execution = _CURRENT.get()
    return Execution() if execution is None else execution


def prepare(subject: Any, name: str, compute: Callable[[], Any], context: Any = None) -> Any:
    """Return a value that all steps of a program share.

    The execution of ``subject`` supplies it. Without a factory, ``compute`` does.

    Args:
        subject: Input of the program. The factory receives it.
        name: Name of the value.
        compute: Calculates the value.
        context: Object that a codec needs to read the value.
    """
    factory = _FACTORY.get()
    if factory is None:
        return compute()
    return factory(subject).prepare(name, compute, context)
