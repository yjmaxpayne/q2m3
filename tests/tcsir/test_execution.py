"""One loop runs every iteration and records what it did.

A resume and a summary trust this record. It must hold the exact input and output of each completed
step, and a status that no incomplete program can get.
"""

import hashlib
import inspect
import json
import os
import signal
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import FrozenInstanceError, fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import q2m3.tcsir as core
from q2m3.tcsir import canonical, read_sealed, recipe_id, records, tasks, write_sealed
from q2m3.tcsir import execution as module
from q2m3.tcsir.errors import TcsirError
from q2m3.tcsir.execution import (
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

from . import execution_worker as worker


class LimitError(Exception):
    """The program reached its step limit."""


class NarrowLimitError(LimitError):
    pass


class Output:
    """A step output that cannot be copied."""

    def __init__(self, value):
        self.value = value

    def __copy__(self):
        raise AssertionError("the executor copied an output")

    __deepcopy__ = __reduce_ex__ = __copy__


def start(value=1.0):
    return {"x": np.array([value])}


def double(state):
    return Output(2 * state["x"])


def follow(state, output):
    return {"x": output.value}


def run(execution, label="stage", steps=2, limit=5):
    return execution.iterate(label, start(), double, follow, lambda s: len(s) == steps, limit)


def summary(stages):
    return [(stage.label, len(stage.steps), stage.status) for stage in stages]


# --- Loop -------------------------------------------------------------------------------------


@pytest.mark.parametrize("last, status", [(2, "converged"), (3, "converged"), (9, "max_steps")])
def test_call_order(last, status):
    calls = []

    def step(state):
        calls.append(("step", state["x"].item()))
        return double(state)

    def advance(state, output):
        calls.append(("advance", state["x"].item(), output.value.item()))
        return follow(state, output)

    def stop(steps):
        calls.append(("stop", len(steps)))
        return len(steps) == last

    execution = Execution()
    steps, found = execution.iterate("stage", start(), step, advance, stop, 3)
    expected = [("step", 1.0), ("stop", 1), ("advance", 1.0, 2.0), ("step", 2.0), ("stop", 2)]
    if last > 2:
        expected += [("advance", 2.0, 4.0), ("step", 4.0), ("stop", 3)]
    assert calls == expected
    assert found == status
    assert type(steps) is tuple
    assert [step.state["x"].item() for step in steps] == [1.0, 2.0, 4.0][:last]
    assert [step.output.value.item() for step in steps] == [2.0, 4.0, 8.0][:last]
    (stage,) = execution.stages
    assert stage.steps == steps and stage.status == status


def test_stop_reads_all_steps_of_its_stage():
    seen = []

    def stop(steps):
        seen.append([step.output.value.item() for step in steps])
        return len(steps) == 2

    execution = Execution()
    for value in (1.0, 5.0):
        execution.iterate("stage", start(value), double, follow, stop, 5)
    assert seen == [[2.0], [2.0, 4.0], [10.0], [10.0, 20.0]]


def test_outputs_are_the_same_objects():
    made, read = [], []

    def step(state):
        made.append(double(state))
        return made[-1]

    def advance(state, output):
        read.append(output)
        return follow(state, output)

    steps, _ = Execution().iterate("stage", start(), step, advance, lambda s: False, 3)
    assert [id(step.output) for step in steps] == [id(output) for output in made]
    assert [id(output) for output in read] == [id(output) for output in made[:2]]


def test_state_is_a_read_only_copy():
    buffer = np.zeros(2)
    table = np.asfortranarray(np.arange(6, dtype=np.float32).reshape(2, 3))
    given = []

    def step(state):
        given.append(state)
        with pytest.raises(ValueError, match="read-only"):
            state["x"][0] = 9
        with pytest.raises(TypeError):
            state["new"] = buffer
        buffer[:] += 1  # the program reuses its buffer
        return None

    def advance(state, output):
        return {"x": buffer, "table": table}

    steps, _ = Execution().iterate("s", advance(None, None), step, advance, lambda s: False, 3)
    assert [step.state["x"].tolist() for step in steps] == [[0, 0], [1, 1], [2, 2]]
    assert all(step.state is state for step, state in zip(steps, given, strict=True))
    for step in steps:
        kept = step.state["table"]
        assert kept.dtype == np.float32 and np.array_equal(kept, table)
        assert kept.flags.f_contiguous and not kept.flags.c_contiguous
    assert buffer.flags.writeable and table.flags.writeable


@pytest.mark.parametrize(
    "value", [None, np.array([1, None]), np.ma.masked_array([1.0], [True])], ids=str
)
def test_state_rejects_other_values(value):
    calls = []
    with pytest.raises(TypeError, match="determinants"):
        Execution().iterate("s", {"determinants": value}, calls.append, follow, len, 1)
    assert calls == []


def test_stages_are_recorded_in_call_order():
    execution = Execution()
    assert execution.stages == ()
    run(execution, "sampled", steps=9, limit=3)
    run(execution, "fixed", steps=1)
    run(execution, "sampled", steps=2)
    assert type(execution.stages) is tuple
    assert summary(execution.stages) == [
        ("sampled", 3, "max_steps"),
        ("fixed", 1, "converged"),
        ("sampled", 2, "converged"),
    ]


@pytest.mark.parametrize(
    "source, call, kept",
    [("step", 1, 0), ("step", 3, 2), ("advance", 1, 1), ("advance", 2, 2), ("stop", 1, 1)]
    + [("stop", 3, 3)],
)
def test_error_keeps_the_completed_steps(source, call, kept):
    error, calls = ArithmeticError("diverged"), []

    def failing(name, function):
        def wrapped(*arguments):
            calls.append(name)
            if name == source and calls.count(name) == call:
                raise error
            return function(*arguments)

        return wrapped

    functions = [failing("step", double), failing("advance", follow), failing("stop", lambda s: 0)]
    execution = Execution()
    with pytest.raises(ArithmeticError) as caught:
        execution.iterate("stage", start(), *functions, 5)
    assert caught.value is error
    assert summary(execution.stages) == [("stage", kept, "failed")]
    assert execution.status is None
    run(execution)  # the program can catch the error and continue
    assert summary(execution.stages)[1] == ("stage", 2, "converged")


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_interrupt_records_no_status(interrupt):
    def step(state):
        raise interrupt

    with pytest.raises(interrupt), execution_scope(None, LimitError) as execution:
        run(execution)
        execution.iterate("cut", start(), step, follow, len, 5)
    assert summary(execution.stages) == [("stage", 2, "converged"), ("cut", 0, None)]
    assert execution.status is None


def test_wall_time_covers_only_the_step(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(module, "perf_counter", lambda: clock[0])

    def taking(seconds, function):
        def wrapped(*arguments):
            clock[0] += seconds
            return function(*arguments)

        return wrapped

    stop = taking(1000, lambda s: False)
    steps, _ = Execution().iterate("s", start(), taking(10, double), taking(100, follow), stop, 3)
    assert [step.wall_s for step in steps] == [10, 10, 10]
    assert [(type(step.session), step.session) for step in steps] == [(int, 0)] * 3


@pytest.mark.parametrize("limit", [0, -1])
def test_step_limit_must_be_positive(limit):
    execution = Execution()
    with pytest.raises(ValueError, match="max_steps"):
        run(execution, limit=limit)
    assert execution.stages == ()


# --- Terminal status --------------------------------------------------------------------------


@pytest.mark.parametrize("end", ["converged", "max_steps", "failed", "close"])
def test_ended_execution_rejects_work(end):
    execution, calls = Execution(), []
    run(execution)
    if end == "close":
        execution.close()
        execution.close()  # a second call has no effect
    else:
        execution.finish(end)
    with pytest.raises(RuntimeError):
        execution.iterate("late", start(), calls.append, follow, len, 1)
    with pytest.raises(RuntimeError):
        execution.prepare("frame", lambda: calls.append("compute"))
    assert calls == []
    assert summary(execution.stages) == [("stage", 2, "converged")]


def test_closed_execution_keeps_its_status():
    execution = Execution()
    run(execution)
    execution.finish("converged", "first")
    execution.close()
    with pytest.raises(RuntimeError, match="closed"):
        execution.finish("converged", "second")
    assert (execution.status, execution.detail) == ("converged", "first")


@pytest.mark.parametrize("word", ["Converged", "", None, "done"])
def test_finish_rejects_other_words(word):
    execution = Execution()
    run(execution)
    with pytest.raises(ValueError):
        execution.finish(word)
    assert execution.status is None


STATUSES = ("converged", "max_steps", "failed")


@pytest.mark.parametrize("first", STATUSES)
def test_finish_does_not_replace_a_status(first):
    execution = Execution()
    run(execution)
    execution.finish(first, "kept")
    for other in set(STATUSES) - {first}:
        with pytest.raises(RuntimeError, match=first):
            execution.finish(other, "replaced")
    assert (execution.status, execution.detail) == (first, "kept")


@pytest.mark.parametrize("status", STATUSES)
def test_finish_can_add_a_detail(status):
    execution = Execution()
    run(execution)
    execution.finish(status)
    assert (execution.status, execution.detail) == (status, None)
    execution.finish(status, "the caller rejected the result")
    assert (execution.status, execution.detail) == (status, "the caller rejected the result")


def test_converged_needs_a_step():
    execution = Execution()
    with pytest.raises(RuntimeError, match="step"):
        execution.finish("converged")
    with pytest.raises(ZeroDivisionError):
        execution.iterate("stage", start(), lambda state: 1 / 0, follow, len, 1)
    with pytest.raises(RuntimeError, match="step"):
        execution.finish("converged")
    assert execution.status is None
    execution.finish("failed")
    assert execution.status == "failed"


def fail_and_continue(execution):
    run(execution, steps=9)
    with pytest.raises(ZeroDivisionError):
        execution.iterate("rerun", start(), lambda state: 1 / 0, follow, len, 1)


def raising(error):
    def program(execution):
        run(execution)
        raise error

    return program


@pytest.mark.parametrize(
    "program, status, detail",
    [
        (run, "converged", None),
        (lambda execution: run(execution, steps=9), "converged", None),
        (fail_and_continue, "converged", None),
        (raising(LimitError("15 steps")), "max_steps", "LimitError: 15 steps"),
        (raising(NarrowLimitError("rerun")), "max_steps", "NarrowLimitError: rerun"),
        (raising(OSError("disk")), "failed", "OSError: disk"),
        (raising(TcsirError("state_mismatch", "step 3")), None, None),
    ],
    ids=["normal", "last stage open", "caught error", "limit", "subclass", "error", "rejection"],
)
def test_scope_records_the_terminal_status(program, status, detail):
    error = None
    try:
        with execution_scope(None, LimitError) as execution:
            program(execution)
    except Exception as raised:
        error = raised
    assert (execution.status, execution.detail) == (status, detail)
    assert (error is None) is (status == "converged")


def test_scope_without_a_step_records_no_status():
    with execution_scope(None, LimitError) as execution:
        pass
    assert execution.status is None


@pytest.mark.parametrize("end", [Execution.close, lambda execution: execution.finish("converged")])
def test_scope_keeps_the_error_of_the_program(end):
    error = ArithmeticError("diverged")
    with pytest.raises(ArithmeticError) as caught, execution_scope(None, LimitError) as execution:
        run(execution)
        end(execution)
        raise error
    assert caught.value is error
    assert any("status was not recorded" in note for note in error.__notes__)


# --- Context ----------------------------------------------------------------------------------


def test_scope_restores_the_outer_execution():
    with execution_scope("outer", LimitError) as outer:
        assert current_execution() is outer
        with execution_scope("inner", LimitError) as inner:
            assert inner is not outer
            assert current_execution() is inner
        assert current_execution() is outer
        with pytest.raises(LimitError), execution_scope("inner", LimitError):
            raise LimitError
        assert current_execution() is outer
    assert current_execution() is not outer


def test_factory_supplies_the_execution():
    made = {}

    def factory(subject):
        return made.setdefault(subject, Execution())

    with execution_factory(factory):
        for subject in ("vacuum", "relaxed"):
            with execution_scope(subject, LimitError) as execution:
                assert list(made)[-1] == subject
                assert execution is made[subject] is current_execution()
                run(execution)
    assert [execution.status for execution in made.values()] == ["converged", "converged"]


def test_factory_ends_with_its_block():
    first, second = Execution(), Execution()

    def supplied():
        with execution_scope(None, LimitError) as execution:
            return execution

    with execution_factory(lambda subject: first):
        with pytest.raises(LimitError), execution_factory(lambda subject: second):
            assert supplied() is second
            raise LimitError
        assert supplied() is first
    assert supplied() not in (first, second)


def test_prepare_uses_the_execution_of_the_factory():
    calls = []

    class Recording(Execution):
        def prepare(self, *arguments):
            calls.append(arguments)
            return "stored"

    def compute():
        raise AssertionError("the execution holds the value")

    with execution_factory(lambda subject: calls.append(subject) or Recording()):
        assert prepare("vacuum", "frame", compute, "molecule") == "stored"
        assert prepare("relaxed", "frame", compute) == "stored"
    assert calls == [
        "vacuum",
        ("frame", compute, "molecule"),
        "relaxed",
        ("frame", compute, None),
    ]


def test_prepare_without_a_factory_computes():
    value = object()
    with execution_scope(None, LimitError) as execution:
        run(execution)
        execution.close = None  # not called: the scope does not own the execution
        execution.prepare = None
        assert prepare("vacuum", "frame", lambda: value, "molecule") is value


def test_prepare_returns_the_computed_object():
    execution, calls = Execution(), []

    def compute():
        calls.append("compute")
        return Output(1)

    value = execution.prepare("frame", compute, "molecule")
    assert type(value) is Output and value.value == 1
    assert calls == ["compute"]
    assert execution.stages == () and execution.replayed == 0


def test_current_execution_without_a_scope():
    def factory(subject):
        raise AssertionError("no scope asked for an execution")

    with execution_factory(factory):
        first, second = current_execution(), current_execution()
    assert type(first) is type(second) is Execution
    assert first is not second


# --- Files ------------------------------------------------------------------------------------

HEAD, HEAD_VERSION, STEP_VERSION = "execution.tcsir", "tcsir.execution.v1", "tcsir.step.v1"


def run_on_disk(root, stop_after=None, error=None, program=worker.program, **changes):
    """Open, run and close. The program raises instead of the step after ``stop_after`` steps."""
    execution, calls, caught = worker.open_execution(root, **changes), [], None

    def calculate(state):
        if len(calls) == stop_after:
            raise error or KeyboardInterrupt
        calls.append(state)
        return worker.calculate(state)

    try:
        with execution_factory(lambda subject: execution), execution_scope(None, LimitError):
            program(execution, calculate)
    except BaseException as raised:
        caught = raised
    execution.close()
    return SimpleNamespace(execution=execution, calculated=len(calls), error=caught)


def ending(error):
    def program(execution, calculate):
        worker.program(execution, calculate)
        if error is not None:
            raise error

    return program


def read_head(root):
    return read_sealed(root / HEAD, HEAD_VERSION)[0]


def recorded(root):
    head = read_head(root)
    return head["status"], head["detail"], [tuple(stage.values()) for stage in head["stages"]]


def digests(root):
    """Digest of each file. The lock file has no content."""
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.iterdir()
        if path.name != "lock"
    }


def reseal(path, change, version=STEP_VERSION):
    meta, arrays = read_sealed(path, version)
    change(meta, arrays)
    write_sealed(path, version, meta, arrays)


def step_file(number):
    return f"{number:06d}.step"


def flat(execution):
    return [step for stage in execution.stages for step in stage.steps]


@pytest.fixture(scope="module")
def reference():
    execution = Execution()
    worker.program(execution)
    return worker.describe(execution.stages)


def test_files_of_an_execution(tmp_path):
    execution = run_on_disk(tmp_path).execution
    steps = [step_file(number) for number in range(worker.STEPS)]
    assert sorted(digests(tmp_path)) == [*steps, HEAD, "frame.prepared", "shift.prepared"]
    head = read_head(tmp_path)
    (session,) = head.pop("sessions")
    problem, request = worker.ARGUMENTS["problem"], worker.ARGUMENTS["request"]
    assert head.pop("request_id") not in ("", recipe_id("request", request))
    assert head == {
        "execution_id": execution.id,
        "problem_id": recipe_id("problem", problem),
        "problem": canonical(problem),
        "request": canonical(request),
        "codec": "worker.output.v1",
        "prepared": {"frame": "worker.frame.v1", "shift": "worker.frame.v1"},
        "stages": [
            {"label": "sampled", "steps": 4, "status": "max_steps"},
            {"label": "fixed", "steps": 3, "status": "converged"},
            {"label": "sampled", "steps": 2, "status": "converged"},
        ],
        "status": "converged",
        "detail": None,
    }
    assert set(session) == {"software", "started", "threads"}
    assert session["software"] == worker.ARGUMENTS["software"]
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    assert session["threads"] == {name: os.environ.get(name) for name in names}
    places = [(i, s.label, k) for i, s in enumerate(execution.stages) for k in range(len(s.steps))]
    for number, (step, place) in enumerate(zip(flat(execution), places, strict=True)):
        meta, arrays = read_sealed(tmp_path / step_file(number), STEP_VERSION)
        assert step.wall_s > 0
        assert meta == {
            "execution_id": execution.id,
            "sequence": number,
            "stage": place[0],
            "label": place[1],
            "step": place[2],
            "wall_s": step.wall_s,
            "session": 0,
            "output": {"energy": step.output.energy, "note": step.output.note},
        }
        expected = {f"state.{name}": value for name, value in step.state.items()}
        expected |= {"output.x": step.output.x}
        assert arrays.keys() == expected.keys()
        for name, value in expected.items():
            assert arrays[name].dtype == value.dtype and arrays[name].shape == value.shape
            assert arrays[name].tobytes() == value.tobytes()
    meta, arrays = read_sealed(tmp_path / "shift.prepared", STEP_VERSION)
    assert meta == {"execution_id": execution.id, "name": "shift", "output": None}
    assert arrays["x"].tolist() == [0.3, 0.7, 0.11]


def test_each_step_is_on_disk_before_the_next_function(tmp_path):
    seen, expected = [], []

    def counting(name, function):
        def wrapped(*arguments):
            seen.append((name, len(list(tmp_path.glob("*.step")))))
            return function(*arguments)

        return wrapped

    execution = worker.open_execution(tmp_path, prepared=None)
    state = {"x": np.ones(2), "seeds": np.array([1])}
    for done in (0, 3):
        functions = [counting("step", worker.calculate), counting("advance", worker.advance)]
        stop = counting("stop", lambda steps: len(steps) == 3)
        execution.iterate("stage", state, *functions, stop, 5)
        for number in range(done, done + 3):
            expected += [("advance", number)] if number > done else []
            expected += [("step", number), ("stop", number + 1)]
    execution.close()
    assert seen == expected


def test_disk_execution_passes_the_same_objects(tmp_path):
    made, read = [], []

    def step(state):
        made.append(worker.calculate(state))
        return made[-1]

    def advance(state, output):
        read.append(output)
        return worker.advance(state, output)

    execution = worker.open_execution(tmp_path, prepared=None)
    state = {"x": np.ones(2), "seeds": np.array([1])}
    steps, _ = execution.iterate("stage", state, step, advance, lambda steps: False, 3)
    execution.close()
    assert [id(step.output) for step in steps] == [id(output) for output in made]
    assert [id(output) for output in read] == [id(output) for output in made[:2]]


@pytest.mark.parametrize("cut", range(worker.STEPS + 1))
def test_resume_calculates_only_the_missing_steps(tmp_path, reference, cut):
    first = run_on_disk(tmp_path, stop_after=cut)
    assert first.calculated == cut
    assert type(first.error) is (KeyboardInterrupt if cut < worker.STEPS else type(None))
    second = run_on_disk(tmp_path)
    assert second.error is None
    assert (second.execution.replayed, second.calculated) == (cut, worker.STEPS - cut)
    assert second.execution.id == first.execution.id
    assert (second.execution.status, second.execution.detail) == ("converged", None)
    assert worker.describe(second.execution.stages) == reference
    steps = flat(second.execution)
    assert [step.session for step in steps] == [0] * cut + [1] * (worker.STEPS - cut)
    assert [step.wall_s for step in steps[:cut]] == [step.wall_s for step in flat(first.execution)]
    assert all(step.wall_s > 0 for step in steps)


def test_resume_over_three_sessions(tmp_path, reference):
    for stop_after in (2, 3, None):
        run_on_disk(tmp_path, stop_after)
    last = run_on_disk(tmp_path)
    assert last.calculated == 0
    assert [step.session for step in flat(last.execution)] == [0] * 2 + [1] * 3 + [2] * 4
    assert worker.describe(last.execution.stages) == reference
    assert len(read_head(tmp_path)["sessions"]) == 4


@contextmanager
def killed(root, cut, *options):
    """Run the program in a new process, and end it with SIGKILL before the step after ``cut``."""
    command = [sys.executable, worker.__file__, "run", str(root), str(cut), *options]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as one:
        assert one.stdout.readline() == "ready\n"
        check_locked(root)
        one.kill()
        assert one.wait() == -signal.SIGKILL
        yield one


def resume(root):
    """Run the complete program in a new process."""
    command = [sys.executable, worker.__file__, "run", str(root), str(worker.STEPS)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.parametrize("cut", range(worker.STEPS))
def test_resume_after_sigkill(tmp_path, reference, cut):
    with killed(tmp_path, cut):
        committed, head = len(list(tmp_path.glob("*.step"))), read_head(tmp_path)
    done = resume(tmp_path)
    assert (done["calculated"], done["replayed"]) == (worker.STEPS - cut, cut)
    assert committed == cut
    assert done["stages"] == json.loads(json.dumps(reference))
    after = read_head(tmp_path)
    assert done["id"] == after["execution_id"] == head["execution_id"]
    assert (head["status"], after["status"]) == (None, "converged")
    assert len(after["sessions"]) == 2


def report_of_kills(*arguments):
    """Kill a program at each of its writes. ``kill_worker`` forks, so it needs a new process."""
    command = [sys.executable, str(Path(__file__).with_name("kill_worker.py")), *arguments]
    done = subprocess.run(command, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.parametrize("start", ["new", "values", "0", "2", "4"])
def test_kill_at_each_write(tmp_path, reference, start):
    """A kill leaves the old file or the complete new one, and a reader and a resume accept both.

    ``start`` is an empty directory, or one with the status ``failed``: before the shared values,
    or after this number of steps. New files must not appear below the old status.
    """
    first = int(start) if start.isdigit() else 0
    report = report_of_kills("program", str(tmp_path), start)
    names, expected = report["names"], []
    for number in range(len(names)):
        for moment in ("before", "after"):
            done = names[: number + (moment == "after")]
            saved = first + sum(name.endswith(".step") for name in done)
            status = None if done else "failed"
            found = [saved, "converged" if len(done) == len(names) else status]
            case = {"write": number, "moment": moment, "killed": True}
            case |= {"temporary": int(moment == "before"), "saved": saved}
            case |= {"read": found if done or start != "new" else "FileNotFoundError"}
            case |= {"resume": [worker.STEPS - saved, json.loads(json.dumps(reference))]}
            expected.append(case | {"end": [worker.STEPS, "converged"]})
    assert report["cases"] == expected
    steps = [step_file(number) for number in range(worker.STEPS)]
    values = ["frame.prepared", "shift.prepared"] if first == 0 and start != "0" else []
    order = [HEAD, *values, *steps[first:4], *([HEAD] if first < 4 else [])]
    assert names == [*order, *steps[4:7], HEAD, *steps[7:], HEAD, HEAD]


def test_lock_of_a_killed_process(tmp_path):
    with killed(tmp_path, 5, "fork") as one:
        assert probe(tmp_path) == "open"
        done = resume(tmp_path)
        assert (done["calculated"], done["replayed"]) == (4, 5)
        one.stdin.write("alive\n")
        one.stdin.flush()
        assert one.stdout.readline() == "alive\n"  # the child lived during the resume


@pytest.mark.parametrize("deleted", [1, 2, 3])
def test_resume_recalculates_a_deleted_last_step(tmp_path, reference, deleted):
    run_on_disk(tmp_path)
    for number in range(worker.STEPS - deleted, worker.STEPS):
        (tmp_path / step_file(number)).unlink()
    with pytest.raises(TcsirError) as caught:
        read(tmp_path)
    assert caught.value.reason == "missing_step"
    again = run_on_disk(tmp_path)
    assert (again.calculated, again.error) == (deleted, None)
    assert worker.describe(again.execution.stages) == reference
    assert recorded(tmp_path)[0] == "converged"
    assert worker.describe(read(tmp_path).stages) == reference


def test_replayed_state_keeps_the_memory_layout(tmp_path):
    """The layout selects the BLAS path, so it can change the last bits of the next result."""
    x = np.arange(24.0).reshape(2, 3, 4).transpose(1, 0, 2)
    found = []
    for _ in range(2):
        execution = worker.open_execution(tmp_path, prepared=None)
        state = {"x": x, "seeds": np.array([1])}
        steps, _ = execution.iterate("s", state, worker.calculate, worker.advance, len, 1)
        execution.close()
        kept = steps[0].state["x"]
        found.append((execution.replayed, kept.strides, kept.flags.writeable))
    assert found == [(0, (32, 96, 8), False), (1, (32, 96, 8), False)]


def test_resume_compares_the_only_saved_step(tmp_path):
    """The first state can depend on the threads, and a program can have one step."""
    calculated = []

    def step(state):
        calculated.append(state)
        return worker.calculate(state)

    def attempt(value):
        execution = worker.open_execution(tmp_path, prepared=None)
        state = {"x": np.array([value]), "seeds": np.array([1])}
        try:
            execution.iterate("s", state, step, worker.advance, len, 1)
        finally:
            execution.close()
        return execution.replayed

    assert attempt(1.0) == 0
    before = digests(tmp_path)
    with pytest.raises(TcsirError) as caught:
        attempt(3.0)
    assert caught.value.reason == "state_mismatch"
    assert digests(tmp_path) == before
    assert attempt(1.0) == 1
    assert len(calculated) == 1


# --- A stage inside a stage -------------------------------------------------------------------


def new_execution(place, root):
    return Execution() if place == "memory" else worker.open_execution(root, prepared=None)


def staged(execution, source=None, act=None, label="outer"):
    """Run a stage of 3 steps. The second call of the function ``source`` first calls ``act``."""
    calls = []

    def wrap(name, function):
        def wrapped(*arguments):
            calls.append(name)
            if name == source and calls.count(name) == 2:
                act(execution)
            return function(*arguments)

        return wrapped

    state = {"x": np.ones(2), "seeds": np.array([1])}
    functions = wrap("step", worker.calculate), wrap("advance", worker.advance)
    execution.iterate(label, state, *functions, wrap("stop", lambda steps: len(steps) == 3), 9)


def nested(execution):
    staged(execution, label="inner")


def end_with(error):
    def act(execution):
        raise error

    return act


@pytest.mark.parametrize("source", ["step", "advance", "stop"])
@pytest.mark.parametrize("place", ["memory", "disk"])
def test_nested_stage_is_rejected(tmp_path, place, source):
    """The saved steps of two stages would mix, and no process could continue from them."""

    def attempt(root, act):
        execution = new_execution(place, root)
        with execution_factory(lambda subject: execution), pytest.raises(RuntimeError) as caught:
            with execution_scope(None, LimitError):
                staged(execution, source, act)
        execution.close()
        files = None
        if place == "disk":
            files = recorded(root)[0], recorded(root)[2], sorted(digests(root))
        found = summary(execution.stages), execution.status, files
        return found, execution.detail, str(caught.value)

    found, detail, text = attempt(tmp_path / "nested", nested)
    assert text == "A function of a running stage cannot start another stage."
    assert detail == f"RuntimeError: {text}"
    kept = 1 if source == "step" else 2
    assert found[:2] == ([("outer", kept, "failed")], "failed")
    assert found == attempt(tmp_path / "other", end_with(RuntimeError("other")))[0]
    if place == "disk":
        again = new_execution(place, tmp_path / "nested")
        staged(again)
        again.finish("converged")
        again.close()
        assert again.replayed == kept
        assert summary(read(tmp_path / "nested").stages) == [("outer", 3, "converged")]


@pytest.mark.parametrize("source", ["step", "advance", "stop"])
@pytest.mark.parametrize("place", ["memory", "disk"])
def test_caught_rejection_changes_nothing(tmp_path, place, source):
    def refused_twice(execution):
        for _ in range(2):
            with pytest.raises(RuntimeError, match="running stage"):
                nested(execution)

    for replayed in (0, 3):
        execution = new_execution(place, tmp_path)
        staged(execution, source, refused_twice)
        execution.finish("converged")
        execution.close()
        assert summary(execution.stages) == [("outer", 3, "converged")]
        if place == "disk":
            assert execution.replayed == replayed
            assert summary(read(tmp_path).stages) == [("outer", 3, "converged")]


@pytest.mark.parametrize("status", STATUSES)
@pytest.mark.parametrize("source", ["step", "advance", "stop"])
@pytest.mark.parametrize("place", ["memory", "disk"])
def test_finish_inside_a_stage_is_rejected(tmp_path, place, source, status):
    """A resume could not repeat a program that ended before its last saved step."""
    execution = new_execution(place, tmp_path)
    with execution_factory(lambda subject: execution), pytest.raises(RuntimeError) as caught:
        with execution_scope(None, LimitError):
            staged(execution, source, lambda execution: execution.finish(status, "early"))
    execution.close()
    text = "A function of a running stage cannot end the execution."
    kept = 1 if source == "step" else 2
    assert str(caught.value) == text
    # The scope still records the end, because the stage is over then.
    assert (execution.status, execution.detail) == ("failed", f"RuntimeError: {text}")
    assert summary(execution.stages) == [("outer", kept, "failed")]
    if place == "disk":
        assert recorded(tmp_path)[0] == "failed"
        again = new_execution(place, tmp_path)
        staged(again)
        again.finish("converged")
        again.close()
        assert again.replayed == kept
        assert summary(read(tmp_path).stages) == [("outer", 3, "converged")]


@pytest.mark.parametrize("source", ["step", "advance", "stop"])
@pytest.mark.parametrize("place", ["memory", "disk"])
def test_caught_finish_changes_nothing(tmp_path, place, source):
    """The new run and the resume of a complete run give the same answer."""

    def refused(execution):
        for status in STATUSES:
            with pytest.raises(RuntimeError, match="running stage"):
                execution.finish(status)

    for replayed in (0, 3):
        execution = new_execution(place, tmp_path)
        staged(execution, source, refused)  # ``step`` does not run for a saved step
        assert (execution.status, execution.detail) == (None, None)
        execution.finish("converged")
        execution.close()
        assert summary(execution.stages) == [("outer", 3, "converged")]
        if place == "disk":
            assert execution.replayed == replayed
            assert read(tmp_path).status == "converged"


@pytest.mark.parametrize("place", ["memory", "disk"])
def test_scope_inside_a_stage_cannot_end_the_execution(tmp_path, place):
    """The end of the inner scope would record ``converged`` for the outer program."""

    def inner(execution):
        with execution_scope(None, LimitError):
            pass

    execution = new_execution(place, tmp_path)
    with execution_factory(lambda subject: execution):
        with pytest.raises(RuntimeError, match="running stage cannot end"):
            with execution_scope(None, LimitError):
                staged(execution, "advance", inner)
    execution.close()
    assert execution.status == "failed"
    assert summary(execution.stages) == [("outer", 2, "failed")]


# Its first line is the answer to a call that another thread makes during a stage. Its second line
# is the end of the execution.
OTHER_THREAD = r"""
import json, sys, threading
folder, root, source, call = sys.argv[1:]
sys.path.insert(0, folder)
import execution_worker as worker
import numpy as np
from q2m3.tcsir import Execution

execution = worker.open_execution(root, prepared=None) if root else Execution()
main, calls = threading.get_ident(), []

def attempt():
    try:
        execution.finish("converged") if call == "finish" else stage("inner")
        answer = ["accepted"]
    except Exception as error:
        answer = [type(error).__name__, str(error)]
    print(json.dumps([*answer, threading.get_ident() != main]), flush=True)

def wrap(name, function):
    def wrapped(*arguments):
        calls.append(name)
        if name == source and calls.count(name) == 2:
            thread = threading.Thread(target=attempt)
            thread.start()
            thread.join()
        return function(*arguments)
    return wrapped

def stage(label):
    state = {"x": np.ones(2), "seeds": np.array([1])}
    step, stop = wrap("step", worker.calculate), wrap("stop", lambda steps: len(steps) == 3)
    execution.iterate(label, state, step, worker.advance, stop, 9)

stage("outer")
execution.finish("converged")
execution.close()
stages = [[s.label, len(s.steps), s.status] for s in execution.stages]
print(json.dumps([execution.status, stages]))
"""


@pytest.mark.parametrize(
    "call, text", [("finish", "end the execution"), ("iterate", "start another stage")]
)
@pytest.mark.parametrize("source", ["step", "stop"])
@pytest.mark.parametrize("place", ["memory", "disk"])
def test_call_from_another_thread_is_rejected(tmp_path, place, source, call, text):
    """A function can wait for a thread that uses the same execution."""
    root = tmp_path / "run"
    options = [
        str(Path(worker.__file__).parent),
        str(root) if place == "disk" else "",
        source,
        call,
    ]
    done = subprocess.run(
        [sys.executable, "-c", OTHER_THREAD, *options], capture_output=True, text=True, timeout=120
    )
    lines = [json.loads(line) for line in done.stdout.splitlines()]
    message = f"A function of a running stage cannot {text}."
    assert lines[:1] == [["RuntimeError", message, True]], done.stderr
    assert done.returncode == 0, done.stderr
    assert lines[1:] == [["converged", [["outer", 3, "converged"]]]]
    if place == "disk":
        assert recorded(root) == ("converged", None, [("outer", 3, "converged")])


STAGE_ENDS = {  # end of the first stage: its error, and the stages in the record
    "normal": (None, [("outer", 3, "converged")]),
    "error": (ArithmeticError(), [("outer", 1, "failed")]),
    "interrupt": (KeyboardInterrupt(), [("outer", 1, None)]),
    "argument": (ValueError(), []),
}


@pytest.mark.parametrize("end", STAGE_ENDS)
@pytest.mark.parametrize("place", ["memory", "disk"])
def test_stage_after_another_end(tmp_path, place, end):
    error, expected = STAGE_ENDS[end]
    execution = new_execution(place, tmp_path)
    if error is None:
        staged(execution)
    else:
        with pytest.raises(type(error)):
            if end == "argument":
                execution.iterate("outer", start(), double, follow, len, 0)
            staged(execution, "step", end_with(error))
    staged(execution, label="next")
    execution.close()
    assert summary(execution.stages) == [*expected, ("next", 3, "converged")]


@pytest.mark.parametrize("place", ["memory", "disk"])
def test_step_can_use_another_execution(tmp_path, place):
    """A step can run a complete program of its own."""
    inner = []

    def act(outer):
        inner.append(new_execution(place, tmp_path / "inner"))
        nested(inner[0])
        inner[0].close()
        with execution_scope("own", LimitError) as own:
            nested(current_execution())
        inner.append(own)

    outer = new_execution(place, tmp_path / "outer")
    staged(outer, "step", act)
    outer.close()
    assert summary(outer.stages) == [("outer", 3, "converged")]
    assert [summary(item.stages) for item in inner] == [[("inner", 3, "converged")]] * 2


def test_step_can_read_a_shared_value(tmp_path):
    execution, seen = worker.open_execution(tmp_path, prepared={"frame": worker.FrameCodec()}), []

    def act(execution):
        seen.append(execution.prepare("frame", None, "water").x.tolist())

    execution.prepare("frame", lambda: worker.Frame(np.array([0.5, 2.0]), "water"), "water")
    staged(execution, "step", act)
    execution.close()
    assert seen == [[0.5, 2.0]]
    assert summary(execution.stages) == [("outer", 3, "converged")]


def with_version(codec, version):
    return type("Next", (codec,), {"version": version})()


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"problem": {"molecule": "water", "charge": 1}}, "request_mismatch"),
        ({"request": {"solver": "cosine", "seed": 8}}, "request_mismatch"),
        ({"software": {"numpy": "1", "worker": "3"}}, "software_mismatch"),
        ({"software": {"numpy": "1"}}, "software_mismatch"),
        ({"software": {"numpy": "1", "worker": "2", "scipy": "1"}}, "software_mismatch"),
        ({"codec": with_version(worker.OutputCodec, "worker.output.v2")}, "unknown_version"),
        (
            {
                "prepared": {
                    "frame": worker.FrameCodec(),
                    "shift": with_version(worker.FrameCodec, "worker.frame.v2"),
                }
            },
            "unknown_version",
        ),
        ({"prepared": {"frame": worker.FrameCodec()}}, "unknown_version"),
        ({"prepared": None}, "unknown_version"),
    ],
    ids=["problem", "request", "software", "less software", "more software", "codec"]
    + ["prepared codec", "less prepared", "no prepared"],
)
def test_open_rejects_other_inputs(tmp_path, changes, reason):
    run_on_disk(tmp_path, stop_after=5)
    before = digests(tmp_path)
    with pytest.raises(TcsirError) as caught:
        worker.open_execution(tmp_path, **changes)
    assert caught.value.reason == reason
    assert digests(tmp_path) == before


def delete(*names):
    def damage(root, other):
        for name in names:
            (root / name).unlink()

    return damage


def take(name):
    def damage(root, other):
        (root / name).write_bytes((other / name).read_bytes())

    return damage


def swap(one, two):
    def damage(root, other):
        first, second = (root / one).read_bytes(), (root / two).read_bytes()
        (root / one).write_bytes(second)
        (root / two).write_bytes(first)

    return damage


def next_version(name, version):
    def damage(root, other):
        write_sealed(root / name, version.replace("v1", "v2"), *read_sealed(root / name, version))

    return damage


def cut(name, end):
    def damage(root, other):
        (root / name).write_bytes((root / name).read_bytes()[:end])

    return damage


def edit(number, change):
    return lambda root, other: reseal(root / step_file(number), change)


DAMAGES = {
    "first step": (delete(step_file(0)), "missing_step"),
    "last step of a stage": (delete(step_file(3)), "missing_step"),
    "first step of a stage": (delete(step_file(4)), "missing_step"),
    "middle step": (delete(step_file(5)), "missing_step"),
    "two steps": (delete(step_file(3), step_file(8)), "missing_step"),
    "swapped steps": (swap(step_file(4), step_file(5)), "state_mismatch"),
    "foreign step": (take(step_file(8)), "state_mismatch"),
    "foreign value": (take("shift.prepared"), "state_mismatch"),
    "swapped values": (swap("frame.prepared", "shift.prepared"), "state_mismatch"),
    "no frame": (delete("frame.prepared"), "missing_field"),
    "no shift": (delete("shift.prepared"), "missing_field"),
    "no record": (delete(HEAD), "missing_field"),
    "only values": (delete(HEAD, *map(step_file, range(worker.STEPS))), "missing_field"),
    "only steps": (delete(HEAD, "frame.prepared", "shift.prepared"), "missing_field"),
    "step version": (next_version(step_file(8), STEP_VERSION), "unknown_version"),
    "value version": (next_version("shift.prepared", STEP_VERSION), "unknown_version"),
    "record version": (next_version(HEAD, HEAD_VERSION), "unknown_version"),
    "no energy": (edit(3, lambda meta, arrays: meta["output"].pop("energy")), "missing_field"),
    "no note": (edit(0, lambda meta, arrays: meta["output"].pop("note")), "missing_field"),
    "no output array": (edit(8, lambda meta, arrays: arrays.pop("output.x")), "missing_field"),
    "empty step": (cut(step_file(8), 0), "corrupt"),
    "truncated step": (cut(step_file(8), -100), "corrupt"),
    "empty value": (cut("frame.prepared", 0), "corrupt"),
    "truncated record": (cut(HEAD, -1), "corrupt"),
}


def read(root):
    return read_execution(root, worker.OutputCodec())


def check_damage(root, other, damage, reason, reader):
    run_on_disk(root)
    run_on_disk(other)
    damage(root, other)
    before = digests(root)
    with pytest.raises(TcsirError) as caught:
        reader(root)
    assert caught.value.reason == reason
    assert digests(root) == before


@pytest.mark.parametrize("damage, reason", DAMAGES.values(), ids=DAMAGES)
def test_open_rejects_damaged_directories(tmp_path, damage, reason):
    check_damage(tmp_path / "root", tmp_path / "other", damage, reason, worker.open_execution)


@pytest.mark.parametrize("damage, reason", DAMAGES.values(), ids=DAMAGES)
def test_read_execution_rejects_damaged_directories(tmp_path, damage, reason):
    check_damage(tmp_path / "root", tmp_path / "other", damage, reason, read)


def swap_contents(root, other):
    """Swap two steps of one stage. Each file keeps its own number."""
    first, second = (read_sealed(root / step_file(n), STEP_VERSION) for n in (4, 5))
    for number, own, new in ((4, first, second), (5, second, first)):
        place = {name: own[0][name] for name in ("sequence", "stage", "label", "step")}
        write_sealed(root / step_file(number), STEP_VERSION, new[0] | place, new[1])


def next_bit(meta, arrays):
    arrays["output.x"] = np.nextafter(arrays["output.x"], 9)


@pytest.mark.parametrize(
    "damage, replayed",
    [
        (swap_contents, 4),
        (edit(3, lambda meta, arrays: arrays.pop("state.x")), 3),
        (edit(5, lambda meta, arrays: arrays.pop("state.seeds")), 5),
        (edit(4, next_bit), 5),
        (edit(3, next_bit), 4),
    ],
    ids=["swapped contents", "no state", "no seeds", "output", "last output of a stage"],
)
def test_replay_rejects_damaged_steps(tmp_path, damage, replayed):
    """The digests of these files are valid, so only the replay finds the damage."""
    run_on_disk(tmp_path)
    damage(tmp_path, None)
    before = digests(tmp_path)
    again = run_on_disk(tmp_path)
    assert type(again.error) is TcsirError and again.error.reason == "state_mismatch"
    assert (again.calculated, again.execution.replayed) == (0, replayed)
    assert digests(tmp_path) == before


@pytest.mark.parametrize("name", [step_file(0), step_file(8), HEAD, "shift.prepared"])
def test_damaged_bytes_are_rejected(tmp_path, name):
    run_on_disk(tmp_path)
    content, reasons = (tmp_path / name).read_bytes(), []
    places = {*range(90), *range(90, len(content), len(content) // 30), len(content) - 1}
    for place in sorted(places):
        damaged = bytearray(content)
        damaged[place] ^= 1 << place % 8
        (tmp_path / name).write_bytes(damaged)
        before = digests(tmp_path)
        for reader in (worker.open_execution, read):
            with pytest.raises(TcsirError) as caught:
                reader(tmp_path)
            reasons.append(caught.value.reason)
        assert digests(tmp_path) == before
    assert len(reasons) > 230 and set(reasons) == {"corrupt"}


@pytest.mark.parametrize(
    "prepare_root, calculated",
    [
        (lambda root: run_on_disk(root), 0),
        (lambda root: run_on_disk(root) and (root / f".{step_file(9)}.1.tmp").write_bytes(b"x"), 0),
        (lambda root: root.mkdir(), worker.STEPS),
        (lambda root: None, worker.STEPS),
    ],
    ids=["complete", "temporary file", "empty directory", "new directory"],
)
def test_accepted_directories(tmp_path, reference, prepare_root, calculated):
    root = tmp_path / "a" / "b" if calculated else tmp_path / "run"
    root.parent.mkdir(exist_ok=True)
    prepare_root(root)
    done = run_on_disk(root)
    assert (done.error, done.calculated) == (None, calculated)
    assert done.execution.replayed == worker.STEPS - calculated
    assert worker.describe(done.execution.stages) == reference


def without(name, number, key):
    return lambda head: head[name][number].pop(key)


@pytest.mark.parametrize("reader", [worker.open_execution, read], ids=["open", "read"])
@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda head: head["sessions"].clear(), "corrupt"),
        (lambda head: head.update(sessions=None), "corrupt"),
        (lambda head: head.update(stages=[1]), "corrupt"),
        (lambda head: head.update(prepared=None), "corrupt"),
        *((without("sessions", 0, key), "missing_field") for key in ("software", "threads")),
        *((without("sessions", 1, key), "missing_field") for key in ("software", "threads")),
        *((without("stages", 0, key), "missing_field") for key in ("label", "steps", "status")),
        *((without("stages", 2, key), "missing_field") for key in ("label", "steps", "status")),
    ],
)
def test_incomplete_records_are_rejected(tmp_path, change, reason, reader):
    run_on_disk(tmp_path, stop_after=5)
    run_on_disk(tmp_path)
    head = read_head(tmp_path)
    assert (len(head["sessions"]), len(head["stages"])) == (2, 3)
    change(head)
    write_sealed(tmp_path / HEAD, HEAD_VERSION, head, {})
    before = digests(tmp_path)
    with pytest.raises(TcsirError) as caught:
        reader(tmp_path)
    assert caught.value.reason == reason
    assert digests(tmp_path) == before


HEAD_KEYS = ["execution_id", "problem_id", "request_id", "problem", "request", "codec", "prepared"]
HEAD_KEYS += ["sessions", "stages", "status", "detail"]
STEP_KEYS = ["execution_id", "sequence", "stage", "label", "step", "wall_s", "session", "output"]


@pytest.mark.parametrize("key", HEAD_KEYS)
def test_open_rejects_a_record_without_a_key(tmp_path, key):
    run_on_disk(tmp_path)
    assert list(read_head(tmp_path)) and set(read_head(tmp_path)) == set(HEAD_KEYS)
    reseal(tmp_path / HEAD, lambda meta, arrays: meta.pop(key), HEAD_VERSION)
    with pytest.raises(TcsirError, match=key) as caught:
        worker.open_execution(tmp_path)
    assert caught.value.reason == "missing_field"


@pytest.mark.parametrize("key", STEP_KEYS)
def test_open_rejects_a_step_without_a_key(tmp_path, key):
    run_on_disk(tmp_path)
    assert set(read_sealed(tmp_path / step_file(8), STEP_VERSION)[0]) == set(STEP_KEYS)
    reseal(tmp_path / step_file(8), lambda meta, arrays: meta.pop(key))
    with pytest.raises(TcsirError, match=key) as caught:
        worker.open_execution(tmp_path)
    assert caught.value.reason == "missing_field"


@pytest.mark.parametrize("place", ["step", "prepared"])
@pytest.mark.parametrize(
    "error, reason",
    [(KeyError, "missing_field"), (ZeroDivisionError, "corrupt"), (TcsirError, "unit")],
)
def test_codec_errors_have_reasons(tmp_path, place, error, reason):
    def decode(self, *arguments):
        raise error("unit", "text") if error is TcsirError else error("energy")

    run_on_disk(tmp_path)
    before = digests(tmp_path)
    if place == "step":
        changes = {"codec": type("Broken", (worker.OutputCodec,), {"decode": decode})()}
    else:
        broken = type("Broken", (worker.FrameCodec,), {"decode": decode})()
        changes = {"prepared": {"frame": worker.FrameCodec(), "shift": broken}}
    try:
        found = run_on_disk(tmp_path, **changes).error
    except TcsirError as caught:  # open() decodes the steps
        found = caught
    assert type(found) is TcsirError and found.reason == reason
    assert digests(tmp_path) == before


STATE_CHANGES = {
    "last bit": lambda s: s | {"x": np.nextafter(s["x"], 9)},
    "negative zero": lambda s: s | {"x": s["x"] * [-1, 1]},
    "dtype": lambda s: s | {"x": s["x"].astype(np.float32)},
    "shape": lambda s: s | {"x": s["x"][None]},
    "second array": lambda s: s | {"seeds": s["seeds"] + 1},
    "less": lambda s: {"x": s["x"]},
    "more": lambda s: s | {"y": s["x"]},
}


@pytest.mark.parametrize("place", [0, 5])
@pytest.mark.parametrize("change", STATE_CHANGES.values(), ids=STATE_CHANGES)
def test_replay_rejects_another_state(tmp_path, change, place):
    def program(change=None, step=worker.calculate):
        def state(number):
            state = {"x": np.array([0.0, number]), "seeds": np.arange(number + 1)}
            return change(state) if change and number == place else state

        def advance(old, output):
            return state(int(old["x"].flat[-1]) + 1)

        execution = worker.open_execution(tmp_path, prepared=None)
        try:
            execution.iterate("stage", state(0), step, advance, lambda s: False, 8)
        finally:
            execution.close()
            assert execution.replayed == (place if change else 0)

    def never(state):
        raise AssertionError("a saved step was calculated")

    program()
    before = digests(tmp_path)
    with pytest.raises(TcsirError, match="OMP_NUM_THREADS") as caught:
        program(change, never)
    assert caught.value.reason == "state_mismatch"
    assert digests(tmp_path) == before


@pytest.mark.parametrize(
    "plan, replayed",
    [
        ([("a", 2), ("c", 2)], 2),
        ([("a", 3)], 2),
        ([("a", 1), ("b", 2)], 1),
        ([("a", 2), ("a", 2)], 2),
        ([("a", 0), ("a", 2)], 0),
        ([("a", 2), ("b", 2), ("a", 1)], 3),
    ],
    ids=["label", "more steps", "fewer steps", "old label", "empty stage", "renumbered step"],
)
def test_replay_rejects_another_program(tmp_path, plan, replayed):
    """All steps have the same state, so only their places differ."""
    state = {"x": np.ones(2), "seeds": np.array([1])}

    def program(plan):
        execution = worker.open_execution(tmp_path, prepared=None)
        try:
            for label, count in plan:
                functions = (worker.calculate, lambda s, o: state, lambda s, n=count: len(s) == n)
                if count:
                    execution.iterate(label, state, *functions, 5)
                else:
                    with pytest.raises(TypeError):
                        execution.iterate(label, {"x": None}, *functions, 5)
        finally:
            execution.close()
            found.append(execution.replayed)

    found, saved = [], [("a", 2), ("b", 2), ("a", 1)]
    program(saved)
    if plan == saved:
        reseal(tmp_path / step_file(3), lambda meta, arrays: meta.update(step=2))
    before = digests(tmp_path)
    with pytest.raises(TcsirError) as caught:
        program(plan)
    assert caught.value.reason == "state_mismatch"
    assert found == [0, replayed]
    assert digests(tmp_path) == before


def first_stage(execution, calculate):
    def stop(execution, *arguments):
        if execution.stages:
            raise StopIteration
        return Execution.iterate(execution, *arguments)

    proxy = SimpleNamespace(prepare=execution.prepare, iterate=lambda *a: stop(execution, *a))
    with pytest.raises(StopIteration):
        worker.program(proxy, calculate)


@pytest.mark.parametrize("end", STATUSES)
def test_unused_saved_steps_are_rejected(tmp_path, end):
    run_on_disk(tmp_path)
    before = digests(tmp_path)
    execution = worker.open_execution(tmp_path)
    first_stage(execution, worker.calculate)
    assert execution.replayed == 4
    with pytest.raises(TcsirError, match="5") as caught:
        execution.finish(end)
    execution.close()
    assert caught.value.reason == "state_mismatch"
    assert execution.status is None
    assert digests(tmp_path) == before


def test_error_before_the_last_saved_step_is_not_recorded(tmp_path):
    def program(execution, calculate):
        first_stage(execution, calculate)
        raise error

    run_on_disk(tmp_path, stop_after=6)
    before, error = digests(tmp_path), ZeroDivisionError("lost")
    again = run_on_disk(tmp_path, program=program)
    assert again.error is error
    assert any("state_mismatch" in note for note in getattr(error, "__notes__", []))
    assert digests(tmp_path) == before
    assert run_on_disk(tmp_path).calculated == 3


ENDS = {
    "converged": lambda text: None,
    "max_steps": LimitError,
    "failed": ZeroDivisionError,
    None: KeyboardInterrupt,
}
RECORDED = {  # status on disk -> end of a complete replay -> status on disk
    None: {None: None, "failed": "failed", "max_steps": "max_steps", "converged": "converged"},
    "failed": {None: "failed", "failed": "failed", "max_steps": "max_steps"},
    "max_steps": {None: "max_steps", "failed": "max_steps", "max_steps": "max_steps"},
    "converged": {None: "converged", "failed": "converged", "max_steps": "converged"},
}


@pytest.mark.parametrize("second", ENDS)
@pytest.mark.parametrize("first", ENDS)
def test_status_after_a_complete_replay(tmp_path, first, second):
    run_on_disk(tmp_path, program=ending(ENDS[first]("one")))
    before = digests(tmp_path)
    assert recorded(tmp_path)[0] == first
    again = run_on_disk(tmp_path, program=ending(ENDS[second]("two")))
    assert (again.calculated, again.execution.replayed) == (0, worker.STEPS)
    assert again.execution.status == second
    expected = RECORDED[first].get(second, "converged")
    found = recorded(tmp_path)
    assert found[0] == expected
    if expected == first and second != "converged":
        assert digests(tmp_path) == before
    else:
        text = {"max_steps": "LimitError: two", "failed": "ZeroDivisionError: two"}
        assert found[1] == text.get(second)
        assert [stage[:2] for stage in found[2]] == [("sampled", 4), ("fixed", 3), ("sampled", 2)]
        assert len(read_head(tmp_path)["sessions"]) == 2


def test_running_execution_has_no_status_on_disk(tmp_path):
    run_on_disk(tmp_path / "new", stop_after=5)
    first = ("sampled", 4, "max_steps")
    assert recorded(tmp_path / "new") == (None, None, [first])
    root = tmp_path / "old"
    run_on_disk(root)
    for number in (7, 8):
        (root / step_file(number)).unlink()
    run_on_disk(root, stop_after=1)
    stages = [first, ("fixed", 3, "converged"), ("sampled", 0, None)]
    assert recorded(root) == (None, None, stages)
    assert len(read_head(root)["sessions"]) == 2


def test_error_after_a_resume_is_recorded(tmp_path, reference):
    run_on_disk(tmp_path, stop_after=3)
    failed = run_on_disk(tmp_path, stop_after=2, error=ZeroDivisionError("lost"))
    stages = [("sampled", 4, "max_steps"), ("fixed", 1, "failed")]
    assert recorded(tmp_path) == ("failed", "ZeroDivisionError: lost", stages)
    assert (failed.execution.status, failed.execution.detail) == recorded(tmp_path)[:2]
    done = run_on_disk(tmp_path)
    assert done.calculated == 4
    assert worker.describe(done.execution.stages) == reference
    assert recorded(tmp_path)[:2] == ("converged", None)


def test_disk_scope_without_a_step_is_an_error(tmp_path):
    lost = run_on_disk(tmp_path, program=lambda execution, calculate: worker.program(Execution()))
    assert type(lost.error) is RuntimeError and "step" in str(lost.error)
    status, detail, stages = recorded(tmp_path)
    assert (status, stages) == ("failed", []) and "step" in detail
    assert run_on_disk(tmp_path).calculated == worker.STEPS


def test_two_directories_have_different_identities(tmp_path):
    first, second = (run_on_disk(tmp_path / name).execution for name in ("one", "two"))
    heads = [read_head(tmp_path / name) for name in ("one", "two")]
    assert heads[0]["request_id"] == heads[1]["request_id"]
    assert first.id != second.id
    assert [head["execution_id"] for head in heads] == [first.id, second.id]


def test_prepare_on_disk(tmp_path):
    made = []

    def compute():
        made.append(worker.Frame(np.array([0.1, 0.7]), "computed"))
        return made[-1]

    codecs = {"frame": worker.FrameCodec()}
    execution = worker.open_execution(tmp_path, prepared=codecs)
    assert execution.prepare("frame", compute, "water") is made[0]
    assert "frame.prepared" in digests(tmp_path)
    again = execution.prepare("frame", compute, "ice")
    execution.close()
    before = digests(tmp_path)
    execution = worker.open_execution(tmp_path, prepared=codecs)
    resumed = execution.prepare("frame", compute, "steam")
    execution.close()
    assert len(made) == 1
    assert [again.molecule, resumed.molecule] == ["ice", "steam"]
    assert again.x.tolist() == resumed.x.tolist() == [0.1, 0.7]
    assert execution.stages == () and execution.replayed == 0
    assert digests(tmp_path) == before


def test_prepare_rejects_an_undeclared_name(tmp_path):
    calls = []
    execution = worker.open_execution(tmp_path)
    with pytest.raises(ValueError, match="orbitals"):
        execution.prepare("orbitals", lambda: calls.append(1))
    execution.close()
    assert calls == []


def test_iterate_needs_the_prepared_values(tmp_path):
    calls = []

    def step(state):
        calls.append(state)
        return worker.Output(0.0, None, state["x"])

    execution = worker.open_execution(tmp_path)
    execution.prepare("frame", lambda: worker.Frame(np.ones(2), None))
    with pytest.raises(RuntimeError, match="shift"):
        execution.iterate("stage", start(), step, follow, len, 1)
    execution.close()
    assert calls == [] and execution.stages == ()


def failing_writes(monkeypatch, condition):
    def write(path, version, meta, arrays, **options):
        if condition(path, meta):
            raise OSError(28, "No space left on device")
        write_sealed(path, version, meta, arrays, **options)

    monkeypatch.setattr(module, "write_sealed", write)


def test_failed_step_write_keeps_the_committed_steps(tmp_path, monkeypatch, reference):
    with monkeypatch.context() as patch:
        failing_writes(patch, lambda path, meta: path.name == step_file(5))
        first = run_on_disk(tmp_path)
    assert type(first.error) is OSError and first.calculated == 6
    assert recorded(tmp_path)[0] == "failed"
    assert recorded(tmp_path)[2] == [("sampled", 4, "max_steps"), ("fixed", 1, "failed")]
    assert summary(first.execution.stages) == recorded(tmp_path)[2]
    second = run_on_disk(tmp_path)
    assert second.calculated == 4
    assert worker.describe(second.execution.stages) == reference


@pytest.mark.parametrize("error", [None, ZeroDivisionError("lost")], ids=["normal", "error"])
def test_failed_status_write_is_noted(tmp_path, monkeypatch, error):
    with monkeypatch.context() as patch:
        failing_writes(patch, lambda path, meta: meta.get("status") is not None)
        run = run_on_disk(tmp_path, program=ending(error))
    assert run.error is error if error else type(run.error) is OSError
    assert any("No space left" in note for note in getattr(run.error, "__notes__", []))
    assert run.execution.status is None
    assert recorded(tmp_path)[0] is None
    assert run_on_disk(tmp_path).calculated == 0


def test_finish_after_a_failed_write_at_the_end_of_a_stage(tmp_path, monkeypatch):
    """The stage is over when the program receives the error, so the program can record its end."""

    def end_of_stage(path, meta):  # the record of an ended stage, before the end of the execution
        return path.name == HEAD and meta["status"] is None and meta["stages"][-1:] == [ended]

    ended, stages = {"label": "outer", "steps": 3, "status": "converged"}, [
        ("outer", 3, "converged")
    ]
    execution = new_execution("disk", tmp_path)
    with monkeypatch.context() as patch:
        failing_writes(patch, end_of_stage)
        with pytest.raises(OSError, match="No space left"):
            staged(execution)
        assert (execution.status, recorded(tmp_path)) == (None, (None, None, []))
        execution.finish("failed", "no space")
    execution.close()
    assert (execution.status, execution.detail) == ("failed", "no space")
    assert summary(execution.stages) == stages
    assert recorded(tmp_path) == ("failed", "no space", stages)
    again = new_execution("disk", tmp_path)
    staged(again)
    again.finish("converged")
    again.close()
    assert (again.replayed, recorded(tmp_path)) == (3, ("converged", None, stages))


def test_root_is_fixed_at_open(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    execution = worker.open_execution("run")
    (tmp_path / "other").mkdir()
    monkeypatch.chdir(tmp_path / "other")
    worker.program(execution)
    execution.finish("converged")
    execution.close()
    assert recorded(tmp_path / "run")[0] == "converged"
    assert digests(tmp_path / "other") == {}


# --- Lock -------------------------------------------------------------------------------------


@contextmanager
def held(root):
    """Open the directory in a new process. The value is ``open`` or the reason of a rejection."""
    command = [sys.executable, worker.__file__, "hold", str(root)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as one:
        yield one.stdout.readline().strip()


def probe(root):
    with held(root) as found:
        return found


def check_locked(root):
    with pytest.raises(TcsirError) as caught:
        worker.open_execution(root)
    assert caught.value.reason == "locked"


def test_second_open_is_rejected(tmp_path, monkeypatch):
    root = tmp_path / "run"
    run_on_disk(root, stop_after=5)
    execution = worker.open_execution(root)
    before = digests(root)
    (tmp_path / "link").symlink_to(root)
    monkeypatch.chdir(tmp_path)
    for name in (root, "run", "link"):
        check_locked(name)
    assert probe(root) == "locked"  # the rejected calls did not release the lock
    assert digests(root) == before
    worker.program(execution)
    execution.finish("converged")
    execution.close()
    assert recorded(root)[0] == "converged"


def test_directory_of_another_process_is_rejected(tmp_path):
    with held(tmp_path) as found:
        assert found == "open"
        before = digests(tmp_path)
        check_locked(tmp_path)
        assert digests(tmp_path) == before
    assert run_on_disk(tmp_path).error is None


def interrupted(self, *arguments):
    raise KeyboardInterrupt


@pytest.mark.parametrize(
    "changes, kind",
    [
        ({"software": {}}, TcsirError),
        (
            {"codec": type("Slow", (worker.OutputCodec,), {"decode": interrupted})()},
            KeyboardInterrupt,
        ),
    ],
    ids=["rejection", "interrupt"],
)
def test_failed_open_releases_the_lock(tmp_path, changes, kind):
    run_on_disk(tmp_path, stop_after=5)
    with pytest.raises(kind):
        worker.open_execution(tmp_path, **changes)
    assert probe(tmp_path) == "open"
    worker.open_execution(tmp_path).close()


def test_close_releases_only_its_own_lock(tmp_path):
    first = worker.open_execution(tmp_path)
    first.close()
    second = worker.open_execution(tmp_path)
    first.close()
    check_locked(tmp_path)
    assert probe(tmp_path) == "locked"
    second.close()
    assert probe(tmp_path) == "open"


def at_step(number):
    def program(execution, event):
        calls = []

        def calculate(state):
            calls.append(1)
            if len(calls) == number:
                event()
            return worker.calculate(state)

        worker.program(execution, calculate)

    return program


def at_value(execution, event):
    execution.prepare("frame", lambda: event() or worker.Frame(np.ones(2), None))


def at_stage_end(execution, event):
    worker.program(execution)
    state = {"x": np.ones(2), "seeds": np.array([1])}
    stop = lambda steps: event() or True  # noqa: E731
    execution.iterate("late", state, worker.calculate, worker.advance, stop, 1)


def at_end(execution, event):
    worker.program(execution)
    event()
    execution.finish("converged")


WRITES = {  # number of saved steps, and a program that calls ``event`` just before one write
    "first write of a resume": (2, at_step(1)),
    "later step": (2, at_step(3)),
    "value": (None, at_value),
    "stage end": (None, at_stage_end),
    "status": (None, at_end),
}


@pytest.mark.parametrize("replaced", [False, True], ids=["deleted", "replaced"])
@pytest.mark.parametrize("saved, program", WRITES.values(), ids=WRITES)
def test_write_needs_the_lock(tmp_path, saved, program, replaced):
    if saved:
        run_on_disk(tmp_path, stop_after=saved)
    before = []

    def lose():
        (tmp_path / "lock").unlink()
        if replaced:
            (tmp_path / "lock").touch()
        before.append(digests(tmp_path))

    execution = worker.open_execution(tmp_path)
    with pytest.raises(TcsirError) as caught:
        program(execution, lose)
    execution.close()
    assert caught.value.reason == "locked"
    assert execution.status is None
    assert [digests(tmp_path)] == before
    worker.open_execution(tmp_path).close()


@pytest.mark.parametrize("reopened", [False, True], ids=["closed", "opened again"])
@pytest.mark.parametrize("saved, program", WRITES.values(), ids=WRITES)
def test_write_after_close_is_rejected(tmp_path, saved, program, reopened):
    if saved:
        run_on_disk(tmp_path, stop_after=saved)
    before, others = [], []

    def close():
        execution.close()
        if reopened:
            others.append(worker.open_execution(tmp_path))
        before.append(digests(tmp_path))

    execution = worker.open_execution(tmp_path)
    with pytest.raises(RuntimeError, match="closed"):
        program(execution, close)
    assert [digests(tmp_path)] == before
    for other in others:
        check_locked(tmp_path)
        other.close()


def test_write_takes_a_released_lock_again(tmp_path, reference):
    """A copy of the directory closes the lock file, and this releases a POSIX lock."""
    seen = []

    def calculate(state):
        if not seen:
            (tmp_path / "lock").read_bytes()
        if len(seen) < 2:
            seen.append(probe(tmp_path))
        return worker.calculate(state)

    done = run_on_disk(tmp_path, program=lambda execution, _: worker.program(execution, calculate))
    assert done.error is None
    assert seen == ["open", "locked"]
    assert worker.describe(done.execution.stages) == reference


def test_write_after_another_process_took_the_lock(tmp_path, reference):
    before = []

    def calculate(state):
        (tmp_path / "lock").read_bytes()
        assert others.enter_context(held(tmp_path)) == "open"
        before.append(digests(tmp_path))
        return worker.calculate(state)

    with ExitStack() as others:
        program = lambda execution, _: worker.program(execution, calculate)  # noqa: E731
        lost = run_on_disk(tmp_path, program=program)
        assert type(lost.error) is TcsirError and lost.error.reason == "locked"
        assert lost.execution.status is None
        assert [digests(tmp_path)] == before
    done = run_on_disk(tmp_path)
    assert (done.error, done.calculated) == (None, worker.STEPS)
    assert worker.describe(done.execution.stages) == reference


def test_record_is_read_after_the_lock(tmp_path, monkeypatch, reference):
    """Another process runs the whole program just before this one gets the lock."""
    lockf = module.fcntl.lockf

    def late(*arguments):
        if not (tmp_path / HEAD).exists():
            command = [sys.executable, worker.__file__, "run", str(tmp_path), "9"]
            subprocess.run(command, check=True, capture_output=True, timeout=300)
        return lockf(*arguments)

    monkeypatch.setattr(module.fcntl, "lockf", late)
    done = run_on_disk(tmp_path)
    assert (done.error, done.calculated) == (None, 0)
    assert worker.describe(done.execution.stages) == reference


def test_two_threads_open_one_directory(tmp_path):
    done = subprocess.run(
        [sys.executable, worker.__file__, "race", str(tmp_path), "100"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [["locked", "open"]] * 100


# --- Reading ----------------------------------------------------------------------------------


@pytest.mark.parametrize("cut", range(worker.STEPS + 1))
def test_read_execution_returns_the_saved_steps(tmp_path, cut):
    last = run_on_disk(tmp_path, stop_after=min(cut, 2))
    if cut > 2:
        last = run_on_disk(tmp_path, stop_after=cut - 2)
    record = read(tmp_path)
    assert record.head == read_head(tmp_path)
    assert record.status == last.execution.status == ("converged" if cut == worker.STEPS else None)
    expected = [stage for stage in last.execution.stages if stage.steps]
    assert type(record.stages) is tuple and {type(s.steps) for s in record.stages} <= {tuple}
    assert worker.describe(record.stages) == worker.describe(expected)
    steps, saved = flat(record), flat(last.execution)
    assert len(steps) == cut
    assert [step.wall_s for step in steps] == [step.wall_s for step in saved]
    assert [step.session for step in steps] == [0] * min(cut, 2) + [1] * max(cut - 2, 0)
    for step in steps:
        with pytest.raises(ValueError, match="read-only"):
            step.state["x"][0] = 9
        with pytest.raises(TypeError):
            step.state["new"] = 1


@pytest.mark.parametrize("moment, steps", [("before", [4, 3, 2]), ("after", [])])
def test_reader_beside_a_writer(tmp_path, monkeypatch, moment, steps):
    """The writer does all its work just before or just after the reader looks at the steps.

    A reader that takes the shared values too early, or the record too late, rejects good files.
    """
    writer, original, looks = worker.open_execution(tmp_path), module._read_steps, []

    def write():
        worker.program(writer)
        writer.finish("converged")
        writer.close()

    def read_steps(*arguments):
        looks.append(moment)
        if moment == "before":
            write()
        found = original(*arguments)
        if moment == "after":
            write()
        return found

    with monkeypatch.context() as patch:
        patch.setattr(module, "_read_steps", read_steps)
        record = read(tmp_path)
    assert looks == [moment]
    assert (record.status, [len(stage.steps) for stage in record.stages]) == (None, steps)
    later = read(tmp_path)
    assert (later.status, [len(stage.steps) for stage in later.stages]) == ("converged", [4, 3, 2])


@pytest.mark.parametrize("end", ENDS)
def test_read_execution_reports_the_end(tmp_path, end):
    run_on_disk(tmp_path, program=ending(ENDS[end]("one")))
    record = read(tmp_path)
    details = {"max_steps": "LimitError: one", "failed": "ZeroDivisionError: one"}
    assert (record.status, record.head["detail"]) == (end, details.get(end))
    expected = [("sampled", 4, "max_steps"), ("fixed", 3, "converged"), ("sampled", 2, "converged")]
    assert summary(record.stages) == expected


def test_read_execution_shows_a_rejected_result(tmp_path):
    execution = worker.open_execution(tmp_path)
    worker.program(execution)
    execution.finish("converged")
    execution.finish("converged", "DomainError: the subspace is too small")
    execution.close()
    record = read(tmp_path)
    assert record.status == "converged"
    assert record.head["detail"] == "DomainError: the subspace is too small"


def counts(first, last, **changes):
    def change(head):
        head["stages"][0]["steps"], head["stages"][2]["steps"] = first, last
        head["stages"][2].update(changes)

    return change


@pytest.mark.parametrize(
    "change",
    [
        counts(5, 1),
        counts(3, 2),
        counts(4, 1),
        counts(4, 3, status="failed"),
        lambda head: counts(5, 2)(head) or head.update(status=None),
    ],
    ids=["same total", "more files", "more files at the end", "failed stage", "no status"],
)
def test_read_execution_compares_the_counts(tmp_path, change):
    run_on_disk(tmp_path)
    assert read(tmp_path).status == "converged"
    reseal(tmp_path / HEAD, lambda head, arrays: change(head), HEAD_VERSION)
    with pytest.raises(TcsirError) as caught:
        read(tmp_path)
    assert caught.value.reason == "missing_step"


@pytest.mark.parametrize(
    "number, changes, reason",
    [
        (8, {"label": "fixed"}, "state_mismatch"),
        (0, {"label": "fixed"}, "state_mismatch"),
        (8, {"step": 2}, "state_mismatch"),
        (4, {"step": 1}, "state_mismatch"),
        (8, {"stage": 0, "step": 4}, "state_mismatch"),  # the next free place of an old stage
        (8, {"stage": 4, "step": 0}, "state_mismatch"),
        (0, {"stage": -3}, "state_mismatch"),
        (0, {"stage": None}, "corrupt"),
    ],
)
def test_read_execution_rejects_other_places(tmp_path, number, changes, reason):
    run_on_disk(tmp_path)
    reseal(tmp_path / step_file(number), lambda meta, arrays: meta.update(changes))
    with pytest.raises(TcsirError) as caught:
        read(tmp_path)
    assert caught.value.reason == reason


def test_read_execution_changes_nothing(tmp_path):
    def state():
        paths = [tmp_path, *tmp_path.iterdir()]
        return {path.name: (path.stat().st_mtime_ns, path.is_file()) for path in paths}

    run_on_disk(tmp_path, stop_after=5)
    with held(tmp_path) as found:
        before = state()
        assert found == "open" and "lock" in before
        assert len(flat(read(tmp_path))) == 5
        assert state() == before
    execution = worker.open_execution(tmp_path)
    assert len(flat(read(tmp_path))) == 5
    assert probe(tmp_path) == "locked"  # the reader did not release the lock of this process
    execution.close()
    (tmp_path / "lock").unlink()
    before = state()
    assert len(flat(read(tmp_path))) == 5
    assert state() == before


def test_read_execution_without_a_record(tmp_path):
    for root in (tmp_path / "none", tmp_path):
        with pytest.raises(FileNotFoundError):
            read(root)
    assert list(tmp_path.iterdir()) == []


def test_record_holds_every_earlier_stage(tmp_path):
    """A stage without a step has no file. Only the record can show it."""

    def program(execution, calculate):
        state = {"x": np.ones(2), "seeds": np.array([1])}
        functions = (calculate, worker.advance, lambda steps: False)
        execution.prepare("frame", lambda: worker.Frame(np.ones(2), None))
        execution.prepare("shift", lambda: worker.Frame(np.ones(2), None))
        execution.iterate("first", state, *functions, 1)
        with pytest.raises(ZeroDivisionError):
            execution.iterate("broken", state, lambda state: 1 / 0, *functions[1:], 5)
        execution.iterate("last", state, *functions, 5)

    run_on_disk(tmp_path, stop_after=2, program=program)
    expected = [("first", 1, "max_steps"), ("broken", 0, "failed"), ("last", 1, None)]
    assert summary(read(tmp_path).stages) == expected


# --- Identity, threads and processes ----------------------------------------------------------


def test_two_executions_have_different_identities():
    executions = []
    for _ in range(2):
        with execution_scope("same request", LimitError) as execution:
            before = execution.id
            run(execution)
        assert execution.id == before
        executions.append(execution)
    names = {execution.id for execution in executions + [Execution() for _ in range(100)]}
    assert len(names) == 102
    assert all(type(name) is str and name for name in names)


AUDIT = r"""
import json, os, subprocess, sys, threading, types
parent = types.ModuleType("q2m3")
parent.__path__ = [sys.argv[1]]
sys.modules["q2m3"] = parent
import numpy as np
from q2m3.tcsir import execution as module

WATCHED = ("_thread.", "os.fork", "os.posix_spawn", "os.exec", "os.system", "subprocess.")
events, tasks = [], []

def audit(name, arguments):
    if name.startswith(WATCHED):
        events.append(name)
    elif name == "open" and arguments[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
        events.append(f"open {arguments[0]}")

def count():
    tasks.append(len(os.listdir("/proc/self/task")))

def step(state):
    count()
    return state["x"] @ state["x"]

def program():
    with module.execution_scope("request", ArithmeticError) as execution:
        module.prepare("request", "frame", count)
        for label in ("first", "second"):
            state = {"x": np.eye(200)}
            module.current_execution().iterate(
                label, state, step, lambda s, o: {"x": o}, lambda s: len(s) == 3, 5
            )
    count()
    return execution.status, sum(len(stage.steps) for stage in execution.stages)

class ArrayCodec:
    version = "1"

    def encode(self, output):
        return None, {} if output is None else {"x": output}

    def decode(self, meta, arrays, context=None):
        return arrays.get("x")

def on_disk():
    codec = ArrayCodec()
    execution = module.Execution.open(
        sys.argv[2], problem=1, request=2, codec=codec, software={}, prepared={"frame": codec}
    )
    with module.execution_factory(lambda subject: execution):
        found = program()
    execution.close()
    return [*found, execution.replayed]

count()
sys.addaudithook(audit)
found = program()
quiet, before = list(events), list(tasks)
events.clear()
tasks.clear()
disk = {"programs": [on_disk(), on_disk()], "events": list(events), "tasks": list(tasks)}
events.clear()
tasks.clear()
thread = threading.Thread(target=count)
thread.start()
thread.join()
subprocess.run([sys.executable, "-c", ""], check=True)
if os.fork() == 0:
    os._exit(0)
os.wait()
open(os.devnull, "w").close()
memory = {"program": found, "events": quiet, "tasks": before}
print(json.dumps(memory | {"disk": disk, "control": events, "control_tasks": tasks}))
"""


@pytest.fixture(scope="module")
def audited(tmp_path_factory):
    root = tmp_path_factory.mktemp("audit").resolve() / "run"
    done = subprocess.run(
        [sys.executable, "-I", "-c", AUDIT, str(Path(core.__file__).parents[1]), str(root)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout) | {"root": str(root)}


def test_memory_execution_starts_nothing(audited):
    assert audited["program"] == ["converged", 6]
    assert audited["events"] == []
    assert len(audited["tasks"]) == 9 and len(set(audited["tasks"])) == 1


def test_disk_execution_writes_only_in_its_directory(audited):
    disk = audited["disk"]
    assert disk["programs"] == [["converged", 6, 0], ["converged", 6, 6]]
    assert len(disk["events"]) >= 8  # 6 steps, the frame and the record
    assert [
        event for event in disk["events"] if not event.startswith(f"open {audited['root']}/")
    ] == []
    assert len(disk["tasks"]) == 9 and len(set(disk["tasks"])) == 1


def test_audit_reports_threads_processes_and_files(audited):
    names = " ".join(audited["control"])
    for expected in ("subprocess.Popen", "os.fork", "open /dev/null"):
        assert expected in names
    # Python 3.11 has no audit event for a new thread. The number of tasks shows it in all versions.
    assert "_thread.start" in names or sys.version_info < (3, 12)
    assert audited["control_tasks"] == [audited["tasks"][0] + 1]


# --- Interface --------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", [Step, Stage, ExecutionRecord])
def test_records_are_immutable(kind):
    record = kind(*(None for _ in fields(kind)))
    for field in fields(kind):
        with pytest.raises(FrozenInstanceError):
            setattr(record, field.name, 1)


INTERFACE = {
    Execution: "()",
    Execution.open: "(root, *, problem, request, codec, software, prepared=None)",
    Execution.iterate: "(self, label, state, step, advance, stop, max_steps)",
    Execution.prepare: "(self, name, compute, context=None)",
    Execution.finish: "(self, status, detail=None)",
    Execution.close: "(self)",
    Step: "(state, output, wall_s, session)",
    Stage: "(label, steps, status)",
    Codec.encode: "(self, output)",
    Codec.decode: "(self, meta, arrays)",
    ExecutionRecord: "(head, stages)",
    read_execution: "(root, codec)",
    execution_factory: "(factory)",
    execution_scope: "(subject, max_steps_error)",
    current_execution: "()",
    prepare: "(subject, name, compute, context=None)",
}


@pytest.mark.parametrize("item", INTERFACE, ids=lambda item: item.__qualname__)
def test_interface(item):
    signature = inspect.signature(item)
    plain = [p.replace(annotation=p.empty) for p in signature.parameters.values()]
    assert str(inspect.Signature(plain)) == INTERFACE[item]
    assert set(Codec.__annotations__) == {"version"}


@pytest.mark.parametrize("part", [records, module, tasks], ids=lambda part: part.__name__)
def test_names_are_public(part):
    own = {
        name: value
        for name, value in vars(part).items()
        if not name.startswith("_") and getattr(value, "__module__", None) == part.__name__
    }
    assert len(own) >= 5
    assert {name: getattr(core, name, None) for name in own} == own
