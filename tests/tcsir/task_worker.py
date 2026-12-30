"""Calculation functions of the task tests, and commands that run in a new process.

pytest does not rewrite this file, so its functions have the same bytecode in each process. A
calculation function must not contain ``assert``.

- ``digests`` prints the digest of each function in ``FUNCTIONS``, the identity of ``example()``
  and the order in which this process stores a set constant.
- ``jobs`` prints the outcome of ``attempt`` for each set of its arguments.
- ``race`` starts tasks at the same time as another process.
- ``threads`` starts tasks in two threads at the same time.
"""

import functools
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

from q2m3.tcsir.errors import TcsirError
from q2m3.tcsir.execution import Execution
from q2m3.tcsir.records import Result
from q2m3.tcsir.tasks import Task, TaskStore, checkpoint_directory, function_id

BASE = """
def f(config, needs, mol, scale=1.5, *, shift=0.25):
    def inner(x):
        return np.sqrt(x) * 2.0
    if config["kind"] in {"point", "density", "dipole", "monopole"}:
        return inner(mol["a"]) * scale + shift
    return None
"""
MOVED = "\n\n# A note.\n" + BASE.replace("    def inner", "    # Another note.\n\n    def inner")
ARGUMENTS = "def f(config, needs, {}):\n    return a - b\n"
FREE = """
def make(low, high):
    def f(config, needs):
        return {}
    return f
f = make(1.0, 2.0)
"""
SHORT_TRY = """
def f(config, needs):
    error = ValueError
    try:
        first(config)
    except error:
        return 0
    second(config)
    return 1
"""
LONG_TRY = """
def f(config, needs):
    error = ValueError
    try:
        first(config)
        second(config)
    except error:
        return 0
    return 1
"""
TABLE = "def f(config, needs, table=TABLE):\n    return table.sum()\n"
HELPER = """
def helper(x):
    return {} * x
def f(config, needs):
    return helper(1.0)
"""
CLOSURE = """
def make(value):
    def f(config, needs):
        return value
    return f
f = make({})
"""
DECORATED = """
def timed(g):
    @functools.wraps(g)
    def wrapper(*arguments):
        return g(*arguments)
    return wrapper
@timed
def f(config, needs):
    return {}
"""
SETS = """
def f(config, needs):
    def inner(x):
        return x in {"one", "two", "three", "four"}
    return inner(config) or config in {("a", 1), ("b", 2), None, b"c", "d", 1.5}
"""


def build(source, name="<user>", **names):
    """Return the function ``f`` of a source text."""
    space = {"np": np, "functools": functools, **names}
    exec(compile(source, name, "exec"), space)
    return space["f"]


def table(middle):
    """Return an array whose ``repr`` does not show the middle value."""
    values = np.arange(5000.0)
    values[2500] = middle
    return values


def edited(old, new):
    return build(BASE), build(BASE.replace(old, new))


def filled(source, first, second):
    return build(source.format(first)), build(source.format(second))


# Name of the change: the two functions, and whether they have the same digest.
VARIANTS = {
    "comments, lines and file": ((build(BASE), build(MOVED, "/other/user.py")), True),
    "constant": (edited("2.0", "2.5"), False),
    "global or attribute name": (edited("np.sqrt", "np.cbrt"), False),
    "nested function": (edited("(x) * 2.0", "(x) + 2.0"), False),
    "set constant": (edited('"monopole"', '"dimer"'), False),
    "positional default": (edited("1.5", "1.25"), False),
    "keyword default": (edited("0.25", "0.5"), False),
    "argument order": (filled(ARGUMENTS, "a, b", "b, a"), False),
    "free variable": (filled(FREE, "low", "high"), False),
    "extent of try": ((build(SHORT_TRY), build(LONG_TRY)), False),
    "array default": ((build(TABLE, TABLE=table(0)), build(TABLE, TABLE=table(1))), False),
}
# The digest does not show these changes. The user must change the version of the method.
LIMITS = {
    "helper": filled(HELPER, 1.0, 2.0),
    "value in a closure": filled(CLOSURE, 1.0, 2.0),
    "decorated function": filled(DECORATED, 1.0, 2.0),
}


def energy(config, needs, density, weights=np.array([0.5, 0.25]), *, kinds=("a", "b")):
    if config["kind"] in {"point", "density", "dipole", "monopole"}:
        return density * weights
    return kinds


FUNCTIONS = {
    **{f"{name}, {i}": f for name, (pair, _) in VARIANTS.items() for i, f in enumerate(pair)},
    "sets": build(SETS),
    "function of a module": energy,
    "lambda": lambda config, needs: 1,
}


def example():
    """Return a task with an upstream task."""
    config = {"charge": 1, "x": [np.arange(3.0), (0.0, -0.0)]}
    density = Task("density", "scf", "1", config, energy)
    return Task("energy", "ci", "2", {"seed": 7}, energy, ((density, ("gamma", "energy")),))


def digests():
    words = next(c for c in build(BASE).__code__.co_consts if isinstance(c, frozenset))
    return {
        "functions": {name: function_id(function) for name, function in FUNCTIONS.items()},
        "task": example().id,
        "set order": list(words),
    }


# --- A chain of three tasks. Its result is 6 * base * scale * rate -----------------------------

SOURCE = """
def f(config, needs):
    return Result("source", "converged", {"x": VALUE})
"""
COUPLING = """
def f(config, needs, source):
    return Result("coupling", "converged", {"j": VALUE * source["x"]})
"""
COUPLING_ON_DISK = """
def f(config, needs, source):
    run, x = iterate(config, needs, lambda state: state["x"] + VALUE * source["x"], 1)
    return Result(run, "converged", {"j": float(x[0])})
"""
# The state of a step does not show the function of the coupling, as in a propagation.
TOTAL = """
def f(config, needs, coupling):
    def step(state):
        count_step()
        return state["x"] + VALUE * coupling["j"]
    before_directory()
    run, x = iterate(config, needs, step, 6)
    values = {"x": float(x[0]), "square": float(x[0] ** 2)}
    return Result(run, "converged", {name: values[name] for name in needs})
"""
CONTROL = {}  # settings of the running attempt


class Stopped(BaseException):
    """The process stops here. An execution records no status for it."""


class ArrayCodec:
    version = "array.v1"

    def encode(self, output):
        return {}, {"x": output}

    def decode(self, meta, arrays):
        return arrays["x"]


def count_step():
    if CONTROL["steps"] == CONTROL["stop"]:
        if CONTROL["kill"]:
            os.kill(os.getpid(), signal.SIGKILL)
        raise Stopped
    CONTROL["steps"] += 1


def before_directory():
    CONTROL["before"]()


def iterate(config, needs, step, count):
    place = checkpoint_directory()
    run = Execution()
    if place is not None:
        software = {"solver": CONTROL["solver"]}
        run = Execution.open(
            place, problem=config, request=list(needs), codec=ArrayCodec(), software=software
        )
    try:
        steps, status = run.iterate(
            "sum",
            {"x": np.zeros(1)},
            step,
            lambda state, output: {"x": output},
            lambda steps: len(steps) == count,
            count,
        )
        run.finish(status)
    finally:
        run.close()
    return run.id, steps[-1].output


def valued(source, value):
    names = {"Result": Result, "iterate": iterate, "count_step": count_step}
    names["before_directory"] = before_directory
    return build(source.replace("VALUE", str(value)), **names)


def chain(store, base=1, scale=1, rate=1, upstream="plain", config=0, version="1"):
    """Return the last task.

    ``upstream`` is ``plain``, ``checkpoint`` when the coupling has a checkpoint, or ``bare`` when
    only ``store`` knows the functions of the first two tasks.
    """

    def upstream_task(first, second):
        source = Task("source", "s", "1", {}, first)
        return Task("coupling", "c", "1", {}, second, ((source, ("x",)),))

    text = COUPLING_ON_DISK if upstream == "checkpoint" else COUPLING
    coupling = upstream_task(valued(SOURCE, base), valued(text, scale))
    if upstream == "bare":
        store.run(coupling, ("j",))
        CONTROL["given"] = sum(store.computed.values())
        coupling = upstream_task(None, None)
    return Task("total", "sum", version, {"i": config}, valued(TOTAL, rate), ((coupling, ("j",)),))


def attempt(root, needs=("x",), stop=None, kill=False, solver="1", before=lambda: None, **changes):
    """Do what one process does. Return the actions of the plan, the value, or the reasons."""
    CONTROL.update(steps=0, given=0, stop=stop, kill=kill, solver=solver, before=before)
    store, found = TaskStore(root), {}
    try:
        lines = store.plan(chain(store, **changes), needs)
        found["plan"] = [line.action for line in lines]
    except TcsirError as error:
        found |= {"plan": error.reason, "text": str(error)}
    try:
        found["run"] = store.run(chain(store, **changes), needs)["x"]
    except TcsirError as error:
        found["run"] = error.reason
    except Stopped:
        found["run"] = "stopped"
    calls = sum(store.computed.values()) - CONTROL["given"]
    return found | {"steps": CONTROL["steps"], "calls": calls}


def race(folder, me, rate, rounds):
    """Start one task in each round, at the same time as the other process."""
    found = []
    for i in range(rounds):
        marks = [Path(folder, "marks", f"{i}-{process}") for process in (me, 1 - me)]

        def wait(marks=marks):
            marks[0].touch()
            deadline = time.monotonic() + 60
            while not marks[1].exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("The other process did not come.")

        found.append(attempt(Path(folder, str(i)), rate=rate, before=wait)["run"])
    return found


PLACE = """
def f(config, needs):
    barrier.wait()
    return Result(str(checkpoint_directory()), "converged", {"x": VALUE})
"""


def threads(folder, values, rounds):
    """Return the outcomes of each round, then those of the same tasks in a new store."""
    found = []
    for i in range(rounds):
        root, names = Path(folder, str(i)), {"Result": Result}
        names |= {"barrier": threading.Barrier(2, timeout=60)}
        names |= {"checkpoint_directory": checkpoint_directory}
        tasks = [
            Task("t", "m", "1", {}, build(PLACE.replace("VALUE", str(value)), **names))
            for value in values
        ]
        outcomes = [None, None]

        def start(k, root=root, tasks=tasks, outcomes=outcomes):
            try:
                outcomes[k] = TaskStore(root).run(tasks[k], ("x",))["x"]
            except Exception as error:
                outcomes[k] = getattr(error, "reason", type(error).__name__)

        both = [threading.Thread(target=start, args=(k,)) for k in (0, 1)]
        for thread in both:
            thread.start()
        for thread in both:
            thread.join()
        later = []
        for made in tasks:
            try:
                later.append(TaskStore(root).plan(made, ("x",))[0].action)
            except TcsirError as error:
                later.append(error.reason)
        found.append([outcomes, later])
    return found


def jobs(items):
    return [attempt(**item) for item in items]


if __name__ == "__main__":
    command = {"digests": digests, "jobs": jobs, "race": race, "threads": threads}[sys.argv[1]]
    print(json.dumps(command(*map(json.loads, sys.argv[2:]))))
