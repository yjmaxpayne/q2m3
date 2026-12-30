"""A stored result belongs to one task and one calculation function.

The identity of a task must change with everything that its function can observe. The digest of a
function must change with its code, and must not change between processes. Otherwise the program
uses an old result, or refuses a valid one.
"""

import functools
import hashlib
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
import threading
from collections import Counter
from dataclasses import FrozenInstanceError, fields
from enum import StrEnum
from itertools import permutations
from pathlib import Path
from types import CodeType, MappingProxyType

import numpy as np
import pytest

from q2m3.tcsir.errors import TcsirError
from q2m3.tcsir.recipes import canonical, typed
from q2m3.tcsir.records import Result
from q2m3.tcsir.sealed import read_sealed, write_sealed
from q2m3.tcsir.tasks import Planned, Task, TaskStore, checkpoint_directory, function_id

from . import task_worker as worker
from .test_execution import report_of_kills
from .test_recipes import LIBRARY_SUBCLASSES, NON_FINITE, OBSERVABLE, OTHER_VALUES, SAME


def digest(kind, recipe):
    """Digest of a recipe that is written by hand."""
    text = json.dumps(recipe, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"tcsir.{kind}.v1\0{text}".encode()).hexdigest()


# --- Digest of a function ---------------------------------------------------------------------


def test_function_id_form():
    """A changed form makes every stored digest unusable."""
    f = worker.build(
        "def f(a, b=1.5, *, c=(1,)):\n"
        "    def g():\n"
        "        return 2.0\n"
        "    return g() if a in {'y', 'x'} else (1, 'k')\n"
    )
    code = f.__code__
    g = next(constant for constant in code.co_consts if isinstance(constant, CodeType))
    inner = {
        "co_argcount": 0,
        "co_cellvars": [],
        "co_code": g.co_code.hex(),
        "co_consts": ["None", "2.0"],
        "co_exceptiontable": "",
        "co_flags": g.co_flags,
        "co_freevars": [],
        "co_kwonlyargcount": 0,
        "co_names": [],
        "co_posonlyargcount": 0,
        "co_varnames": [],
    }
    outer = {
        "co_argcount": 2,
        "co_cellvars": [],
        "co_code": code.co_code.hex(),
        "co_consts": ["None", inner, {"set": ["'x'", "'y'"]}, "(1, 'k')"],
        "co_exceptiontable": "",
        "co_flags": code.co_flags,
        "co_freevars": [],
        "co_kwonlyargcount": 1,
        "co_names": [],
        "co_posonlyargcount": 0,
        "co_varnames": ["a", "b", "c", "g"],
    }
    recipe = {
        "code": outer,
        "defaults": {"tuple": [{"float": "1.5"}]},
        "keyword_defaults": {"dict": [["c", {"tuple": [1]}]]},
    }
    assert function_id(f) == digest("function", recipe)


@pytest.mark.parametrize("name", worker.VARIANTS)
def test_variants_of_a_function(name):
    (first, second), same = worker.VARIANTS[name]
    assert (function_id(first) == function_id(second)) is same


@pytest.mark.parametrize("name", worker.LIMITS)
def test_digest_does_not_cover_what_a_function_reads_from_outside(name):
    first, second = worker.LIMITS[name]
    assert function_id(first) == function_id(second)


NESTED = """
def make(low):
    def f(config, needs, x, /, *, y=0):
        z = x
        def inner(p, q, /, *, r=0):
            t = r
            s = np.sqrt(t)
            def last():
                return s + low
            return last, z
        return inner, math.pi
    return f
f = make(1.0)
"""
CODE_PARTS = sorted(name for name in dir(CodeType) if name.startswith("co_"))
# Python calculates these from the other parts.
DERIVED = {"co_branches", "co_lines", "co_lnotab", "co_nlocals", "co_positions"}
WITHOUT_EFFECT = {
    "co_filename",
    "co_firstlineno",
    "co_linetable",
    "co_name",
    "co_qualname",
    "co_stacksize",
}


def edited(value):
    """Return another value of the same type. It keeps the number of names."""
    if isinstance(value, tuple) and all(isinstance(item, str) for item in value):
        assert value, "an empty tuple of names has no edit"
        return (*value[:-1], value[-1] + "_")
    if isinstance(value, tuple):
        return (*value, 0)
    return value + {int: 1, str: "_", bytes: b"\0\0"}[type(value)]


def edit_code(code, part, level):
    if level == 0:
        # All positional arguments are positional-only, so this number can only become smaller.
        less = part == "co_posonlyargcount"
        value = getattr(code, part)
        return code.replace(**{part: value - 1 if less else edited(value)})
    inner = next(constant for constant in code.co_consts if isinstance(constant, CodeType))
    changed = edit_code(inner, part, level - 1)
    constants = tuple(changed if constant is inner else constant for constant in code.co_consts)
    return code.replace(co_consts=constants)


@pytest.mark.parametrize("level", [0, 1], ids=["function", "nested function"])
@pytest.mark.parametrize("part", [name for name in CODE_PARTS if name not in DERIVED])
def test_every_part_of_the_code_counts(part, level):
    """A new part in a later Python version fails here until somebody classifies it."""
    first, second = worker.build(NESTED), worker.build(NESTED)
    second.__code__ = edit_code(second.__code__, part, level)
    assert (function_id(first) == function_id(second)) is (part in WITHOUT_EFFECT)


CONSTANTS = """
None True False ... 1 0 1.0 0.0 -0.0 1j -1j '1' b'1' 'None' 'Ellipsis' (1,2) (1,2.0) ((1,2),3)
(1,(2,3)) (1,2,3) ('1',2) (1,'2')
""".split()
MEMBERS = ["{1, 2}", "{1, 2.0}", "{'1', 2}", "{1, '2'}", "(1, 2)", "(2, 1)", "('1', 2)"]


def test_constants_keep_their_type():
    """The bytecode is the same in each group, so only the constant can separate the functions."""
    # Without the docstring, None is the first constant and the bytecode of its function differs.
    pairs = [worker.build(f"def f(x):\n    'Text.'\n    return (x, {c})\n") for c in CONSTANTS]
    members = [worker.build(f"def f(x):\n    return x in {text}\n") for text in MEMBERS]
    for functions in (pairs, members):
        assert len({function.__code__.co_code for function in functions}) == 1
        assert len({function_id(function) for function in functions}) == len(functions)


def start(seed, command, *arguments):
    """Start a command of the worker in a new process."""
    return subprocess.Popen(
        [sys.executable, worker.__file__, command, *map(json.dumps, arguments)],
        env=os.environ | {"PYTHONHASHSEED": seed},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def finish(process, code=0):
    try:
        output, errors = process.communicate(timeout=300)
    finally:
        process.kill()  # after a timeout the process still runs
    assert process.returncode == code, errors
    return json.loads(output) if code == 0 else None


def in_new_process(seed, command="digests", *arguments):
    return finish(start(seed, command, *arguments))


def test_digests_are_the_same_in_new_processes():
    here = worker.digests()
    others = [in_new_process(seed) for seed in ("0", "1", "7")]
    # Without this difference, the test cannot find a digest that depends on the order of a set.
    assert len({tuple(other["set order"]) for other in others}) > 1
    for other in others:
        assert other["functions"] == here["functions"]
        assert other["task"] == here["task"]


def test_calls_do_not_change_the_digest():
    """Python rewrites the bytecode of a function while the function runs."""
    f = worker.build(worker.BASE)
    before, bytecode = function_id(f), f.__code__._co_code_adaptive
    for _ in range(100):
        f({"kind": "point"}, (), {"a": 4.0})
    assert f.__code__._co_code_adaptive != bytecode
    assert function_id(f) == before
    outside = sys.gettrace()
    sys.settrace(lambda *event: lambda *event: None)
    try:
        f({"kind": "point"}, (), {"a": 4.0})
        traced = function_id(f)
    finally:
        sys.settrace(outside)
    assert traced == before


def with_default(value, keyword):
    def f(config, needs, scale=None, *, shift=None):
        return scale, shift

    if keyword:
        f.__kwdefaults__ = {"shift": value}
    else:
        f.__defaults__ = (value,)
    return f


@pytest.mark.parametrize("keyword", [False, True], ids=["positional", "keyword"])
@pytest.mark.parametrize("name", [*OBSERVABLE, *SAME])
def test_defaults_keep_what_the_function_can_observe(name, keyword):
    (first, second), expected = (OBSERVABLE | SAME)[name], name in SAME
    same = function_id(with_default(first, keyword)) == function_id(with_default(second, keyword))
    assert same is expected


@pytest.mark.parametrize("keyword", [False, True], ids=["positional", "keyword"])
@pytest.mark.parametrize("name", [*OTHER_VALUES, *LIBRARY_SUBCLASSES])
def test_defaults_without_a_form_are_rejected(name, keyword):
    value = (OTHER_VALUES | LIBRARY_SUBCLASSES)[name]
    with pytest.raises(TypeError):
        function_id(with_default(value, keyword))


class Calculator:
    def __call__(self, config, needs):
        return 1

    def method(self, config, needs):
        return 1


OTHER_CALLABLES = {
    "partial": functools.partial(worker.energy, density=1),
    "bound method": Calculator().method,
    "builtin": len,
    "class": Calculator,
    "callable object": Calculator(),
    "static method": staticmethod(worker.energy),
    "cached function": functools.lru_cache(worker.energy),
    "numpy function": np.sqrt,
    "code": worker.energy.__code__,
    "None": None,
}


@pytest.mark.parametrize("name", OTHER_CALLABLES)
def test_other_callables_are_rejected(name):
    with pytest.raises(TypeError, match="plain Python function"):
        function_id(OTHER_CALLABLES[name])


def test_attributes_of_a_function_have_no_effect():
    f = worker.build(worker.BASE)
    before = function_id(f)
    f.__name__, f.__qualname__, f.__module__, f.__doc__ = "g", "a.g", "other", "Text."
    f.__annotations__, f.note = {"config": dict}, 1
    f.__globals__["np"] = None
    assert function_id(f) == before


# --- Tasks ------------------------------------------------------------------------------------


def compute(config, needs, *inputs):
    raise RuntimeError("a new task must not call its function")


def configuration():
    return {
        "charge": 1,
        "x": [np.array([0.0, 1.5]), "bohr"],
        "scf": {"levels": [1, 2]},
        "shift": 0.0,
    }


def upstream(name, config=0, reads=()):
    return Task(name, "scf", "1", config, compute, reads)


def task(**changes):
    content = {
        "kind": "energy",
        "method": "ci",
        "version": "2",
        "config": configuration(),
        "compute": compute,
        "reads": ((upstream("density"), ("gamma", "energy")), (upstream("overlap"), ("s",))),
    }
    return Task(**content | changes)


def test_task_identity_form():
    """A changed form makes every stored checkpoint unusable."""
    first, second = upstream("density"), upstream("overlap")
    made = task(config={"seed": 7}, reads=((second, ("s",)), (first, ("gamma", "energy"))))
    recipe = {
        "declaration": ["energy", "ci", "2"],
        "config": {"dict": [["seed", 7]]},
        "reads": [[second.id, ["s"]], [first.id, ["energy", "gamma"]]],
    }
    assert made.id == digest("task", recipe)


CHANGED = {
    "kind": "energy ",
    "method": "sci",
    "version": "3",
    "config": configuration() | {"charge": 2},
    "compute": worker.energy,
    "reads": (),
}


def test_every_field_except_the_function_changes_the_identity():
    assert set(CHANGED) == {field.name for field in fields(Task) if field.init}
    unchanged = [name for name in CHANGED if task(**{name: CHANGED[name]}).id == task().id]
    assert unchanged == ["compute"]


def test_upstream_changes_the_identity():
    a, b = upstream("density"), upstream("overlap")
    moved = upstream("density", reads=((upstream("geometry", 1.5), ("x",)),))
    moved_more = upstream("density", reads=((upstream("geometry", 1.25), ("x",)),))
    reads = [
        ((a, ("ab", "c")), (b, ("s",))),
        ((b, ("s",)), (a, ("ab", "c"))),
        ((a, ("a", "bc")), (b, ("s",))),
        ((a, ("ab", "d")), (b, ("s",))),
        ((a, ("ab",)), (b, ("s",))),
        ((a, ("ab", "c")), (b, ("t",))),
        ((a, ("ab", "c")),),
        ((a, ("ab", "c")), (upstream("overlap", 1), ("s",))),
        ((moved, ("ab", "c")), (b, ("s",))),
        ((moved_more, ("ab", "c")), (b, ("s",))),
    ]
    assert len({task(reads=item).id for item in reads}) == len(reads)


def test_same_task_has_the_same_identity():
    assert task().id == task().id
    a, b = upstream("density"), upstream("overlap")
    spellings = [
        ((a, ("gamma", "energy")), (b, ("s",))),
        [[a, ["energy", "gamma"]], [b, ["s"]]],
        ((one, iter(names)) for one, names in ((a, ("energy", "gamma")), (b, ("s",)))),
    ]
    assert {task(reads=reads).id for reads in spellings} == {task().id}


# A mapping proxy has no deep copy, so a config cannot hold one.
CONFIGS = {name: pair for name, pair in (OBSERVABLE | SAME).items() if name != "dict, proxy"}


@pytest.mark.parametrize("name", CONFIGS)
def test_config_keeps_what_the_function_can_observe(name):
    first, second = CONFIGS[name]
    assert (task(config=first).id == task(config=second).id) is (name in SAME)


def test_config_is_a_deep_copy():
    config = configuration()
    made = task(config=config)
    before = json.dumps(typed(config))
    config["x"][0][1] = 2.5
    config["scf"]["levels"].append(3)
    config["new"] = 1
    assert json.dumps(typed(made.config)) == before
    assert made.id == task().id != task(config=config).id
    made._check_config()


EDITS = {
    "top level": lambda config: config.update(new=1),
    "nested list": lambda config: config["scf"]["levels"].append(3),
    "array": lambda config: config["x"][0].__setitem__(1, 2.5),
    "type": lambda config: config.update(charge=1.0),
    "negative zero": lambda config: config.update(shift=-0.0),
    "order": lambda config: config.update(charge=config.pop("charge")),
    "NaN": lambda config: config["x"][0].__setitem__(1, np.nan),
    "no form": lambda config: config.update(shift=object()),
}


@pytest.mark.parametrize("name", EDITS)
def test_changed_config_is_rejected(name):
    made = task()
    made._check_config()
    EDITS[name](made.config)
    with pytest.raises(TcsirError) as caught:
        made._check_config()
    assert caught.value.reason == "state_mismatch"
    assert "'energy', 'ci', '2'" in str(caught.value)


def test_task_is_immutable():
    a, b = upstream("density"), upstream("overlap")
    names = ["gamma", "energy"]
    reads = [[a, names], [b, ["s"]]]
    made = task(reads=reads)
    names.append("other")
    reads.pop()
    assert made.reads == ((a, ("gamma", "energy")), (b, ("s",)))
    assert made.declaration == ("energy", "ci", "2")
    assert made.compute is compute
    assert len(fields(Task)) == 7
    for field in fields(Task):
        with pytest.raises(FrozenInstanceError):
            setattr(made, field.name, getattr(made, field.name))
    with pytest.raises(TypeError):
        task(id=made.id)
    assert len({made, task(reads=made.reads)}) == 2


def test_task_without_a_function():
    known = Task("density", "scf", "1", 0, None)
    assert known.compute is None
    assert known.id == upstream("density").id
    assert task(reads=((known, ("s",)),)).id == task(reads=((upstream("density"), ("s",)),)).id


UNUSABLE = {
    "partial": lambda: {"compute": functools.partial(compute)},
    "default without a form": lambda: {"compute": with_default(object(), False)},
    "config without a form": lambda: {"config": [object()]},
    "config without a copy": lambda: {"config": [threading.Lock()]},
    "mapping proxy": lambda: {"config": [MappingProxyType({"a": 1})]},
    "config with NaN": lambda: {"config": [NON_FINITE[0]]},
    "positional default with NaN": lambda: {"compute": with_default(NON_FINITE[0], False)},
    "keyword default with NaN": lambda: {"compute": with_default(NON_FINITE[0], True)},
}


@pytest.mark.parametrize("name", UNUSABLE)
def test_task_rejects_unusable_input(name):
    with pytest.raises((TypeError, TcsirError)) as caught:
        task(**UNUSABLE[name]())
    expected = "non_finite" if "NaN" in name else None
    assert getattr(caught.value, "reason", None) == expected


@pytest.mark.parametrize("value", [(1, 2), ["1"], 2, 1.5, None], ids=str)
@pytest.mark.parametrize("name", ["kind", "method", "version"])
def test_declaration_must_be_text(name, value):
    """A task file cannot give a tuple back, so it would stop all tasks of its directory."""
    with pytest.raises(TypeError, match=f"The {name} of a task must be a string, not "):
        task(**{name: value})


class Method(StrEnum):
    CI = "ci"


def test_text_declarations_are_accepted():
    assert task(method=Method.CI).id == task().id
    assert len({task(version=text).id for text in ("", "2.0", "é", "1 2")}) == 4


# --- Plan and run -----------------------------------------------------------------------------

CALLS = []  # each calculation function writes here, so the count does not depend on TaskStore


@pytest.fixture(autouse=True)
def no_calls():
    CALLS.clear()
    OUTCOMES.clear()


def electrons(config, needs):
    CALLS.append("electrons")
    # Only the energy depends on the geometry. The upstream value of the coupling stays the same.
    values = {"energy": config["x"] ** 2, "dipole": 3, "density": 5}
    return Result(f"frame {config['x']}", "converged", {name: values[name] for name in needs})


def coupling(config, needs, frame):
    CALLS.append("coupling")
    (value,) = frame.values.values()
    return Result("coupling", "converged", {"j": value * config["scale"]})


def squared_coupling(config, needs, frame):
    CALLS.append("coupling")
    (value,) = frame.values.values()
    return Result("coupling", "converged", {"j": value**2 * config["scale"]})


def propagation(config, needs, coupling, *frames):
    CALLS.append("propagation")
    populations = [1]
    for frame in frames:
        populations.append(populations[-1] * coupling["j"] + frame["energy"] * config["dt"])
    return Result("propagation", "converged", {"population": populations})


def statistics(config, needs, run):
    CALLS.append("statistics")
    blocks = {}
    for i, value in enumerate(run["population"]):
        blocks[i // config["block"]] = blocks.get(i // config["block"], 0) + value
    return Result("statistics", "converged", {"blocks": list(blocks.values())})


FRAMES = tuple(range(1, 81))


def workflow(
    frames=FRAMES,
    origin=0,
    method="dipole",
    quantity="dipole",
    version="1",
    function=coupling,
    dt=1,
    block=8,
):
    """Return the statistics of a trajectory. The coupling reads one frame, ``frames[origin]``."""
    stages = [Task("electrons", "scf", "1", {"x": x}, electrons) for x in frames]
    couple = Task(
        "coupling", method, version, {"scale": 2}, function, ((stages[origin], (quantity,)),)
    )
    reads = ((couple, ("j",)), *((stage, ("energy",)) for stage in stages))
    propagate = Task("propagation", "unitary", "1", {"dt": dt}, propagation, reads)
    return Task(
        "statistics", "mean", "1", {"block": block}, statistics, ((propagate, ("population",)),)
    )


def reference(j, frames=FRAMES, dt=1, block=8):
    """Closed form of the recursion in ``propagation``."""
    populations = [
        j**n + dt * sum(x**2 * j ** (n - 1 - k) for k, x in enumerate(frames[:n]))
        for n in range(len(frames) + 1)
    ]
    return [sum(populations[i : i + block]) for i in range(0, len(populations), block)]


def frames_of(target):
    propagate = target.reads[0][0]
    return [stage for stage, _ in propagate.reads[1:]]


def save_density(store):
    """Another calculation asked for the density of the first frame before."""
    store.run(frames_of(workflow())[0], ("density", "dipole", "energy"))


def lose_energy(store):
    """The store has a result without the energy, for example from an old file."""
    stage = frames_of(workflow())[5]
    store._results[stage.id] = [Result("old", "converged", {"density": 5})]


ONE, LAST = (1001, *FRAMES[1:]), (*FRAMES[:40], 1041, *FRAMES[41:])
MOVED_FRAMES = tuple(x + 1000 for x in FRAMES)
ANOTHER = {"method": "transition", "quantity": "density"}
TWICE = {"function": squared_coupling, "version": "2"}
# Changes of the workflow, action and count of the electrons, counts of the coupling, the
# propagation and the statistics, input of the reference, and an earlier use of the store.
REPLACEMENTS = {
    "nothing": ({}, "compute", (0, 0, 0, 0), {"j": 6}, None),
    "blocks": ({"block": 7}, "compute", (0, 0, 0, 1), {"j": 6, "block": 7}, None),
    "frame 41": ({"frames": LAST}, "compute", (1, 0, 1, 1), {"j": 6, "frames": LAST}, None),
    "frame 1": ({"frames": ONE}, "compute", (1, 1, 1, 1), {"j": 6, "frames": ONE}, None),
    "all frames": (
        {"frames": MOVED_FRAMES},
        "compute",
        (80, 1, 1, 1),
        {"j": 6, "frames": MOVED_FRAMES},
        None,
    ),
    "reversed frames": (
        {"frames": FRAMES[::-1], "origin": -1},
        "compute",
        (0, 0, 1, 1),
        {"j": 6, "frames": FRAMES[::-1]},
        None,
    ),
    "time step": ({"dt": 3}, "compute", (0, 0, 1, 1), {"j": 6, "dt": 3}, None),
    "function and version": (TWICE, "compute", (0, 1, 1, 1), {"j": 18}, None),
    "method, density stored": (ANOTHER, "compute", (0, 1, 1, 1), {"j": 10}, save_density),
    "method, density not stored": (ANOTHER, "backfill", (1, 1, 1, 1), {"j": 10}, None),
    "only the quantity": ({"quantity": "density"}, "backfill", (1, 1, 1, 1), {"j": 10}, None),
    "blocks, energy lost": (
        {"block": 7},
        "compute",
        (0, 0, 0, 1),
        {"j": 6, "block": 7},
        lose_energy,
    ),
}
KINDS = ("electrons", "coupling", "propagation", "statistics")


@pytest.mark.parametrize("name", REPLACEMENTS)
def test_replacements(name):
    """The plan is the promise to the user: these tasks run again, and no others."""
    changes, action, counts, content, earlier = REPLACEMENTS[name]
    store = TaskStore()
    first = store.run(workflow(), ("blocks",))
    assert Counter(CALLS) == store.computed == dict(zip(KINDS, (80, 1, 1, 1), strict=True))
    assert first["blocks"] == reference(6)
    if earlier:
        earlier(store)
    CALLS.clear()
    before = store.computed.copy()

    lines = store.plan(workflow(**changes), ("blocks",))
    assert CALLS == []
    expected = {kind: count for kind, count in zip(KINDS, counts, strict=True) if count}
    listed = Counter((line.task.kind, line.action) for line in lines if line.action != "reuse")
    assert listed == {
        (kind, action if kind == "electrons" else "compute"): count
        for kind, count in expected.items()
    }
    assert len(lines) == 83

    result = store.run(workflow(**changes), ("blocks",))
    assert Counter(CALLS) == store.computed - before == expected
    assert result["blocks"] == reference(**content)
    assert {line.action for line in store.plan(workflow(**changes), ("blocks",))} == {"reuse"}


def fill(config, needs, *inputs):
    CALLS.append(config)
    return Result(f"run of {config}", "converged", {name: [config, name] for name in needs})


def node(name, *reads, compute=fill):
    """Return a task whose kind and config are its name."""
    return Task(name, "m", "1", name, compute, reads)


def described(lines):
    return [(line.task.kind, line.action, line.needs) for line in lines]


def test_plan_lists_every_task():
    a = node("a")
    b = node("b", (a, ("z", "x")))
    c = node("c", (a, ("y", "x")), (b, ("v",)))
    s, n = node("s"), node("n")
    t = node("t", (s, ("e",)), (c, ("w", "u")), (n, ()), (b, ("v2",)))
    store = TaskStore()

    fresh = store.plan(t, ["q", "p", "q"])
    assert type(fresh) is tuple
    assert [field.name for field in fields(Planned)] == ["task", "action", "needs"]
    assert all(line.task is made for line, made in zip(fresh, (s, a, b, c, n, t), strict=True))
    assert described(fresh) == [
        ("s", "compute", ("e",)),
        ("a", "compute", ("x", "y", "z")),
        ("b", "compute", ("v", "v2")),
        ("c", "compute", ("u", "w")),
        ("n", "compute", ()),
        ("t", "compute", ("p", "q")),
    ]
    for field in fields(Planned):
        with pytest.raises(FrozenInstanceError):
            setattr(fresh[0], field.name, None)

    store.run(b, ("v",))
    assert described(store.plan(t, ("p",))) == [
        ("s", "compute", ("e",)),
        ("a", "backfill", ("x", "y", "z")),
        ("b", "backfill", ("v", "v2")),
        ("c", "compute", ("u", "w")),
        ("n", "compute", ()),
        ("t", "compute", ("p",)),
    ]
    CALLS.clear()
    store.run(t, ("p",))
    assert CALLS == ["s", "a", "b", "c", "n", "t"]
    unused = [(name, "reuse", ()) for name in "sabcn"]
    assert described(store.plan(t, ("p",))) == [*unused, ("t", "reuse", ("p",))]
    assert described(store.plan(t, ("p", "q"))) == [
        ("s", "reuse", ("e",)),
        ("a", "reuse", ()),
        ("b", "reuse", ("v2",)),
        ("c", "reuse", ("u", "w")),
        ("n", "reuse", ()),
        ("t", "backfill", ("p", "q")),
    ]


def test_long_chain_of_tasks():
    last = node("0")
    for i in range(1, 3000):
        last = node(str(i), (last, ("x",)))
    store = TaskStore()
    assert len(store.plan(last, ("x",))) == 3000
    assert store.run(last, ("x",))["x"] == ["2999", "x"]
    assert CALLS == [str(i) for i in range(3000)]


def state(store):
    results = {name: tuple(found) for name, found in store._results.items()}
    return results, dict(store._functions), dict(store.computed)


def refused(store, target, needs, match=None):
    """Return the reason. ``plan`` and ``run`` agree, call no function and change nothing."""
    before, calls, reasons = state(store), list(CALLS), set()
    for method in (store.plan, store.run):
        with pytest.raises(TcsirError, match=match) as caught:
            method(target, needs)
        reasons.add(caught.value.reason)
    assert state(store) == before
    assert calls == CALLS
    (reason,) = reasons
    return reason


OUTCOMES = []


def scripted(config, needs, *inputs):
    """Return or raise the next object of ``OUTCOMES``."""
    CALLS.append(config)
    outcome = OUTCOMES.pop(0)
    if isinstance(outcome, Exception):
        raise outcome
    return outcome


def ended(status="converged", **values):
    return Result("e", status, values)


OLD = {
    "nothing": ((), "compute", "missing_field"),
    "unconverged": ((ended("max_steps", x=1),), "compute", "not_converged"),
    "no status": ((ended(None, x=1),), "compute", "not_converged"),
    "other quantity": ((ended(y=1),), "backfill", "missing_field"),
    "None": ((ended(x=None),), "backfill", "missing_field"),
    "other quantity, unconverged": (
        (ended(y=1), ended("max_steps", x=1)),
        "backfill",
        "missing_field",
    ),
    "unconverged, other quantity": (
        (ended("max_steps", x=1), ended(y=1)),
        "backfill",
        "missing_field",
    ),
    "complete": ((ended(x=1),), "reuse", None),
    "complete, unconverged": ((ended(x=1), ended("max_steps", x=2)), "reuse", None),
    "complete, other quantity": ((ended(x=1), ended(y=2)), "reuse", None),
}


@pytest.mark.parametrize("name", OLD)
def test_state_of_an_upstream_task(name):
    outcomes, action, reason = OLD[name]
    store = TaskStore()
    known, lost = (node("u", compute=function) for function in (scripted, None))
    for outcome in outcomes:
        OUTCOMES.append(outcome)
        with pytest.raises(TcsirError):  # the store keeps a result that does not give "never"
            store.run(known, ("never",))
    CALLS.clear()

    target = node("t", (known, ("x",)))
    assert described(store.plan(target, ("p",))) == [
        ("u", action, ("x",)),
        ("t", "compute", ("p",)),
    ]
    target = node("t", (lost, ("x",)))
    if reason:
        assert refused(store, target, ("p",), match="'u', 'm', '1'") == reason
        assert refused(store, lost, ("x",)) == reason
    else:
        assert store.run(lost, ("x",))["x"] == 1
        store.run(target, ("p",))
        assert CALLS == ["t"]

    # Nobody reads the upstream task when the store has the result of the target.
    done = TaskStore()
    OUTCOMES.append(ended(x=1))
    done.run(node("t", (known, ("x",))), ("p",))
    done._results.pop(lost.id)
    assert described(done.plan(target, ("p",))) == [("u", "reuse", ()), ("t", "reuse", ("p",))]
    assert done.run(target, ("p",))["p"] == ["t", "p"]


def test_plan_writes_no_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = TaskStore()
    empty = state(store)
    assert len(store.plan(workflow(), ("blocks",))) == 83
    assert state(store) == empty
    assert CALLS == []
    store.run(workflow(), ("blocks",))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("stored", [False, True], ids=["new", "stored"])
@pytest.mark.parametrize("position", ["target", "first", "last", "equal task"])
def test_changed_config_stops_plan_and_run(position, stored):
    def made(name, *reads):
        return Task(name, "m", "1", {"in": [name]}, fill, reads)

    first, last, equal = made("a"), made("b"), made("a")
    middle = made("c", (first, ("x",)), (last, ("x",)))
    target = made("t", (middle, ("x",)), (equal, ("x",)))
    store = TaskStore()
    if stored:
        store.run(target, ("p",))
    changed = {"target": target, "first": first, "last": last, "equal task": equal}[position]
    changed.config["in"].append(1)
    assert refused(store, target, ("p",), match=changed.kind) == "state_mismatch"


def constant(value):
    return worker.build(f"def f(config, needs):\n    return result(needs, {value})\n", result=every)


def every(needs, value):
    CALLS.append(value)
    return Result("e", "converged", {name: value for name in needs})


def variant(function, config=0):
    return Task("k", "m", "1", config, function)


def reader(*tasks):
    return node("t", *((task, ("x",)) for task in tasks))


def shifted(value):
    f = constant(1)
    f.__defaults__ = (value,)
    return f


# Results that the store already has, and the new workflow.
CONFLICTS = {
    "two tasks": lambda: ([], reader(variant(constant(1), 0), variant(constant(2), 1))),
    "equal tasks": lambda: ([], reader(variant(constant(1)), variant(constant(2)))),
    "equal tasks, first without a function": lambda: (
        [],
        reader(variant(None), variant(constant(1)), variant(constant(2))),
    ),
    "stored result": lambda: ([variant(constant(1))], variant(constant(2))),
    "stored result, default": lambda: ([variant(shifted(1))], variant(shifted(2))),
    "stored result of another task": lambda: (
        [variant(constant(1), 1)],
        reader(variant(constant(2), 0)),
    ),
    "upstream of a stored target": lambda: (
        [reader(variant(constant(1)))],
        reader(variant(constant(2))),
    ),
}


@pytest.mark.parametrize("name", CONFLICTS)
def test_conflicting_functions_are_refused(name):
    """One version of a method has one function. Otherwise the user gets an old result."""
    earlier, target = CONFLICTS[name]()
    store = TaskStore()
    for task_before in earlier:
        store.run(task_before, ("x",))
    assert refused(store, target, ("x",), match="'k', 'm', '1'") == "method_conflict"


def test_equal_function_is_not_a_conflict():
    store = TaskStore()
    assert store.run(variant(constant(1)), ("x",))["x"] == 1
    assert store.run(variant(constant(1)), ("x",))["x"] == 1
    assert CALLS == [1]
    assert store.run(variant(constant(1), 5), ("x",))["x"] == 1
    assert store.run(variant(None), ("x",))["x"] == 1
    raised = Task("k", "m", "2", 0, constant(2))
    assert store.run(raised, ("x",))["x"] == 2
    assert CALLS == [1, 1, 2]


@pytest.mark.parametrize("order", [(0, 1), (1, 0)], ids=["function first", "function last"])
def test_equal_tasks_can_share_one_function(order):
    pair = [variant(constant(1)), variant(None)]
    target = reader(*(pair[i] for i in order))
    store = TaskStore()
    assert described(store.plan(target, ("p",))) == [
        ("k", "compute", ("x",)),
        ("t", "compute", ("p",)),
    ]
    store.run(target, ("p",))
    assert CALLS == [1, "t"]


def test_function_that_edits_its_default_is_refused():
    """The second frame would use another function than the first frame."""
    f = worker.build(
        "def f(config, needs, seen=[]):\n"
        "    seen.append(1)\n"
        "    return result(needs, len(seen))\n",
        result=every,
    )
    store = TaskStore()
    with pytest.raises(TcsirError) as caught:
        store.run(reader(variant(f, 0), variant(f, 1)), ("p",))
    assert caught.value.reason == "method_conflict"
    assert CALLS == [1]


def test_order_of_the_refusals():
    """A changed config comes before a conflict, and a conflict before a missing result."""
    changed, lost = Task("a", "m", "1", [0], fill), node("lost", compute=None)
    target = reader(lost, variant(constant(1), 0), variant(constant(2), 1), changed)
    store = TaskStore()
    assert refused(store, target, ("p",)) == "method_conflict"
    changed.config.append(1)
    assert refused(store, target, ("p",)) == "state_mismatch"
    assert refused(store, reader(lost), ("p",)) == "missing_field"


@pytest.mark.parametrize("quantity", ["x", "y"], ids=["complete", "not complete"])
@pytest.mark.parametrize("status", ["max_steps", "Converged", "", None])
def test_unconverged_result_stops_the_run(status, quantity):
    first, second = node("a"), node("u", compute=scripted)
    target = node("t", (first, ("x",)), (second, ("x",)))
    store = TaskStore()
    OUTCOMES.extend([ended(status, **{quantity: [1]}), ended(x=[2])])
    with pytest.raises(TcsirError, match="'u', 'm', '1'") as caught:
        store.run(target, ("p",))
    assert caught.value.reason == "not_converged"
    assert repr(status) in str(caught.value)
    assert CALLS == ["a", "u"]
    assert refused(store, node("u", compute=None), ("x",)) == "not_converged"
    assert described(store.plan(target, ("p",)))[1] == ("u", "compute", ("x",))
    store.run(target, ("p",))
    assert CALLS == ["a", "u", "u", "t"]
    assert store.computed == {"a": 1, "u": 2, "t": 1}


@pytest.mark.parametrize("values", [{"y": 1}, {"x": None, "y": 1}, {}])
def test_missing_quantity_stops_the_run(values):
    store = TaskStore()
    known = node("u", compute=scripted)
    target = node("t", (known, ("x",)))
    OUTCOMES.extend([Result("e", "converged", values, {"x": "It was too large."}), ended(x=2)])
    with pytest.raises(TcsirError, match="It was too large") as caught:
        store.run(target, ("p",))
    assert caught.value.reason == "missing_field"
    assert CALLS == ["u"]
    assert described(store.plan(target, ("p",)))[0] == ("u", "backfill", ("x",))
    store.run(target, ("p",))
    assert store.run(known, ("x",))["x"] == 2
    assert CALLS == ["u", "u", "t"]


@pytest.mark.parametrize("value", [None, {"x": 1}, ({"x": 1}, "converged")])
def test_other_return_values_are_refused(value):
    store = TaskStore()
    OUTCOMES.append(value)
    target = node("t", (node("u", compute=scripted), ("x",)))
    with pytest.raises(TypeError, match=type(value).__name__):
        store.run(target, ("p",))
    assert CALLS == ["u"]
    assert described(store.plan(target, ("p",)))[0] == ("u", "compute", ("x",))


@pytest.mark.parametrize("error", [RuntimeError("no memory"), KeyError("x"), None])
def test_failed_call_can_be_corrected(error):
    """No result depends on the wrong function, so the user can keep the version."""
    store = TaskStore()
    OUTCOMES.append(error)
    with pytest.raises((RuntimeError, KeyError, TypeError)) as caught:
        store.run(Task("k", "m", "1", 0, scripted), ("x",))
    assert error is None or caught.value is error
    assert store.computed == {"k": 1}
    assert store.run(variant(constant(4)), ("x",))["x"] == 4
    assert store.computed == {"k": 2}


def test_backfill_does_not_hide_an_older_result():
    store, made = TaskStore(), node("a")
    for _ in range(2):
        for name in ("x", "y"):
            assert store.run(made, (name,))[name] == ["a", name]
    assert CALLS == ["a", "a"]
    assert described(store.plan(made, ("x", "y"))) == [("a", "backfill", ("x", "y"))]
    store.run(made, ("x", "y"))
    store.run(made, ("y", "x"))
    assert CALLS == ["a", "a", "a"]


@pytest.mark.parametrize("value", [0, 0.0, False, "", [], np.zeros(1), np.zeros(2)], ids=repr)
def test_false_values_are_present(value):
    store, made = TaskStore(), node("a", compute=scripted)
    OUTCOMES.append(ended(x=value))
    for _ in range(2):
        found = store.run(made, ("x",))["x"]
        assert type(found) is type(value)
        assert np.array_equal(found, value)
    assert CALLS == ["a"]


def edits_config(config, needs):
    config["in"]["i"] += 1
    return Result("e", "converged", {name: config["in"]["i"] for name in needs})


def test_function_cannot_edit_its_task():
    store = TaskStore()
    made = Task("k", "m", "1", {"in": {"i": 0}}, edits_config)
    assert store.run(made, ("x",))["x"] == 1
    assert store.run(made, ("x", "y"))["y"] == 1
    assert made.config == {"in": {"i": 0}}


def edits_input(config, needs, upstream):
    upstream["x"].append(config)
    return Result("e", "converged", {"p": upstream["x"]})


def test_stored_values_cannot_change():
    """The function, a downstream function and the caller all have a reference to a list."""
    store, kept = TaskStore(), ended(x=[1])
    OUTCOMES.append(kept)
    source = node("u", compute=scripted)
    for name in (8, 9):
        target = Task("t", "m", "1", name, edits_input, ((source, ("x",)),))
        for _ in range(2):
            found = store.run(target, ("p",))
            assert found["p"] == [1, name]
            found["p"].append(7)
        kept["x"].append(6)
        assert store.run(source, ("x",))["x"] == [1]
    assert CALLS == ["u"]


def test_run_returns_the_whole_result():
    store = TaskStore()
    values = {"x": np.array([1.0, -0.0]), "extra": 2}
    OUTCOMES.append(Result("run 7", "converged", values, {"large": "Not stored."}))
    for _ in range(2):
        found = store.run(node("u", compute=scripted), ("x",))
        assert type(found) is Result
        assert (found.execution_id, found.status) == ("run 7", "converged")
        assert set(found.values) == {"x", "extra"}
        assert found["x"].tobytes() == values["x"].tobytes()
        assert not found["x"].flags.writeable
        assert dict(found.missing) == {"large": "Not stored."}


def test_order_of_the_names_does_not_change_the_input():
    """The identity does not show this order, so the function must not see it."""

    def pair(config, needs):
        return Result("pair", "converged", {"y": 2.0, "x": 1.0})

    def difference(config, needs, pair):
        a, b = pair.values.values()
        return Result("difference", "converged", {"d": a - b})

    source, shared = Task("pair", "m", "1", 0, pair), TaskStore()
    targets = [
        Task("difference", "m", "1", 0, difference, ((source, names),))
        for names in (("x", "y"), ("y", "x"))
    ]
    assert targets[0].id == targets[1].id
    for store in (TaskStore, lambda: shared):  # calculated again, and reused
        assert [store().run(target, ("d",))["d"] for target in targets] == [-1.0, -1.0]
    assert shared.computed == {"pair": 1, "difference": 1}


def test_order_of_three_names_does_not_change_the_input():
    """Three names have orders that an exchange of two names does not give."""

    def triple(config, needs):
        return Result("triple", "converged", {"z": 3, "x": 1, "y": 2})

    def digits(config, needs, triple):
        a, b, c = triple.values.values()
        return Result("digits", "converged", {"d": 100 * a + 10 * b + c})

    source, shared = Task("triple", "m", "1", 0, triple), TaskStore()
    targets = [
        Task("digits", "m", "1", 0, digits, ((source, names),)) for names in permutations("xyz")
    ]
    assert len(targets) == 6 and len({target.id for target in targets}) == 1
    for store in (TaskStore, lambda: shared):  # calculated again, and reused
        assert [store().run(target, ("d",))["d"] for target in targets] == [123] * 6
    assert shared.computed == {"triple": 1, "digits": 1}


def test_function_receives_only_what_the_task_declares():
    seen = []

    def records(config, needs, *inputs):
        seen.append((config, needs, inputs))
        return Result("e", "converged", {name: 1 for name in needs})

    def reads_more(config, needs, upstream):
        return Result("e", "converged", {"p": upstream["y"]})

    a, b = node("a"), node("b")
    store = TaskStore()
    for source in (a, b):
        store.run(source, ("x", "y", "z"))
    target = Task("t", "m", "1", {"k": [1]}, records, ((b, ("z", "x")), (a, ("y",))))
    # The function comes from this scope, but its digest does not include ``seen``.
    store.run(target, ["q", "p", "q"])
    ((config, needs, inputs),) = seen
    assert config == {"k": [1]}
    assert config is not target.config
    assert needs == ("p", "q")
    assert [type(item) for item in inputs] == [Result, Result]
    assert [dict(item.values) for item in inputs] == [
        {"z": ["b", "z"], "x": ["b", "x"]},
        {"y": ["a", "y"]},
    ]
    assert [(i.execution_id, i.status) for i in inputs] == [
        ("run of b", "converged"),
        ("run of a", "converged"),
    ]
    with pytest.raises(TcsirError) as caught:
        store.run(Task("t", "other", "1", 0, reads_more, ((a, ("x",)),)), ("p",))
    assert caught.value.reason == "missing_field"
    # The execution of this task did store the quantity. The message must not deny it.
    assert "This result does not hold it." in caught.value.message


SINGLE = {
    "plan": lambda: TaskStore().plan(node("a"), "xy"),
    "run": lambda: TaskStore().run(node("a"), "xy"),
    "reads": lambda: node("t", (node("a"), "xy")),
    "last of reads": lambda: node("t", (node("a"), ("x",)), (node("b"), "x")),
    "empty": lambda: node("t", (node("a"), "")),
}


@pytest.mark.parametrize("name", SINGLE)
def test_single_string_of_quantities_is_rejected(name):
    """Python would split the string into quantities of one letter."""
    with pytest.raises(TypeError, match="single string"):
        SINGLE[name]()
    assert CALLS == []


@pytest.mark.parametrize("form", [list, tuple, set, iter, dict.fromkeys])
def test_forms_of_the_quantities(form):
    store, made = TaskStore(), node("a")
    store.run(made, ("x",))
    names = ["y", "x"]
    assert store.plan(made, form(names))[0].needs == ("x", "y")
    store.run(made, ("z",))
    assert set(store.run(made, form(names)).values) == {"x", "y"}
    store.run(made, ("w",))
    assert set(store.run(made, form(names)).values) == {"x", "y"}
    assert CALLS == ["a"] * 4


def test_stores_are_separate():
    first, second = TaskStore(), TaskStore()
    first.run(node("a"), ("x",))
    assert second.computed == {}
    assert described(second.plan(node("a"), ("x",))) == [("a", "compute", ("x",))]
    assert second.run(node("a", compute=constant(3)), ("x",))["x"] == 3


# --- Checkpoints of a task --------------------------------------------------------------------
# The chain of the worker gives 6 * base * scale * rate in 6 steps. With another function, the old
# value is 6, the right value is 30 and a mixture after 3 steps is 18.


def content(root):
    """All paths below a directory, with the content of the files."""
    paths = root.rglob("*")
    return {str(p.relative_to(root)): p.read_bytes() if p.is_file() else None for p in paths}


def blocked(root, **options):
    """Return the reason. ``plan`` and ``run`` agree, calculate nothing and change no file."""
    before = content(root)
    found = worker.attempt(root, **options)
    assert found["plan"] == found["run"]
    assert (found["steps"], found["calls"]) == (0, 0)
    assert content(root) == before
    return found["plan"]


def task_file(root, kind="total", config=0):
    target = worker.chain(None, config=config)
    made = target if kind == "total" else target.reads[0][0]
    return root / made.id / "task.tcsir"


def rewrite(path, version="tcsir.task.v1", drop=None, **changes):
    meta = read_sealed(path, "tcsir.task.v1")[0] | changes
    meta.pop(drop, None)
    write_sealed(path, version, meta, {})


def flip_bit(path):
    data = path.read_bytes()
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))


def test_resume_in_new_processes(tmp_path):
    killed = tmp_path / "killed"
    finish(start("1", "jobs", [{"root": str(killed), "stop": 3, "kill": True}]), code=-9)
    changes = ({}, {"rate": 5}, {"scale": 5}, {"base": 5})
    roots = [tmp_path / str(i) for i in range(len(changes))]
    for root in roots:
        shutil.copytree(killed, root)
    items = [{"root": str(root), **change} for root, change in zip(roots, changes, strict=True)]
    same, *others = in_new_process("7", "jobs", items)
    assert (same["run"], same["steps"], same["calls"]) == (6.0, 3, 3)
    for root, found in zip(roots[1:], others, strict=True):
        assert (found["plan"], found["run"]) == ("method_conflict", "method_conflict")
        assert (found["steps"], found["calls"]) == (0, 0)
        assert content(root) == content(killed)


def test_kill_at_each_write_of_a_task(tmp_path):
    """The task file is written first, so the next process always knows the functions."""
    report = report_of_kills("task", str(tmp_path))
    names, expected = report["names"], []
    for number in range(len(names)):
        for moment in ("before", "after"):
            done = names[: number + (moment == "after")]
            saved = sum(name.endswith(".step") for name in done)
            case = {"write": number, "moment": moment, "killed": True}
            # A hard link makes the task file, so its temporary file is still there afterwards.
            linked = done == ["task.tcsir"]
            case |= {"temporary": int(moment == "before" or linked), "saved": saved}
            case |= {"other function": ["method_conflict", 0] if done else [12.0, 6]}
            expected.append(case | {"resume": [6.0, 6 - saved]})
    assert report["cases"] == expected
    steps = [f"{number:06d}.step" for number in range(6)]
    assert names == ["task.tcsir", "execution.tcsir", *steps, "execution.tcsir", "execution.tcsir"]


@pytest.mark.parametrize("stop", [0, 3, None], ids=["no step", "3 steps", "complete"])
@pytest.mark.parametrize("upstream", ["checkpoint", "plain", "bare"])
def test_saved_steps_belong_to_all_functions(tmp_path, upstream, stop):
    """A step can depend on an upstream function, and its state does not show this."""
    root = tmp_path / "root"
    first = worker.attempt(root, stop=stop, upstream=upstream)
    assert first["run"] == (6.0 if stop is None else "stopped")
    for name in ("base", "scale", "rate"):
        assert blocked(root, upstream=upstream, **{name: 5}) == "method_conflict"
        assert worker.attempt(tmp_path / name, upstream=upstream, **{name: 5})["run"] == 30.0
    again = worker.attempt(root, upstream=upstream)
    given = ["reuse"] * 2 if upstream == "bare" else ["compute"] * 2
    assert again["plan"] == [*given, "compute"]
    assert (again["run"], again["steps"]) == (6.0, 0 if stop is None else 6 - stop)


def test_other_tasks_of_the_root_are_compared(tmp_path):
    worker.attempt(tmp_path, config=1)
    assert blocked(tmp_path, rate=5) == "method_conflict"
    text = worker.attempt(tmp_path, rate=5)["text"]
    assert "('total', 'sum', '1')" in text
    assert str(task_file(tmp_path, config=1)) in text
    assert TaskStore(tmp_path).run(variant(constant(2)), ("x",))["x"] == 2
    assert worker.attempt(tmp_path)["run"] == 6.0


def test_two_functions_in_one_root_block_both(tmp_path):
    """Two processes can start two configs at the same time, each with its own function."""
    root = tmp_path / "root"
    worker.attempt(root, config=0, rate=1)
    worker.attempt(tmp_path / "other", config=1, rate=5)
    shutil.copytree(tmp_path / "other", root, dirs_exist_ok=True)
    for config in (0, 1, 2):
        for rate in (1, 5):
            assert blocked(root, config=config, rate=rate) == "method_conflict"
    unknown = Task("total", "sum", "1", {}, None)
    assert refused(TaskStore(root), unknown, ("x",)) == "method_conflict"
    assert TaskStore(root).run(variant(constant(2)), ("x",))["x"] == 2
    assert worker.attempt(root, rate=5, version="2")["run"] == 30.0


def test_functions_of_the_store_are_compared_with_the_root(tmp_path):
    store = TaskStore(tmp_path)
    target = worker.chain(store, scale=5, upstream="bare")
    worker.attempt(tmp_path, scale=1)
    assert refused(store, target, ("x",)) == "method_conflict"


def test_new_version_uses_a_new_directory(tmp_path):
    worker.attempt(tmp_path)
    before = content(tmp_path)
    found = worker.attempt(tmp_path, rate=5, version="2")
    assert (found["run"], found["steps"]) == (30.0, 6)
    assert before.items() <= content(tmp_path).items()
    assert worker.attempt(tmp_path)["steps"] == 0


@pytest.mark.parametrize("stop", [0, 3, None], ids=["no step", "3 steps", "complete"])
@pytest.mark.parametrize("kind", ["total", "coupling"])
def test_lost_task_file(tmp_path, kind, stop):
    """Nobody knows which function calculated the steps."""
    worker.attempt(tmp_path, upstream="checkpoint", stop=stop)
    path = task_file(tmp_path, kind)
    path.unlink()
    for rate in (1, 5):
        assert blocked(tmp_path, upstream="checkpoint", rate=rate) == "missing_field"
    if kind == "total":
        assert worker.attempt(tmp_path, upstream="checkpoint", config=1)["run"] == 6.0
    # Without the steps, the task is new. A process that was killed can leave a temporary file.
    for child in path.parent.iterdir():
        shutil.rmtree(child)
    (path.parent / ".task.tcsir.0.tmp").touch()
    assert worker.attempt(tmp_path, upstream="checkpoint")["run"] == 6.0
    assert path.exists()


def test_other_bytecode_version(tmp_path):
    worker.attempt(tmp_path)
    rewrite(task_file(tmp_path), bytecode="0000")
    for changes in ({}, {"rate": 5}, {"config": 1}, {"version": "2"}):
        assert blocked(tmp_path, **changes) == "software_mismatch"
    assert TaskStore(tmp_path).run(variant(constant(2)), ("x",))["x"] == 2


UNREADABLE = {
    "one bit": (flip_bit, "corrupt"),
    "version": (lambda path: rewrite(path, version="tcsir.task.v2"), "unknown_version"),
    "no functions": (lambda path: rewrite(path, drop="functions"), "missing_field"),
    "no bytecode": (lambda path: rewrite(path, drop="bytecode"), "missing_field"),
    "type of functions": (lambda path: rewrite(path, functions=1), "corrupt"),
    "form of functions": (lambda path: rewrite(path, functions=[["total"]]), "corrupt"),
}


@pytest.mark.parametrize("name", UNREADABLE)
def test_unreadable_task_file_stops_all_tasks(tmp_path, name):
    damage, reason = UNREADABLE[name]
    worker.attempt(tmp_path)
    damage(task_file(tmp_path))
    for changes in ({}, {"rate": 5}, {"config": 1}):
        assert blocked(tmp_path, **changes) == reason
    assert refused(TaskStore(tmp_path), variant(constant(1)), ("x",)) == reason


def test_errors_of_the_file_system_are_not_hidden(tmp_path):
    worker.attempt(tmp_path / "root")
    path = task_file(tmp_path / "root")
    path.unlink(missing_ok=True)
    path.mkdir(parents=True)
    (tmp_path / "file").touch()
    for root in (tmp_path / "root", tmp_path / "file"):
        for method in (TaskStore(root).plan, TaskStore(root).run):
            with pytest.raises(OSError):
                method(variant(constant(1)), ("x",))
    assert CALLS == []


def test_order_of_the_refusals_with_a_root(tmp_path):
    """Repair one cause after the other. Each repair shows the next reason."""
    for config in range(4):
        worker.attempt(tmp_path, config=config)
    lost, foreign, damaged, _ = (task_file(tmp_path, config=i) for i in range(4))
    saved = {path: path.read_bytes() for path in (lost, foreign, damaged)}
    lost.unlink()
    rewrite(foreign, bytecode="0000")
    flip_bit(damaged)
    target = worker.chain(None, rate=5)
    conflict = reader(target, variant(constant(1), 0), variant(constant(2), 1))

    def reason():
        """The conflict is between a task file and the workflow, or also inside the workflow."""
        (found,) = {refused(TaskStore(tmp_path), made, ("x",)) for made in (target, conflict)}
        return found

    target.config["i"] = 9
    assert reason() == "state_mismatch"
    target.config["i"] = 0
    assert reason() == "corrupt"
    damaged.write_bytes(saved[damaged])
    assert reason() == "software_mismatch"
    foreign.write_bytes(saved[foreign])
    assert reason() == "missing_field"
    lost.write_bytes(saved[lost])
    assert reason() == "method_conflict"
    assert worker.attempt(tmp_path)["steps"] == 0


def test_refusals_of_the_execution_come_last(tmp_path):
    worker.attempt(tmp_path)
    before = content(tmp_path)
    found = worker.attempt(tmp_path, solver="2")
    assert found["plan"] == ["compute"] * 3
    assert (found["run"], found["steps"]) == ("software_mismatch", 0)
    assert content(tmp_path) == before
    assert blocked(tmp_path, solver="2", rate=5) == "method_conflict"


def test_task_file_form(tmp_path):
    worker.attempt(str(tmp_path), needs=("x", "square", "x"))
    target = worker.chain(None)
    coupling = target.reads[0][0]
    ((source, _),) = coupling.reads
    needs = digest("needs", ["square", "x"])
    assert {path.name for path in tmp_path.iterdir()} == {target.id}
    home = tmp_path / target.id
    assert {path.name for path in home.iterdir()} == {"task.tcsir", needs}
    assert (home / needs / "execution.tcsir").exists()
    meta, arrays = read_sealed(home / "task.tcsir", "tcsir.task.v1")
    assert arrays == {}
    assert meta == {
        "bytecode": importlib.util.MAGIC_NUMBER.hex(),
        "functions": [
            [list(made.declaration), function_id(made.compute)]
            for made in (source, coupling, target)
        ],
    }


def test_two_processes_start_one_task(tmp_path):
    (tmp_path / "marks").mkdir()
    rates, values, rounds = (1, 5), (6.0, 30.0), 30
    pair = [start("0", "race", str(tmp_path), me, rates[me], rounds) for me in (0, 1)]
    outcomes = list(zip(*map(finish, pair), strict=True))
    assert len(outcomes) == rounds
    for i, outcome in enumerate(outcomes):
        won = [k for k in (0, 1) if outcome[k] == values[k]]
        assert len(won) == 1, outcome
        (winner,) = won
        assert outcome[1 - winner] == "method_conflict"
        assert blocked(tmp_path / str(i), rate=rates[1 - winner]) == "method_conflict"
        again = worker.attempt(tmp_path / str(i), rate=rates[winner])
        assert (again["run"], again["steps"]) == (values[winner], 0)


def test_two_threads_start_one_task(tmp_path):
    found = in_new_process("0", "threads", str(tmp_path / "different"), (1, 5), 200)
    assert len(found) == 200
    for outcome, later in found:
        won = [k for k, value in enumerate((1, 5)) if outcome[k] == value]
        assert len(won) == 1, outcome
        assert outcome[1 - won[0]] == "method_conflict"
        assert (later[won[0]], later[1 - won[0]]) == ("compute", "method_conflict")
    same = in_new_process("0", "threads", str(tmp_path / "same"), (3, 3), 50)
    assert same == [[[3, 3], ["compute", "compute"]]] * 50


# Files of another process that started the same task after ``plan``, and the outcome.
LATE = {
    "same functions": ({}, None, 6.0),
    "rate": ({"rate": 5}, None, "method_conflict"),
    "scale": ({"scale": 5}, None, "method_conflict"),
    "base": ({"base": 5}, None, "method_conflict"),
    "bytecode": ({"rate": 5}, lambda path: rewrite(path, bytecode="0000"), "software_mismatch"),
    "one bit": ({}, flip_bit, "corrupt"),
    "version": ({}, UNREADABLE["version"][0], "unknown_version"),
}


@pytest.mark.parametrize("name", LATE)
def test_task_file_of_another_process_is_checked(tmp_path, name):
    changes, edit, outcome = LATE[name]
    other, root = tmp_path / "other", tmp_path / "root"
    worker.attempt(other, **changes)
    if edit:
        edit(task_file(other))
    found = worker.attempt(root, before=lambda: shutil.copytree(other, root, dirs_exist_ok=True))
    assert found["plan"] == ["compute"] * 3
    assert (found["run"], found["steps"]) == (outcome, 0)
    if outcome != 6.0:
        assert content(root) == content(other)


@pytest.mark.parametrize("look", [0, 1])
def test_other_process_starts_between_two_looks(tmp_path, monkeypatch, look):
    target = worker.chain(None)
    (tmp_path / target.id).mkdir()
    original, looks = Path.iterdir, []

    def iterdir(path):
        looks.append(path)
        if len(looks) == look + 1:
            with monkeypatch.context() as patch:
                patch.setattr(Path, "iterdir", original)
                assert worker.attempt(tmp_path)["run"] == 6.0
        return original(path)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    assert len(TaskStore(tmp_path).plan(target, ("x",))) == 3
    assert len(looks) > look


def test_each_set_of_quantities_has_a_directory(tmp_path):
    """The inner request can depend on the quantities."""
    both = ("x", "square")
    worker.attempt(tmp_path)
    store = TaskStore(tmp_path)
    target = worker.chain(store)
    store.run(target, ("x",))
    assert store.plan(target, both)[-1].action == "backfill"
    assert store.run(target, both)["square"] == 36.0
    for needs in (("x",), both, both[::-1]):
        found = worker.attempt(tmp_path, needs=needs)
        assert (found["run"], found["steps"]) == (6.0, 0)


def test_checkpoint_directory_belongs_to_one_calculation(tmp_path):
    seen = []

    def asks(config, needs):
        seen.append(checkpoint_directory())
        return ended(x=1)

    def nests(config, needs):
        own = checkpoint_directory()
        TaskStore().run(node("inner", compute=asks), ("x",))
        TaskStore(tmp_path / "b").run(node("inner", compute=asks), ("x",))
        seen.extend([own, checkpoint_directory()])
        raise RuntimeError("no memory")

    assert checkpoint_directory() is None
    with pytest.raises(RuntimeError, match="no memory"):
        TaskStore(tmp_path / "a").run(node("outer", compute=nests), ("x",))
    assert checkpoint_directory() is None
    needs = digest("needs", ["x"])
    inner, outer = (node(name, compute=None).id for name in ("inner", "outer"))
    own = tmp_path / "a" / outer / needs
    assert seen == [None, tmp_path / "b" / inner / needs, own, own]
    assert own.is_dir()


def test_files_appear_at_the_first_call(tmp_path):
    root = tmp_path / "a" / "b"
    store = TaskStore(root)
    store.plan(worker.chain(store), ("x",))
    store.run(variant(constant(1)), ("x",))
    assert list(tmp_path.iterdir()) == []
    worker.attempt(root)
    assert [path.name for path in root.iterdir()] == [worker.chain(None).id]


def test_relative_root(tmp_path, monkeypatch):
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path)
    store = TaskStore("root")
    monkeypatch.chdir(tmp_path / "elsewhere")
    worker.attempt(tmp_path / "root")
    worker.CONTROL["steps"] = 0
    assert store.run(worker.chain(store), ("x",))["x"] == 6.0
    assert worker.CONTROL["steps"] == 0
    assert list((tmp_path / "elsewhere").iterdir()) == []


# --- Interface --------------------------------------------------------------------------------

INTERFACE = {
    function_id: "(function)",
    Task: "(kind, method, version, config, compute, reads=())",
    Planned: "(task, action, needs)",
    TaskStore: "(checkpoints=None)",
    TaskStore.plan: "(self, target, needs)",
    TaskStore.run: "(self, target, needs)",
    checkpoint_directory: "()",
}


@pytest.mark.parametrize("item", INTERFACE, ids=lambda item: item.__qualname__)
def test_interface(item):
    signature = inspect.signature(item)
    plain = [p.replace(annotation=p.empty) for p in signature.parameters.values()]
    assert str(inspect.Signature(plain)) == INTERFACE[item]


# --- Input of a solver ------------------------------------------------------------------------


def test_environment_is_a_recipe():
    from q2m3.environment import PE_WATER_PNA6W1, MMEnvironment, PlacedMolecule

    def environment(z):
        places = np.array([[0.0, 0.0, 3.0], [0.0, 3.0, z]])
        return MMEnvironment([PlacedMolecule(PE_WATER_PNA6W1, np.eye(3), x) for x in places])

    def identity(value):
        return task(config=value).id

    for form in (typed, canonical, identity):
        first, again, moved = (json.dumps(form(environment(z))) for z in (1.0, 1.0, 1.001))
        assert first == again != moved
