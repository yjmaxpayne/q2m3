# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Recorded contract of ``run_sqd_embedded``: signature, document, exceptions and side effects.

The snapshot records the behavior of one commit. It shows that the behavior did not
change, not that it is correct. Each numerical call runs in a new interpreter: this file
is then a script, and an audit hook records the opened files, processes and threads.

C code raises no audit event. The record therefore misses files that only the HDF5
library opens, and the threads of OpenMP and of the ffsim pool.

Other tests show that ``q2m3`` has one self-consistent loop, that the TCSIR executor runs
each step of it, and that simultaneous calls do not change each other.

Print a new snapshot with ``python tests/sqd/test_embedded_migration.py snapshot``.
"""

from __future__ import annotations

import ast
import gc
import importlib
import inspect
import json
import multiprocessing
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import tracemalloc
import weakref
from collections import Counter
from contextlib import contextmanager
from dataclasses import fields, replace
from functools import cache
from pathlib import Path
from unittest import mock

import pytest

pytestmark = [
    pytest.mark.sqd,
    pytest.mark.skipif(
        not (sys.platform.startswith("linux") and platform.machine() == "x86_64"),
        reason="The SQD worker runs only on Linux x86_64",
    ),
]

REPO = Path(__file__).parents[2]
FIXTURES = Path(__file__).parent / "fixtures"
SNAPSHOT = FIXTURES / "embedded_s0_contract.json"
CALLS = ("point_charge-casci", "pe-casci", "pe-sqd")
RAISING = ("static", "pe")
RETURNED = "returned a result"
# The removed loop, and the end of each name of the temporary program that replaced it.
OLD_NAMES = ("_run_loop", "_iterate", "_converged", "_not_converged", "_freeze_sensitivity")
OLD_NAMES += ("_LoopStage", "_SQDLoop")
OLD_NAME = re.compile(rf"(?<!\w)(?:{'|'.join(OLD_NAMES)}|\w*_s1)(?!\w)")
# Label and status of each stage, for the forms of ``checkpoint_worker.py``.
ONE_STAGE = [["sampled_set", "converged"]]
STAGES = {
    "vacuum": ONE_STAGE,
    "point charges": ONE_STAGE,
    "polarizable": ONE_STAGE,
    "stages": [["sampled_set", "max_steps"], *[["fixed_set", "converged"]] * 2],
    "frame loss": ONE_STAGE * 2,
}
ONE_STEP = ("vacuum", "point charges")

WRITE_FLAGS = ("WRONLY", "RDWR", "CREAT", "EXCL", "TRUNC", "APPEND")
EVENTS = {
    "open": "open",
    "os.mkdir": "mkdir",
    "os.rename": "rename",
    "os.link": "link",
    "os.symlink": "link",
    "os.fork": "process",
    "os.forkpty": "process",
    "os.posix_spawn": "process",
    "subprocess.Popen": "process",
    "_thread.start_new_thread": "thread",
    "_thread.start_joinable_thread": "thread",
}
# Names of ``tempfile`` and PySCF: 8 random characters, with or without a known prefix.
RANDOM_NAME = re.compile(r"(tmp|q2m3_pe_)?[a-z0-9_]{8}")


class Recorder:
    """Record files opened for writing, new directories, processes and threads.

    Forked processes write to the same record. Random names, process numbers and the
    base directories are replaced, and equal lines are counted. ``/dev/null`` is left out.
    """

    def __init__(self, base: dict[str, Path]) -> None:
        tempfile.gettempdir()  # The first call writes a probe file.
        self._base = {label: str(path) for label, path in base.items()}
        self._pid = os.getpid()
        self._log = os.memfd_create("events")
        self._active = False
        if sys.version_info < (3, 12):  # No audit event exists for a new thread.
            start = threading._start_new_thread

            def audited_start(*args):
                sys.audit("_thread.start_new_thread", *args)
                return start(*args)

            threading._start_new_thread = audited_start
        sys.addaudithook(self._hook)

    @contextmanager
    def recording(self):
        self._active = True
        try:
            yield
        finally:
            self._active = False

    def _hook(self, event, args) -> None:
        if not self._active or event not in EVENTS:
            return
        kind, detail = EVENTS[event], ""
        if kind == "open":
            flags = args[2] if isinstance(args[2], int) else 0
            names = [name for name in WRITE_FLAGS if flags & getattr(os, f"O_{name}")]
            if not names or args[0] == os.devnull:
                return
            detail = f" {self.label(args[0])} {'|'.join(names)}"
        elif kind == "mkdir":
            detail = f" {self.label(args[0])}"
        elif kind in ("rename", "link"):
            detail = f" {self.label(args[0])} {self.label(args[1])}"
        process = "caller" if os.getpid() == self._pid else "worker"
        os.write(self._log, f"{process} {kind} by {_origin()}{detail}\n".encode())

    def label(self, path) -> str:
        """Replace the base directory, the process numbers and the random names of ``path``."""
        if isinstance(path, int):
            return "<fd>"
        path = os.path.abspath(os.fsdecode(path))
        for label, base in self._base.items():
            if path == base or path.startswith(base + os.sep):
                parts = path[len(base) :].split(os.sep)
                if label == "<tmp>":
                    parts = [_masked(part) for part in parts]
                path = label + os.sep.join(parts)
                break
        return re.sub(rf"(?<!\d)({self._pid}|{os.getpid()})(?!\d)", "<pid>", path)

    def lines(self) -> list[str]:
        """Return the sorted lines with their counts.

        The number of threads that another package starts in a worker depends on the number
        of its iterations, so such a line has the count ``some``.
        """
        os.lseek(self._log, 0, os.SEEK_SET)
        with open(self._log, encoding="utf-8", closefd=False) as log:
            counts = Counter(log.read().splitlines())
        return [
            f"{line} x {'some' if re.match('worker thread by (?!q2m3$)', line) else n}"
            for line, n in sorted(counts.items())
        ]


def _masked(name: str) -> str:
    match = RANDOM_NAME.fullmatch(name)
    return f"{match[1] or ''}*" if match else name


def _origin() -> str:
    """Return the innermost package on the stack that is not the standard library."""
    frame = sys._getframe(1)
    while frame:
        package = frame.f_globals.get("__name__", "").split(".")[0]
        if package not in sys.stdlib_module_names and package != "__main__":
            return package
        frame = frame.f_back
    return "script"


def _text(value) -> list[str]:
    """Lines of the JSON text. They show the order of the keys and the type of each number."""
    return json.dumps(value, indent=1).splitlines()


def _layout(node):
    """Replace each value by its type, and each array by the distinct layouts of its items."""
    if isinstance(node, dict):
        return {key: _layout(value) for key, value in node.items()}
    if isinstance(node, list):
        layouts = []
        for item in map(_layout, node):
            if item not in layouts:
                layouts.append(item)
        return layouts
    return type(node).__name__


def document_layout(document: dict) -> dict:
    """Return the ordered fields and types of a result document.

    Only the names of the ``sqd_result`` fields are kept, because its audit data depend on
    the memory of the host.
    """
    layout = _layout(document)
    if document["sqd_result"] is not None:
        layout["sqd_result"] = list(document["sqd_result"])
    return layout


def signature() -> dict:
    """Return the parameters of ``run_sqd_embedded``; a required one has the default null."""
    from q2m3.sqd import run_sqd_embedded

    found = inspect.signature(run_sqd_embedded)
    return {
        "parameters": [
            {
                "name": p.name,
                "kind": p.kind.name,
                "annotation": p.annotation,
                "default": None if p.default is p.empty else repr(p.default),
            }
            for p in found.parameters.values()
        ],
        "returns": found.return_annotation,
    }


def result_fields() -> list[str]:
    from q2m3.sqd.embedded import EmbeddedSQDResult

    return [field.name for field in fields(EmbeddedSQDResult)]


# Functions of the new interpreter.


def _environment(n_waters: int):
    from tests.sqd import test_embedded_baseline as baseline

    archive = json.loads(baseline.BASELINE.read_text(encoding="utf-8"))
    return baseline._environment(archive["waters"][:n_waters])


def _pyridine(basis: str):
    from q2m3.molecule import MoleculeConfig
    from tests.sqd.conftest import _atoms

    atoms = _atoms()[3:]
    return MoleculeConfig(
        "pyridine", [a for a, _ in atoms], [x.tolist() for _, x in atoms], 0, 6, 6, basis
    )


def _files(recorder: Recorder, base: dict[str, Path]) -> list[str]:
    """Return the entries of the temporary and the current directory."""
    return sorted(recorder.label(p) for n in ("<tmp>", "<cwd>") for p in base[n].rglob("*"))


def _call(form: str, base: dict[str, Path], out: Path) -> dict:
    """Run one successful call and record its side effects."""
    from q2m3.interfaces.embedded_frame import ActiveSpaceSpec
    from q2m3.sqd import run_sqd_embedded
    from q2m3.sqd.config import LUCJConfig
    from q2m3.sqd.embedded_contract import write_embedded_result

    model, solver = form.split("-")
    qm, environment = _pyridine("6-31g*"), _environment(8)
    options = {}
    if solver == "sqd":
        options = {"seed": 0, "allow_partial_subspace": True, "lucj": LUCJConfig(shots=2000)}
    recorder = Recorder(base)
    with recorder.recording():
        result = run_sqd_embedded(
            qm,
            active=ActiveSpaceSpec.contiguous(6, 6),
            environment=environment,
            model=model,
            frame="relaxed",
            solver=solver,
            **options,
        )
    left = _files(recorder, base)
    document = out.with_name("document.json")
    write_embedded_result(result, document)
    content = json.loads(document.read_text(encoding="utf-8"))
    record = {"events": recorder.lines(), "left": left, "layout": document_layout(content)}
    return record | {"document": content}


def _raised(**options) -> list[str] | str:
    """Return the names of the exception type and its bases, or ``RETURNED``."""
    from q2m3.interfaces.embedded_frame import ActiveSpaceSpec
    from q2m3.molecule import MoleculeConfig
    from q2m3.sqd import run_sqd_embedded

    h2 = MoleculeConfig("h2", ["H", "H"], [[0, 0, 0], [0, 0, 0.74]], 0, 2, 2, "sto-3g")
    arguments = {
        "qm": h2,
        "active": ActiveSpaceSpec.contiguous(2, 2),
        "environment": _environment(2),
        "model": "point_charge",
        "frame": "relaxed",
        "solver": "casci",
    } | options
    try:
        run_sqd_embedded(arguments.pop("qm"), **arguments)
    except Exception as error:
        return [f"{c.__module__}.{c.__qualname__}" for c in type(error).__mro__[:-1]]
    return RETURNED


def _raise_static() -> dict:
    """Trigger every documented exception that needs no polarizable-embedding backend."""
    import ffsim
    import numpy as np
    from pyscf import scf

    from q2m3.interfaces.embedded_frame import ActiveSpaceSpec, IntegralSpec
    from q2m3.sqd.config import LUCJConfig, ReferenceConfig

    vacuum = {"model": None, "environment": None, "frame": "vacuum"}
    large = {"qm": _pyridine("cc-pvtz"), "active": ActiveSpaceSpec.contiguous(6, 6)}
    raised = {
        "periodic cell": _raised(cell=object()),
        "unknown frame": _raised(frame="other"),
        "frame loss without a model": _raised(**vacuum, report_frame_loss=True),
        "seed without sampling": _raised(seed=1),
        "unknown auxiliary basis": _raised(integrals=IntegralSpec.density_fitting("nope")),
        "too many orbitals": _raised(**large),
        "partial subspace": _raised(solver="sqd", lucj=LUCJConfig(shots=1)),
        "wall budget": _raised(solver="sqd", reference=ReferenceConfig(wall_budget_s=1e-3)),
        "memory budget": _raised(solver="sqd", reference=ReferenceConfig(rss_budget_mb=1.0)),
    }
    with mock.patch.object(scf.hf.SCF, "max_cycle", 1):
        raised["frame SCF"] = _raised()
    with mock.patch.dict(sys.modules, {"pyscf.solvent.pol_embed": None}):
        raised["missing backend"] = _raised(model="pe")
    # The pool cannot be stopped, so this case is the last one.
    ffsim.apply_diag_coulomb_evolution(
        np.full(4, 0.5, dtype=complex), np.zeros((2, 2)), 0.0, 2, (1, 1)
    )
    raised["started thread pool"] = _raised(solver="sqd")
    return raised


def _raise_pe() -> dict:
    """Trigger the exceptions of the polarizable frame and loop."""
    from pyscf import scf

    from q2m3.sqd import embedded

    real, seen = embedded.embedded_step, []

    def drifting_step(problem, d_in, determinants=None):
        """Real step with an energy that changes by 1 Ha per call. Only the first one samples."""
        if determinants is None and problem.solver == "sqd" and seen:
            determinants = seen[0].determinants
        out = real(problem, d_in, determinants)
        seen.append(replace(out, e_total=out.e_total + len(seen)))
        return seen[-1]

    raised = {"induced dipoles": _raised(model="pe", pe_options={"maxiter": 1})}
    with mock.patch.object(scf.hf.SCF, "max_cycle", 1):
        raised["frame SCF"] = _raised(model="pe")
    for solver in ("casci", "sqd"):
        seen.clear()
        options = {"allow_partial_subspace": True} if solver == "sqd" else {}
        with mock.patch.object(embedded, "embedded_step", drifting_step):
            raised[f"{solver} loop"] = _raised(model="pe", solver=solver, **options)
    return raised


def _write_and_delete(name: str) -> None:
    Path(name).write_text("x")
    os.remove(name)
    thread = threading.Thread(target=int)
    thread.start()
    thread.join()


def _forms(base: dict[str, Path]) -> dict:
    """Open files, and start processes and threads, in each form that a caller can use."""
    recorder = Recorder(base)
    with recorder.recording():
        for name, mode in (("w", "w"), ("a", "a"), ("x", "x"), ("w", "r+"), ("w", "r"), ("w", "w")):
            open(name, mode).close()
        os.close(os.open("low", os.O_WRONLY | os.O_CREAT))
        os.remove("low")
        Path(f"log.{os.getpid()}").write_text("x")
        Path(os.devnull).write_text("x")
        os.mkdir("sub")
        os.replace("a", "b")
        with tempfile.TemporaryDirectory(prefix="q2m3_pe_") as directory:
            Path(directory, "inner.txt").write_text("x")
        for name in ("abcd1234", "manifest"):
            Path(base["<tmp>"], name).write_text("x")
        _write_and_delete("gone")
        subprocess.run(["true"], check=True)
        worker = multiprocessing.get_context("fork").Process(
            target=_write_and_delete, args=("worker",)
        )
        worker.start()
        worker.join()
    return {"events": recorder.lines(), "left": _files(recorder, base)}


def _loop_outside(problem, determinants=None):
    """Loop that does not use the executor. Its step is a function called ``iterate``."""
    from q2m3.sqd import embedded

    def iterate(d_in):
        return embedded.embedded_step(problem, d_in, determinants)

    d_ins, outputs = [embedded._reference_density(problem)], []
    while True:
        outputs.append(iterate(d_ins[-1]))
        record = embedded._StageRecord(tuple(d_ins), tuple(outputs))
        if embedded._stage_converged(record):
            return record, True
        d_ins.append(outputs[-1].d_out)


def _executed(form: str) -> dict:
    """Run one form and find the executor on the stack of each step.

    ``stages`` has the label, the status, the number of steps and the number of step calls for
    each call of the executor. ``outside`` is the number of step calls that it does not make.
    """
    import checkpoint_worker as worker

    from q2m3 import tcsir
    from q2m3.sqd import embedded

    changes = {"_run_stage": _loop_outside} if form == "loop outside" else {}
    form = "polarizable" if changes else form
    execute, step = tcsir.Execution.iterate, worker.scripted_step(form)
    stages, outside = [], []

    def iterate(self, label, *arguments, **options):
        stages.append(entry := [label, None, 0, 0])
        steps, status = execute(self, label, *arguments, **options)
        entry[1:3] = status, len(steps)
        return steps, status

    def watched(*arguments):
        frame = sys._getframe(1)
        while frame and frame.f_code is not execute.__code__:
            frame = frame.f_back
        if frame:
            stages[-1][3] += 1
        else:
            outside.append(None)
        return step(*arguments)

    options = worker.arguments_of(form)
    with (
        mock.patch.object(tcsir.Execution, "iterate", iterate),
        mock.patch.multiple(embedded, embedded_step=watched, **changes),
    ):
        embedded.run_sqd_embedded(options.pop("qm"), **options)
    return {"stages": stages, "outside": len(outside)}


def _unconverged(form: str) -> dict:
    """Make one call without and one with a checkpoint, then read the steps of the checkpoint."""
    import checkpoint_worker as worker

    from q2m3.sqd import embedded_checkpoint

    step, energies = worker.real_step, []

    def recorded(*arguments):
        output = step(*arguments)
        energies.append(output.e_total)
        return output

    plain, _ = worker.outcome(form)
    with mock.patch.object(worker, "real_step", recorded):
        checkpointed, _ = worker.outcome(form, Path("run"))
    read = {
        frame: {
            "status": record.status,
            "detail": record.head["detail"],
            "stages": [
                [s.status, [step.output.e_total for step in s.steps]] for s in record.stages
            ],
        }
        for frame, record in embedded_checkpoint.read_embedded_checkpoint("run").items()
    }
    return {"errors": [plain, checkpointed], "energies": energies, "read": read}


def _saved_steps(place: Path) -> dict | None:
    """Return the number of steps of each frame, or None without a checkpoint."""
    from q2m3.sqd.embedded_checkpoint import read_embedded_checkpoint

    if not place.exists():
        return None
    held = read_embedded_checkpoint(place)
    return {frame: sum(len(s.steps) for s in r.stages) for frame, r in held.items()}


def _simultaneous() -> dict:
    """Make three different calls in three threads. They meet in their first two steps."""
    import checkpoint_worker as worker

    from q2m3.sqd import embedded, embedded_checkpoint

    calls = {
        "default": ("casci", "relaxed", embedded.run_sqd_embedded),
        "first": ("hf", "relaxed", embedded_checkpoint.run_sqd_embedded_checkpointed),
        "second": ("casci", "vacuum", embedded_checkpoint.run_sqd_embedded_checkpointed),
    }
    step, meeting = embedded.embedded_step, threading.Barrier(len(calls), timeout=120)
    counts, changed, found = Counter(), set(), {}

    def run(name: str, function, *place):
        options = worker.arguments_of("polarizable")
        options |= {"solver": calls[name][0], "frame": calls[name][1]}
        try:
            return function(*place, options.pop("qm"), **options)
        except Exception as error:
            meeting.abort()
            return f"{type(error).__name__}: {error}"

    def counted(*arguments):
        counts[threading.current_thread().name] += 1
        return step(*arguments)

    def met(*arguments):
        if counts[threading.current_thread().name] < 2:
            meeting.wait()
        # Python itself adds a registry when the module shows a warning.
        new = {n for n, v in vars(embedded).items() if names.get(n) is not v}
        changed.update(name for name in new if not name.startswith("__"))
        return counted(*arguments)

    def run_in_thread(name: str) -> None:
        place = () if name == "default" else (Path(name),)
        found[name] = run(name, calls[name][2], *place)

    alone = {}
    with mock.patch.object(embedded, "embedded_step", counted):
        for name in calls:
            before = counts["MainThread"]
            alone[name] = run(name, embedded.run_sqd_embedded), counts["MainThread"] - before
    with mock.patch.object(embedded, "embedded_step", met):
        names = dict(vars(embedded))
        threads = [threading.Thread(target=run_in_thread, args=(n,), name=n) for n in calls]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    answer = {
        name: {
            "errors": [r if isinstance(r, str) else None for r in (result, found[name])],
            "differences": worker.differences(result, found[name], worker.CALL_TIMES),
            "steps": [steps, counts[name]],
            "saved": _saved_steps(Path(name)),
        }
        for name, (result, steps) in alone.items()
    }
    files = sorted(path.name for path in Path().iterdir())
    return {"calls": answer, "changed names": sorted(changed), "files": files}


def _stopped() -> dict:
    """Stop a checkpointed call in its second step, and then make the default call."""
    import checkpoint_worker as worker

    def default(name: str) -> list:
        before = worker.files(Path(name))
        result, calls = worker.outcome("polarizable")
        error = result if isinstance(result, str) else None
        return [error, calls, worker.files(Path(name)) == before]

    answers = {"alone": default("alone")}
    for error in (KeyboardInterrupt, SystemExit, ValueError):

        def stop(error=error):
            raise error

        name = error.__name__
        try:
            worker.outcome("polarizable", Path(name), 1, stop)
        except SystemExit:
            pass
        assert list(Path(name).rglob("*.step"))
        answers[name] = default(name)
    return answers


def _main(form: str, root: Path) -> None:
    import q2m3

    source = Path(q2m3.__file__)
    base = {
        "<tmp>": root / "tmp",
        "<cwd>": root / "cwd",
        "<src>": source.parents[1],
        "<home>": Path.home(),
    }
    out = root / "record.json"
    if form == "forms":
        record = _forms(base)
    elif form in CALLS:
        record = _call(form, base, out)
    elif form == "simultaneous":
        record = _simultaneous()
    elif form == "stopped":
        record = _stopped()
    elif ":" in form:
        function, form = form.split(":")
        record = {"executed": _executed, "unconverged": _unconverged}[function](form)
    else:
        record = {"static": _raise_static, "pe": _raise_pe}[form]()
    out.write_text(json.dumps({"source": str(source), "record": record}), encoding="utf-8")


# Functions of the test process.


@cache
def record_of(form: str) -> dict:
    """Run this file for ``form`` in a new interpreter that loads the same source tree."""
    import q2m3

    source = Path(q2m3.__file__)
    # Coverage and PySCF settings of the caller would add or move files.
    kept = {k: v for k, v in os.environ.items() if not k.startswith(("COV", "PYSCF_"))}
    with tempfile.TemporaryDirectory(prefix="contract-") as name:
        root = Path(name).resolve()
        for directory in ("tmp", "cwd"):
            (root / directory).mkdir()
        added = {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join([str(source.parents[1]), str(REPO)]),
            "TMPDIR": str(root / "tmp"),
        }
        process = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), form, str(root)],
            cwd=root / "cwd",
            env=kept | added,
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert process.returncode == 0, process.stderr[-3000:]
        answer = json.loads((root / "record.json").read_text(encoding="utf-8"))
    assert answer["source"] == str(source)
    return answer["record"]


def snapshot() -> dict:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
    )
    calls = {form: record_of(form) for form in CALLS}
    return {
        "commit": head.stdout.strip(),
        "signature": signature(),
        "result_fields": result_fields(),
        "exceptions": {group: record_of(group) for group in RAISING},
        "documents": {form: record["layout"] for form, record in calls.items()},
        "side_effects": {
            form: {name: record[name] for name in ("events", "left")}
            for form, record in calls.items()
        },
    }


def _leaves(node, path: str = "") -> dict:
    """Map the path of each single value of a document to the value."""
    if not isinstance(node, dict | list):
        return {path: node}
    items = node.items() if isinstance(node, dict) else enumerate(node)
    return {p: v for key, item in items for p, v in _leaves(item, f"{path}/{key}").items()}


def _agree(a, b) -> bool:
    """Compare two values. Floats can differ by 1e-10, and NaN never agrees."""
    if type(a) is not type(b):
        return False
    return abs(a - b) <= 1e-10 if type(a) is float else a == b


def _old_names(text: str) -> set[str]:
    """Return the old names in the text, comments included, and in each string of the syntax tree.

    The tree joins the parts of a string and normalizes the letters of an identifier.
    """
    found = set(OLD_NAME.findall(text))
    for node in ast.walk(ast.parse(text)):
        for _, value in ast.iter_fields(node):
            for item in value if isinstance(value, list) else [value]:
                if isinstance(item, str):
                    found.update(OLD_NAME.findall(item))
    return found


@pytest.fixture(scope="module")
def recorded() -> dict:
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def _needs_backend(form: str) -> None:
    if form.startswith("pe"):
        pytest.importorskip("cppe")


def test_signature_matches_snapshot(recorded) -> None:
    assert _text(signature()) == _text(recorded["signature"])


def test_result_fields_match_snapshot(recorded) -> None:
    from q2m3.sqd.embedded_contract import RESULT_FIELDS

    assert result_fields() == recorded["result_fields"]
    assert list(RESULT_FIELDS) == recorded["result_fields"]


@pytest.mark.parametrize("form", CALLS)
def test_document_layout_matches_snapshot(recorded, form) -> None:
    _needs_backend(form)
    assert _text(record_of(form)["layout"]) == _text(recorded["documents"][form])


@pytest.mark.parametrize("solver", ["casci", "sqd"])
def test_archived_document_has_snapshot_layout(recorded, solver) -> None:
    from q2m3.sqd.embedded_contract import read_embedded_result

    document = read_embedded_result(FIXTURES / f"embedded_v1_{solver}.json")
    assert _text(document_layout(document)) == _text(recorded["documents"][f"pe-{solver}"])
    assert document["schema_version"] == "embedded.result.v1"
    inputs = document["input"]
    assert (inputs["model"], inputs["frame"], inputs["solver"]) == ("pe", "relaxed", solver)
    assert len(inputs["environment"]["molecules"]) == 8
    if solver == "sqd":
        assert inputs["lucj"] == {"n_reps": 2, "shots": 2000, "interaction_pairs": None}
        assert (inputs["seed"], inputs["allow_partial_subspace"]) == (0, True)


@pytest.mark.parametrize("group", RAISING)
def test_call_raises_recorded_exceptions(recorded, group) -> None:
    _needs_backend(group)
    assert _text(record_of(group)) == _text(recorded["exceptions"][group])


def test_snapshot_covers_every_documented_exception(recorded) -> None:
    from q2m3.sqd import run_sqd_embedded

    section = inspect.getdoc(run_sqd_embedded).split("Raises:\n")[1]
    documented = set(re.findall(r"^ {4}(\w+): ", section, re.MULTILINE))
    names = [bases[0] for group in recorded["exceptions"].values() for bases in group.values()]
    assert {name.rsplit(".", 1)[1] for name in names} == documented


@pytest.mark.parametrize("form", CALLS)
def test_call_writes_only_recorded_files(recorded, form) -> None:
    """Also covers the started processes and threads, and files that the call deletes."""
    _needs_backend(form)
    actual = {name: record_of(form)[name] for name in ("events", "left")}
    assert _text(actual) == _text(recorded["side_effects"][form])


def test_recorder_lists_every_form() -> None:
    """The recorder must see each way to write, also in a worker and when the file is gone."""
    record = record_of("forms")
    assert record["events"] == [
        "caller mkdir by script <cwd>/sub x 1",
        "caller mkdir by script <tmp>/q2m3_pe_* x 1",
        "caller open by script <cwd>/a WRONLY|CREAT|APPEND x 1",
        "caller open by script <cwd>/gone WRONLY|CREAT|TRUNC x 1",
        "caller open by script <cwd>/log.<pid> WRONLY|CREAT|TRUNC x 1",
        "caller open by script <cwd>/low WRONLY|CREAT x 1",
        "caller open by script <cwd>/w RDWR x 1",
        "caller open by script <cwd>/w WRONLY|CREAT|TRUNC x 2",
        "caller open by script <cwd>/x WRONLY|CREAT|EXCL x 1",
        "caller open by script <tmp>/* WRONLY|CREAT|TRUNC x 2",
        "caller open by script <tmp>/q2m3_pe_*/inner.txt WRONLY|CREAT|TRUNC x 1",
        "caller process by script x 2",
        "caller rename by script <cwd>/a <cwd>/b x 1",
        "caller thread by script x 1",
        "worker open by script <cwd>/worker WRONLY|CREAT|TRUNC x 1",
        "worker thread by script x some",
    ]
    assert record["left"] == [
        "<cwd>/b",
        "<cwd>/log.<pid>",
        "<cwd>/sub",
        "<cwd>/w",
        "<cwd>/x",
        "<tmp>/*",
        "<tmp>/*",
    ]


def test_old_loop_names_are_absent() -> None:
    """The package has one self-consistent loop."""
    import q2m3

    files = sorted(Path(q2m3.__file__).parent.rglob("*.py"))
    assert len(files) > 0
    found = {}
    for path in files:
        names = _old_names(path.read_text(encoding="utf-8")) | _old_names(repr(path.stem))
        if names:
            found[path.name] = names
    assert found == {}


@pytest.mark.parametrize("name", [*OLD_NAMES, "_program_s1", "_embedded_s1"])
@pytest.mark.parametrize(
    "form",
    [
        "def {}(): pass",
        "class {}: pass",
        "{} = 1",
        "def f({}): pass",
        "f({}=1)",
        "def f():\n    global {}",
        "embedded.{}(1)",
        "# {}",
        'def f():\n    """Call ``{}``."""',
        "setattr(embedded, '{}', 1)",
        "import q2m3.sqd.{}",
        "from q2m3.sqd import {}",
        "from q2m3.sqd.{} import a",
        "from .{} import a",
        "from q2m3.sqd import a as {}",
        "importlib.import_module('q2m3.sqd.{}')",
        "__import__('q2m3.sqd.{}')",
    ],
)
def test_name_search_finds_each_form(form, name) -> None:
    assert _old_names(form.format(name)) == {name}


@pytest.mark.parametrize(
    "text",
    ["setattr(embedded, '_run_' 'loop', 1)", "embedded._run_loo\N{MATHEMATICAL BOLD SMALL P}"],
)
def test_name_search_reads_the_syntax_tree(text) -> None:
    """The text alone does not show these forms."""
    assert OLD_NAME.findall(text) == []
    assert _old_names(text) == {"_run_loop"}


def test_name_search_accepts_other_names() -> None:
    names = ("_run_program", "_run_stage", "is_converged", "_iterate_all", "_not_converged_yet")
    for name in (*names, "iterate", "s1", "_s10", "_s1_state"):
        assert _old_names(f"{name} = '{name}'  # {name}") == set()


@pytest.mark.parametrize("form", STAGES)
def test_every_step_runs_in_the_executor(form) -> None:
    """Each step call is one step of the executor. A loop inside one step gives other numbers."""
    pytest.importorskip("cppe")
    record = record_of(f"executed:{form}")
    assert record["outside"] == 0
    assert [stage[:2] for stage in record["stages"]] == STAGES[form]
    steps, calls = zip(*(stage[2:] for stage in record["stages"]), strict=True)
    assert steps == calls
    assert min(steps) > 0 and (max(steps) == 1) == (form in ONE_STEP)


def test_step_outside_the_executor_is_reported() -> None:
    """The search for the executor compares code and not names."""
    pytest.importorskip("cppe")
    record = record_of("executed:loop outside")
    assert record["stages"] == []
    assert record["outside"] > 1


@pytest.mark.parametrize("solver, steps", [("casci", 3), ("sqd", 2)])
def test_new_call_agrees_with_the_archived_document(solver, steps) -> None:
    """The archive comes from the removed loop, so it also shows a changed stopping rule.

    The sampling result is not compared, because it holds the memory and the times of the host.
    """
    pytest.importorskip("cppe")
    archived = json.loads((FIXTURES / f"embedded_v1_{solver}.json").read_text(encoding="utf-8"))
    kept = archived.keys() - {"wall_s", "timings_s", "versions", "sqd_result"}
    new = record_of(f"pe-{solver}")["document"]
    assert [len(stage["energies"]) for stage in new["history"]] == [steps]
    expected, actual = (_leaves({key: d[key] for key in kept}) for d in (archived, new))
    assert expected.keys() == actual.keys()
    assert {p: (v, actual[p]) for p, v in expected.items() if not _agree(v, actual[p])} == {}


@pytest.mark.parametrize("form, stages", [("oscillates", 1), ("stages, first set oscillates", 2)])
def test_unconverged_call_can_be_read(form, stages) -> None:
    """The exception ends the call, but the checkpoint holds the reason and all the steps."""
    pytest.importorskip("cppe")
    record = record_of(f"unconverged:{form}")
    plain, checkpointed = record["errors"]
    assert plain == checkpointed
    assert plain.startswith("PELoopConvergenceError: ")
    energies = record["energies"]
    assert len(energies) == 15 * stages and len(set(energies)) > 1
    assert record["read"] == {
        "relaxed": {
            "status": "max_steps",
            "detail": plain,
            "stages": [["max_steps", energies[15 * n :][:15]] for n in range(stages)],
        }
    }


def test_simultaneous_calls_are_independent() -> None:
    """A default call and two checkpointed calls run at the same time in one process."""
    pytest.importorskip("cppe")
    record = record_of("simultaneous")
    for name, call in record["calls"].items():
        assert (name, call["errors"], call["differences"]) == (name, [None, None], [])
        alone, together = call["steps"]
        assert (name, together) == (name, alone) and alone > 1
        frame = {"first": "relaxed", "second": "vacuum"}.get(name)
        assert (name, call["saved"]) == (name, {frame: alone} if frame else None)
    assert record["files"] == ["first", "second"]
    assert record["changed names"] == []


def test_default_call_after_a_stopped_call_is_independent() -> None:
    """The default call makes all its steps, and it does not touch the checkpoint."""
    pytest.importorskip("cppe")
    record = record_of("stopped")
    error, calls, unchanged = alone = record.pop("alone")
    assert (error, unchanged) == (None, True) and calls > 1
    assert record == dict.fromkeys(("KeyboardInterrupt", "SystemExit", "ValueError"), alone)


def _project_errors() -> list[type[Exception]]:
    """Exception classes of the package, in an order that does not depend on earlier imports.

    A module counts when the name of a base class in it ends with Error, Exception or Warning.
    """
    import q2m3

    root = Path(q2m3.__file__).parent
    base = re.compile(r"^class \w+\([^)]*(?:Error|Exception|Warning)\b", re.M)
    modules = {
        ".".join(path.relative_to(root.parent).with_suffix("").parts)
        for path in root.rglob("*.py")
        if base.search(path.read_text(encoding="utf-8"))
    }
    for name in modules:
        importlib.import_module(name)
    found, todo = set(), [Exception]
    while todo:
        new = set(todo.pop().__subclasses__()) - found
        found |= new
        todo += new
    return sorted(
        (cls for cls in found if cls.__module__ in modules),
        key=lambda cls: (cls.__module__, cls.__qualname__),
    )


def pytest_generate_tests(metafunc) -> None:
    """Give cases for each exception class. An import at the top would also run in scripts."""
    if "project_error" in metafunc.fixturenames:
        from q2m3.interfaces.polarizable_embedding import InducedDipoleConvergenceError
        from q2m3.sqd import exceptions
        from q2m3.tcsir import TcsirError

        errors = _project_errors()
        known = {cls for cls in vars(exceptions).values() if isinstance(cls, type)}
        assert known and known | {TcsirError, InducedDipoleConvergenceError} <= set(errors)
        errors.remove(InducedDipoleConvergenceError)
        metafunc.parametrize("project_error", errors, ids=lambda cls: cls.__name__)


@pytest.mark.parametrize("n_before", [18, 19, 20])
def test_rerun_raises_each_project_error(monkeypatch, project_error, n_before) -> None:
    """Only the dipole error is a reason without a sensitivity. For example, a resource limit
    in any of the 3 steps of the diagnostic rerun must reach the caller."""
    from tests.sqd.test_embedded import _run_sqd, _two_phase_step

    arguments = ("locked", "scripted") if project_error.__name__ == "TcsirError" else ("scripted",)
    step, raised = _two_phase_step(), project_error(*arguments)

    def failing_rerun(problem, d_in, determinants=None):
        if len(step.d_ins) == n_before:
            raise raised
        return step(problem, d_in, determinants)

    with pytest.raises(project_error) as info:
        _run_sqd(monkeypatch, failing_rerun)
    assert info.value is raised
    assert len(step.d_ins) == n_before


def test_second_stage_error_has_its_own_numbers(monkeypatch) -> None:
    """The last step differs from the earlier steps of its stage and from the first stage.

    The first stage ends with |dE| = 0.1 Ha and dD = 0.01.
    """
    from q2m3.sqd.exceptions import PELoopConvergenceError
    from tests.sqd.test_embedded import _run_sqd, _two_phase_step

    energies = [-1.0, -1.3] * 7 + [-1.5]
    shifts = [0.01, 0.05] * 7 + [0.02]
    with pytest.raises(PELoopConvergenceError) as info:
        _run_sqd(monkeypatch, _two_phase_step(first=(energies, shifts)))
    assert str(info.value) == (
        "The SQD embedded loop on the first sampled set did not converge in 15 steps: "
        "last |dE| = 2.000e-01 Ha, last dD = 3.000e-02"
    )


def test_rerun_reason_has_the_text_of_the_error(monkeypatch) -> None:
    from tests.sqd.test_embedded import _run_sqd, _two_phase_step

    loop = _run_sqd(monkeypatch, _two_phase_step(fail_at=18))
    assert loop.freeze_sensitivity_reason == (
        "The rerun on the last sampled set raised InducedDipoleConvergenceError: scripted"
    )


def test_reason_of_an_unconverged_rerun_has_its_numbers(monkeypatch) -> None:
    """The earlier steps of the rerun have |dE| = 0.4 Ha, and dD = 0.02 after the first step."""
    from tests.sqd.test_embedded import _run_sqd, _two_phase_step

    energies = [-2.5, -2.9] * 7 + [-2.4]
    shifts = [0.03, 0.01] * 7 + [0.025]
    loop = _run_sqd(monkeypatch, _two_phase_step(last=(energies, shifts)))
    assert loop.freeze_sensitivity_reason == (
        "The rerun on the last sampled set did not converge in 15 steps: "
        "last |dE| = 5.000e-01 Ha, last dD = 1.500e-02"
    )


@pytest.mark.parametrize("solver, n_steps", [("casci", 3), ("sqd", 21)])
def test_call_releases_its_steps(monkeypatch, solver, n_steps) -> None:
    """The memory of a process must not grow with the number of calls."""
    from tests.sqd.test_embedded import ScriptedStep, _run, _run_sqd, _two_phase_step

    if solver == "casci":
        run, step = _run, ScriptedStep([-1.0, -1.001, -1.001], [1e-2, 1e-3, 1e-3])
    else:
        run, step = _run_sqd, _two_phase_step()
    kept = []

    def watched(problem, d_in, determinants=None):
        output = step(problem, d_in, determinants)
        step.outputs.clear()
        kept.append((weakref.ref(d_in), weakref.ref(output)))
        return output

    result = run(monkeypatch, watched)
    # The result holds the first step, so the references show the objects of the loop.
    assert [reference() is None for reference in kept[0]] == [False, False]
    del result
    gc.collect()
    assert [[reference() is None for reference in pair] for pair in kept] == [
        [True, True]
    ] * n_steps


@pytest.mark.parametrize("converges", [True, False])
def test_repeated_calls_do_not_use_more_memory(converges) -> None:
    """Weak references do not show a copy that stays in memory.

    Without a leak, 200 calls add about 20 kB of interpreter caches. One density array for
    each call adds more than 57 kB.
    """
    from q2m3.sqd.exceptions import PELoopConvergenceError
    from tests.sqd.test_embedded import (
        FIRST_SET_CONVERGES,
        OSCILLATING,
        _run_sqd,
        _two_phase_step,
    )

    def call() -> bool:
        step = _two_phase_step(first=FIRST_SET_CONVERGES if converges else OSCILLATING)
        with pytest.MonkeyPatch.context() as patch:
            try:
                _run_sqd(patch, step)
            except PELoopConvergenceError:
                return False
        return True

    assert call() == converges
    tracemalloc.start()
    try:
        call()
        gc.collect()
        before = tracemalloc.get_traced_memory()[0]
        for _ in range(200):
            call()
        gc.collect()
        growth = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
    assert growth < 50_000


if __name__ == "__main__":
    if sys.argv[1] == "snapshot":
        print(json.dumps(snapshot(), indent=1))
    else:
        _main(sys.argv[1], Path(sys.argv[2]))
