# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Recorded contract of ``run_sqd_embedded``: signature, document, exceptions and side effects.

The snapshot records the behavior of one commit. It shows that the behavior did not
change, not that it is correct. Each numerical call runs in a new interpreter: this file
is then a script, and an audit hook records the opened files, processes and threads.

C code raises no audit event. The record therefore misses files that only the HDF5
library opens, and the threads of OpenMP and of the ffsim pool.

Print a new snapshot with ``python tests/sqd/test_embedded_migration.py snapshot``.
"""

from __future__ import annotations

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
    layout = document_layout(json.loads(document.read_text(encoding="utf-8")))
    return {"events": recorder.lines(), "left": left, "layout": layout}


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


if __name__ == "__main__":
    if sys.argv[1] == "snapshot":
        print(json.dumps(snapshot(), indent=1))
    else:
        _main(sys.argv[1], Path(sys.argv[2]))
