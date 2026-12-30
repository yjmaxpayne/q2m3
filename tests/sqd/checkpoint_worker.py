# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Calls of the checkpointed workflow. ``test_embedded_checkpoint.py`` runs them in new processes.

The reference is ``run_sqd_embedded`` without a checkpoint, with the same input and the same steps.
Usage: ``python checkpoint_worker.py <function> <directory> [arguments]``. The last line is JSON.
"""

from __future__ import annotations

import json
import os
import re
import signal
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from unittest import mock

import numpy as np
from test_embedded_checkpoint import (
    EDITS,
    NO_SAMPLING,
    VACUUM,
    _archived_result,
    _moved,
    _pyridine,
    _two_waters,
    differences,
)

from q2m3 import tcsir
from q2m3.interfaces.embedded_frame import ActiveSpaceSpec, IntegralSpec
from q2m3.molecule import MoleculeConfig
from q2m3.sqd import embedded, embedded_contract
from q2m3.sqd import embedded_checkpoint as checkpoint
from q2m3.sqd.config import LUCJConfig
from q2m3.sqd.embedded_contract import read_embedded_result, write_embedded_result

BASE = {
    "qm": _pyridine(),
    "active": ActiveSpaceSpec.contiguous(4, 4),
    "environment": _two_waters(),
    "model": "pe",
    "frame": "relaxed",
    "solver": "casci",
}
SAMPLING = {
    "solver": "sqd",
    "lucj": LUCJConfig(shots=200),
    "seed": 3,
    "allow_partial_subspace": True,
}
FORMS = {
    "vacuum": {**VACUUM, "solver": "hf"},
    "hydrogen": {
        **VACUUM,
        "qm": MoleculeConfig("H2", ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], 0, 2, 2),
        "active": ActiveSpaceSpec.contiguous(2, 2),
    },
    "polarizable": {},
    "point charges": {
        "model": "point_charge",
        "integrals": IntegralSpec.density_fitting("def2-universal-jkfit"),
    },
    "frame loss": {"frame": "vacuum", "report_frame_loss": True},
    "sampled": SAMPLING,
    # The steps of the following forms come from ``scripted_step``.
    "stages": SAMPLING,
    "stages, last set fails": SAMPLING,
    "stages, last set oscillates": SAMPLING,
    "stages, first set oscillates": SAMPLING,
    "oscillates": {},
    "dipoles fail": {},
}
FIRST, LATER = ([3, 5, 6], [3, 5, 6, 9]), ([3, 5, 6, 9, 10], [3, 5, 6, 9])
CALL_TIMES = r"wall_s|timings_s|null_reasons\.timings_s\."
SAMPLER_COSTS = CALL_TIMES + r"|.*(wall_s|timings_s|_rss_mb|retained_mb|\.warnings)"

real_step = embedded.embedded_step


def arguments_of(form: str) -> dict:
    return {**BASE, **FORMS[form]}


def oscillating(problem, d_in, output):
    """Replace one density element. The next step then never has the same input."""
    start = embedded._reference_density(problem)[0, 0]
    d_out = output.d_out.copy()
    d_out[0, 0] = start + (1e-3 if d_in[0, 0] <= start else -1e-3)
    d_out.flags.writeable = False
    return replace(output, d_out=d_out)


def scripted_step(form: str):
    """Return a step that depends only on its input, so that a resume can repeat it.

    A step without a given set does not sample. It takes one of two sets and a stored sampling
    result. The first step has the set FIRST, all others have LATER.
    """
    first, later = (tuple(np.array(s) for s in pair) for pair in (FIRST, LATER))

    def step(problem, d_in, determinants=None):
        if form == "dipoles fail":
            raise embedded.InducedDipoleConvergenceError("no dipoles")
        if problem.solver != "sqd":
            return oscillating(problem, d_in, real_step(problem, d_in))
        if determinants is not None:
            output = real_step(problem, d_in, determinants)
            is_first = len(determinants[0]) == len(first[0])
            if form == "stages, last set fails" and not is_first:
                if np.array_equal(d_in, embedded._reference_density(problem)):
                    return output
                raise embedded.InducedDipoleConvergenceError("no dipoles")
            oscillates = {
                True: "stages, first set oscillates",
                False: "stages, last set oscillates",
            }
            return oscillating(problem, d_in, output) if form == oscillates[is_first] else output
        start = np.array_equal(d_in, embedded._reference_density(problem))
        output = oscillating(problem, d_in, real_step(problem, d_in, first if start else later))
        stored = replace(_archived_result(), warnings=("first",) if start else ("later",))
        return replace(output, sqd_result=stored)

    return step if form.startswith(("stages", "oscillates", "dipoles")) else real_step


def interrupt_this_process():
    raise KeyboardInterrupt


def kill_this_process(*args, **options):
    """End without any cleanup: no handler, no ``finally`` and no exit function runs."""
    os.kill(os.getpid(), signal.SIGKILL)


@contextmanager
def counted_steps(form: str, limit: int | None = None, stop=interrupt_this_process):
    """Count the calculated steps. Call ``stop`` when ``limit`` steps are complete."""
    step, calls = scripted_step(form), []

    def counted(*args):
        if len(calls) == limit:
            stop()
        calls.append(None)
        return step(*args)

    with mock.patch.object(embedded, "embedded_step", counted):
        yield calls


def outcome(
    form: str,
    root: Path | None = None,
    limit: int | None = None,
    stop=interrupt_this_process,
    **changes,
):
    """Return the result, or the text of the exception, and the number of calculated steps."""
    arguments = {**arguments_of(form), **changes}
    qm = arguments.pop("qm")
    with counted_steps(form, limit, stop) as calls:
        try:
            if root is None:
                found = embedded.run_sqd_embedded(qm, **arguments)
            else:
                found = checkpoint.run_sqd_embedded_checkpointed(root, qm, **arguments)
        except (Exception, KeyboardInterrupt) as error:
            reason = f" {error.reason}" if isinstance(error, tcsir.TcsirError) else ""
            found = f"{type(error).__name__}{reason}: {error}"
    return found, len(calls)


def files(root: Path) -> dict[str, bytes | None]:
    return {str(p): p.read_bytes() if p.is_file() else None for p in root.rglob("*")}


def records(root: Path) -> dict:
    return {
        frame: {
            "status": record.status,
            "detail": record.head["detail"],
            "stages": [[s.label, len(s.steps), s.status] for s in record.stages],
            "states": [sorted({n for step in s.steps for n in step.state}) for s in record.stages],
        }
        for frame, record in checkpoint.read_embedded_checkpoint(root).items()
    }


def last_step_differences(root: Path, result) -> list[str]:
    """Compare the main result with the steps that the reader returns."""
    stages = checkpoint.read_embedded_checkpoint(root)[result.frame].stages
    last = stages[len(result.history) - 1].steps[-1]
    found = differences(last.state["d_in"], result.density_in)
    pairs = {"d_out": "density_out", "e_total": "total_energy"}
    for name in ("e_solver", "determinants", "gamma", "d_out", "e_total", "components"):
        found += differences(getattr(last.output, name), getattr(result, pairs.get(name, name)))
    if result.solver == "sqd":
        sampled = stages[0].steps[result.sampled_iteration - 1].output.sqd_result
        found += differences(sampled, result.sqd_result)
    return found


def run(root: Path, form: str) -> dict:
    """Compare three calls: without a checkpoint, with a new one, and with the complete one."""
    names = dict(vars(embedded))
    plain, first, again = (outcome(form, place) for place in (None, root, root))
    # Python itself adds a registry when the module shows a warning.
    changed = [n for n, v in vars(embedded).items() if names.get(n) is not v and n[:2] != "__"]
    costs = SAMPLER_COSTS if form == "sampled" else CALL_TIMES
    arguments = arguments_of(form)
    problems, request = checkpoint._recipes(arguments.pop("qm"), **arguments)
    heads = {f: r.head for f, r in checkpoint.read_embedded_checkpoint(root).items()}
    answer = {
        "calls": [plain[1], first[1], again[1]],
        "differences": differences(plain[0], first[0], costs)
        + differences(first[0], again[0], CALL_TIMES),
        "changed names": changed,
        "records": records(root),
        "recipes": {f: [h["problem"], h["request"]] for f, h in heads.items()}
        == {f: [problem, request] for f, problem in problems.items()},
        "error": plain[0] if isinstance(plain[0], str) else None,
    }
    # An unexpected exception or a missing frame is in the answer already.
    texts = [isinstance(found, str) for found, _ in (plain, first, again)]
    if not any(texts) and first[0].frame in heads:
        answer["history"] = [len(stage.energies) for stage in plain[0].history]
        answer["last step"] = last_step_differences(root, first[0])
        times = again[0].timings_s
        answer["again"] = [times["solver"], times["reference_scf"]]
        answer["reason"] = plain[0].freeze_sensitivity_reason
    return answer


def interrupt(root: Path, form: str, *limits: str) -> list:
    """Stop before some steps, each time in a new directory, and continue."""
    plain, total = outcome(form)
    answers = []
    for limit in map(int, limits):
        place = root / str(limit)
        stopped, before = outcome(form, place, limit)
        statuses = [record["status"] for record in records(place).values()]
        result, after = outcome(form, place)
        found = differences(plain, result, CALL_TIMES) + last_step_differences(place, result)
        answers.append(
            [stopped, before, statuses.count("converged"), before + after - total, found]
        )
    return answers


def plain(root: Path, form: str) -> int:
    """Write the result of ``run_sqd_embedded`` without a checkpoint. Return its steps."""
    result, calls = outcome(form)
    write_embedded_result(result, root / "plain.json")
    return calls


def kill(root: Path, form: str, place: str, number: str, wait_s: str = "0") -> None:
    """Kill this process before the step with the number ``number``, which starts at 1.

    0: before the reference frame. More than the number of steps: after the complete call.
    Each solver call before that waits ``wait_s`` seconds.
    """
    solve, before = embedded._solve, int(number)

    def slow(*args):
        time.sleep(float(wait_s))
        return solve(*args)

    build = kill_this_process if before == 0 else embedded.build_frame
    with mock.patch.multiple(embedded, _solve=slow, build_frame=build):
        outcome(form, root / place, before - 1, kill_this_process)
    kill_this_process()


def entries(value, path: str = "") -> dict:
    """Return the single values of a document by path, with the path form of ``differences``."""
    if isinstance(value, dict):
        parts = [(f"{path}." if path else "") + key for key in value]
        pairs = zip(parts, value.values(), strict=True)
    elif isinstance(value, list | tuple):
        pairs = ((f"{path}[{number}]", item) for number, item in enumerate(value))
    else:
        return {path: value}
    return {p: v for part, item in pairs for p, v in entries(item, part).items()}


def distance(a, b, ignored: str) -> float:
    """Return the largest difference of two numbers. It is infinite when another value differs."""
    first, second = (
        {path: value for path, value in entries(x).items() if not re.match(ignored, path)}
        for x in (a, b)
    )
    if first.keys() != second.keys():
        return float("inf")
    pairs = [(value, second[path]) for path, value in first.items()]
    numbers = [abs(x - y) for x, y in pairs if type(x) is type(y) is float]
    same = all(x == y for x, y in pairs if not type(x) is type(y) is float)
    return max(numbers) if same and np.isfinite(numbers).all() else float("inf")


def resume(root: Path, form: str, place: str, edit: str = "none", package: str = "") -> dict:
    """Continue the run in ``place`` and compare the result file with the one of ``plain``.

    Before that, make the change ``edit`` in ``package``, the source that this process imported.
    """
    EDITS[edit](Path(package))
    before = files(root / place)
    start = time.perf_counter()
    result, calls = outcome(form, root / place)
    elapsed = time.perf_counter() - start
    if isinstance(result, str):
        return {"error": result, "calls": calls, "unchanged": files(root / place) == before}
    path = root / f"{place}.json"
    write_embedded_result(result, path)
    documents = [read_embedded_result(p) for p in (root / "plain.json", path)]
    costs = SAMPLER_COSTS if form == "sampled" else CALL_TIMES
    held = checkpoint.read_embedded_checkpoint(root / place)
    main = [step for stage in held[result.frame].stages for step in stage.steps]
    return {
        "error": None,
        "calls": calls,
        "differences": differences(*documents, costs) + last_step_differences(root / place, result),
        "distance": distance(*documents, costs),
        "energies": [document["total_energy"] for document in documents],
        "ends": {frame: [r.status, r.head["detail"]] for frame, r in held.items()},
        "threads": [s and s["threads"] for s in held[result.frame].head["sessions"]],
        "steps": [[step.session, step.wall_s] for step in main],
        "times": dict(result.timings_s),
        "reasons": {k: v for k, v in result.null_reasons.items() if k.startswith("timings_s.")},
        "wall": [result.wall_s, elapsed],
    }


def reseal(root: Path, place: str, change: str) -> list[str]:
    """Write a file of the run in ``place`` again with a valid digest. Return the changed arrays.

    nothing: the last step, with its own content.
    set: the last step becomes the step that starts the last stage of the run in ``full``. That
    stage uses another set with the same density.
    orbital: the frame gets another active virtual orbital, with the integrals for it.
    """
    folder, version = root / place / "relaxed", "tcsir.step.v1"
    path = (
        folder / "reference_frame.prepared" if change == "orbital" else max(folder.glob("*.step"))
    )
    meta, arrays = tcsir.read_sealed(path, version)
    new = dict(arrays)
    if change == "set":
        for source in sorted((root / "full" / "relaxed").glob("*.step")):
            other, content = tcsir.read_sealed(source, version)
            if (other["stage"], other["step"]) == (2, 0):
                meta, new = {**meta, "output": other["output"]}, content
    elif change == "orbital":
        from pyscf import ao2mo, gto

        qm, active = BASE["qm"], meta["output"]["active_indices"]
        mol = gto.M(atom=list(zip(qm.symbols, qm.coords, strict=True)), basis=qm.basis, verbose=0)
        new["mo_coeff"] = arrays["mo_coeff"].copy(order="K")
        last = active[-1]
        new["mo_coeff"][:, [last, last + 1]] = arrays["mo_coeff"][:, [last + 1, last]]
        integrals = ao2mo.kernel(mol, new["mo_coeff"][:, active], compact=False)
        new["h2"] = integrals.reshape(arrays["h2"].shape)
    tcsir.write_sealed(path, version, meta, new)
    return sorted(name for name in new if differences(arrays[name], new[name]))


def contraction(root: Path, form: str) -> dict:
    """Calculate the solver energy from the last saved step with integrals of PySCF.

    ``active_integrals`` has no part in this. The core density is what the active space leaves of
    the saved density.
    """
    from pyscf import ao2mo, fci, gto, scf

    from q2m3.interfaces.polarizable_embedding import pe_energy_operator

    result, _ = outcome(form, root)
    assert not isinstance(result, str), result
    saved = checkpoint.read_embedded_checkpoint(root)[result.frame].stages[-1].steps[-1]
    arguments, output, orbitals = arguments_of(form), saved.output, saved.state["active_coeff"]
    qm, environment = arguments["qm"], arguments["environment"]
    mol = gto.M(atom=list(zip(qm.symbols, qm.coords, strict=True)), basis=qm.basis, verbose=0)
    core = output.d_out - orbitals @ output.gamma @ orbitals.T
    fixed = scf.hf.get_hcore(mol)
    if environment is not None:
        potential = environment.pe_potential()
        fixed = fixed + pe_energy_operator(mol, potential, saved.state["d_in"], None)[1]
    field = scf.hf.get_veff(mol, core)
    constant = mol.energy_nuc() + np.sum(core * (fixed + field / 2))
    one = orbitals.T @ (fixed + field) @ orbitals
    size = len(one)
    two = ao2mo.restore(1, ao2mo.kernel(mol, orbitals), size)

    electrons = arguments["active"].n_electrons // 2
    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-12
    energy, vector = solver.kernel(one, two, size, (electrons, electrons), ecore=constant)
    pairs = solver.make_rdm12(vector, size, (electrons, electrons))[1]
    axis = tcsir.Axis("active orbital", size, "saved orbitals")
    zero = tcsir.EnergyZero("reference", "separate electrons and nuclei")

    def contracted(one, two):
        total = constant
        for factor, values, moment in ((1.0, one, output.gamma), (0.5, two, pairs)):
            axes, order = (axis,) * values.ndim, "chemist" if values.ndim == 4 else ""
            integrals = tcsir.Tensor("integrals", values, axes, "hartree", "PySCF", order, zero)
            density = tcsir.Tensor("density", moment, axes, "dimensionless", "solver", order)
            part = tcsir.contract(integrals, density, unit="hartree", quantity="solver energy")
            total += factor * float(part.data)
        return total

    swapped = [0, 2, 1, 3][:size] if size > 2 else [1, 0]
    found = contracted(one, two)
    return {
        "solver": found - output.e_solver,
        "result": found - result.e_solver,
        "independent solver": found - energy,
        "total": found - result.total_energy,
        "reordered": contracted(one, two.transpose(0, 2, 3, 1)) - output.e_solver,
        "swapped": contracted(one[np.ix_(swapped, swapped)], two) - output.e_solver,
    }


def change(root: Path) -> dict:
    """Change one input of a real calculation. Use the old directory, then a new one."""
    changes = {
        "nothing": {},
        "coordinates": {"qm": _moved(BASE["qm"])},
        "seed": {"seed": 4},
        "shots": {"lucj": LUCJConfig(shots=300)},
        "solver": {"solver": "casci", **NO_SAMPLING},
        "frame loss": {"report_frame_loss": True},
    }
    old = root / "old"
    outcome("sampled", old)
    answers = {}
    for name, changed in changes.items():
        before = files(old)
        found, calls = outcome("sampled", old, **changed)
        same = files(old) == before
        reason = found.split(":")[0] if isinstance(found, str) else None
        result, again = outcome("sampled", root / name, **changed)
        assert not isinstance(result, str), result
        steps = sum(s[1] for record in records(root / name).values() for s in record["stages"])
        answers[name] = [reason, calls, same, again == steps > 0]
    return answers


def unused(root: Path, case: str) -> list:
    """Run a program that does not give all its steps to the execution."""
    scope, current = tcsir.execution_scope, tcsir.current_execution

    @contextmanager
    def no_scope(subject, error):
        if case == "other frame" and subject.frame == "vacuum":
            with scope(subject, error) as execution:
                yield execution
        else:
            yield tcsir.Execution()

    class OneStep:
        """Give the first step to the execution, and calculate the others in memory."""

        def iterate(self, label, state, step, advance, stop, max_steps):
            steps, _ = current().iterate(label, state, step, advance, lambda _: True, 1)
            rest = lambda more: stop((*steps, *more))  # noqa: E731
            state = advance(steps[-1].state, steps[-1].output)
            more, status = tcsir.Execution().iterate(
                label, state, step, advance, rest, max_steps - 1
            )
            return (*steps, *more), status

    name, value = {
        "no scope": ("execution_scope", no_scope),
        "other frame": ("execution_scope", no_scope),
        "no step": ("current_execution", tcsir.Execution),
        "one step": ("current_execution", OneStep),
    }[case]
    with mock.patch.object(tcsir, name, value):
        found, calls = outcome("frame loss", root)
    return [found if isinstance(found, str) else "a result", calls > 0, records(root)]


def reject(root: Path) -> dict:
    """Fail after both loops have converged, then again without a writable record, then succeed."""
    from q2m3.interfaces import polarizable_embedding

    def details():
        return {f: [r["status"], r["detail"]] for f, r in records(root).items()}

    late = mock.patch.object(
        polarizable_embedding, "environment_polarization", side_effect=ValueError("late failure")
    )
    finish = tcsir.Execution.finish

    def full_disk(self, status, detail=None):
        if detail is not None:
            raise OSError("no space")
        finish(self, status, detail)

    answer = {}
    with late:
        answer["late"] = [outcome("frame loss", root)[0], details()]
        with mock.patch.object(tcsir.Execution, "finish", full_disk):
            answer["full disk"] = outcome("frame loss", root)[0]
    result, calls = outcome("frame loss", root)
    answer["retry"] = [isinstance(result, embedded.EmbeddedSQDResult), calls, details()]
    start = embedded._reference_density

    def other_start(problem):
        return start(problem) + (problem.frame == "relaxed")

    with mock.patch.object(embedded, "_reference_density", other_start):
        answer["other state"] = [outcome("frame loss", root)[0].split(":")[0], details()]
    return answer


def other(root: Path) -> list:
    """Use the directory of a relaxed frame for calls with another main frame."""
    outcome("oscillates", root)
    answers = []
    for changed in ({"frame": "vacuum"}, {"frame": "vacuum", "report_frame_loss": True}):
        before = files(root)
        found, calls = outcome("oscillates", root, **changed)
        answers.append([str(found).split(":")[0], calls, files(root) == before])
    return answers


def one_pass(root: Path) -> dict:
    """Give the molecules as an iterator, which a program can read only once."""
    first = FORMS["hydrogen"]["qm"]
    second = replace(first, coords=[[x + 4.0, y, z] for x, y, z in first.coords])
    answers = {}
    for name, parts in {"one molecule": [first], "two": [first, second]}.items():
        plain, ours, again = (
            outcome("hydrogen", place, qm=iter(parts)) for place in (None, root / name, root / name)
        )
        found = differences(plain[0], ours[0], CALL_TIMES)
        found += differences(ours[0], again[0], CALL_TIMES)
        answers[name] = [plain[1], ours[1], again[1], found]
    return answers


def restored(root: Path) -> dict:
    """End a call before its first step, and list the names of ``embedded`` that stay changed."""
    answers = {}
    for error in (KeyboardInterrupt, SystemExit, ValueError):

        def stop(error=error):
            raise error

        names = dict(vars(embedded))
        try:
            outcome("hydrogen", root / error.__name__, 0, stop)
        except SystemExit:
            pass
        answers[error.__name__] = [n for n, v in vars(embedded).items() if names.get(n) is not v]
    return answers


def repaired(root: Path) -> dict:
    """Break the file of one frame, call, repair it, and call again in the same process."""
    result, _ = outcome("frame loss", root)
    answers = {}
    for frame in ("vacuum", "relaxed"):
        path = root / frame / "execution.tcsir"
        content = path.read_bytes()
        path.write_bytes(content[:-1])
        broken, _ = outcome("frame loss", root)
        path.write_bytes(content)
        found, calls = outcome("frame loss", root)
        answers[frame] = [
            str(broken).split(":")[0],
            calls,
            found if isinstance(found, str) else differences(result, found, CALL_TIMES),
        ]
    return answers


def versions(root: Path, form: str, *names: str) -> dict:
    """Continue a complete run while one package has another version."""
    outcome(form, root)
    answers = {}
    for name in names:

        def changed(package, name=name):
            return "0" if package == name else version(package)

        before = files(root)
        with (
            mock.patch.object(checkpoint, "version", changed),
            mock.patch.object(embedded_contract, "version", changed),
            mock.patch.object(embedded_contract, "get_version", lambda c=changed: c("q2m3")),
        ):
            found, calls = outcome(form, root)
        answers[name] = [str(found).split(":")[0], calls, files(root) == before]
    found, calls = outcome(form, root)
    answers["none"] = [found if isinstance(found, str) else "a result", calls]
    return answers


def limits(root: Path) -> dict:
    """Change the stopping rule of the module before both calls."""
    rules = {
        "default": {"_LOOP_TOL_HA": embedded._LOOP_TOL_HA},
        "3 steps": {"_LOOP_TOL_HA": 0.0, "_LOOP_MAX_ITER": 3},
        "energy": {"_LOOP_TOL_HA": 0.0},
        "density": {"_LOOP_TOL_DENSITY": 0.0},
        "loose": {"_LOOP_TOL_HA": 1.0, "_LOOP_TOL_DENSITY": 10.0},
    }
    answers = {}
    for name, rule in rules.items():
        form = "oscillates" if name == "loose" else "polarizable"  # it never meets the default rule
        with mock.patch.multiple(embedded, **rule):
            pair = [outcome(form, place) for place in (None, root / name)]
        answers[name] = [[f if isinstance(f, str) else "a result", calls] for f, calls in pair]
    return answers


if __name__ == "__main__":
    functions = (run, interrupt, plain, kill, resume, reseal, contraction, change, unused, reject)
    functions += (other, one_pass, restored, repaired, versions, limits)
    function = {f.__name__: f for f in functions}[sys.argv[1]]
    answer = function(Path(sys.argv[2]), *sys.argv[3:])
    print(json.dumps({"__file__": checkpoint.__file__, "answer": answer}))
