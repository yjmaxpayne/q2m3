"""Programs that end with SIGKILL during a write. They run in a new process.

A complete file appears when its temporary name changes to its final name. Each case kills the
process one time, just before or just after this change, for each write of the program. Then it
reports what a reader finds and what the next process does.

- ``program FOLDER START`` runs the program of ``execution_worker``. START is ``new``, ``values``
  when an earlier process failed before the shared values, or the number of steps before a failure.
- ``task FOLDER`` runs the chain of ``task_worker``.
"""

import json
import os
import re
import shutil
import signal
import sys
from pathlib import Path

import execution_worker
import task_worker

from q2m3.tcsir import read_execution

MOMENTS = ("before", "after")


def in_child(action, *target):
    """Run ``action`` in a child process.

    ``target`` is the number of a write and the moment of the kill. Return the names of the written
    files and the result or the error of ``action``. Return None after SIGKILL.
    """
    reader, writer = os.pipe()
    child = os.fork()
    if child == 0:
        names = []

        def watched(rename):
            def wrapped(source, path):
                here = len(names)
                if target == (here, "before"):
                    os.kill(os.getpid(), signal.SIGKILL)
                rename(source, path)
                if target == (here, "after"):
                    os.kill(os.getpid(), signal.SIGKILL)
                names.append(Path(path).name)

            return wrapped

        os.replace, os.link = watched(os.replace), watched(os.link)
        try:
            result = action()
        except Exception as error:
            result = f"{type(error).__name__}: {error}"
        with open(writer, "w") as stream:
            json.dump([names, result], stream)
        os._exit(0)
    os.close(writer)
    with open(reader) as stream:
        text = stream.read()
    _, status = os.waitpid(child, 0)
    if os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL:
        return None
    return json.loads(text)


def saved_steps(root):
    """Number of step files. The names of temporary files do not count."""
    return sum(bool(re.fullmatch(r"\d{6}\.step", path.name)) for path in root.rglob("*"))


def temporary_files(root):
    return sum(path.name.startswith(".") for path in root.rglob("*"))


def run(root):
    calculated = []

    def calculate(state):
        calculated.append(state)
        return execution_worker.calculate(state)

    execution = execution_worker.open_execution(root)
    execution_worker.program(execution, calculate)
    execution.finish("converged")
    execution.close()
    return [len(calculated), execution_worker.describe(execution.stages)]


def fail(root, start):
    """End with the status ``failed`` before the shared values, or after ``start`` steps."""
    calculated = []

    def calculate(state):
        if len(calculated) == int(start):
            raise ArithmeticError
        calculated.append(state)
        return execution_worker.calculate(state)

    execution = execution_worker.open_execution(root)
    try:
        if start != "values":
            execution_worker.program(execution, calculate)
    except ArithmeticError:
        pass
    execution.finish("failed")
    execution.close()


def read(root):
    """Return the number of steps and the status that a reader finds, or its error."""
    try:
        record = read_execution(root, execution_worker.OutputCodec())
    except Exception as error:
        return getattr(error, "reason", type(error).__name__)
    steps = [step for stage in record.stages for step in stage.steps]
    if any(step.session >= len(record.head["sessions"]) for step in steps):
        return "a step of an unknown session"
    return [len(steps), record.status]


def kills(folder, action, prepare_root, look):
    """Kill ``action`` at each moment of each write. Return the names of the writes and the cases."""
    prepare_root(folder / "whole")
    names, _ = in_child(lambda: action(folder / "whole"))
    cases = []
    for number in range(len(names)):
        for moment in MOMENTS:
            root = folder / f"{number}-{moment}"
            prepare_root(root)
            killed = in_child(lambda root=root: action(root), number, moment) is None
            case = {"write": number, "moment": moment, "killed": killed}
            case |= {"temporary": temporary_files(root), "saved": saved_steps(root)}
            cases.append(case | look(root))
    return {"names": names, "cases": cases}


def program(folder, start):
    if start != "new":
        fail(folder / "start", start)

    def prepare_root(root):
        if start != "new":
            shutil.copytree(folder / "start", root)

    def look(root):
        found = read(root)
        _, result = in_child(lambda: run(root))
        return {"read": found, "resume": result, "end": read(root)}

    return kills(folder, run, prepare_root, look)


def task(folder):
    def attempt(root, **changes):
        found = task_worker.attempt(root, **changes)
        return [found["run"], found["steps"]]

    def look(root):
        other = root.with_name(f"{root.name}-other")
        if root.exists():
            shutil.copytree(root, other)
        _, changed = in_child(lambda: attempt(other, rate=2))
        _, result = in_child(lambda: attempt(root))
        return {"other function": changed, "resume": result}

    return kills(folder, attempt, lambda root: None, look)


if __name__ == "__main__":
    command = {"program": program, "task": task}[sys.argv[1]]
    print(json.dumps(command(Path(sys.argv[2]), *sys.argv[3:])))
