"""Program and codecs of the checkpoint tests, and commands that run in a new process.

pytest does not rewrite this file, so its functions have the same bytecode in each process.

- ``run ROOT LIMIT`` runs the program. Before it calculates more than LIMIT steps, it prints
  ``ready`` and waits for SIGKILL.
- ``run ROOT LIMIT fork`` also starts a child process before ``ready``. After the end of its parent,
  the child repeats each input line until the input ends.
- ``hold ROOT`` opens the directory and prints ``open`` or the reason of the rejection. It keeps the
  directory open until its input ends.
- ``race ROOT COUNT`` lets two threads open the same new directory, COUNT times.
"""

import json
import os
import sys
import threading
from pathlib import Path

import numpy as np

from q2m3.tcsir import TcsirError
from q2m3.tcsir.execution import Execution


class Output:
    def __init__(self, energy, note, x):
        self.energy, self.note, self.x = energy, note, x


class OutputCodec:
    version = "worker.output.v1"

    def encode(self, output):
        return {"energy": output.energy, "note": output.note}, {"x": output.x}

    def decode(self, meta, arrays):
        return Output(meta["energy"], meta["note"], arrays["x"])


class Frame:
    """A shared value. Its codec stores only ``x``."""

    def __init__(self, x, molecule):
        self.x, self.molecule = x, molecule


class FrameCodec:
    version = "worker.frame.v1"

    def encode(self, frame):
        return None, {"x": frame.x}

    def decode(self, meta, arrays, context):
        return Frame(arrays["x"], context)


STEPS = 9
ARGUMENTS = {
    "problem": {"molecule": "water", "charge": 0},
    "request": {"solver": "cosine", "seed": 7},
    "software": {"numpy": "1", "worker": "2"},
}


def open_execution(root, **changes):
    arguments = {"codec": OutputCodec(), "prepared": {"frame": FrameCodec(), "shift": FrameCodec()}}
    return Execution.open(root, **(ARGUMENTS | arguments | changes))


def calculate(state):
    x = np.cos(state["x"]) * 0.9 + state["seeds"].sum() / 7
    odd = int(state["seeds"][0]) % 2
    return Output(float(np.sum(x**2)), {"seeds": state["seeds"].tolist()} if odd else None, x)


def advance(state, output):
    return {"x": output.x, "seeds": state["seeds"] + 1}


def program(execution, calculate=calculate):
    """Run stages of 4, 3 and 2 steps. The first one reaches its step limit."""
    grid = np.linspace(0.1, 1.3, 6).reshape(2, 3)
    frame = execution.prepare("frame", lambda: Frame(grid, "water"), "water")
    shift = execution.prepare("shift", lambda: Frame(np.array([0.3, 0.7, 0.11]), "water"), "water")
    x = frame.x + shift.x
    plan = [("sampled", [3], 9, 4), ("fixed", [3, 5, 8], 3, 9), ("sampled", [13, 21], 2, 9)]
    for label, seeds, count, limit in plan:
        state = {"x": x, "seeds": np.array(seeds)}
        steps, _ = execution.iterate(
            label, state, calculate, advance, lambda steps, count=count: len(steps) == count, limit
        )
        x = steps[-1].output.x


def describe(stages):
    """Return all numbers of the stages, exact and without the times."""

    def exact(array):
        return array.dtype.str, list(array.shape), array.tobytes().hex()

    return [
        [
            stage.label,
            stage.status,
            [
                {
                    "state": {name: exact(value) for name, value in step.state.items()},
                    "energy": step.output.energy.hex(),
                    "note": step.output.note,
                    "x": exact(step.output.x),
                }
                for step in stage.steps
            ],
        ]
        for stage in stages
    ]


def wait_for_signal(*options):
    if "fork" not in options or os.fork():
        print("ready", flush=True)
    for line in sys.stdin:
        print(line, end="", flush=True)
    os._exit(9)


def run(root, limit, *options):
    calculated = []

    def limited(state):
        if len(calculated) == int(limit):
            wait_for_signal(*options)
        calculated.append(1)
        return calculate(state)

    execution = open_execution(root)
    program(execution, limited)
    execution.finish("converged")
    execution.close()
    found = {"id": execution.id, "calculated": len(calculated), "replayed": execution.replayed}
    print(json.dumps(found | {"stages": describe(execution.stages)}))


def attempt(root):
    """Return the execution, or the reason of the rejection."""
    try:
        return open_execution(root)
    except TcsirError as error:
        return error.reason


def hold(root):
    found = attempt(root)
    print(found if isinstance(found, str) else "open", flush=True)
    sys.stdin.read()


def race(root, count):
    sys.setswitchinterval(1e-6)
    results = []
    for number in range(int(count)):
        barrier, found = threading.Barrier(2), []

        def compete(directory=Path(root, str(number)), barrier=barrier, found=found):
            barrier.wait()
            found.append(attempt(directory))

        threads = [threading.Thread(target=compete) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        results.append(sorted("open" if isinstance(i, Execution) else i for i in found))
        for item in found:
            if isinstance(item, Execution):
                item.close()
    print(json.dumps(results))


if __name__ == "__main__":
    {"run": run, "hold": hold, "race": race}[sys.argv[1]](*sys.argv[2:])
