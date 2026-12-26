"""Optional SQD fixtures; missing extras never break test collection."""

from __future__ import annotations

import importlib.util
import os
import time
from pathlib import Path

import numpy as np
import pytest

S66_18 = Path(__file__).parents[1] / "data" / "third_party" / "s66_18_water_pyridine.xyz"


def pytest_runtest_setup(item):
    """Skip only marked SQD tests when the optional distributions are absent."""
    if item.get_closest_marker("sqd") is not None:
        _require_sqd_extra()


def _require_sqd_extra():
    missing = [
        name for name in ("ffsim", "qiskit_addon_sqd") if importlib.util.find_spec(name) is None
    ]
    if missing:
        pytest.skip(f"SQD extra is not installed: {', '.join(missing)}")


@pytest.fixture(scope="session")
def sqd_modules():
    """Import optional dependencies at execution time, after the availability guard."""
    import importlib

    _require_sqd_extra()
    return tuple(importlib.import_module(name) for name in ("ffsim", "qiskit_addon_sqd"))


def _atoms() -> list[tuple[str, np.ndarray]]:
    """Atoms of the S66 #18 water-pyridine dimer: water first, then pyridine."""
    rows = [line.split() for line in S66_18.read_text().splitlines()[2:] if line.strip()]
    return [(r[0], np.array([float(x) for x in r[1:4]])) for r in rows]


def _thread_count() -> int:
    """Least number of threads of this process in a window of about 0.1 s.

    Linux can list a joined Python thread in ``/proc/self/task`` for some milliseconds.
    One reading can count such a thread, for example a finished PySCF worker.
    """
    counts = []
    for _ in range(11):
        counts.append(len(os.listdir("/proc/self/task")))
        time.sleep(0.01)
    return min(counts)


@pytest.fixture(scope="module")
def water_env():
    """One PE water placed on the S66 #18 water geometry."""
    from q2m3.environment import PE_WATER_PNA6W1, MMEnvironment, PlacedMolecule
    from q2m3.environment import _kabsch_rotation as kabsch_rotation

    target = np.array([xyz for _, xyz in _atoms()[:3]])
    rotation = kabsch_rotation(PE_WATER_PNA6W1.local_coords, target)
    return MMEnvironment((PlacedMolecule(PE_WATER_PNA6W1, rotation, target[0]),))


@pytest.fixture(scope="module")
def pyridine_631gs():
    """S66 #18 pyridine in 6-31G*."""
    from q2m3.molecule import MoleculeConfig

    atoms = _atoms()[3:]
    return MoleculeConfig(
        "pyridine", [a for a, _ in atoms], [x.tolist() for _, x in atoms], 0, 6, 6, "6-31g*"
    )
