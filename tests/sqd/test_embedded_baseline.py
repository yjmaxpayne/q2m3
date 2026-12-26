# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Regression check of ``run_sqd_embedded`` against archived runs.

The archive holds four runs of pyridine (6e, 6o) in 6-31G* with 8 PE waters:
point charges or PE, each with CASCI or SQD. It records the behavior of one
commit and does not show that the energies are correct. Floats are stored with
``float.hex()``. Energies are in Hartree and water origins are in Angstrom.
"""

from __future__ import annotations

import copy
import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest

pytestmark = [
    pytest.mark.sqd,
    pytest.mark.skipif(
        not (sys.platform.startswith("linux") and platform.machine() == "x86_64"),
        reason="The SQD worker runs only on Linux x86_64",
    ),
]

BASELINE = Path(__file__).parent / "fixtures" / "embedded_pyridine_8w.json"
CASES = ("point_charge-casci", "point_charge-sqd", "pe-casci", "pe-sqd")
TOLERANCE = 1e-10
SQD_ONLY = ("e_t0", "residual", "baseline_energy", "subspace_dims")
VERSIONED_PACKAGES = ("q2m3", "numpy", "scipy", "pyscf", "cppe", "ffsim", "qiskit-addon-sqd")


def _encode(value):
    """Convert arrays and tuples to lists, and floats to hexadecimal strings."""
    if isinstance(value, np.ndarray | np.generic):
        value = value.tolist()
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, dict):
        return {key: _encode(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_encode(item) for item in value]
    return value


def _decode(values) -> np.ndarray:
    """Convert nested lists of hexadecimal strings to a float array."""
    return np.vectorize(float.fromhex, otypes=[float])(np.array(values))


def _environment(waters):
    from q2m3.environment import PE_WATER_PNA6W1, MMEnvironment, PlacedMolecule

    return MMEnvironment(
        tuple(
            PlacedMolecule(PE_WATER_PNA6W1, _decode(water["rotation"]), _decode(water["origin"]))
            for water in waters
        )
    )


def case_payload(case: str, molecule, waters: list[dict]) -> dict:
    """Run one archived case and convert its result to the JSON layout of the archive."""
    from q2m3.interfaces.embedded_frame import ActiveSpaceSpec
    from q2m3.sqd import run_sqd_embedded

    model, solver = case.split("-")
    result = run_sqd_embedded(
        molecule,
        active=ActiveSpaceSpec.contiguous(6, 6),
        environment=_environment(waters),
        model=model,
        frame="relaxed",
        solver=solver,
        report_frame_loss=True,
        **({"seed": 0, "allow_partial_subspace": True} if solver == "sqd" else {}),
    )
    return _encode(
        {
            "total_energy": result.total_energy,
            "components": dict(result.components),
            "e_solver": result.e_solver,
            "reference_scf_energy": result.reference_scf_energy,
            "frame_loss_ha": result.frame_loss_ha,
            "e_t0": result.e_t0,
            "residual": result.residual,
            "baseline_energy": result.baseline_energy,
            "step_energies": [stage.energies for stage in result.history],
            "gamma": result.gamma,
            "density_out_diagonal": np.diagonal(result.density_out),
            "subspace_dims": result.subspace_dims,
        }
    )


def archive_payload(molecule, waters: list[dict], cases=CASES) -> dict:
    """Run ``cases`` and return the archive content, with the origin of the numbers."""
    from pyscf import lib

    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    )
    return {
        "head": head.stdout.strip(),
        "versions": {
            "python": platform.python_version(),
            **{name: metadata.version(name) for name in VERSIONED_PACKAGES},
        },
        "threads": lib.num_threads(),
        "waters": waters,
        "cases": {case: case_payload(case, molecule, waters) for case in cases},
    }


def _leaves(node, path: str = "") -> dict:
    """Map the path of every value below ``node`` to the value."""
    if not isinstance(node, dict | list):
        return {path: node}
    items = node.items() if isinstance(node, dict) else enumerate(node)
    return {
        leaf: value
        for key, item in items
        for leaf, value in _leaves(item, f"{path}/{key}" if path else str(key)).items()
    }


def assert_same_cases(expected: dict, actual: dict) -> None:
    """Compare two ``cases`` mappings of the archive.

    Both must hold the same cases, quantities and array shapes. Floats must agree
    within ``TOLERANCE``, and NaN values fail. Other values must be equal.
    """
    want, got = _leaves(expected), _leaves(actual)
    assert not want.keys() ^ got.keys(), f"only one side has {sorted(want.keys() ^ got.keys())}"
    for path, value in want.items():
        if isinstance(value, str) and isinstance(got[path], str):
            difference = abs(float.fromhex(got[path]) - float.fromhex(value))
            assert difference <= TOLERANCE, f"{path}: difference {difference} > {TOLERANCE}"
        else:
            assert got[path] == value, f"{path}: {got[path]!r} != {value!r}"


@pytest.fixture
def cases() -> dict:
    common = {"components": {"qm": -246.5, "electrostatic": -0.021}, "frame_loss_ha": 5.9e-4}
    return _encode(
        {
            "point_charge-casci": {
                **common,
                "total_energy": -246.72,
                "e_t0": None,
                "step_energies": [[-246.71]],
                "gamma": [[1.98, 0.011], [0.012, 0.02]],
                "subspace_dims": None,
            },
            "pe-sqd": {
                **common,
                "total_energy": -246.73,
                "e_t0": -247.03,
                "step_energies": [[-246.74, -246.75], [-246.76]],
                "gamma": [[1.97, 0.013], [0.014, 0.03]],
                "subspace_dims": [10, 8],
            },
        }
    )


def _float_paths(node, path=()):
    """Return the key path of every hexadecimal float below ``node``."""
    if isinstance(node, str):
        return [path]
    items = node.items() if isinstance(node, dict) else enumerate(node or ())
    return [
        p
        for key, item in items
        if not isinstance(item, int)
        for p in _float_paths(item, (*path, key))
    ]


def _replace(cases: dict, path: tuple, change) -> dict:
    """Return a copy of ``cases`` with ``change`` applied to the value at ``path``."""
    edited = copy.deepcopy(cases)
    node = edited
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = change(node[path[-1]])
    return edited


def _shifted(delta: float):
    return lambda text: (float.fromhex(text) + delta).hex()


def _label(path: tuple) -> str:
    return "/".join(map(str, path)) + ":"


def test_comparison_accepts_identical_cases(cases):
    assert_same_cases(cases, copy.deepcopy(cases))


@pytest.mark.parametrize("delta", [5e-11, -5e-11])
def test_comparison_accepts_difference_within_tolerance(cases, delta):
    assert_same_cases(cases, _replace(cases, ("pe-sqd", "total_energy"), _shifted(delta)))


@pytest.mark.parametrize("delta", [2e-10, -2e-10])
def test_comparison_rejects_change_of_any_float(cases, delta):
    paths = _float_paths(cases)
    assert len(paths) == 21
    for path in paths:
        with pytest.raises(AssertionError) as error:
            assert_same_cases(cases, _replace(cases, path, _shifted(delta)))
        assert _label(path) in str(error.value)


def test_comparison_rejects_nan(cases):
    for path in _float_paths(cases):
        with pytest.raises(AssertionError) as error:
            assert_same_cases(cases, _replace(cases, path, lambda _: float("nan").hex()))
        assert _label(path) in str(error.value)


@pytest.mark.parametrize("name", ["point_charge-casci", "pe-sqd"])
def test_comparison_rejects_missing_case(cases, name):
    actual = {key: value for key, value in cases.items() if key != name}
    with pytest.raises(AssertionError, match=name):
        assert_same_cases(cases, actual)


def test_comparison_rejects_extra_case(cases):
    actual = {**cases, "pe-hf": cases["pe-sqd"]}
    with pytest.raises(AssertionError, match="pe-hf"):
        assert_same_cases(cases, actual)


def test_comparison_rejects_missing_step(cases):
    actual = _replace(cases, ("pe-sqd", "step_energies", 0), lambda steps: steps[:-1])
    with pytest.raises(AssertionError, match="pe-sqd/step_energies/0/1"):
        assert_same_cases(cases, actual)


@pytest.mark.parametrize("index", [0, 1])
def test_comparison_rejects_changed_dimension(cases, index):
    actual = _replace(cases, ("pe-sqd", "subspace_dims", index), lambda n: n + 1)
    with pytest.raises(AssertionError, match=f"pe-sqd/subspace_dims/{index}:"):
        assert_same_cases(cases, actual)


def test_comparison_rejects_missing_value(cases):
    lost = _replace(cases, ("pe-sqd", "e_t0"), lambda _: None)
    for expected, actual in ((cases, lost), (lost, cases)):
        with pytest.raises(AssertionError, match="pe-sqd/e_t0:"):
            assert_same_cases(expected, actual)


@pytest.fixture(scope="module")
def archive() -> dict:
    return json.loads(BASELINE.read_text(encoding="utf-8"))


def test_archive_holds_every_case(archive):
    assert tuple(archive["cases"]) == CASES
    assert len(archive["waters"]) == 8
    for case, values in archive["cases"].items():
        assert set(values) == {
            "total_energy",
            "components",
            "e_solver",
            "reference_scf_energy",
            "frame_loss_ha",
            *SQD_ONLY,
            "step_energies",
            "gamma",
            "density_out_diagonal",
        }
        missing = {name for name, value in values.items() if value is None}
        assert missing == (set() if case.endswith("-sqd") else set(SQD_ONLY))


@pytest.mark.parametrize("case", CASES)
def test_run_matches_archive(archive, pyridine_631gs, case):
    if case.startswith("pe-"):
        pytest.importorskip("cppe")
    actual = case_payload(case, pyridine_631gs, archive["waters"])
    assert_same_cases({case: archive["cases"][case]}, {case: actual})
