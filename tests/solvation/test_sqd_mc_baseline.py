# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Regression check of the default TIP3P SQD-MC run against an archived run.

The archive holds a 20-step run of H3O+ (4e, 4o) with 8 TIP3P waters and
``random_seed=42``. Floats are stored with ``float.hex()``. Energies are in
Hartree. The final configuration holds positions in Angstrom and angles in radians.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import platform
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest

from q2m3.molecule import MoleculeConfig

pytestmark = [
    pytest.mark.sqd,
    pytest.mark.skipif(
        not (sys.platform.startswith("linux") and platform.machine() == "x86_64"),
        reason="SQD-MC runs only on Linux x86_64",
    ),
]

BASELINE = Path(__file__).parent / "fixtures" / "sqd_mc_tip3p_seed42_20steps.json"
ENERGY_TERMS = ("e_qpe", "e_mm_sol_sol", "e_qmmm_vdw")
TOLERANCE = 1e-10
VERSIONED_PACKAGES = (
    "q2m3",
    "numpy",
    "scipy",
    "pyscf",
    "pennylane",
    "jax",
    "ffsim",
    "qiskit",
    "qiskit-addon-sqd",
)


def baseline_config():
    """Return the archived run settings. Unlisted settings use their defaults."""
    from q2m3.solvation import SQDSolvationConfig

    molecule = MoleculeConfig(
        name="H3O+",
        symbols=["O", "H", "H", "H"],
        coords=[
            [0.0000, 0.0000, 0.1173],
            [0.0000, 0.9572, -0.4692],
            [0.8286, -0.4786, -0.4692],
            [-0.8286, -0.4786, -0.4692],
        ],
        charge=1,
        active_electrons=4,
        active_orbitals=4,
        basis="sto-3g",
    )
    return SQDSolvationConfig(molecule=molecule, n_waters=8, n_mc_steps=20, random_seed=42)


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


def run_payload(config, result) -> dict:
    """Convert a run to the JSON layout of the archive."""
    return {
        "config": _encode(dataclasses.asdict(config)),
        "versions": {
            "python": platform.python_version(),
            **{name: metadata.version(name) for name in VERSIONED_PACKAGES},
        },
        "accepted": _encode(result.accepted),
        "energies": {
            term: _encode([getattr(step, term) for step in result.mc.step_results])
            for term in ENERGY_TERMS
        },
        "final_solvent_states": _encode(result.mc.final_solvent_states),
    }


def assert_same_run(expected: dict, actual: dict) -> None:
    """Compare two payloads of ``run_payload``.

    ``versions`` and settings that only ``actual`` has are not compared. Energies
    and the final configuration must agree within ``TOLERANCE``. NaN values fail.
    """
    config = {key: value for key, value in actual["config"].items() if key in expected["config"]}
    assert config == expected["config"], "config differs"
    assert actual["accepted"] == expected["accepted"], "accepted differs"
    pairs = {term: (expected["energies"][term], actual["energies"][term]) for term in ENERGY_TERMS}
    pairs["final_solvent_states"] = (
        expected["final_solvent_states"],
        actual["final_solvent_states"],
    )
    for name, values in pairs.items():
        want, got = map(_decode, values)
        assert got.shape == want.shape, f"{name}: shape {got.shape} != {want.shape}"
        difference = np.abs(got - want).max()
        assert difference <= TOLERANCE, f"{name}: max difference {difference} > {TOLERANCE}"


@pytest.fixture
def payload() -> dict:
    return {
        "config": {"random_seed": 42, "temperature": (300.0).hex(), "lucj": None},
        "versions": {"python": "3.12.0"},
        "accepted": [True, False, True],
        "energies": {
            "e_qpe": _encode([-75.31, -75.32, -75.29]),
            "e_mm_sol_sol": _encode([0.011, -0.012, 0.013]),
            "e_qmmm_vdw": _encode([-0.0021, 0.0022, 0.0023]),
        },
        "final_solvent_states": _encode(
            [[2.9, 0.5, -0.6, 0.7, -0.2, 0.9], [-2.7, 0.3, 0.2, 0.1, 0.4, -0.3]]
        ),
    }


def _shift(values: list, index: int, delta: float) -> None:
    values[index] = (float.fromhex(values[index]) + delta).hex()


def test_comparison_accepts_identical_runs(payload):
    assert_same_run(payload, copy.deepcopy(payload))


def test_comparison_accepts_difference_within_tolerance(payload):
    actual = copy.deepcopy(payload)
    _shift(actual["energies"]["e_qpe"], 1, 5e-11)
    assert_same_run(payload, actual)


def test_comparison_accepts_new_config_keys(payload):
    actual = copy.deepcopy(payload)
    actual["config"]["new_setting"] = None
    assert_same_run(payload, actual)


def test_comparison_accepts_changed_versions(payload):
    actual = copy.deepcopy(payload)
    actual["versions"]["python"] = "3.12.1"
    assert_same_run(payload, actual)


@pytest.mark.parametrize("step", [0, -1], ids=["first", "last"])
@pytest.mark.parametrize("term", ENERGY_TERMS)
def test_comparison_rejects_energy_change(payload, term, step):
    actual = copy.deepcopy(payload)
    _shift(actual["energies"][term], step, -2e-10)
    with pytest.raises(AssertionError, match=term):
        assert_same_run(payload, actual)


def test_comparison_rejects_nan_energy(payload):
    actual = copy.deepcopy(payload)
    actual["energies"]["e_qpe"][1] = float("nan").hex()
    with pytest.raises(AssertionError, match="e_qpe"):
        assert_same_run(payload, actual)


def test_comparison_rejects_missing_step(payload):
    # Equal values broadcast to a zero difference, so only a shape check can reject this input.
    payload["energies"]["e_qpe"] = _encode([-75.3, -75.3, -75.3])
    actual = copy.deepcopy(payload)
    actual["energies"]["e_qpe"] = _encode([-75.3])
    with pytest.raises(AssertionError, match="e_qpe"):
        assert_same_run(payload, actual)


@pytest.mark.parametrize(
    "changed",
    [[False, False, True], [True, True, True], [True, False, False], [False, True, True]],
    ids=["first", "middle", "last", "same-count"],
)
def test_comparison_rejects_flipped_acceptance(payload, changed):
    actual = copy.deepcopy(payload)
    actual["accepted"] = changed
    with pytest.raises(AssertionError, match="accepted"):
        assert_same_run(payload, actual)


@pytest.mark.parametrize(
    ("molecule", "component"), [(0, 0), (-1, 4)], ids=["first-position", "last-angle"]
)
def test_comparison_rejects_moved_final_configuration(payload, molecule, component):
    actual = copy.deepcopy(payload)
    _shift(actual["final_solvent_states"][molecule], component, 1e-9)
    with pytest.raises(AssertionError, match="final_solvent_states"):
        assert_same_run(payload, actual)


@pytest.mark.parametrize(
    ("key", "value"),
    [("random_seed", 43), ("temperature", (301.0).hex())],
    ids=["random_seed", "temperature"],
)
def test_comparison_rejects_changed_config(payload, key, value):
    actual = copy.deepcopy(payload)
    actual["config"][key] = value
    with pytest.raises(AssertionError, match="config"):
        assert_same_run(payload, actual)


def test_comparison_rejects_missing_config_key(payload):
    actual = copy.deepcopy(payload)
    del actual["config"]["lucj"]
    with pytest.raises(AssertionError, match="config"):
        assert_same_run(payload, actual)


def test_default_run_matches_archived_baseline(monkeypatch):
    pytest.importorskip("q2m3.sqd.orchestrator")
    from q2m3.solvation import run_sqd_solvation

    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    expected = json.loads(BASELINE.read_text(encoding="utf-8"))
    config = baseline_config()
    rng_state = np.random.get_state()
    try:
        result = run_sqd_solvation(config)
    finally:
        np.random.set_state(rng_state)
    assert_same_run(expected, run_payload(config, result))
