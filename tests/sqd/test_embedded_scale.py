# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Opt-in acceptance runs of density fitting for a 438 AO dimer in 6-31G*.

The runs start only with ``Q2M3_DF_SCALE=1``. They also need two variables:

- ``Q2M3_DF_GEOMETRY``: XYZ file of the dimer. The repository does not contain it. Its
  SHA-256 must match ``fixtures/bai_nct_exact_hf.json``.
- ``Q2M3_DF_RESULTS``: directory for one JSON file per run.

Each run uses a new interpreter, so no memory of an earlier run is in its baseline. The
test process samples the RSS of that process tree. Memory is in decimal MB, energy in Hartree.
A counterpoise energy needs three runs, so these tests do not check it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from q2m3.profiling.memory import _proc_rss_bytes, _process_tree_pids

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = Path(__file__).parent / "fixtures" / "bai_nct_exact_hf.json"
TREE_CAP_MB = 12288.0
SQD_CAP_MB = 8192.0
TENSOR_BUDGET_MB = 3700.0
BUDGET_TOLERANCE_MB = 100.0
POLL_INTERVAL_S = 0.01
JKFIT = "def2-universal-jkfit"
# Subsystem, auxiliary basis, solver, number of point-charge waters. xdist gives each of
# four workers two neighbouring runs, so the order pairs long runs with short runs.
RUNS = {
    "AB-water-sqd": ("AB", JKFIT, "sqd", 8),
    "B-weigend": ("B", "weigend", "hf", 0),
    "AB-sqd": ("AB", JKFIT, "sqd", 0),
    "A-weigend": ("A", "weigend", "hf", 0),
    "AB-jkfit": ("AB", JKFIT, "hf", 0),
    "AB-weigend": ("AB", "weigend", "hf", 0),
    "A-jkfit": ("A", JKFIT, "hf", 0),
    "B-jkfit": ("B", JKFIT, "hf", 0),
}
CHILD = "import sys; from tests.sqd import test_embedded_scale as t; t._run_child(sys.argv[1])"


def _dimer(subsystem: str):
    """Read the dimer. The atoms of the other monomer become ghost atoms."""
    from q2m3.molecule import MoleculeConfig

    lines = Path(os.environ["Q2M3_DF_GEOMETRY"]).read_text().splitlines()
    n_a = int(re.search(r"n_bai=(\d+)", lines[1])[1])
    atoms = [line.split() for line in lines[2:]]
    ghosts = {"AB": (), "A": range(n_a, len(atoms)), "B": range(n_a)}[subsystem]
    symbols = [f"ghost-{a[0]}" if i in ghosts else a[0] for i, a in enumerate(atoms)]
    coords = [[float(x) for x in a[1:4]] for a in atoms]
    return MoleculeConfig("dimer", symbols, coords, 0, 6, 6, "6-31g*")


def _run_child(name: str) -> None:
    """Run one case and print its record as one JSON line, without coordinates."""
    import numpy as np
    from pyscf import lib

    from q2m3.environment import MMEnvironment
    from q2m3.interfaces import embedded_frame
    from q2m3.interfaces.embedded_frame import ActiveSpaceSpec, IntegralSpec
    from q2m3.sqd import embedded
    from tests.sqd.test_embedded import _shell_waters

    subsystem, auxbasis, solver, n_waters = RUNS[name]
    qm = _dimer(subsystem)
    kwargs = {}
    if solver == "sqd":
        kwargs |= {"seed": 0, "allow_partial_subspace": True}
    if n_waters:
        waters = _shell_waters(qm.coords_array, n_waters, np.random.default_rng(7))
        kwargs |= {"environment": MMEnvironment(tuple(waters)), "model": "point_charge"}
        kwargs |= {"report_frame_loss": True}
    else:
        kwargs |= {"environment": None, "model": None}

    # Record what the memory guard reads and what the finished SCF object used.
    frames = []
    fitting_memory_mb, reference_scf = embedded._fitting_memory_mb, embedded_frame._reference_scf

    def recorded_memory(n_ao, n_aux):
        tensor_mb, estimate_mb = fitting_memory_mb(n_ao, n_aux)
        frames.append(
            {
                "time": time.monotonic(),
                "rss_mb": embedded._process_tree_rss_mb(),
                "tensor_mb": tensor_mb,
                "estimate_mb": estimate_mb,
                "n_ao": n_ao,
                "n_aux": n_aux,
            }
        )
        return tensor_mb, estimate_mb

    def recorded_scf(mol, *args):
        mf = reference_scf(mol, *args)
        frames[-1] |= {
            "n_electrons": mol.nelectron,
            "conv_tol": mf.conv_tol,
            "auxbasis": mf.with_df.auxbasis,
            "budget_mb": mf.with_df.max_memory - frames[-1]["rss_mb"],
            "cycles": mf.cycles,
        }
        return mf

    embedded._fitting_memory_mb = recorded_memory
    embedded_frame._reference_scf = recorded_scf
    result = embedded.run_sqd_embedded(
        qm,
        active=ActiveSpaceSpec.contiguous(6, 6),
        frame="vacuum",
        solver=solver,
        # The default constructor must select the default auxiliary basis.
        integrals=(
            IntegralSpec.density_fitting()
            if auxbasis == JKFIT
            else IntegralSpec.density_fitting(auxbasis)
        ),
        **kwargs,
    )
    sqd = result.sqd_result
    status = Path("/proc/self/status").read_text()
    record = {
        "package": embedded.__file__,
        "threads": lib.num_threads(),
        "frames": frames,
        "scf_energy": result.reference_scf_energy,
        "total_energy": result.total_energy,
        "frame_loss_ha": result.frame_loss_ha,
        "subspace_dims": result.subspace_dims,
        "sqd_peak_mb": None if sqd is None else sqd.diagnostics["resources"]["peak_rss_mb"],
        "main_process_vm_hwm_mb": int(re.search(r"VmHWM:\s+(\d+)", status)[1]) * 1024 / 1e6,
        "wall_s": result.wall_s,
        "timings_s": dict(result.timings_s),
        "sqd_timings_s": None if sqd is None else dict(sqd.timings_s),
    }
    print(json.dumps(record))


def _poll_tree_rss(process: subprocess.Popen) -> list[tuple[float, float]]:
    """Sample (monotonic time, RSS in MB) of a process and its descendants until it exits."""
    samples = []
    while process.poll() is None:
        rss = sum(_proc_rss_bytes(pid) for pid in _process_tree_pids(process.pid))
        samples.append((time.monotonic(), rss / 1e6))
        time.sleep(POLL_INTERVAL_S)
    return samples


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("Q2M3_DF_SCALE") != "1",
    reason="The 438 AO acceptance runs need Q2M3_DF_SCALE=1",
)
@pytest.mark.parametrize("name", RUNS)
def test_fitted_run_stays_within_limits(name: str, tmp_path: Path) -> None:
    """Every fitted run stays below its memory estimate and below the process-tree caps."""
    from q2m3.sqd import embedded

    subsystem, auxbasis, solver, n_waters = RUNS[name]
    reference = json.loads(REFERENCE.read_text())
    results = Path(os.environ["Q2M3_DF_RESULTS"])
    geometry = Path(os.environ["Q2M3_DF_GEOMETRY"])
    digest = hashlib.sha256(geometry.read_bytes()).hexdigest()
    assert digest == reference["geometry"]["sha256"]

    log = tmp_path / "child.log"
    threads = dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "1")
    record = {"run": name, "geometry_sha256": digest, "load_start": os.getloadavg()}
    start = time.monotonic()
    with log.open("w") as stream:
        process = subprocess.Popen(
            [sys.executable, "-c", CHILD, name],
            cwd=ROOT,
            env={**os.environ, **threads},
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        try:
            samples = _poll_tree_rss(process)
        finally:
            process.kill()
            process.wait()
    record |= {
        "returncode": process.returncode,
        "load_end": os.getloadavg(),
        "process_wall_s": time.monotonic() - start,
        "samples": len(samples),
        "tree_peak_mb": max(rss for _, rss in samples),
    }
    output = log.read_text().splitlines()
    if process.returncode == 0:
        record |= json.loads(output[-1])
        frames = record["frames"]
        ends = [frame["time"] for frame in frames[1:]] + [math.inf]
        for frame, end in zip(frames, ends, strict=True):
            frame["peak_mb"] = max(rss for t, rss in samples if frame["time"] <= t < end)
            frame["increment_mb"] = frame["peak_mb"] - frame["rss_mb"]
    # Write the record before the checks, because a failed run must keep its data.
    (results / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")

    assert process.returncode == 0, "\n".join(output[-5:])
    assert record["package"] == embedded.__file__
    assert len(frames) == (2 if n_waters else 1)
    for frame in frames:
        assert frame["n_ao"] == reference["nao"]
        assert frame["n_electrons"] == reference["runs"][subsystem]["electrons"]
        assert frame["conv_tol"] == reference["conv_tol"]
        assert frame["auxbasis"] == auxbasis
        assert abs(frame["budget_mb"] - TENSOR_BUDGET_MB) <= BUDGET_TOLERANCE_MB
        assert frame["increment_mb"] <= frame["estimate_mb"]
    assert record["tree_peak_mb"] <= TREE_CAP_MB
    if solver == "sqd":
        assert 0 < record["sqd_peak_mb"] < SQD_CAP_MB
