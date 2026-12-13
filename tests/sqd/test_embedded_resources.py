"""Embedded SQD resources: report of a partial subspace and the pre-allocation domain guard."""

from __future__ import annotations

import os

import numpy as np
import pytest

from q2m3.interfaces.embedded_frame import ActiveSpaceSpec
from q2m3.molecule import MoleculeConfig
from q2m3.sqd import embedded
from q2m3.sqd.embedded import render_embedded_report, run_sqd_embedded
from q2m3.sqd.exceptions import ResourceModelDomainError

H3O = [[0.0, 0.0, 0.1], [0.0, 0.95, -0.25], [0.82, -0.47, -0.25], [-0.82, -0.47, -0.25]]
CHILD_PID = 2**22 + 7


@pytest.mark.sqd
def test_pyridine_partial_subspace_report(pyridine_631gs, water_env, monkeypatch) -> None:
    pytest.importorskip("cppe")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    result = run_sqd_embedded(
        pyridine_631gs,
        active=ActiveSpaceSpec.avas(("N 2py", "C 2py")),
        environment=water_env,
        model="pe",
        frame="vacuum",
        solver="sqd",
        seed=1,
        allow_partial_subspace=True,
    )
    assert result.full_subspace is False
    assert result.baseline_energy is not None
    text = render_embedded_report(result)
    assert f"- Baseline: {result.baseline_energy:.8f} Ha" in text
    assert "E_T0" in text
    assert "Residual" in text


def _fake_tree(monkeypatch, parent_bytes: int, *child_bytes: int) -> dict[int, int]:
    """Make this process and its live children report the given VmRSS (bytes)."""
    rss = {os.getpid(): parent_bytes}
    rss.update({CHILD_PID + k: b for k, b in enumerate(child_bytes)})
    monkeypatch.setattr(embedded, "_process_tree_pids", lambda pid: {pid, *rss})
    monkeypatch.setattr(embedded, "_proc_rss_bytes", lambda pid: rss.get(pid, 0))
    return rss


@pytest.mark.parametrize("n_ao, n_sites", [(96, 24), (112, 3), (8, 24), (112, 0)])
def test_domain_accepts_measured_corners(monkeypatch, n_ao, n_sites) -> None:
    _fake_tree(monkeypatch, 500 * 10**6, 300 * 10**6)
    embedded._check_resource_domain(n_ao, n_sites)


@pytest.mark.parametrize(
    "n_ao, n_sites", [(97, 24), (96, 25), (113, 3), (112, 4), (113, 0), (112, 24), (97, 4)]
)
def test_domain_rejects_one_past_each_limit(monkeypatch, n_ao, n_sites) -> None:
    _fake_tree(monkeypatch, 500 * 10**6, 300 * 10**6)
    with pytest.raises(ResourceModelDomainError, match=f"{n_ao} AO and {n_sites} PE sites"):
        embedded._check_resource_domain(n_ao, n_sites)


def test_domain_rejection_names_every_measured_box(monkeypatch) -> None:
    # The message must state the limits actually enforced, not a stale copy.
    _fake_tree(monkeypatch, 500 * 10**6, 300 * 10**6)
    monkeypatch.setattr(embedded, "_RESOURCE_DOMAIN", ((7, 2), (9, 1)))
    with pytest.raises(ResourceModelDomainError) as info:
        embedded._check_resource_domain(10, 0)
    assert "AO <= 7 and sites <= 2" in str(info.value)
    assert "AO <= 9 and sites <= 1" in str(info.value)


def test_tree_rss_sums_parent_and_live_children(monkeypatch) -> None:
    # Two live children with different RSS: "parent + largest child" gives 800, not 1000.
    rss = _fake_tree(monkeypatch, 500 * 10**6, 300 * 10**6, 200 * 10**6)
    base = embedded._process_tree_rss_mb()
    assert base == pytest.approx(1000.0, rel=1e-12)
    for step, pid in enumerate((os.getpid(), CHILD_PID, CHILD_PID + 1), start=1):
        rss[pid] += 10**6
        assert embedded._process_tree_rss_mb() == pytest.approx(base + step, rel=1e-12)


def test_process_tree_rss_starts_at_this_process(monkeypatch) -> None:
    # Only this process's pid yields the child; any other root sees itself alone.
    rss = {os.getpid(): 500 * 10**6, CHILD_PID: 300 * 10**6}
    monkeypatch.setattr(
        embedded, "_process_tree_pids", lambda pid: set(rss) if pid == os.getpid() else {pid}
    )
    monkeypatch.setattr(embedded, "_proc_rss_bytes", lambda pid: rss.get(pid, 0))
    assert embedded._process_tree_rss_mb() == pytest.approx(800.0, rel=1e-12)


@pytest.mark.parametrize(
    "parent, child, rejected",
    [
        pytest.param(7000 * 10**6, 6000 * 10**6, True, id="split"),
        pytest.param(12000 * 2**20, 0, True, id="mib"),
        pytest.param(6144 * 10**6, 6144 * 10**6, True, id="at_cap"),
        pytest.param(6000 * 10**6, 6287 * 10**6, False, id="below_cap"),
    ],
)
def test_rss_cap_rejects_tree_at_or_over_12288_decimal_mb(
    monkeypatch, parent, child, rejected
) -> None:
    _fake_tree(monkeypatch, parent, child)
    if rejected:
        with pytest.raises(ResourceModelDomainError, match="12288 MB"):
            embedded._check_resource_domain(8, 3)
    else:
        embedded._check_resource_domain(8, 3)


class _Allocated(Exception):
    """Raised by the frame spy: the run reached its first allocation."""


def _spy_frame(monkeypatch) -> list[int]:
    calls: list[int] = []

    def spy(*args, **kwargs):
        calls.append(1)
        raise _Allocated

    monkeypatch.setattr(embedded, "build_frame", spy)
    return calls


def _h3o() -> MoleculeConfig:
    return MoleculeConfig("h3o", ["O", "H", "H", "H"], H3O, 1, 4, 4, "sto-3g")


def _far_pe_waters(n: int):
    from q2m3.environment import PE_WATER_PNA6W1, MMEnvironment, PlacedMolecule

    return MMEnvironment(
        tuple(
            PlacedMolecule(PE_WATER_PNA6W1, np.eye(3), np.array([10.0 + 6.0 * k, 0.0, 0.0]))
            for k in range(n)
        )
    )


def _water_qz() -> MoleculeConfig:
    coords = [[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]]
    return MoleculeConfig("water", ["O", "H", "H"], coords, 0, 4, 4, "cc-pvqz")


@pytest.mark.parametrize(
    "case, message",
    [("ao", "115 AO and 0 PE sites"), ("sites", "8 AO and 27 PE sites")],
)
def test_guard_runs_before_frame_allocation(monkeypatch, case, message) -> None:
    _fake_tree(monkeypatch, 500 * 10**6, 300 * 10**6)
    calls = _spy_frame(monkeypatch)
    if case == "ao":
        qm, env, model = _water_qz(), None, None
    else:
        qm, env, model = _h3o(), _far_pe_waters(9), "pe"
    with pytest.raises(ResourceModelDomainError, match=message):
        embedded.build_embedded_problem(
            qm,
            active=ActiveSpaceSpec.contiguous(4, 4),
            environment=env,
            model=model,
            frame="vacuum",
            solver="hf",
        )
    assert calls == []


def test_rss_guard_runs_before_frame_allocation(monkeypatch) -> None:
    _fake_tree(monkeypatch, 7000 * 10**6, 6000 * 10**6)
    calls = _spy_frame(monkeypatch)
    with pytest.raises(ResourceModelDomainError, match="12288 MB"):
        embedded.build_embedded_problem(
            _h3o(),
            active=ActiveSpaceSpec.contiguous(4, 4),
            environment=None,
            model=None,
            frame="vacuum",
            solver="hf",
        )
    assert calls == []
