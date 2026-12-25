"""Embedded SQD resources: report of a partial subspace and the pre-allocation domain guard."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from q2m3.interfaces import polarizable_embedding
from q2m3.interfaces.embedded_frame import ActiveSpaceSpec, IntegralSpec
from q2m3.molecule import MoleculeConfig
from q2m3.sqd import embedded
from q2m3.sqd.config import ReferenceConfig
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


FITTED = IntegralSpec.density_fitting()
AUXBASIS = "def2-universal-jkfit"
MODELS = [
    pytest.param(None, id="vacuum"),
    pytest.param("point_charge", id="point_charge"),
    pytest.param("pe", id="pe"),
]


def _build(qm, *, model=None, environment=None, integrals=FITTED, solver="hf", **kw):
    """Build a problem in the relaxed frame of ``environment``, or in the vacuum frame."""
    frame = "vacuum" if model is None else "relaxed"
    options = dict(
        active=ActiveSpaceSpec.contiguous(4, 4),
        environment=environment,
        model=model,
        frame=frame,
        solver=solver,
        integrals=integrals,
    )
    return embedded.build_embedded_problem(qm, **(options | kw))


def _molecule(n_ao: int) -> MoleculeConfig:
    """O and H atoms on a 3 Angstrom grid with ``n_ao`` def2-SVP functions (O: 14, H: 5)."""
    n_o = next(n for n in range(n_ao // 14, -1, -1) if (n_ao - 14 * n) % 5 == 0)
    symbols = ["O"] * n_o + ["H"] * ((n_ao - 14 * n_o) // 5)
    coords = [[3.0 * (i % 8), 3.0 * (i // 8), 0.0] for i in range(len(symbols))]
    charge = (8 * n_o + len(symbols) - n_o) % 2
    return MoleculeConfig("grid", symbols, coords, charge, 4, 4, "def2-svp")


def _fit_size(qm: MoleculeConfig, auxbasis: str = AUXBASIS) -> tuple[float, float]:
    """Tensor size and memory increment of a small molecule, from the PySCF basis sizes."""
    from pyscf import df, gto

    mol = gto.M(
        atom=list(zip(qm.symbols, qm.coords, strict=True)), basis=qm.basis, charge=qm.charge
    )
    n_aux = df.addons.make_auxmol(mol, auxbasis).nao
    tensor = n_aux * mol.nao * (mol.nao + 1) / 2 * 8 / 1e6
    increment = n_aux**2 * 8 / 1e6 + 4 * tensor
    assert increment < 3626  # above this value the formula has another branch
    return tensor, increment


def _count_scf(monkeypatch, *, stop: bool) -> list[int]:
    """Count the SCF starts. With ``stop``, each start raises ``_Allocated``."""
    from pyscf import scf

    starts: list[int] = []
    kernel = scf.hf.kernel

    def spy(*args, **kwargs):
        starts.append(1)
        if stop:
            raise _Allocated
        return kernel(*args, **kwargs)

    monkeypatch.setattr(scf.hf, "kernel", spy)
    return starts


def _count_tensor_builds(monkeypatch) -> list[int]:
    """Count the three-center allocations and stop each one."""
    from pyscf.df import incore

    builds: list[int] = []

    def spy(*args, **kwargs):
        builds.append(1)
        raise _Allocated

    monkeypatch.setattr(incore, "cholesky_eri", spy)
    return builds


@pytest.mark.parametrize(
    "integrals, n_ao, n_sites, accepted",
    [
        (IntegralSpec.exact(), 96, 24, True),
        (IntegralSpec.exact(), 112, 3, True),
        (IntegralSpec.exact(), 113, 0, False),
        (IntegralSpec.exact(), 97, 4, False),
        (IntegralSpec.exact(), 438, 0, False),
        (FITTED, 96, 24, True),
        (FITTED, 112, 3, True),
        (FITTED, 438, 0, True),
        (FITTED, 439, 0, False),
        (FITTED, 438, 1, False),
        (FITTED, 112, 4, False),
    ],
    ids=lambda value: getattr(value, "method", None),
)
def test_domain_depends_on_integral_method(monkeypatch, integrals, n_ao, n_sites, accepted) -> None:
    """Only a fitted run may use the large box. A rejected run starts no SCF."""
    _fake_tree(monkeypatch, 500 * 10**6, 300 * 10**6)
    starts = _count_scf(monkeypatch, stop=True)
    environment = model = None
    if n_sites:
        sites = SimpleNamespace(
            symbols=["O"] * n_sites, coords=np.array([[4.0 * k, 0, 90.0] for k in range(n_sites)])
        )
        environment, model = SimpleNamespace(pe_potential=lambda: sites), "pe"
    kw = dict(model=model, environment=environment, integrals=integrals, frame="vacuum")
    if accepted:
        with pytest.raises(_Allocated):
            _build(_molecule(n_ao), **kw)
        assert starts == [1]
    else:
        with pytest.raises(
            ResourceModelDomainError, match=f"^{n_ao} AO and {n_sites} PE sites are outside"
        ):
            _build(_molecule(n_ao), **kw)
        assert starts == []


@pytest.mark.parametrize(
    "method, n_ao, n_sites, box",
    [
        ("exact", 112, 0, (112, 3)),
        ("density_fitting", 8, 0, (96, 24)),
        ("density_fitting", 112, 0, (112, 3)),
        ("density_fitting", 438, 0, (438, 0)),
    ],
)
def test_domain_returns_first_matching_box(monkeypatch, method, n_ao, n_sites, box) -> None:
    _fake_tree(monkeypatch, 500 * 10**6)
    assert embedded._check_resource_domain(n_ao, n_sites, method) == box


@pytest.mark.parametrize(
    "n_ao, n_aux, increment",
    [(112, 655, 136), (300, 1690, 2465), (438, 2479, 3626), (200, 16600, 4874)],
)
def test_fitting_memory_matches_hand_values(n_ao, n_aux, increment) -> None:
    """The hand values are for a tensor budget of 3700 MB."""
    assert embedded._fitting_memory_mb(n_ao, n_aux)[1] == pytest.approx(increment, abs=1.0)


@pytest.mark.parametrize("offset", [-0.5, 0.0, 0.5])
@pytest.mark.parametrize(
    "solver, rss_budget_mb, available_kib, cap",
    [
        pytest.param("hf", None, 4 * 10**6, 12288.0, id="hf"),
        pytest.param("casci", None, 4 * 10**6, 12288.0, id="casci"),
        pytest.param("sqd", None, 50 * 10**6, 8192.0, id="sqd-default"),
        pytest.param("sqd", 5000.0, 50 * 10**6, 5000.0, id="sqd-reference"),
        pytest.param("sqd", None, 4 * 10**6, 4096.0, id="sqd-available"),
    ],
)
def test_fitting_memory_cap_boundary(
    monkeypatch, solver, rss_budget_mb, available_kib, cap, offset
) -> None:
    """The sum of the current memory and the estimate must stay below the cap."""
    qm = _molecule(112)
    estimate = _fit_size(qm)[1]
    current = cap - estimate + offset
    if offset == 0:
        assert current + estimate == cap
    monkeypatch.setattr(embedded, "_process_tree_rss_mb", lambda: current)
    meminfo = f"MemTotal: 1 kB\nMemAvailable: {available_kib} kB\n"
    monkeypatch.setattr(embedded, "Path", lambda _: SimpleNamespace(read_text=lambda: meminfo))
    builds = _count_tensor_builds(monkeypatch)
    reference = None if rss_budget_mb is None else ReferenceConfig(rss_budget_mb=rss_budget_mb)
    if offset < 0:
        with pytest.raises(_Allocated):
            _build(qm, solver=solver, reference=reference)
        assert builds == [1]
    else:
        with pytest.raises(ResourceModelDomainError) as info:
            _build(qm, solver=solver, reference=reference)
        assert builds == []
        for value in (estimate, current, cap):
            assert f"{value:.0f} MB" in str(info.value)


@pytest.mark.parametrize(
    "solver, integrals, accepted",
    [("sqd", FITTED, False), ("hf", FITTED, True), ("sqd", IntegralSpec.exact(), True)],
    ids=["sqd-fitted", "hf-fitted", "sqd-exact"],
)
def test_fitting_cap_is_lower_for_sqd(monkeypatch, solver, integrals, accepted) -> None:
    """5374 MB in use plus 3626 MB is above the SQD cap and below 12288 MB."""
    _fake_tree(monkeypatch, 5374 * 10**6)
    starts = _count_scf(monkeypatch, stop=True)
    qm = _molecule(438) if integrals is FITTED else _h3o()
    if accepted:
        with pytest.raises(_Allocated):
            _build(qm, solver=solver, integrals=integrals)
        assert starts == [1]
    else:
        with pytest.raises(ResourceModelDomainError, match="3626 MB.*5374 MB.*8192 MB"):
            _build(qm, solver=solver, integrals=integrals)
        assert starts == []


@pytest.mark.parametrize("grown", [None, "parent", "child"])
def test_fitting_memory_counts_parent_and_child(monkeypatch, grown) -> None:
    rss = _fake_tree(monkeypatch, 6000 * 10**6, 6000 * 10**6)
    starts = _count_scf(monkeypatch, stop=True)
    if grown is None:
        with pytest.raises(_Allocated):
            _build(_h3o())
        assert starts == [1]
        return
    rss[os.getpid() if grown == "parent" else CHILD_PID] += 400 * 10**6
    with pytest.raises(ResourceModelDomainError, match="12400 MB"):
        _build(_h3o())
    assert starts == []


def test_fitting_memory_checked_for_each_frame(monkeypatch) -> None:
    rss = _fake_tree(monkeypatch, 500 * 10**6)
    built = []
    build_frame = embedded.build_frame

    def growing(*args, **kwargs):
        frame = build_frame(*args, **kwargs)
        built.append(frame.frame_source)
        rss[os.getpid()] = 12288 * 10**6
        return frame

    monkeypatch.setattr(embedded, "build_frame", growing)
    with pytest.raises(ResourceModelDomainError, match="12288 MB"):
        run_sqd_embedded(
            _h3o(),
            active=ActiveSpaceSpec.contiguous(4, 4),
            environment=_far_pe_waters(1),
            model="point_charge",
            frame="vacuum",
            solver="hf",
            report_frame_loss=True,
            integrals=FITTED,
        )
    assert built == ["vacuum_rhf"]


@pytest.fixture
def memory_holders():
    """Hold 500 MB in this process and 500 MB in a child process."""
    held = np.ones(500 * 10**6 // 8)
    code = "held = b'x' * (500 * 10**6); print('ready', flush=True); input()"
    with subprocess.Popen(
        [sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as child:
        try:
            assert child.stdout.readline() == "ready\n"
            yield child.pid
        finally:
            child.communicate("\n")
    assert held[0] == 1.0


@pytest.mark.parametrize("model", MODELS)
def test_tensor_budget_is_relative_to_process_rss(monkeypatch, memory_holders, model) -> None:
    """PySCF sees 3700 MB of free memory, whatever this process and its children hold."""
    from pyscf import df, lib

    if model == "pe":
        pytest.importorskip("cppe")
    assert embedded._proc_rss_bytes(memory_holders) > 400 * 10**6
    assert abs(4000 - lib.current_memory()[0] - 3700) > 100  # a fixed 4000 MB must fail
    free = []

    def stop(self):
        free.append(self.max_memory - lib.current_memory()[0])
        raise _Allocated

    monkeypatch.setattr(df.DF, "build", stop)
    with pytest.raises(_Allocated):
        _build(_h3o(), model=model, environment=None if model is None else _far_pe_waters(1))
    print(f"free memory at the tensor build = {free} MB")
    assert free == [pytest.approx(3700, abs=100)]


@pytest.mark.parametrize("model", MODELS)
def test_tensor_budget_is_one_reading_plus_the_constant(monkeypatch, model) -> None:
    """PySCF subtracts its own reading, so a unit error in the budget grows with the RSS."""
    from pyscf import df, lib

    if model == "pe":
        pytest.importorskip("cppe")
    budgets = []

    def stop(self):
        budgets.append(self.max_memory)
        raise _Allocated

    monkeypatch.setattr(lib, "current_memory", lambda: (1000.0, 2000.0))
    monkeypatch.setattr(df.DF, "build", stop)
    with pytest.raises(_Allocated):
        _build(_h3o(), model=model, environment=None if model is None else _far_pe_waters(1))
    assert budgets == [4700.0]


@pytest.mark.parametrize("model", MODELS)
def test_fitted_scf_convergence_limit(monkeypatch, model) -> None:
    """The fitted SCF converges to 1e-10 Ha. PySCF uses 1e-9 Ha by default."""
    from pyscf import scf

    if model == "pe":
        pytest.importorskip("cppe")
    limits = []

    def stop(mf, conv_tol, *args, **kwargs):
        limits.append((conv_tol, hasattr(mf, "with_df")))
        raise _Allocated

    monkeypatch.setattr(scf.hf, "kernel", stop)
    with pytest.raises(_Allocated):
        _build(_h3o(), model=model, environment=None if model is None else _far_pe_waters(1))
    assert limits == [(1e-10, True)]


def test_fitting_guard_uses_the_auxbasis_of_the_caller(monkeypatch) -> None:
    """The limit is between the tensor sizes of two auxiliary bases of one molecule."""
    qm, larger = _h3o(), "cc-pv5z-jkfit"
    sizes = [_fit_size(qm, auxbasis)[0] for auxbasis in (AUXBASIS, larger)]
    assert sizes[0] < 0.9 * sizes[1]
    monkeypatch.setattr(polarizable_embedding, "TENSOR_BUDGET_MB", sum(sizes) / 2 / 0.8)
    starts = _count_scf(monkeypatch, stop=True)
    with pytest.raises(_Allocated):
        _build(qm)
    assert starts == [1]
    with pytest.raises(ResourceModelDomainError, match="80% of the tensor budget"):
        _build(qm, integrals=IntegralSpec.density_fitting(larger))
    assert starts == [1]


@pytest.mark.parametrize("scale, accepted", [(1.001, True), (0.999, False)])
def test_tensor_over_budget_share_stops_before_scf(monkeypatch, scale, accepted) -> None:
    """The check before the SCF must reject the run, not the check of the finished tensor."""
    qm = _h3o()
    monkeypatch.setattr(polarizable_embedding, "TENSOR_BUDGET_MB", _fit_size(qm)[0] / 0.8 * scale)
    starts = _count_scf(monkeypatch, stop=accepted)
    if accepted:
        with pytest.raises(_Allocated):
            _build(qm)
        assert starts == [1]
    else:
        with pytest.raises(ResourceModelDomainError) as info:
            _build(qm)
        assert starts == []
        assert "80% of the tensor budget" in str(info.value)


@pytest.mark.parametrize("model", MODELS)
def test_disk_tensor_is_rejected(monkeypatch, model) -> None:
    """PySCF writes the tensor to a file when its free memory is too small."""
    from pyscf import df

    if model == "pe":
        pytest.importorskip("cppe")
    build = df.DF.build
    tensors = []

    def on_disk(self):
        self.max_memory = 0
        out = build(self)
        tensors.append(self._cderi)
        return out

    monkeypatch.setattr(df.DF, "build", on_disk)
    with pytest.raises(ResourceModelDomainError, match="on disk"):
        _build(_h3o(), model=model, environment=None if model is None else _far_pe_waters(1))
    assert len(tensors) == 1 and not isinstance(tensors[0], np.ndarray)
