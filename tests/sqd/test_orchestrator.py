"""Public SQD entry points execute and preserve the scientific result contract."""

import importlib
import json
import multiprocessing
import os
import signal
import subprocess
import sys
import threading
from contextlib import nullcontext, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.sqd


def mod():
    return importlib.import_module("q2m3.sqd.orchestrator")


def assert_same_energy(actual, expected):
    assert actual == pytest.approx(expected, abs=1e-10, rel=0)


def test_energy_oracle_rejects_ten_nanohartree_error():
    with pytest.raises(AssertionError):
        assert_same_energy(-75.0 + 1e-8, -75.0)


def test_geometry_reference_only_roundtrip(tmp_path):
    from q2m3.utils.io import save_json_results

    result = mod().run_sqd(
        ["H", "H"],
        np.array([[0, 0, 0], [0, 0, 0.74]]),
        active_electrons=2,
        active_orbitals=2,
        mode="reference_only",
        verbose=False,
    )
    assert result.validate() is result
    assert result.baseline_tier == "T0"
    assert result.baseline_energy < result.hf_energy
    assert result.sqd_energy is None
    assert result.backend is None
    assert result.null_reasons["shots"] == "reference_only"
    assert result.diagnostics["resources"]["peak_rss_mb"] > 0
    path = tmp_path / "reference.json"
    save_json_results(result, path)
    assert json.loads(path.read_text())["status"] == "reference_only"
    with pytest.raises(TypeError):
        result.provenance["seed"] = 4


@pytest.fixture(scope="module")
def h2_data():
    from q2m3.molecule import MoleculeConfig
    from q2m3.sqd.ansatz import build_ccsd_seed
    from q2m3.sqd.integrals import build_integrals

    data = build_integrals(
        MoleculeConfig("h2", ["H", "H"], [[0, 0, 0], [0, 0, 0.9]], 0, 2, 4, "6-31g"),
        host_available_mb=4096,
    )
    return data, build_ccsd_seed(data, host_available_mb=4096)


def low(data, seed_data, **kwargs):
    return mod().run_sqd_from_integrals(
        data.h1,
        data.h2,
        data.e_core,
        norb=data.norb,
        nelec=data.nelec,
        context=data.context,
        seed_data=seed_data,
        **kwargs,
    )


def test_full_high_low_same_frame_seed(h2_data, tmp_path):
    from q2m3.sqd.config import LUCJConfig
    from q2m3.utils.io import save_json_results

    data, seed_data = h2_data
    lucj = LUCJConfig(n_reps=2, shots=512)
    high = mod().run_sqd(
        ["H", "H"],
        np.array([[0, 0, 0], [0, 0, 0.9]]),
        active_electrons=2,
        active_orbitals=4,
        basis="6-31g",
        lucj=lucj,
        seed=31,
        verbose=False,
    )
    result = low(data, seed_data, lucj=lucj, seed=31)
    for key in (
        "sqd_energy",
        "baseline_energy",
        "hf_energy",
        "iso_active_space_ccsd_energy",
        "iso_ndet_sci_energy",
        "iso_ndet_random_energy",
    ):
        assert_same_energy(getattr(high, key), getattr(result, key))
    assert high.subspace_dims == result.subspace_dims
    assert high.unique_dets_vs_shots == result.unique_dets_vs_shots
    assert result.seed == 31
    assert result.backend == "ffsim"
    assert result.provenance["context"]["hamiltonian_id"] == data.context.hamiltonian_id
    assert result.diagnostics["diagonalization_allocations"]
    path = tmp_path / "full.json"
    save_json_results(result, path)
    assert len(json.loads(path.read_text())) == 40


@pytest.mark.parametrize("tier", ["T1", "T2"])
def test_actual_downgraded_solver_result_json(h2_data, monkeypatch, tmp_path, tier):
    from q2m3.sqd import reference as reference_module
    from q2m3.utils.io import save_json_results

    original = reference_module.build_reference_candidates

    def candidates(*args, **kwargs):
        return tuple(
            replace(c, estimated_wall_s=1e8) if c.tier != tier else c
            for c in original(*args, **kwargs)
        )

    monkeypatch.setattr(reference_module, "build_reference_candidates", candidates)
    data, _ = h2_data
    with pytest.warns(RuntimeWarning, match="downgrad"):
        result = low(data, None, mode="reference_only")
    assert result.baseline_tier == tier
    assert result.baseline_downgrade_reason
    assert result.warnings
    assert result.baseline_uncertainty_mHa is None
    assert result.reference_attempts[-1].outcome == "success"
    path = tmp_path / f"{tier}.json"
    save_json_results(result, path)
    assert json.loads(path.read_text())["baseline_tier"] == tier


def test_seed_propagation_and_reference_only_omits_work(h2_data, monkeypatch):
    from q2m3.sqd.config import LUCJConfig

    engine = mod()
    for name in ("diagonalize_samples", "run_reference", "run_comparisons"):
        original = getattr(engine, name)

        def checked(*args, _original=original, **kwargs):
            assert kwargs["seed"] == 71
            return _original(*args, **kwargs)

        monkeypatch.setattr(engine, name, checked)
    sample = engine.FfsimSampler.sample

    def checked_sample(*args, **kwargs):
        assert kwargs["seed"] == 71
        return sample(*args, **kwargs)

    monkeypatch.setattr(engine.FfsimSampler, "sample", checked_sample)
    data, seed_data = h2_data
    low(data, seed_data, lucj=LUCJConfig(shots=128), seed=71)

    def forbidden(*args, **kwargs):
        raise AssertionError("reference-only executed SQD work")

    for name in ("build_lucj_from_integrals", "diagonalize_samples", "run_comparisons"):
        monkeypatch.setattr(engine, name, forbidden)
    monkeypatch.setattr(engine.FfsimSampler, "sample", forbidden)
    assert low(data, None, mode="reference_only", seed=71).status == "reference_only"


@pytest.mark.parametrize("failure", ["sampling", "ccsd", "budget", "baseline", "validate"])
def test_failures_never_return_success(h2_data, monkeypatch, failure):
    from q2m3.sqd.config import LUCJConfig, ReferenceConfig
    from q2m3.sqd.exceptions import (
        BaselineUnavailableError,
        CCSDConvergenceError,
        ResourceLimitError,
        SamplingIntegrityError,
    )

    data, seed_data = h2_data
    options = {"lucj": LUCJConfig(shots=128)}
    if failure == "sampling":

        def fail(*args, **kwargs):
            raise SamplingIntegrityError("injected bad sampling")

        monkeypatch.setattr(mod().FfsimSampler, "sample", fail)
        expected = SamplingIntegrityError
    elif failure == "ccsd":
        seed_data = replace(seed_data, converged=False)
        expected = CCSDConvergenceError
    elif failure == "budget":
        options["reference"] = ReferenceConfig(rss_budget_mb=1)
        expected = ResourceLimitError
    elif failure == "baseline":
        from q2m3.sqd import reference as reference_module

        original = reference_module.build_reference_candidates
        monkeypatch.setattr(
            reference_module,
            "build_reference_candidates",
            lambda *a, **k: tuple(replace(c, estimated_wall_s=1e8) for c in original(*a, **k)),
        )
        expected = BaselineUnavailableError
    else:
        options["seed"] = -1
        expected = ValueError
    with pytest.raises(expected):
        low(data, seed_data, **options)


def test_budget_guard_is_consumed_before_prepare(h2_data, monkeypatch):
    from q2m3.sqd.exceptions import ResourceLimitError

    def denied(*args, **kwargs):
        raise ResourceLimitError("preallocation guard consumed")

    monkeypatch.setattr(mod(), "guard_allocation", denied)
    with pytest.raises(ResourceLimitError, match="preallocation guard consumed"):
        low(*h2_data)


def test_low_seed_actual_energy_is_authenticated(h2_data):
    from q2m3.sqd.exceptions import ProvenanceMismatchError

    data, seed_data = h2_data
    with pytest.raises(ProvenanceMismatchError):
        low(
            data, replace(seed_data, ccsd_energy=seed_data.ccsd_energy + 0.1), mode="reference_only"
        )


def _detached_sleeper(path):
    os.setsid()
    Path(path).write_text(str(os.getpid()))
    sleep(30)


def _nested_sleep(path):
    child = multiprocessing.get_context("fork").Process(target=_detached_sleeper, args=(path,))
    child.start()
    sleep(30)


def test_timeout_terminates_descendant_in_another_session(tmp_path):
    from q2m3.sqd.exceptions import ReferenceTimeoutError

    path = tmp_path / "descendant.pid"
    with pytest.raises(ReferenceTimeoutError):
        mod()._supervise(_nested_sleep, (str(path),), {}, deadline=monotonic() + 0.5, cap=8192)
    pid = int(path.read_text())
    for _ in range(100):
        try:
            state = Path(f"/proc/{pid}/stat").read_text().split()[2]
        except (FileNotFoundError, ProcessLookupError):
            break
        if state == "Z":
            break
        sleep(0.01)
    else:
        pytest.fail("detached grandchild survived deadline cancellation")


@dataclass(frozen=True)
class _LargeResult:
    """Worker result that does not fit in a Linux pipe (64 KiB)."""

    data: bytes = b"x" * 1_000_000
    warnings: tuple[str, ...] = ()


def _supervise_sleeper(where, log):
    """Supervise workers that log their pid, sleep, and return a large result."""
    from q2m3.sqd import reference

    engine = mod()
    # The transport rebuilds only records that q2m3.sqd defines.
    _LargeResult.__module__, engine._LargeResult = engine.__name__, _LargeResult

    def work(inner=lambda: sleep(1)):
        with open(log, "a") as stream:
            stream.write(f"{os.getpid()}\n")
        inner()
        return _LargeResult()

    def supervise_reference():
        solver = SimpleNamespace(solve=work)
        result, *_ = reference._supervise(solver, (), {}, monotonic() + 60, 1e6)
        assert result.data == _LargeResult().data

    def supervise_orchestrator(*args):
        result, _ = engine._supervise(work, args, {}, deadline=monotonic() + 60, cap=1e6)
        assert result.data == _LargeResult().data  # the worker adds its own warnings

    def supervise_from_two_threads():
        # Both pipes exist before either fork, so each worker inherits the pipe of the other.
        barrier, forked = threading.Barrier(2, timeout=10), threading.Event()
        calls, rss_mb = threading.local(), engine._rss_mb

        def rss_after_both_pipes(pid):
            # The supervisor makes its first call before its fork, and its second call after it.
            calls.count = getattr(calls, "count", 0) + 1
            if calls.count == 1 and barrier.wait():
                forked.wait(10)  # the filelock package rejects two forks at the same time
            elif calls.count == 2:
                forked.set()
            return rss_mb(pid)

        engine._rss_mb = rss_after_both_pipes
        other = threading.Thread(target=supervise_orchestrator)
        other.start()
        supervise_orchestrator()
        other.join()

    def probe_blocked_pool():
        # A started ffsim pool makes the probe wait forever. A long sleep stands for that.
        engine._pool_operation = lambda: work(lambda: sleep(60))
        sys.modules.setdefault("ffsim", None)
        engine._check_fork_safety()

    {
        "orchestrator": supervise_orchestrator,
        "reference": supervise_reference,
        "nested": lambda: supervise_orchestrator(supervise_reference),
        "threads": supervise_from_two_threads,
        "probe": probe_blocked_pool,
    }[where]()


def _is_running(pid):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return False
    return state not in "ZX"  # a zombie shows X for a moment while its parent reaps it


@pytest.mark.parametrize(
    ("where", "workers", "signum"),
    [
        ("orchestrator", 1, signal.SIGKILL),
        ("orchestrator", 1, signal.SIGTERM),
        ("reference", 1, signal.SIGKILL),
        ("reference", 1, signal.SIGTERM),
        ("nested", 2, signal.SIGKILL),
        ("threads", 2, signal.SIGKILL),
        ("probe", 1, signal.SIGKILL),
    ],
)
def test_worker_ends_when_a_signal_ends_its_parent(tmp_path, where, workers, signum):
    log, pids = tmp_path / "workers.pid", []
    log.touch()
    parent = multiprocessing.get_context("fork").Process(
        target=_supervise_sleeper, args=(where, log)
    )
    parent.start()
    try:
        deadline = monotonic() + 20
        while len(pids) < workers and monotonic() < deadline:
            sleep(0.01)
            pids = [int(pid) for pid in log.read_text().split()]
        assert len(pids) == workers
        os.kill(parent.pid, signum)
        parent.join()
        assert parent.exitcode == -signum  # the signal ended it, so no finally block ran
        deadline = monotonic() + 5
        while any(map(_is_running, pids)) and monotonic() < deadline:
            sleep(0.01)
        assert not [pid for pid in pids if _is_running(pid)]
    finally:
        parent.kill()
        parent.join()
        for pid in filter(_is_running, pids):
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize("where", ["orchestrator", "reference", "nested", "threads"])
def test_large_result_returns_when_no_signal_arrives(tmp_path, where):
    log = tmp_path / "workers.pid"
    log.touch()
    parent = multiprocessing.get_context("fork").Process(
        target=_supervise_sleeper, args=(where, log)
    )
    parent.start()
    try:
        parent.join(30)
        assert parent.exitcode == 0
    finally:
        parent.kill()
        parent.join()


@pytest.mark.parametrize("parent_is_alive", [True, False])
def test_worker_runs_only_when_its_parent_is_alive(tmp_path, parent_is_alive):
    """The parent can end after the fork and before the child subscribes to that event."""
    from q2m3.sqd.reference import _end_with_parent

    marker = tmp_path / "ran"
    parent_pid = os.getpid() if parent_is_alive else os.getppid()
    child = multiprocessing.get_context("fork").Process(
        target=_end_with_parent, args=(parent_pid, marker.touch)
    )
    child.start()
    child.join()
    assert marker.exists() == parent_is_alive


@pytest.mark.parametrize("status", [0, -1])
def test_worker_runs_only_when_the_kernel_accepts_the_subscription(monkeypatch, status):
    """A sandbox can refuse prctl. The worker must then fail, and not run without a guard."""
    from q2m3.sqd.reference import _end_with_parent

    requests, runs = [], []

    def prctl(*args):  # a real call would subscribe the test process
        requests.append(args)
        return status

    monkeypatch.setattr("ctypes.CDLL", lambda *args, **kwargs: SimpleNamespace(prctl=prctl))
    outcome = pytest.raises(OSError, match="PR_SET_PDEATHSIG") if status else nullcontext()
    with outcome:
        _end_with_parent(os.getppid(), runs.append, "ran")
    assert requests == [(1, signal.SIGKILL, 0, 0, 0)]
    assert runs == ([] if status else ["ran"])


def _allocate_until_killed():
    arrays = []
    while True:
        arrays.append(np.ones(4_000_000, dtype=np.float64))
        sleep(0.02)


def test_runtime_rss_guard_stops_actual_allocation():
    from q2m3.sqd.exceptions import ResourceLimitError

    engine = mod()
    cap = 2 * engine._rss_mb(os.getpid()) + 180
    with pytest.raises(ResourceLimitError, match="process tree RSS"):
        engine._supervise(_allocate_until_killed, (), {}, deadline=monotonic() + 10, cap=cap)


@pytest.mark.parametrize("entry", ["geometry", "integrals"])
@pytest.mark.parametrize("gate", ["validate", "guard"])
def test_public_entry_consumes_gate_before_numerical_work(h2_data, monkeypatch, entry, gate):
    from q2m3.sqd.exceptions import ResourceLimitError

    engine = mod()
    expected = ValueError if gate == "validate" else ResourceLimitError

    def reject(*args, **kwargs):
        raise expected("entry gate deliberately denied")

    def forbidden(*args, **kwargs):
        raise AssertionError("numerical work started before entry gate")

    monkeypatch.setattr(engine, "build_integrals", forbidden)
    monkeypatch.setattr(engine, "build_lucj_from_integrals", forbidden)
    if gate == "guard":
        monkeypatch.setattr(engine, "guard_allocation", reject)
    elif entry == "geometry":
        monkeypatch.setattr(engine.SQDConfig, "validate", reject)
    else:
        monkeypatch.setattr(engine, "validate_integral_inputs", reject)
    with pytest.raises(expected, match="entry gate deliberately denied"):
        if entry == "geometry":
            engine.run_sqd(
                ["H", "H"],
                np.array([[0, 0, 0], [0, 0, 0.74]]),
                active_electrons=2,
                active_orbitals=2,
                verbose=False,
            )
        else:
            low(*h2_data)


def test_geometry_ccsd_failure_precedes_reference(monkeypatch):
    from q2m3.sqd.exceptions import CCSDConvergenceError

    def failed_seed(*args, **kwargs):
        raise CCSDConvergenceError("geometry seed failed")

    def forbidden(*args, **kwargs):
        raise AssertionError("reference ran after failed CCSD")

    engine = mod()
    monkeypatch.setattr(engine, "build_ccsd_seed", failed_seed)
    monkeypatch.setattr(engine, "run_reference", forbidden)
    with pytest.raises(CCSDConvergenceError, match="geometry seed failed"):
        engine.run_sqd(
            ["H", "H"],
            np.array([[0, 0, 0], [0, 0, 0.74]]),
            active_electrons=2,
            active_orbitals=2,
            verbose=False,
        )


def test_partial_result_payload_remains_deadline_supervised(monkeypatch):
    import struct

    from q2m3.sqd.exceptions import ReferenceTimeoutError

    def partial_writer(sender, function, args, kwargs):
        os.setsid()
        os.write(sender.fileno(), struct.pack("!i", 10000) + b"partial")
        sleep(2)
        sender.close()

    monkeypatch.setattr(mod(), "_worker", partial_writer)
    started = monotonic()
    with pytest.raises(ReferenceTimeoutError):
        mod()._supervise(lambda: None, (), {}, deadline=started + 0.2, cap=8192)
    assert monotonic() - started < 1


def test_result_reconstruction_remains_deadline_supervised(monkeypatch):
    from q2m3.sqd.exceptions import ReferenceTimeoutError

    def payload_writer(sender, function, args, kwargs):
        os.setsid()
        sender.send(("result", ("value", np.ones(200_000))))
        sender.close()

    original = mod()._unwire

    def slow_reconstruction(value):
        sleep(1.2)
        return original(value)

    monkeypatch.setattr(mod(), "_worker", payload_writer)
    monkeypatch.setattr(mod(), "_unwire", slow_reconstruction)
    started = monotonic()
    with pytest.raises(ReferenceTimeoutError):
        mod()._supervise(lambda: None, (), {}, deadline=started + 0.3, cap=8192)
    assert monotonic() - started < 1


def test_float32_reference_hf_uses_float64_physical_arithmetic(h2_data):
    from q2m3.sqd.integrals import hamiltonian_id

    data, _ = h2_data
    h1, h2 = data.h1.astype(np.float32), data.h2.astype(np.float32)
    context = replace(
        data.context,
        hamiltonian_id=hamiltonian_id(h1, h2, data.e_core, norb=data.norb, nelec=data.nelec),
    )
    result = mod().run_sqd_from_integrals(
        h1,
        h2,
        data.e_core,
        norb=data.norb,
        nelec=data.nelec,
        context=context,
        seed_data=None,
        mode="reference_only",
    )
    one, two = h1.astype(np.float64), h2.astype(np.float64)
    o = data.nelec[0]
    expected = data.e_core + sum(2 * one[i, i] for i in range(o))
    expected += sum(2 * two[i, i, j, j] - two[i, j, j, i] for i in range(o) for j in range(o))
    assert result.hf_energy == pytest.approx(expected, abs=1e-12, rel=0)


@pytest.mark.parametrize("entry", ["geometry", "integrals"])
@pytest.mark.parametrize("mode", ["full", "reference_only"])
def test_public_entries_keep_timing_keys_and_reasons(h2_data, entry, mode):
    """The extra stages of the embedded path must not reach the public entries."""
    data, seed_data = h2_data
    if entry == "geometry":
        result = mod().run_sqd(
            ["H", "H"],
            np.array([[0, 0, 0], [0, 0, 0.9]]),
            active_electrons=2,
            active_orbitals=4,
            basis="6-31g",
            verbose=False,
            mode=mode,
        )
        absent = set()
    else:
        result = low(data, seed_data if mode == "full" else None, mode=mode)
        absent = {"geometry", "integrals", "ccsd"}
    if mode == "reference_only":
        absent |= {"ccsd", "prepare", "sample", "diagonalize", "comparison"}
    assert set(result.timings_s) == {
        "geometry",
        "integrals",
        "ccsd",
        "prepare",
        "sample",
        "diagonalize",
        "reference",
        "comparison",
        "total",
    }
    reasons = {k: v for k, v in result.null_reasons.items() if k.startswith("timings_s.")}
    assert reasons == {f"timings_s.{name}": "not_executed" for name in absent}
    assert not [key for key in result.diagnostics if key.startswith("_")]


POOL_SCRIPT = """
import json, sys, time
import ffsim
import numpy as np
from q2m3.interfaces.embedded_frame import ActiveSpaceSpec
from q2m3.molecule import MoleculeConfig
from q2m3.sqd import embedded, orchestrator
from q2m3.sqd.config import ReferenceConfig

def h2_run(mode):
    return orchestrator.run_sqd(
        ["H", "H"], np.array([[0, 0, 0], [0, 0, 0.74]]), active_electrons=2,
        active_orbitals=2, reference=ReferenceConfig(wall_budget_s=60), verbose=False, mode=mode,
    )

def build(solver):
    h2 = MoleculeConfig("h2", ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], 0, 2, 2, "sto-3g")
    return embedded.build_embedded_problem(
        h2, active=ActiveSpaceSpec.contiguous(2, 2), environment=None, model=None,
        frame="vacuum", solver=solver,
    )

def failure(call, *args):
    start = time.monotonic()
    try:
        call(*args)
    except Exception as error:
        return [type(error).__name__, str(error), time.monotonic() - start]
    return ["no error", "", time.monotonic() - start]

frames = []
build_frame = embedded.build_frame
embedded.build_frame = lambda *args: frames.append(args) or build_frame(*args)
if sys.argv[1] == "started":
    state = ffsim.hartree_fock_state(2, (1, 1))
    ffsim.apply_diag_coulomb_evolution(state, np.eye(2), 0.1, 2, (1, 1))
    report = dict(run=failure(h2_run, "full"), build=failure(build, "sqd"), frames=len(frames))
    report["reference_status"] = h2_run("reference_only").status
    report["casci_solver"] = build("casci").solver
else:
    report = dict(energy=h2_run("full").sqd_energy, solver=build("sqd").solver)
print(json.dumps(report))
"""


def _pool_report(state):
    """Run POOL_SCRIPT in a new interpreter: a pool in this process would stop later tests."""
    process = subprocess.run(
        [sys.executable, "-c", POOL_SCRIPT, state],
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    return json.loads(process.stdout.splitlines()[-1])


def test_started_ffsim_pool_raises_before_work():
    """A forked worker cannot use the pool of its parent, so the entries must not wait for it."""
    report = _pool_report("started")
    for entry in ("run", "build"):
        kind, message, seconds = report[entry]
        assert kind == "RuntimeError", report[entry]
        assert "thread pool" in message and "new process" in message
        assert seconds < 40  # the wall budget of the run is 60 s
    assert report["frames"] == 0
    assert report["reference_status"] == "reference_only"
    assert report["casci_solver"] == "casci"


def test_imported_ffsim_without_pool_runs():
    """The import alone starts no pool, so it must not block an SQD run."""
    report = _pool_report("imported")
    assert report["energy"] == pytest.approx(-1.1372838344885, abs=1e-6)
    assert report["solver"] == "sqd"


THREAD_PROBE = """
import json, os, pathlib, sys
import pytest

class Probe:
    passed = []

    def pytest_collection_finish(self):
        self.before = len(os.listdir("/proc/self/task"))

    def pytest_runtest_logreport(self, report):
        if report.when == "call" and report.passed:
            self.passed.append(report.nodeid.rpartition("::")[2])

    def pytest_sessionfinish(self):
        self.after = len(os.listdir("/proc/self/task"))

probe = Probe()
code = pytest.main(["-p", "no:cacheprovider", "-o", "addopts=", "-q", sys.argv[1]], plugins=[probe])
report = dict(started=probe.after - probe.before, passed=probe.passed)
pathlib.Path(sys.argv[2]).write_text(json.dumps(report))
sys.exit(code)
"""


def test_sampling_tests_do_not_start_a_thread_pool(tmp_path):
    """A later test in the same process forks, and a fork does not copy pool threads.

    The forked SQD worker would then wait until its wall budget expires.
    """
    path = tmp_path / "threads.json"
    process = subprocess.run(
        [sys.executable, "-c", THREAD_PROBE, "tests/sqd/test_sampling.py", str(path)],
        cwd=Path(__file__).parents[2],
        # Fix the pool size: an inherited small value would hide the pool from the threshold.
        env={**os.environ, "RAYON_NUM_THREADS": str(os.cpu_count())},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    report = json.loads(path.read_text())
    assert "test_h2_prepare_and_seeded_samples" in report["passed"]
    assert report["started"] < os.cpu_count() / 2
