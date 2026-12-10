"""Reports of embedded active-space runs and of SQD Monte Carlo runs."""

from __future__ import annotations

import re
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from q2m3.constants import HARTREE_TO_KCAL_MOL
from q2m3.solvation.sqd_mc import SQDMCResult, render_sqd_mc_summary
from q2m3.sqd.embedded import EmbeddedSQDResult, LoopHistory, render_embedded_report


def _result(**changes) -> EmbeddedSQDResult:
    """A partial-subspace PE result; every number is distinct to catch swapped fields."""
    base = dict(
        total_energy=-246.123456,
        components=MappingProxyType({"qm": -246.1, "electrostatic": -0.02, "induction": -0.0035}),
        density_in=np.eye(2),
        density_out=np.eye(2),
        gamma=np.eye(2),
        e_solver=-10.5,
        determinants=(np.array([1, 2]), np.array([1, 2])),
        determinants_frozen_at=1,
        freeze_sensitivity_ha=2.0e-6,
        freeze_sensitivity_reason=None,
        sampled_iteration=2,
        environment_polarization_ha=-0.0017,
        frame="relaxed",
        frame_source="pe_rhf",
        frame_loss_ha=0.0042,
        solver="sqd",
        history=(LoopHistory((-1.0, -1.1, -1.2), (0.1, 0.01, 0.001), (7, 7, 7), ((2, 2),) * 3),),
        last_delta_e=-3.0e-7,
        last_delta_d=4.0e-5,
        single_shot_energy=-0.00071,
        single_shot_density=0.0031,
        reference_scf_energy=-246.0,
        active_space=(6, 6, "avas"),
        subspace_dims=(18, 17),
        full_subspace=False,
        sqd_result=SimpleNamespace(seed=7),
        parameter_sources=MappingProxyType({"water": ("TIP3P (Jorgensen 1983)", "pna_6w.pot")}),
        pe_options=MappingProxyType({"induced_thresh": 1e-8}),
        wall_s=12.5,
        e_t0=-10.5123,
        residual=0.0123,
        baseline_energy=-10.5121,
        baseline_tier="exact",
        baseline_method="casci (exact)",
    )
    base.update(changes)
    return EmbeddedSQDResult(**base)


def test_report_lists_required_fields():
    full = _result(
        full_subspace=True,
        subspace_dims=(20, 20),
        baseline_energy=None,
        baseline_tier=None,
        baseline_method=None,
    )
    text = render_embedded_report(full)
    for label in (
        "water: TIP3P (Jorgensen 1983); PE pna_6w.pot",
        "Frame: relaxed (pe_rhf)",
        "Active space: 6 electrons, 6 orbitals (avas)",
        "Subspace dimensions: (20, 20)",
        "Full subspace: True",
        "Frame loss",
        "Single shot - self-consistent",
        "qm",
        "electrostatic",
        "induction",
        "Environment polarization",
        "Loop iterations: 3",
        "Wall clock: 12.5 s",
        "SQD seed: 7",
    ):
        assert label in text, label


def test_partial_report_lists_t0_residual_seed_baseline():
    text = render_embedded_report(_result())
    for label in (
        "Full subspace: False",
        "E_solver (SQD): -10.50000000 Ha",
        "E_T0 (exact CASCI): -10.51230000 Ha",
        "Residual E_SQD - E_T0: 0.01230000 Ha",
        "SQD seed: 7",
        "Baseline: -10.51210000 Ha (tier exact, method casci (exact))",
    ):
        assert label in text, label


@pytest.mark.parametrize(
    ("changes", "name"),
    [
        ({"full_subspace": None}, "full_subspace"),
        ({"e_t0": None}, "e_t0"),
        ({"residual": None}, "residual"),
        ({"sqd_result": SimpleNamespace(seed=None)}, "seed"),
        ({"baseline_energy": None}, "baseline_energy"),
    ],
)
def test_report_rejects_missing_field(changes, name):
    with pytest.raises(ValueError, match=name):
        render_embedded_report(_result(**changes))


def test_report_converts_kcal_with_constant():
    text = render_embedded_report(_result())
    match = re.search(r"Residual E_SQD - E_T0: \S+ Ha \((\S+) kcal/mol\)", text)
    assert match is not None
    assert float(match.group(1)) == pytest.approx(0.0123 * HARTREE_TO_KCAL_MOL, rel=1e-9)
    assert HARTREE_TO_KCAL_MOL == 627.5094


def test_report_rejects_banned_terms():
    sources = MappingProxyType({"quantum advantage": ("TIP3P", None)})
    with pytest.raises(ValueError, match="banned"):
        render_embedded_report(_result(parameter_sources=sources))


def _mc_result(callback_times, **changes) -> SQDMCResult:
    n = len(callback_times)
    base = dict(
        mc=SimpleNamespace(
            callback_times=np.array(callback_times),
            quantum_energies=np.full(n, -1.0),
        ),
        initial_step=None,
        sqd_results=(None,) * n,
        accepted=np.zeros(n, dtype=bool),
        min_qm_mm_A=np.full(n, 2.5),
        provenance={"sqd_seed": 0, "random_seed": 42, "parameter_sets": {}},
    )
    base.update(changes)
    return SQDMCResult(**base)


def test_mc_summary_lists_charges_seeds_drift_iterations_time():
    result = _mc_result(
        [1.0, 2.0],
        provenance={
            "domain": "partial",
            "sqd_seed": 5,
            "random_seed": 11,
            "parameter_sets": {
                "quantum": "water PE parameters (pna_6w.pot)",
                "solvent_solvent": "water classical charges and site LJ (TIP3P)",
            },
        },
        active_space_overlap=np.array([0.97, 0.995]),
        loop_iterations=np.array([4, 6]),
    )
    text = render_sqd_mc_summary(result)
    for label in (
        "QM-MM charges: water PE parameters (pna_6w.pot)",
        "Solvent-solvent charges: water classical charges and site LJ (TIP3P)",
        "SQD seed: 5",
        "MC seed: 11",
        "Minimum active-space overlap: 0.970",
        "Loop iterations: total 10, max 6",
        "Step wall clock: 3.0 s",
    ):
        assert label in text, label


def test_mc_summary_keeps_point_charge_route_text():
    text = render_sqd_mc_summary(_mc_result([0.5]))
    assert "Minimum active-space overlap: not tracked" in text
    assert "Loop iterations: not tracked" in text


def test_mc_summary_reports_equilibration_drift():
    # Trial energies fall by 1 mHa per step; the last trial failed the partition check.
    energies = np.append(-1.0 - 0.001 * np.arange(10), np.inf)
    result = _mc_result([1.0] * 11)
    result.mc.quantum_energies = energies
    text = render_sqd_mc_summary(result)
    finite = energies[np.isfinite(energies)]
    # Ten finite points give five windows of two; drift = last window mean - first.
    drift_mha = (finite[8:].mean() - finite[:2].mean()) * 1000
    assert drift_mha == pytest.approx(-8.0)
    line = next(row for row in text.splitlines() if row.startswith("- Drift diagnostic"))
    assert "detect_equilibration" in line
    assert f"drift {drift_mha:.3f} mHa" in line
    assert "monotonic yes" in line


def test_mc_summary_reports_short_trajectory_drift():
    text = render_sqd_mc_summary(_mc_result([1.0, 2.0]))
    assert "- Drift diagnostic (detect_equilibration): fewer than 10 finite energies" in text


def test_mc_summary_renders_embedded_step_rows():
    with_baseline = _result(total_energy=-1.2, e_solver=-1.0100, baseline_energy=-1.0125)
    without_baseline = _result(full_subspace=True, baseline_energy=None, baseline_tier=None)
    result = _mc_result(
        [1.0, 1.0],
        sqd_results=(with_baseline, without_baseline),
        accepted=np.array([True, False]),
    )
    text = render_sqd_mc_summary(result)
    # delta = (e_solver - baseline_energy) in mHa; both energies exclude the PE correction.
    delta_mha = (-1.0100 - (-1.0125)) * 1000
    assert f"| 0 | yes | {delta_mha:.2f} | exact | casci (exact) |" in text
    assert "| 1 | no | - |" in text
