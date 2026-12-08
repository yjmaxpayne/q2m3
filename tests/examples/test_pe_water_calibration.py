# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT
"""Physical checks of the S66 #18 water-pyridine calibration (6-31G*).

The checks use physical constraints only. They do not compare with stored
prototype numbers.
"""

import numpy as np
import pytest

pytest.importorskip("cppe")

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def result():
    from examples.sqd.pe_water_calibration import calibrate

    return calibrate("6-31g*")


def test_heitler_london_density_conserves_electron_count(result):
    s = result["dimer_mol"].intor("int1e_ovlp")
    n_electrons = result["dimer_mol"].nelectron
    assert abs(np.trace(result["hl_density"] @ s) - n_electrons) <= 1e-10


def test_heitler_london_density_is_idempotent(result):
    # A non-orthogonalized product of monomer orbitals keeps Tr(D.S) = N, so only
    # idempotency (D S D = 2 D) shows that the Loewdin step was applied.
    d = result["hl_density"]
    s = result["dimer_mol"].intor("int1e_ovlp")
    assert np.max(np.abs(d @ s @ d - 2 * d)) <= 1e-10


def test_heitler_london_energy_lies_above_dimer_scf(result):
    e = result["energies"]
    assert e["heitler_london"] >= e["dimer"]


def test_point_charges_share_the_pe_monopole_source(result):
    pc, pe = result["point_charge"], result["pe_full"]
    assert pc["source"] == pe["source"]
    np.testing.assert_array_equal(pc["charges"], pe["potential"].m0)


def test_recovery_uses_relaxation_energies_only(result):
    e = result["energies"]
    supermolecule = e["dimer"] - e["heitler_london"]
    pc = result["point_charge"]
    pe = result["pe_full"]
    expected = {
        "point_charge": (pc["e_relaxed"] - pc["e_frozen"]) / supermolecule,
        "pe_full_relaxed": (pe["e_relaxed"] - pe["e_static_reference"]) / supermolecule,
    }
    for key, value in expected.items():
        assert result["recovery"][key] == pytest.approx(value, rel=0, abs=1e-12)
    # The total QM/MM interaction differs from the relaxation energy here.
    total = (pc["e_relaxed"] - e["vacuum"]) / supermolecule
    assert abs(total - result["recovery"]["point_charge"]) > 1e-3


def test_report_lists_the_recovery_criterion_fields(result):
    report = result["recovery_criterion"]
    assert report["frame"] == "relaxed"
    assert report["level"] == "HF"
    assert report["basis"] == "6-31g*"
    assert report["pe_source"] == report["point_charge_source"]
    assert report["difference"] == pytest.approx(
        report["recovery_pe"] - report["recovery_point_charge"], rel=0, abs=1e-15
    )
    assert report["passed"] == (report["difference"] >= 0.25)
    for key in ("pe_full_vacuum_frame", "pe_m0_polarizability_relaxed"):
        assert key in result["recovery"]
