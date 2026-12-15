# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Tests for the neutral MM environment data model.

The numbers below are synthetic test data, not registered physical parameters.
"""

from pathlib import Path

import numpy as np
import pytest

from q2m3.environment import (
    MMEnvironment,
    PEParams,
    PEPotential,
    PlacedMolecule,
    SolventSpecies,
)

CLASSICAL = np.array([-0.8, 0.4, 0.4])
M0 = np.array([-0.7, 0.35, 0.35])
M1 = np.array([[0.1, -0.2, 0.3], [0.05, 0.02, -0.04], [-0.03, 0.06, 0.01]])
# Six components in the order xx, xy, xz, yy, yz, zz; all different.
M2 = np.array(
    [
        [0.11, 0.21, 0.31, 0.41, 0.51, 0.61],
        [0.12, -0.22, 0.32, -0.42, 0.52, -0.62],
        [0.13, 0.23, -0.33, 0.43, -0.53, 0.63],
    ]
)
ALPHA = np.array(
    [
        [5.0, 0.3, -0.2, 4.0, 0.1, 3.0],
        [2.0, 0.1, 0.4, 1.5, -0.3, 1.0],
        [2.2, -0.2, 0.1, 1.4, 0.2, 0.9],
    ]
)
COORDS = np.array([[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.76, 0.59, 0.0]])


def make_pe(m0=M0, orders=(0, 1, 2), extra=None) -> PEParams:
    multipoles = {0: m0, 1: M1, 2: M2}
    multipoles = {k: multipoles[k] for k in orders}
    if extra:
        multipoles.update(extra)
    return PEParams(multipoles=multipoles, polarizability=ALPHA, source="synthetic test data")


def make_species(charges=CLASSICAL, coords=COORDS, pe="default", name="W") -> SolventSpecies:
    return SolventSpecies(
        name=name,
        symbols=("O", "H", "H"),
        local_coords=coords,
        charges=charges,
        lj_sigma=np.array([3.0, 0.0, 0.0]),
        lj_epsilon=np.array([0.1, 0.0, 0.0]),
        net_charge=0.0,
        source="synthetic test data",
        pe=make_pe() if pe == "default" else pe,
    )


def rotation_about(axis, angle) -> np.ndarray:
    k = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * kx + (1 - np.cos(angle)) * kx @ kx


def sym6_to_3x3(v) -> np.ndarray:
    xx, xy, xz, yy, yz, zz = v
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def two_molecule_environment() -> MMEnvironment:
    species = make_species()
    return MMEnvironment(
        (
            PlacedMolecule(species, np.eye(3), np.zeros(3)),
            PlacedMolecule(species, rotation_about((0, 0, 1), 0.4), np.array([3.0, 0.0, 0.0])),
        )
    )


# --- charge sums, orders and arrays (SolventSpecies guard) ---


def test_species_accepts_consistent_charges():
    shift = np.array([5e-7, 0.0, 0.0])
    species = make_species(charges=CLASSICAL + shift, pe=make_pe(m0=M0 + shift))
    assert abs(species.charges.sum() - species.net_charge) > 4e-7


def test_species_rejects_classical_charge_sum_mismatch():
    make_species(pe=None)
    with pytest.raises(ValueError, match="classical charges sum"):
        make_species(charges=CLASSICAL + np.array([0.1, 0.0, 0.0]), pe=None)


def test_species_rejects_m0_sum_mismatch():
    make_species()
    with pytest.raises(ValueError, match="M0 sum"):
        make_species(pe=make_pe(m0=M0 + np.array([0.1, 0.0, 0.0])))


def test_species_rejects_multipole_order_above_two():
    make_species()
    with pytest.raises(ValueError, match="multipole order"):
        make_species(pe=make_pe(extra={3: np.zeros((3, 10))}))


@pytest.mark.parametrize("case", ["shape", "nan", "inf"])
def test_species_rejects_bad_arrays(case):
    make_species()
    if case == "shape":
        kwargs, match = {"coords": COORDS[:, :2]}, "shape"
    elif case == "nan":
        coords = COORDS.copy()
        coords[1, 2] = np.nan
        kwargs, match = {"coords": coords}, "finite"
    else:
        m0 = np.array([np.inf, -np.inf, 0.0])
        kwargs, match = {"pe": make_pe(m0=m0)}, "finite"
    with pytest.raises(ValueError, match=match):
        make_species(**kwargs)


# --- placement and tensor rotation ---


@pytest.mark.parametrize(
    "rotation",
    [
        pytest.param(
            np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), id="non_orthogonal"
        ),
        pytest.param(np.diag([1.0, 1.0, -1.0]), id="reflection"),
    ],
)
def test_placed_molecule_rejects_improper_rotation(rotation):
    species = make_species()
    PlacedMolecule(species, rotation_about((1, 2, 3), 0.7), np.zeros(3))
    match = "orthogonal" if np.isclose(np.linalg.det(rotation), 1.0) else "determinant"
    with pytest.raises(ValueError, match=match):
        PlacedMolecule(species, rotation, np.zeros(3))


def test_placed_molecule_rotates_pe_tensors():
    r = rotation_about((1, 2, 3), 0.7)
    assert np.max(np.abs(r - r.T)) > 0.1
    origin = np.array([1.0, -2.0, 0.5])
    placed = PlacedMolecule(make_species(), r, origin)

    expected_m2 = np.array([r @ sym6_to_3x3(v) @ r.T for v in M2])
    expected_alpha = np.array([r @ sym6_to_3x3(v) @ r.T for v in ALPHA])
    got_m2 = np.array([sym6_to_3x3(v) for v in placed.m2])
    got_alpha = np.array([sym6_to_3x3(v) for v in placed.polarizability])

    np.testing.assert_allclose(placed.coords, COORDS @ r.T + origin, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(placed.m0, M0)
    np.testing.assert_allclose(placed.m1, M1 @ r.T, rtol=0, atol=1e-12)
    np.testing.assert_allclose(got_m2, expected_m2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(got_alpha, expected_alpha, rtol=0, atol=1e-12)


# --- QM-MM charges and classical charges ---


def test_qmmm_charges_match_potential_m0_site_by_site():
    env = two_molecule_environment()
    coords, charges = env.qmmm_charges()
    potential = env.pe_potential()
    assert not np.array_equal(charges, np.tile(CLASSICAL, 2))
    np.testing.assert_array_equal(charges, potential.m0)
    np.testing.assert_array_equal(charges, np.tile(M0, 2))
    np.testing.assert_array_equal(coords, potential.coords)


def test_classical_charges_use_registered_classical_charges():
    env = two_molecule_environment()
    np.testing.assert_array_equal(env.classical_charges(), np.tile(CLASSICAL, 2))


def test_qmmm_charges_fall_back_to_classical_without_pe():
    plain = PlacedMolecule(make_species(pe=None, name="plain"), np.eye(3), np.zeros(3))
    pe = PlacedMolecule(make_species(), np.eye(3), np.array([4.0, 0.0, 0.0]))
    _, charges = MMEnvironment((plain, pe)).qmmm_charges()
    np.testing.assert_array_equal(charges, np.concatenate([CLASSICAL, M0]))


def test_empty_environment_returns_empty_charge_arrays():
    """An environment without molecules gives empty arrays from both charge sets."""
    env = MMEnvironment()
    coords, charges = env.qmmm_charges()
    assert coords.shape == (0, 3)
    assert charges.shape == (0,)
    assert env.classical_charges().shape == (0,)


# --- potential description ---


def test_pe_potential_rejects_molecule_without_pe():
    two_molecule_environment().pe_potential()
    plain = PlacedMolecule(make_species(pe=None, name="plain"), np.eye(3), np.zeros(3))
    env = MMEnvironment((two_molecule_environment().molecules[0], plain))
    with pytest.raises(ValueError, match="no PE parameters"):
        env.pe_potential()


def test_pe_potential_writes_missing_orders_as_zero():
    species = make_species(pe=make_pe(orders=(0, 2)))
    potential = MMEnvironment((PlacedMolecule(species, np.eye(3), np.zeros(3)),)).pe_potential()
    assert potential.m1.shape == (3, 3)
    np.testing.assert_array_equal(potential.m1, np.zeros((3, 3)))
    np.testing.assert_allclose(potential.m2, M2, rtol=0, atol=1e-15)


def test_pe_potential_exclusions_are_same_molecule_sites():
    potential = two_molecule_environment().pe_potential()
    np.testing.assert_array_equal(potential.molecule_index, [0, 0, 0, 1, 1, 1])
    assert potential.exclusions == ((1, 2), (0, 2), (0, 1), (4, 5), (3, 5), (3, 4))


@pytest.mark.parametrize(
    "case, site0",
    [
        ("missing", (1,)),
        ("duplicate", (1, 1, 2)),
        ("self", (0, 1, 2)),
        ("cross_molecule", (1, 3)),
        ("omitted", None),
    ],
)
def test_potential_rejects_bad_exclusions(case, site0):
    good = two_molecule_environment().pe_potential()
    fields = {
        name: getattr(good, name)
        for name in (
            "coords",
            "symbols",
            "molecule_index",
            "m0",
            "m1",
            "m2",
            "polarizability",
            "exclusions",
        )
    }
    PEPotential(**fields)
    if site0 is None:
        exclusions = tuple(() for _ in good.exclusions)
    else:
        exclusions = (site0,) + good.exclusions[1:]
    with pytest.raises(ValueError, match="exclusion"):
        PEPotential(**{**fields, "exclusions": exclusions})


# --- Registered PE water: independent alignment from the raw pna_6w.pot -------------

POT_FILE = Path(__file__).parent / "data" / "third_party" / "pna_6w.pot"


def read_pot_water1() -> dict[str, np.ndarray]:
    """Parse sites 1-3 of pna_6w.pot (Angstrom coordinates, a.u. parameters)."""
    lines = POT_FILE.read_text().splitlines()

    def rows(header: str, width: int) -> np.ndarray:
        start = lines.index(header) + 2
        return np.array([[float(x) for x in lines[start + k].split()[1:]] for k in range(3)])[
            :, :width
        ]

    coord_start = lines.index("@COORDINATES") + 3
    sites = [lines[coord_start + k].split() for k in range(3)]
    return {
        "symbols": tuple(s[0] for s in sites),
        "coords": np.array([[float(x) for x in s[1:4]] for s in sites]),
        "m0": rows("ORDER 0", 1)[:, 0],
        "m1": rows("ORDER 1", 3),
        "m2": rows("ORDER 2", 6),
        "polarizability": rows("ORDER 1 1", 6),
    }


def horn_rotation(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Equal-weight least-squares rotation R with R @ mobile_i ~ target_i (Horn quaternions)."""
    p = mobile - mobile.mean(axis=0)
    q = target - target.mean(axis=0)
    s = p.T @ q
    (sxx, sxy, sxz), (syx, syy, syz), (szx, szy, szz) = s
    n = np.array(
        [
            [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
            [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
            [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
            [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
        ]
    )
    w, v = np.linalg.eigh(n)
    q0, q1, q2, q3 = v[:, np.argmax(w)]
    return np.array(
        [
            [q0**2 + q1**2 - q2**2 - q3**2, 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
            [2 * (q1 * q2 + q0 * q3), q0**2 - q1**2 + q2**2 - q3**2, 2 * (q2 * q3 - q0 * q1)],
            [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), q0**2 - q1**2 - q2**2 + q3**2],
        ]
    )


def rotate_sym6_reference(tensors: np.ndarray, r: np.ndarray) -> np.ndarray:
    full = np.array([sym6_to_3x3(t) for t in tensors])
    rotated = np.einsum("ia,nab,jb->nij", r, full, r)
    return rotated[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]


def independent_alignment() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    from q2m3.solvation.solvent import TIP3P_WATER

    raw = read_pot_water1()
    r = horn_rotation(raw["coords"], TIP3P_WATER.local_coords)
    aligned = {
        "m0": raw["m0"],
        "m1": raw["m1"] @ r.T,
        "m2": rotate_sym6_reference(raw["m2"], r),
        "polarizability": rotate_sym6_reference(raw["polarizability"], r),
    }
    return r, aligned


def registered_tensor(name: str) -> np.ndarray:
    from q2m3.environment import PE_WATER_PNA6W1

    pe = PE_WATER_PNA6W1.pe
    if name == "polarizability":
        return pe.polarizability
    return pe.multipoles[{"m0": 0, "m1": 1, "m2": 2}[name]]


@pytest.mark.parametrize("name", ["m0", "m1", "m2", "polarizability"])
def test_pe_water_matches_independent_alignment(name):
    _, aligned = independent_alignment()
    np.testing.assert_allclose(registered_tensor(name), aligned[name], rtol=0, atol=1e-12)


def test_pe_water_alignment_is_nontrivial():
    from q2m3.solvation.solvent import TIP3P_WATER

    raw = read_pot_water1()
    assert raw["symbols"] == ("O", "H", "H") == tuple(TIP3P_WATER.symbols)
    r, aligned = independent_alignment()
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-12) and np.linalg.det(r) > 0
    assert np.linalg.norm(r - np.eye(3)) > 0.1 and np.linalg.norm(r - r.T) > 0.1
    # The aligned LoProp geometry lies within 0.01 Angstrom of TIP3P (measured: 0.0081).
    centered = raw["coords"] - raw["coords"].mean(axis=0)
    target = TIP3P_WATER.local_coords - TIP3P_WATER.local_coords.mean(axis=0)
    assert np.max(np.linalg.norm(centered @ r.T - target, axis=1)) < 0.01
    for name in ("m1", "m2", "polarizability"):
        assert np.max(np.abs(aligned[name] - raw[name])) > 0.1


def test_pe_water_uses_tip3p_geometry_charges_and_lj():
    from q2m3.environment import PE_WATER_PNA6W1
    from q2m3.solvation.solvent import TIP3P_WATER

    species = PE_WATER_PNA6W1
    assert species.symbols == ("O", "H", "H")
    assert np.array_equal(species.local_coords, TIP3P_WATER.local_coords)
    assert np.array_equal(species.charges, TIP3P_WATER.charges)
    lj = [TIP3P_WATER.get_lj_params(i) for i in range(3)]
    assert np.array_equal(species.lj_sigma, [s for s, _ in lj])
    assert np.array_equal(species.lj_epsilon, [e for _, e in lj])
    assert species.net_charge == 0.0


def test_pe_water_source_names_file_url_license_and_loprop():
    from q2m3.environment import PE_WATER_PNA6W1

    source = PE_WATER_PNA6W1.pe.source
    for text in (
        "pe_water_pna6w1.json",
        "tests/potfiles/pna_6w.pot",
        "https://github.com/maxscheurer/cppe",
        "LGPL-3.0",
        "LoProp, non-standard",
    ):
        assert text in source


@pytest.mark.catalyst
def test_solvent_model_old_and_new_paths_share_class():
    """The legacy solvent module re-exports the classes defined in the neutral module."""
    import q2m3.environment as environment
    import q2m3.solvation as solvation_package
    from q2m3.solvation import solvent

    for name in ("SolventModel", "SolventAtom"):
        new = getattr(environment, name, None)
        assert getattr(solvent, name) is new
        assert new.__module__ == "q2m3.environment"
    for model in (solvent.TIP3P_WATER, solvent.SPC_E_WATER):
        assert type(model) is environment.SolventModel
    assert solvation_package.SolventModel is environment.SolventModel


def test_environment_has_no_forbidden_imports():
    """The neutral model must not import the SQD, solvation or interfaces layers."""
    from tests.sqd.test_imports import boundary_violations

    path = Path(__file__).resolve().parents[1] / "src/q2m3/environment.py"
    forbidden = ("q2m3.sqd", "q2m3.solvation", "q2m3.interfaces")
    assert boundary_violations(path.read_text(), "q2m3", forbidden) == []
