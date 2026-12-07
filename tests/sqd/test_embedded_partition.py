"""QM/MM partition guards of the embedded SQD entry: coincident atoms and split bonds."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from pyscf.data import radii
from pyscf.data.elements import charge
from pyscf.lib import param

from q2m3.environment import PE_WATER_PNA6W1, MMEnvironment, PlacedMolecule
from q2m3.interfaces.embedded_frame import ActiveSpaceSpec
from q2m3.molecule import MoleculeConfig
from q2m3.sqd.embedded import build_embedded_problem
from tests.sqd.conftest import _atoms

COVALENT_FACTOR = 1.2
OH_THRESHOLD = 1.164
WATER_OH = 0.9572


def _radius(symbol: str) -> float:
    return float(radii.COVALENT[charge(symbol)] * param.BOHR)


def _closest(qm_symbols, qm_xyz, mm_symbols, mm_xyz) -> tuple[float, float, str]:
    """Return (distance, threshold, pair) of the QM-MM pair closest to its threshold."""
    best = (np.inf, 1.0, "")
    for a, xa in zip(qm_symbols, np.asarray(qm_xyz, dtype=float), strict=True):
        for b, xb in zip(mm_symbols, np.asarray(mm_xyz, dtype=float), strict=True):
            d = float(np.linalg.norm(xa - xb))
            t = COVALENT_FACTOR * (_radius(a) + _radius(b))
            if d / t < best[0] / best[1]:
                best = (d, t, f"{a}-{b}")
    return best


def _env_atoms(env: MMEnvironment) -> tuple[list[str], np.ndarray]:
    symbols = [s for mol in env.molecules for s in mol.species.symbols]
    return symbols, env.qmmm_charges()[0]


def _s66_pyridine_water():
    from q2m3.environment import _kabsch_rotation

    atoms = _atoms()
    target = np.array([x for _, x in atoms[:3]])
    rotation = _kabsch_rotation(PE_WATER_PNA6W1.local_coords, target)
    env = MMEnvironment((PlacedMolecule(PE_WATER_PNA6W1, rotation, target[0]),))
    return [a for a, _ in atoms[3:]], [x for _, x in atoms[3:]], *_env_atoms(env)


def _embedded_case(name: str):
    from tests.sqd import test_embedded as te

    if name == "h2_far":
        qm = te._h2()
        _, _, mm_symbols, mm_xyz = _s66_pyridine_water()
        return qm.symbols, qm.coords, mm_symbols, mm_xyz
    qm, env = {"h3o_contact": te._h3o_contact, "pyridinium_shell": te._pyridinium_shell}[name]()
    return qm.symbols, qm.coords, *_env_atoms(env)


def _pna_6w_water():
    from tests.interfaces.test_polarizable_embedding import RAW_POTFILE, _read_raw_potential

    potential = _read_raw_potential(RAW_POTFILE)
    o = np.array([8.051, 1.156, -0.935])
    qm = [o, o + [0.9572, 0.0, 0.0], o + [-0.24, 0.927, 0.0]]
    return ["O", "H", "H"], qm, list(potential.symbols), potential.coords


def _rotation_waters():
    from scipy.spatial.transform import Rotation

    qm = [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.24, 0.927, 0.0]]
    origins = [[3.2, 0.3, 0.0], [0.2, -3.3, 0.6], [-0.5, 0.8, 3.4]]
    rotations = Rotation.random(3, random_state=0).as_matrix()
    placed = [
        PlacedMolecule(PE_WATER_PNA6W1, r, np.array(o))
        for r, o in zip(rotations, origins, strict=True)
    ]
    return ["O", "H", "H"], qm, *_env_atoms(MMEnvironment(placed))


def _import_probe_h2():
    env = MMEnvironment((PlacedMolecule(PE_WATER_PNA6W1, np.eye(3), np.array([0.0, 0.0, 4.0])),))
    return ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], *_env_atoms(env)


H3O_GEOMETRIES = {
    "h3o_631g": [
        [0.0, 0.0, 0.1],
        [0.95, 0.0, -0.25],
        [-0.475, 0.823, -0.25],
        [-0.475, -0.823, -0.25],
    ],
    "h3o_sto3g": [
        [0.0, 0.0, 0.1173],
        [0.0, 0.9572, -0.4692],
        [0.8286, -0.4786, -0.4692],
        [-0.8286, -0.4786, -0.4692],
    ],
}


def _sqd_mc_ring(geometry: str, n_waters: int):
    """Initial TIP3P ring of the SQD-MC entry (default radius and seed)."""
    from q2m3.solvation.solvent import TIP3P_WATER, initialize_solvent_ring
    from q2m3.solvation.sqd_mc import SQDSolvationConfig

    xyz = np.array(H3O_GEOMETRIES[geometry])
    fields = SQDSolvationConfig.__dataclass_fields__
    ring = initialize_solvent_ring(
        TIP3P_WATER,
        n_waters,
        xyz.mean(axis=0),
        fields["initial_water_distance"].default,
        fields["random_seed"].default,
    )
    symbols = [s for mol in ring for s in mol.model.symbols]
    coords = np.concatenate([mol.get_atom_coords() for mol in ring])
    return ["O", "H", "H", "H"], xyz, symbols, coords


FIXTURES = {
    "s66_pyridine_water": _s66_pyridine_water,
    "h2_far_water": lambda: _embedded_case("h2_far"),
    "h3o_contact": lambda: _embedded_case("h3o_contact"),
    "pyridinium_shell": lambda: _embedded_case("pyridinium_shell"),
    "pna_6w_qm_water": _pna_6w_water,
    "rotation_waters": _rotation_waters,
    "import_probe_h2": _import_probe_h2,
    **{
        f"sqd_mc_{g}_{n}w": (lambda g=g, n=n: _sqd_mc_ring(g, n))
        for g in H3O_GEOMETRIES
        for n in (2, 3, 8)
    },
}


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_existing_fixtures_clear_covalent_threshold(name: str) -> None:
    """Every existing QM/MM fixture keeps each QM-MM pair at or above 1.2 x covalent radii."""
    d, t, pair = _closest(*FIXTURES[name]())
    print(f"SCAN {name} pair={pair} d_min={d:.4f} threshold={t:.4f} ratio={d / t:.3f}")
    assert d >= t


QM_WATER = [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.24, 0.927, 0.0]]


def _outward(oh: float) -> tuple[np.ndarray, np.ndarray, MMEnvironment]:
    """MM water at the origin; return a point ``oh`` beyond its first H on the O-H axis."""
    o, h = PE_WATER_PNA6W1.local_coords[:2]
    u = (h - o) / np.linalg.norm(h - o)
    env = MMEnvironment((PlacedMolecule(PE_WATER_PNA6W1, np.eye(3), np.zeros(3)),))
    return h + oh * u, u, env


def _water_contact(oh: float, symbols=("O", "H", "H")) -> tuple[MoleculeConfig, MMEnvironment]:
    """QM water whose O sits ``oh`` Angstrom from the first H of one MM water, H-bond style."""
    qm_o, u, env = _outward(oh)
    v = np.cross(u, [0.0, 0.0, 1.0])
    v /= np.linalg.norm(v)
    angle = np.deg2rad(104.5)
    hs = [qm_o + WATER_OH * u, qm_o + WATER_OH * (np.cos(angle) * u + np.sin(angle) * v)]
    coords = [qm_o.tolist()] + [x.tolist() for x in hs]
    return MoleculeConfig("water", list(symbols), coords, 0, 4, 4, "sto-3g"), env


def _build(qm, env):
    return build_embedded_problem(
        qm,
        active=ActiveSpaceSpec.contiguous(4, 4),
        environment=env,
        model="point_charge",
        frame="vacuum",
        solver="hf",
    )


def _min_qm_mm(qm, env) -> float:
    xyz = env.qmmm_charges()[0]
    return float(np.min(np.linalg.norm(np.array(qm.coords)[:, None] - xyz[None], axis=2)))


def test_oh_threshold_matches_cordero_radii() -> None:
    assert COVALENT_FACTOR * (_radius("O") + _radius("H")) == pytest.approx(OH_THRESHOLD, abs=1e-3)


def test_split_water_raises_covalent_guard() -> None:
    """Water O in the QM region and its H in the MM region is a split bond."""
    qm_o, _, env = _outward(WATER_OH)
    qm = MoleculeConfig("o", ["O"], [qm_o.tolist()], 0, 4, 4, "sto-3g")
    assert _min_qm_mm(qm, env) == pytest.approx(WATER_OH, abs=1e-9)
    with pytest.raises(ValueError, match="covalent"):
        _build(qm, env)


def test_pe_guard_reads_potential_sites() -> None:
    """With model='pe' the guard checks the PE sites; the stub has no molecules."""
    qm_o, _, env = _outward(WATER_OH)
    qm = MoleculeConfig("o", ["O"], [qm_o.tolist()], 0, 4, 4, "sto-3g")
    symbols, xyz = _env_atoms(env)
    stub = SimpleNamespace(pe_potential=lambda: SimpleNamespace(coords=xyz, symbols=symbols))
    with pytest.raises(ValueError, match="covalent"):
        build_embedded_problem(
            qm,
            active=ActiveSpaceSpec.contiguous(4, 4),
            environment=stub,
            model="pe",
            frame="vacuum",
            solver="hf",
        )


@pytest.mark.parametrize("oh", [1.10, 1.163])
def test_contact_below_threshold_raises(oh: float) -> None:
    """A contact above 1.0 x but below 1.2 x the radius sum is rejected."""
    qm, env = _water_contact(oh)
    assert _min_qm_mm(qm, env) == pytest.approx(oh, abs=1e-9)
    with pytest.raises(ValueError, match="covalent"):
        _build(qm, env)


@pytest.mark.parametrize("oh", [1.165, 1.34])
def test_short_contact_passes(oh: float) -> None:
    qm, env = _water_contact(oh)
    assert _min_qm_mm(qm, env) == pytest.approx(oh, abs=1e-9)
    assert _build(qm, env).qm is qm


def test_coincident_atoms_raise_coincidence_guard() -> None:
    qm, env = _water_contact(0.0)
    assert _min_qm_mm(qm, env) < 1e-6
    with pytest.raises(ValueError, match="coincide"):
        _build(qm, env)


def _guard_cases() -> dict:
    """Split-bond inputs that put the violating pair away from every shortcut position."""
    o, h = PE_WATER_PNA6W1.local_coords[:2]
    u = (h - o) / np.linalg.norm(h - o)
    far = np.array([20.0, 0.0, 0.0])
    split = h + 1.0 * u  # 1.0 A from the MM H: inside 1.164 A, outside 1e-6 A

    def env(*origins):
        return MMEnvironment(tuple(PlacedMolecule(PE_WATER_PNA6W1, np.eye(3), x) for x in origins))

    def mol(name, symbols, coords):
        return MoleculeConfig(
            name, list(symbols), [list(map(float, c)) for c in coords], 0, 4, 4, "sto-3g"
        )

    origin = np.zeros(3)
    return {
        "qm_atom_not_first": (mol("ho", ["H", "O"], [far, split]), env(origin)),
        "qm_second_molecule": ([mol("he", ["He"], [far]), mol("o", ["O"], [split])], env(origin)),
        "mm_second_molecule": (mol("o", ["O"], [split]), env(far, origin)),
        # nearest pair H-H at 0.80 A clears 0.744 A; the O-H pair at 1.0 A violates
        "nearest_not_worst": (
            mol("oh", ["O", "H"], [split, h + 0.80 * np.array([0.0, 0.0, 1.0])]),
            env(origin),
        ),
        # QM element order differs from the MM order, so the MM radii must come from MM atoms
        "radius_slice": (mol("hho", ["He", "He", "O"], [far, far + 3, h + 1.15 * u]), env(origin)),
        # 1e-3 A apart: the covalent guard rejects it, not the coincidence guard
        "near_coincident": (mol("o", ["O"], [h + 1e-3 * u]), env(origin)),
    }


@pytest.mark.parametrize("case", sorted(_guard_cases()))
@pytest.mark.parametrize("model", ["point_charge", "pe"])
def test_covalent_guard_checks_every_pair(model: str, case: str) -> None:
    """Every QM-MM pair is checked, whichever QM atom, MM molecule or element order violates."""
    qm, env = _guard_cases()[case]
    with pytest.raises(ValueError, match="covalent radii"):
        build_embedded_problem(
            qm,
            active=ActiveSpaceSpec.contiguous(2, 2),
            environment=env,
            model=model,
            frame="vacuum",
            solver="hf",
        )


@pytest.mark.parametrize("symbol", ["X", "Bk", "OW"])
def test_unknown_element_raises(symbol: str) -> None:
    """An element without a covalent radius cannot be checked, so it is rejected."""
    qm, env = _water_contact(3.0, symbols=(symbol, "H", "H"))
    with pytest.raises(ValueError, match="covalent radius"):
        _build(qm, env)


ENERGY_TOL_HA = 1e-8
COMPLEX_ACTIVE = (4, 4)


def _s66_molecules() -> tuple[MoleculeConfig, MoleculeConfig]:
    """S66 #18 pyridine and water as two STO-3G QM molecules."""
    atoms = _atoms()

    def mol(name, rows):
        return MoleculeConfig(
            name, [a for a, _ in rows], [x.tolist() for _, x in rows], 0, 4, 4, "sto-3g"
        )

    return mol("pyridine", atoms[3:]), mol("water", atoms[:3])


def _complex_env() -> MMEnvironment:
    """Two PE waters 4.5 Angstrom above and below the centroid of the S66 #18 complex."""
    centre = np.mean([x for _, x in _atoms()], axis=0)
    return MMEnvironment(
        tuple(
            PlacedMolecule(PE_WATER_PNA6W1, np.eye(3), centre + [0.0, 0.0, dz])
            for dz in (4.5, -4.5)
        )
    )


def _complex_mol(parts):
    from pyscf import gto

    return gto.M(
        atom=[(s, x) for p in parts for s, x in zip(p.symbols, p.coords, strict=True)],
        basis="sto-3g",
        unit="Angstrom",
        verbose=0,
    )


def _run_complex(parts, environment, model, frame):
    from q2m3.sqd.embedded import run_sqd_embedded

    return run_sqd_embedded(
        list(parts),
        active=ActiveSpaceSpec.contiguous(*COMPLEX_ACTIVE),
        environment=environment,
        model=model,
        frame=frame,
        solver="casci",
    )


def test_complex_pe_energy_matches_pyscf_pe_casci(tmp_path) -> None:
    """Pyridine and water together in the QM region match an independent PySCF PE-CASCI."""
    pytest.importorskip("cppe")
    from pyscf import mcscf, scf
    from pyscf.solvent import pol_embed

    from tests.interfaces.test_embedded_frame import _potfile

    parts = _s66_molecules()
    env = _complex_env()
    result = _run_complex(parts, env, "pe", "relaxed")

    mol = _complex_mol(parts)
    potfile = str(_potfile(env.pe_potential(), tmp_path / "ref.pot"))
    mf = pol_embed.pe_for_scf(scf.RHF(mol), pol_embed.PolEmbed(mol, {"potfile": potfile}))
    mf.conv_tol = 1e-12
    mf.kernel()
    mc = pol_embed.pe_for_casci(
        mcscf.CASCI(mf, COMPLEX_ACTIVE[1], COMPLEX_ACTIVE[0]),
        pol_embed.PolEmbed(mol, {"potfile": potfile}),
    )
    mc.verbose = 0
    mc.fcisolver.conv_tol = 1e-12
    mc.kernel()
    assert abs(result.total_energy - mc.e_tot) <= ENERGY_TOL_HA


def test_complex_without_environment_matches_vacuum_casci() -> None:
    from pyscf import mcscf, scf

    parts = _s66_molecules()
    result = _run_complex(parts, None, None, "vacuum")

    mf = scf.RHF(_complex_mol(parts))
    mf.conv_tol = 1e-12
    mf.kernel()
    mc = mcscf.CASCI(mf, COMPLEX_ACTIVE[1], COMPLEX_ACTIVE[0])
    mc.verbose = 0
    mc.fcisolver.conv_tol = 1e-12
    mc.kernel()
    assert abs(result.total_energy - mc.e_tot) <= ENERGY_TOL_HA


def test_molecule_order_changes_frame_id_not_energy() -> None:
    """Swapping the QM molecules gives a new frame id but the same PE-CASCI energy."""
    pytest.importorskip("cppe")
    from q2m3.sqd.integrals import _frame_id

    pyridine, water = _s66_molecules()
    env = _complex_env()
    ids, energies = [], []
    for parts in ((pyridine, water), (water, pyridine)):
        problem = build_embedded_problem(
            list(parts),
            active=ActiveSpaceSpec.contiguous(*COMPLEX_ACTIVE),
            environment=env,
            model="pe",
            frame="relaxed",
            solver="casci",
        )
        fd = problem.frame_data
        ids.append(_frame_id(problem.qm, fd.mo_coeff, fd.active_indices, fd.n_core))
        energies.append(_run_complex(parts, env, "pe", "relaxed").total_energy)
    assert ids[0] != ids[1]
    assert abs(energies[0] - energies[1]) <= ENERGY_TOL_HA


H3O = [[0.0, 0.0, 0.0], [0.98, 0.0, 0.0], [-0.49, 0.849, 0.0], [-0.49, -0.849, 0.0]]


def test_merged_qm_sums_charges_in_input_order() -> None:
    """Charges 0, +1, +1 sum to 2; the first, the last and the maximum all give a wrong value."""

    def shifted(xyz, dx):
        return [[x + dx, y, z] for x, y, z in xyz]

    parts = [
        MoleculeConfig("water", ["O", "H", "H"], QM_WATER, 0, 4, 4, "sto-3g"),
        MoleculeConfig("h3o_a", ["O", "H", "H", "H"], shifted(H3O, 6.0), 1, 4, 4, "sto-3g"),
        MoleculeConfig("h3o_b", ["O", "H", "H", "H"], shifted(H3O, 12.0), 1, 4, 4, "sto-3g"),
    ]
    problem = build_embedded_problem(
        parts,
        active=ActiveSpaceSpec.contiguous(4, 4),
        environment=None,
        model=None,
        frame="vacuum",
        solver="hf",
    )
    assert type(problem.qm.charge) is int and problem.qm.charge == 2
    assert problem.mol.charge == 2 and problem.mol.nelectron == 30
    assert list(problem.qm.symbols) == ["O", "H", "H"] + ["O", "H", "H", "H"] * 2
    assert np.allclose(problem.qm.coords[3], [6.0, 0.0, 0.0])
