# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Embedded calculations with a checkpoint: identities, files, entry points, and version 1 results.

This file is also a script. Tests start it in a new interpreter when the thread count or the
source of the package must be different.
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from functools import partial
from importlib.metadata import version
from inspect import signature
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

import q2m3
from q2m3 import tcsir
from q2m3.environment import PE_WATER_PNA6W1, MMEnvironment, PlacedMolecule
from q2m3.interfaces.embedded_frame import (
    ActiveSpaceSpec,
    FrameData,
    IntegralSpec,
    VacuumIntegrals,
)
from q2m3.molecule import MoleculeConfig
from q2m3.sqd import embedded
from q2m3.sqd import embedded_checkpoint as checkpoint
from q2m3.sqd.config import LUCJConfig, ReferenceConfig
from q2m3.sqd.result import ReferenceAttempt, SQDResult, T1Residual, T2Diagnostics

FIXTURES = Path(__file__).parent / "fixtures"
PACKAGE = Path(q2m3.__file__).parent
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def _pyridine() -> MoleculeConfig:
    document = json.loads((FIXTURES / "embedded_v1_sqd.json").read_text())
    return replace(MoleculeConfig(**document["input"]["qm"]), basis="sto-3g")


def _two_waters() -> MMEnvironment:
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    places = ((np.eye(3), np.array([0.0, 4.0, 1.0])), (turn, np.array([1.0, -4.0, 2.0])))
    return MMEnvironment(tuple(PlacedMolecule(PE_WATER_PNA6W1, r, o) for r, o in places))


ARGUMENTS = MappingProxyType(
    {
        "qm": _pyridine(),
        "active": ActiveSpaceSpec.contiguous(4, 4),
        "environment": _two_waters(),
        "model": "pe",
        "frame": "relaxed",
        "solver": "sqd",
        "report_frame_loss": False,
        "pe_options": {"iso_pol": True},
        "lucj": LUCJConfig(interaction_pairs=(((0, 1),), None)),
        "reference": ReferenceConfig(),
        "seed": 7,
        "allow_partial_subspace": True,
        "integrals": IntegralSpec.density_fitting("def2-universal-jkfit"),
        "cell": None,
    }
)
NO_SAMPLING = {"lucj": None, "reference": None, "seed": None, "allow_partial_subspace": False}
VACUUM = {"model": None, "environment": None, "pe_options": None, "frame": "vacuum"}


def _recipes(**changes):
    arguments = {**ARGUMENTS, **changes}
    problems, request = checkpoint._recipes(arguments.pop("qm"), **arguments)
    return problems[arguments["frame"]], request


def _identities(**changes) -> tuple[str, str]:
    problem, request = _recipes(**changes)
    problem_id = tcsir.recipe_id("problem", problem)
    return problem_id, tcsir.recipe_id("request", {"problem": problem_id, "request": request})


def _with_field(record, name, value):
    """Copy a record and change one field without the checks of its constructor."""
    changed = copy.copy(record)
    object.__setattr__(changed, name, value)
    return changed


def _members(value, name):
    """Yield each member of a container, its class name, and a function that replaces it."""
    if is_dataclass(value):
        for field in fields(value):
            member = f"{type(value).__name__}.{field.name}"
            yield getattr(value, field.name), member, partial(_with_field, value, field.name)
    elif isinstance(value, Mapping):
        for key in value:
            yield value[key], f"{name}[]", lambda new, key=key: {**value, key: new}
    elif isinstance(value, tuple | list):
        for i, item in enumerate(value):
            rebuild = partial(lambda i, new: type(value)([*value[:i], new, *value[i + 1 :]]), i)
            yield item, f"{name}[]", rebuild


def _other_values(value):
    """Yield other values of a leaf. An array gives one for each of its elements."""
    if isinstance(value, np.ndarray):
        for index in np.ndindex(value.shape):
            new = np.array(value, dtype=float)
            new[index] += 1e-3
            yield new
    elif isinstance(value, bool):
        yield not value
    elif isinstance(value, int):
        yield value + 1
    elif isinstance(value, float):
        yield value + 1e-3 * max(1.0, abs(value))
    elif isinstance(value, tuple | list):
        yield type(value)(["added"])
    else:
        yield "set" if value is None else value + "x"


def _changes(value, name):
    """Yield the class of each leaf below ``value``, and a copy where only this leaf is different."""
    members = list(_members(value, name))
    for member, member_name, rebuild in members:
        for leaf, new in _changes(member, member_name):
            yield leaf, rebuild(new)
    if not members:
        for new in _other_values(value):
            yield name, new


CHANGES_PROBLEM = {
    "MoleculeConfig.symbols[]",
    "MoleculeConfig.coords[][]",
    "MoleculeConfig.charge",
    "MoleculeConfig.basis",
    "ActiveSpaceSpec.method",
    "ActiveSpaceSpec.n_electrons",
    "ActiveSpaceSpec.n_orbitals",
    "ActiveSpaceSpec.ao_labels",
    "ActiveSpaceSpec.threshold",
    "SolventSpecies.symbols[]",
    "SolventSpecies.local_coords",
    "SolventSpecies.charges",
    "PEParams.multipoles[]",
    "PEParams.polarizability",
    "PlacedMolecule.rotation",
    "PlacedMolecule.origin",
    "pe_options[]",
    "IntegralSpec.method",
    "IntegralSpec.auxbasis",
}
CHANGES_REQUEST = {
    "report_frame_loss",
    "LUCJConfig.n_reps",
    "LUCJConfig.shots",
    "LUCJConfig.interaction_pairs[]",
    "LUCJConfig.interaction_pairs[][][]",
    "ReferenceConfig.wall_budget_s",
    "ReferenceConfig.rss_budget_mb",
    "ReferenceConfig.allowed_tiers[]",
    "ReferenceConfig.plugins",
    "ReferenceConfig.sci_cutoffs[]",
    "seed",
    "allow_partial_subspace",
}
CHANGES_NOTHING = {
    "MoleculeConfig.name",
    "MoleculeConfig.active_electrons",
    "MoleculeConfig.active_orbitals",
    "SolventSpecies.name",
    "SolventSpecies.source",
    "SolventSpecies.lj_sigma",
    "SolventSpecies.lj_epsilon",
    "SolventSpecies.net_charge",
    "PEParams.source",
}


def test_every_leaf_changes_the_registered_identity():
    """A new input field appears here as an unregistered leaf, whatever its record is."""
    pytest.importorskip("cppe")
    choices = {"model", "frame", "solver", "cell"}  # only some values are legal
    assert set(ARGUMENTS) == set(signature(embedded.run_sqd_embedded).parameters)
    problem_id, request_id = _identities()
    found = {"problem": set(), "request": set(), "nothing": set()}
    for name in ARGUMENTS.keys() - choices:
        for leaf, value in _changes(ARGUMENTS[name], name):
            new_problem, new_request = _identities(**{name: value})
            changed = "problem" if new_problem != problem_id else "request"
            found[changed if new_request != request_id else "nothing"].add(leaf)
    assert found == {
        "problem": CHANGES_PROBLEM,
        "request": CHANGES_REQUEST,
        "nothing": CHANGES_NOTHING,
    }
    assert [len(names) for names in found.values()] == [19, 12, 9]
    registered = {f"{r}.{name}" for r, names in checkpoint.NOT_IN_RECIPE.items() for name in names}
    assert registered == CHANGES_NOTHING


def _point_charges_with_the_options_of_pe() -> dict:
    return {"model": "point_charge", "pe_options": _recipes()[0]["pe_options"]}


@pytest.mark.parametrize(
    ("first", "second", "new_problem", "different"),
    [
        ({}, {"model": "point_charge", "pe_options": None}, True, {"model", "pe_options"}),
        ({}, _point_charges_with_the_options_of_pe, True, {"model"}),
        ({}, {"frame": "vacuum"}, True, {"frame"}),
        ({}, {"solver": "casci", **NO_SAMPLING}, False, {"solver", *NO_SAMPLING}),
        ({"solver": "hf", **NO_SAMPLING}, {"solver": "casci", **NO_SAMPLING}, False, {"solver"}),
    ],
    ids=["model", "model alone", "frame", "solver", "solver alone"],
)
def test_choices_change_the_problem(first, second, new_problem, different):
    pytest.importorskip("cppe")
    second = second() if callable(second) else second
    before, after = _identities(**first), _identities(**second)
    assert (before[0] != after[0]) is new_problem
    assert before[1] != after[1]
    # An "alone" case proves nothing about its entry when another entry also differs.
    old, new = ({**p, **r} for p, r in (_recipes(**first), _recipes(**second)))
    assert {name for name in old if old[name] != new[name]} == different


def test_problem_holds_only_the_inputs():
    """A computed quantity can have other last bits with another thread count."""
    problem, request = _recipes(**VACUUM)
    inputs = "qm active environment model pe_options integrals cell frame"
    assert set(problem) == set(inputs.split())
    method = "observables solver lucj reference seed allow_partial_subspace stop"
    assert set(request) == set(method.split())
    assert set(request["stop"]) == {"energy_ha", "density", "max_steps"}


def test_same_calculation_has_the_same_recipe():
    pytest.importorskip("cppe")
    qm = ARGUMENTS["qm"]
    assert _recipes(qm=[qm]) == _recipes()
    assert _recipes(qm=replace(qm, coords=qm.coords_array)) == _recipes()
    parts = [
        replace(qm, symbols=qm.symbols[a:b], coords=qm.coords[a:b]) for a, b in ((0, 4), (4, 11))
    ]
    assert _recipes(qm=parts) == _recipes()
    assert _recipes(qm=parts[::-1]) != _recipes()
    plain = {**NO_SAMPLING, "allow_partial_subspace": True}
    written = {"lucj": LUCJConfig(), "reference": ReferenceConfig(), "seed": 0}
    for name, value in written.items():
        assert _recipes(**plain) == _recipes(**{**plain, name: value}), name
    # The effective options hold no path of a temporary file, so two calls agree.
    assert _recipes(pe_options=None) == _recipes(pe_options={"iso_pol": False, "maxiter": 50})
    assert _recipes(pe_options=None) == _recipes(pe_options={"ecp": False, "eef": False})


@pytest.mark.parametrize("name", ["ecp", "eef"])
def test_options_that_pyscf_reads_change_the_problem(name):
    """PySCF removes these two options before cppe sees them. ``ecp`` changes the energy."""
    pytest.importorskip("cppe")
    assert _identities(pe_options={name: True})[0] != _identities(pe_options=None)[0]


STOPPING = {"_LOOP_TOL_HA": 1e-7, "_LOOP_TOL_DENSITY": 1e-5, "_LOOP_MAX_ITER": 14}


@pytest.mark.parametrize("name", STOPPING)
def test_stopping_rule_is_read_at_each_call(monkeypatch, name):
    before = _identities(**VACUUM)
    monkeypatch.setattr(embedded, name, STOPPING[name])
    after = _identities(**VACUUM)
    assert before[0] == after[0] and before[1] != after[1]


@pytest.mark.parametrize("frame", ["vacuum", "relaxed"])
def test_frame_loss_needs_both_frames(frame):
    arguments = {**ARGUMENTS, "model": "point_charge", "pe_options": None, "frame": frame}
    qm = arguments.pop("qm")
    main, _ = checkpoint._recipes(qm, **arguments)
    both, _ = checkpoint._recipes(qm, **{**arguments, "report_frame_loss": True})
    other = {"vacuum": "relaxed", "relaxed": "vacuum"}[frame]
    assert list(main) == [frame] and list(both) == [frame, other]
    assert both[frame] == main[frame]
    assert both[other] == {**main[frame], "frame": other}


class Number:
    """Codec of a step that returns one number."""

    version = "number.v1"

    @staticmethod
    def encode(output):
        return output, {}

    @staticmethod
    def decode(meta, arrays):
        return meta


def _calculate(root: Path, **changes) -> int:
    """Run or resume a one-step program with the recipes, and count the calculated steps."""
    calls = []

    def step(state):
        calls.append(state)
        return 1.0

    problem, request = _recipes(**changes)
    run = tcsir.Execution.open(root, problem=problem, request=request, codec=Number, software={})
    try:
        run.iterate("loop", {"x": np.zeros(1)}, step, lambda state, _: state, bool, 1)
        run.finish("converged")
    finally:
        run.close()
    return len(calls)


def _moved(qm: MoleculeConfig) -> MoleculeConfig:
    (x, *rest), *others = qm.coords
    return replace(qm, coords=[[x + 1e-3, *rest], *others])


def _parts() -> dict[str, dict]:
    """One legal change of each part of a problem or request."""
    qm, environment = ARGUMENTS["qm"], ARGUMENTS["environment"]
    first, second = environment.molecules
    shifted = replace(second, origin=second.origin + 1e-3)
    pe = second.species.pe
    stiff = replace(second.species, pe=replace(pe, polarizability=pe.polarizability * 1.01))
    return {
        "element": {"qm": replace(qm, symbols=["P", *qm.symbols[1:]])},
        "coordinates": {"qm": _moved(qm)},
        "charge": {"qm": replace(qm, charge=2)},
        "basis": {"qm": replace(qm, basis="6-31g")},
        "active space": {"active": ActiveSpaceSpec.contiguous(2, 2)},
        "site coordinates": {"environment": MMEnvironment((first, shifted))},
        "site parameters": {"environment": MMEnvironment((first, replace(second, species=stiff)))},
        "model": {"model": "point_charge", "pe_options": None},
        "pe_options": {"pe_options": {"iso_pol": False}},
        "frame": {"frame": "vacuum"},
        "integrals": {"integrals": IntegralSpec.exact()},
        "auxiliary basis": {"integrals": IntegralSpec.density_fitting("weigend")},
        "observables": {"report_frame_loss": True},
        "solver": {"solver": "casci", **NO_SAMPLING},
        "lucj": {"lucj": LUCJConfig(n_reps=1)},
        "reference": {"reference": ReferenceConfig(allowed_tiers=("T0",))},
        "seed": {"seed": 8},
        "partial subspace": {"allow_partial_subspace": False},
    }


@pytest.mark.parametrize("part", [*_parts(), *STOPPING])
def test_changed_part_is_calculated_again(tmp_path, monkeypatch, part):
    """A checkpoint of another calculation is rejected, and a new one calculates its steps."""
    pytest.importorskip("cppe")
    old, new = tmp_path / "old", tmp_path / "new"
    assert [_calculate(old), _calculate(old)] == [1, 0]
    files = {path.name: path.read_bytes() for path in old.iterdir()}
    problem_id = _identities()[0]
    if part in STOPPING:
        monkeypatch.setattr(embedded, part, STOPPING[part])
    changes = _parts().get(part, {})
    with pytest.raises(tcsir.TcsirError) as caught:
        _calculate(old, **changes)
    assert caught.value.reason == "request_mismatch"
    assert {path.name: path.read_bytes() for path in old.iterdir()} == files
    assert _calculate(new, **changes) == 1
    if part == "observables":
        assert _identities(**changes)[0] == problem_id


HELIUM = """BASIS "ao basis" PRINT
He    S
      6.36242139    0.15432897
      1.15892300    0.53532814
      0.31364979    0.44463454
END
"""


@pytest.mark.parametrize("argument", ["qm", "integrals"])
@pytest.mark.parametrize("form", ["{}", "unc{}", "UNC{}", "{}@1s", "unc{}@1s"])
@pytest.mark.parametrize("name", ["relative", "absolute"])
def test_basis_file_is_rejected(tmp_path, monkeypatch, argument, form, name):
    """The identity cannot show the content of a file."""
    from pyscf import gto

    monkeypatch.chdir(tmp_path)
    file = Path("local-basis.dat")
    file.write_text(HELIUM)
    basis = form.format(file if name == "relative" else file.resolve())
    assert gto.M(atom="He 0 0 0", basis=basis, verbose=0).nao > 0  # PySCF reads the file
    changes = {
        "qm": {"qm": replace(ARGUMENTS["qm"], basis=basis)},
        "integrals": {"integrals": IntegralSpec.density_fitting(basis)},
    }[argument]
    with pytest.raises(ValueError, match="basis file"):
        _recipes(**VACUUM, **changes)
    file.unlink()
    _recipes(**VACUUM, **changes)  # the same text is accepted when it names no file


HELIUM_CP2K = """#BASIS SET
He LOCAL-GTH
  1
  1 0 0 3 1
  6.36242139 0.15432897
  1.15892300 0.53532814
  0.31364979 0.44463454
#
"""
# PySCF looks for a title before each element when it reads the file of an alias.
HELIUM_TITLE = HELIUM.replace('BASIS "ao basis" PRINT', "#BASIS SET: (3s) -> [1s]")
ALIASES = {"USER_BASIS_ALIAS": HELIUM_TITLE, "USER_GTH_ALIAS": HELIUM_CP2K}
ALIAS_FORMS = ["mybasis", "My-Basis", " my_ba sis", "uncmybasis", "UNC-My-Basis", "mybasis@1s"]
ALIAS_CASES = [(form, name, "mybasis") for form in ALIAS_FORMS for name in ALIASES]
# PySCF looks in this table before its own GTH table, so the file replaces a basis of PySCF.
ALIAS_CASES.append(("gth-szv", "USER_BASIS_ALIAS", "gthszv"))


@pytest.mark.parametrize("argument", ["qm", "integrals"])
@pytest.mark.parametrize(
    "form, name, key", ALIAS_CASES, ids=[f"{form}-{name}" for form, name, _ in ALIAS_CASES]
)
def test_basis_alias_of_the_user_is_rejected(tmp_path, monkeypatch, argument, name, form, key):
    """The configuration file of PySCF can give a file a name. The recipe shows only the name."""
    from pyscf import gto

    (tmp_path / "local.dat").write_text(ALIASES[name])
    monkeypatch.setattr(gto.basis, "USER_BASIS_DIR", str(tmp_path))
    monkeypatch.setitem(getattr(gto.basis, name), key, "local.dat")
    helium = gto.M(atom="He 0 0 0", basis=form, verbose=0)
    assert helium.nao > 0  # PySCF reads the file
    assert helium._basis["He"][0][1][0] == 6.36242139  # and not a basis of its own
    changes = {
        "qm": {"qm": replace(ARGUMENTS["qm"], basis=form)},
        "integrals": {"integrals": IntegralSpec.density_fitting(form)},
    }[argument]
    with pytest.raises(ValueError, match="basis alias"):
        _recipes(**VACUUM, **changes)
    monkeypatch.delitem(getattr(gto.basis, name), key)
    _recipes(**VACUUM, **changes)  # the same text is accepted when it is no alias


BUILT_IN = ["STO-3G", "unc-sto-3g", "sto-3g@1s", "6-31g*", "def2-universal-jkfit", "gth-szv"]


@pytest.mark.parametrize("basis", [*BUILT_IN, "mybasis2", "Other-Basis"])
def test_other_basis_names_are_accepted(tmp_path, monkeypatch, basis):
    """PySCF looks in its own table first, so an alias with the same key has no effect."""
    from pyscf import gto

    def shells():
        return gto.M(atom="He 0 0 0", basis=basis, verbose=0)._basis if basis in BUILT_IN else None

    before = shells()
    (tmp_path / "local.dat").write_text(HELIUM)
    monkeypatch.setattr(gto.basis, "USER_BASIS_DIR", str(tmp_path))
    own = {"mybasis": "local.dat", "Other-Basis": "local.dat"}  # PySCF never finds the second key
    monkeypatch.setattr(gto.basis, "USER_BASIS_ALIAS", {**own, "sto3g": "local.dat"})
    shadowed = dict.fromkeys(("sto3g", "def2universaljkfit"), "local.dat")
    monkeypatch.setattr(gto.basis, "USER_GTH_ALIAS", shadowed)
    assert shells() == before
    problem, _ = _recipes(**VACUUM, qm=replace(ARGUMENTS["qm"], basis=basis))
    assert problem["qm"]["basis"] == basis
    problem, _ = _recipes(**VACUUM, integrals=IntegralSpec.density_fitting(basis))
    assert problem["integrals"]["auxbasis"] == basis


INVALID = {
    "unknown argument": {"bogus": 1},
    "no molecule": {"qm": []},
    "two bases": {"qm": [ARGUMENTS["qm"], replace(ARGUMENTS["qm"], basis="6-31g")]},
    "model": {"model": "bogus"},
    "solver": {"solver": "bogus", **NO_SAMPLING},
    "frame": {"frame": "bogus"},
    "missing environment": {"environment": None},
    "extra environment": {**VACUUM, "environment": ARGUMENTS["environment"]},
    "relaxed vacuum": {**VACUUM, "frame": "relaxed"},
    "sampling argument": {"solver": "casci"},
    "frame loss": {**VACUUM, "report_frame_loss": True},
    "cell": {"cell": "cubic"},
    "cell and solver": {"cell": "cubic", "solver": "bogus"},
    "cell and frame loss": {**VACUUM, "report_frame_loss": True, "cell": "cubic"},
    "cell and no molecule": {"cell": "cubic", "qm": []},
}


def _error(function, changes) -> Exception:
    arguments = {**ARGUMENTS, "model": "point_charge", "pe_options": None, **changes}
    with pytest.raises(Exception) as caught:  # noqa: B017 - the caller compares the type
        function(arguments.pop("qm"), **arguments)
    return caught.value


@pytest.mark.parametrize("case", INVALID)
def test_invalid_arguments_raise_the_error_of_the_workflow(case):
    ours = _error(checkpoint._recipes, INVALID[case])
    theirs = _error(embedded.run_sqd_embedded, INVALID[case])
    assert type(ours) is type(theirs)
    if type(ours) is not TypeError:  # Python writes the text of a wrong call
        assert str(ours) == str(theirs)


@pytest.mark.parametrize("changes", [{}, {"cell": "cubic"}], ids=["alone", "with a cell"])
def test_missing_backend_raises_the_error_of_the_workflow(monkeypatch, changes):
    monkeypatch.setitem(sys.modules, "pyscf.solvent.pol_embed", None)
    ours = _error(checkpoint._recipes, {"model": "pe", **changes})
    theirs = _error(embedded.run_sqd_embedded, {"model": "pe", **changes})
    assert type(ours) is type(theirs) is ImportError and str(ours) == str(theirs)


@pytest.mark.parametrize(
    ("model", "solver", "packages"),
    [
        (None, "hf", ()),
        ("point_charge", "casci", ()),
        pytest.param("pe", "casci", ("cppe",), id="pe"),
        pytest.param(None, "sqd", ("ffsim", "qiskit-addon-sqd"), marks=pytest.mark.sqd, id="sqd"),
    ],
)
def test_software_names_every_package(model, solver, packages):
    if model == "pe":
        pytest.importorskip("cppe")
    software = checkpoint._software(model, solver)
    source = software.pop("q2m3_source")
    assert len(source) == 64 and int(source, 16)
    names = ("numpy", "scipy", "pyscf", *packages)
    assert software == {"q2m3": q2m3.__version__, **{name: version(name) for name in names}}


def _run_script(
    mode: str,
    *arguments,
    script: str = __file__,
    package: Path = PACKAGE,
    status: int = 0,
    **variables,
) -> dict | None:
    environment = {
        **os.environ,
        **dict.fromkeys(THREADS, "1"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(package.parent),
        **variables,
    }
    command = [sys.executable, script, mode, *map(str, arguments)]
    done = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=300)
    assert done.returncode == status, done.stderr
    if status:
        return None
    answer = json.loads(done.stdout.splitlines()[-1])
    assert Path(answer.pop("__file__")).is_relative_to(package)
    return answer


def test_identities_are_the_same_in_every_process():
    pytest.importorskip("cppe")
    one = _run_script("identities", PYTHONHASHSEED="1")
    four = _run_script("identities", PYTHONHASHSEED="2", **dict.fromkeys(THREADS, "4"))
    assert (one.pop("threads"), four.pop("threads")) == (1, 4)
    assert one == four == {"identities": list(_identities())}


@pytest.fixture
def package(tmp_path):
    """A copy of the package that a test can change."""
    target = tmp_path / "copy" / "q2m3"
    shutil.copytree(PACKAGE, target, ignore=shutil.ignore_patterns("__pycache__"))
    return target


def _change_last_byte(path: Path) -> None:
    content = path.read_bytes()
    assert content.endswith(b"\n")
    path.write_bytes(content[:-1] + b" ")


# Each change keeps the version of the package. The order matters: the first change comes before
# the first question for the software identity.
EDITS = {
    "module": lambda root: _change_last_byte(root / "molecule.py"),
    "data": lambda root: _change_last_byte(root / "data" / "pe_water_pna6w1.json"),
    "renamed": lambda root: (root / "molecule.py").rename(root / "moleculf.py"),
    "added": lambda root: (root / "sqd" / "added.py").write_text(""),
    "removed": lambda root: (root / "molecule.py").unlink(),
    "document": lambda root: _change_last_byte(root / "data" / "README.md"),
    "cache": lambda root: (root / "added.pyc").write_bytes(b"0"),
    "none": lambda root: None,
}


def test_source_change_after_the_import_is_rejected(package):
    """The process still runs the source that it imported, so its identity is not known."""
    answer = _run_script("edits", package, package=package)
    rejected = dict.fromkeys(("module", "data", "renamed", "added", "removed"), "software_mismatch")
    assert answer == {**rejected, "document": None, "cache": None, "none": None}


@pytest.mark.parametrize("edit", ["module", "data", "document"])
def test_source_change_gives_another_software(package, edit):
    before = checkpoint._software(None, "hf")
    assert _run_script("software", package=package) == before
    EDITS[edit](package)
    after = _run_script("software", package=package)
    assert after.keys() == before.keys()
    changed = {name for name in before if before[name] != after[name]}
    assert changed == (set() if edit == "document" else {"q2m3_source"})


def test_every_source_file_is_in_the_software(package, monkeypatch):
    """A checkpoint must not continue with other code, whichever file changed."""

    def reason():
        try:
            checkpoint._software(None, "hf")
        except tcsir.TcsirError as error:
            return error.reason

    monkeypatch.setattr(checkpoint, "__file__", str(package / "sqd" / "embedded_checkpoint.py"))
    files = [p for p in package.rglob("*") if p.suffix in (".py", ".json")]
    names = {path.relative_to(package).as_posix() for path in files}
    assert {"__init__.py", "tcsir/recipes.py", "sqd/embedded_checkpoint.py", "exciton.py"} <= names
    assert reason() is None
    accepted = []
    for path in files:
        content = path.read_bytes()
        path.write_bytes(content + b"\n")
        if reason() != "software_mismatch":
            accepted.append(path.relative_to(package).as_posix())
        path.write_bytes(content)
    assert accepted == []
    assert reason() is None


# Fields that a checkpoint file holds, by the version of the codec. When a record gets another
# field, give the codec a new version and add its entry here. Do not change an entry.
STORED_FIELDS = {
    "embedded.step.v1": {
        embedded.StepOutput: "e_solver determinants gamma d_out e_total components sqd_result",
        SQDResult: (
            "schema_version status sqd_energy hf_energy hf_reference_kind baseline_energy "
            "iso_active_space_ccsd_energy iso_ndet_sci_energy iso_ndet_random_energy "
            "baseline_tier baseline_method baseline_uncertainty_mHa baseline_uncertainty_kind "
            "baseline_downgrade_reason baseline_untrustworthy baseline_t1_residual t1_diagnostic "
            "t2_diagnostics reference_attempts delta_mHa delta_vs_sci_mHa ratio_sqd_over_sci "
            "unique_dets_vs_shots active_space n_reps shots seed subspace_dim subspace_dims "
            "full_ci_dim embedding_mode two_electron_tensor_fixed fixed_mo backend versions "
            "diagnostics provenance timings_s null_reasons warnings"
        ),
        ReferenceAttempt: "tier method outcome reason wall_s peak_rss_mb",
        T1Residual: (
            "loose_cutoff tight_cutoff loose_energy tight_energy loose_residual_mHa reason"
        ),
        T2Diagnostics: (
            "t1_diagnostic ccsd_converged triples_correction_ha ccsd_correlation_energy_ha "
            "triples_ratio high_t1 ccsd_not_converged high_triples ratio_reason"
        ),
    },
    "embedded.frame.v1": {
        FrameData: "mo_coeff active_indices n_core frame_source scf_energy vacuum integrals",
        VacuumIntegrals: "mol mo_coeff active_indices n_core f_core h2 core_energy integrals",
        IntegralSpec: "method auxbasis",
    },
}


def test_stored_fields_are_registered_with_a_codec_version():
    registered = {record: names for v in STORED_FIELDS.values() for record, names in v.items()}
    assert {record: " ".join(f.name for f in fields(record)) for record in registered} == registered


@pytest.mark.parametrize("solver", ["casci", "sqd"])
def test_v1_result_names_what_the_file_does_not_hold(solver):
    path = FIXTURES / f"embedded_v1_{solver}.json"
    result = checkpoint.read_v1_result(path)
    document = json.loads(path.read_text())
    assert set(result.missing) == {"active_integrals", "step_densities", "step_outputs"}
    for name in ("active_integrals", "step_densities", "step_outputs"):
        with pytest.raises(tcsir.TcsirError, match="embedded.result.v1") as caught:
            result[name]
        assert caught.value.reason == "missing_field"
    assert dict(result.values) == document
    assert result["total_energy"] == document["total_energy"]
    assert (result.status, result.execution_id) == ("converged", f"file:{path}")


def test_v1_reader_checks_the_document(tmp_path):
    document = json.loads((FIXTURES / "embedded_v1_casci.json").read_text())
    document["schema_version"] = "embedded.result.v2"
    path = tmp_path / "result.json"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="schema_version"):
        checkpoint.read_v1_result(path)


def test_codecs_have_the_registered_versions():
    codecs = (checkpoint.StepCodec, checkpoint.FrameCodec)
    assert [codec.version for codec in codecs] == list(STORED_FIELDS)
    records = (embedded.StepOutput, FrameData)
    assert all(r in STORED_FIELDS[c.version] for c, r in zip(codecs, records, strict=True))


def differences(a, b, ignored: str = "$.", path: str = "") -> list[str]:
    """List the paths where two values differ in type, key order, array layout or any bit.

    ``ignored`` is a pattern for the start of the paths that do not count.
    """
    if path and re.match(ignored, path):
        return []
    if type(a) is not type(b):
        return [f"{path}: {type(a).__name__} {a!s:.300} != {type(b).__name__} {b!s:.300}"]
    if isinstance(a, np.ndarray):
        same = _array_form(a) == _array_form(b)
    elif is_dataclass(a):
        a, b = ({f.name: getattr(x, f.name) for f in fields(x)} for x in (a, b))
        return differences(a, b, ignored, path)
    elif isinstance(a, Mapping):
        prefix = f"{path}." if path else ""
        keys = [[k for k in x if not re.match(ignored, f"{prefix}{k}")] for x in (a, b)]
        if keys[0] == keys[1]:
            return [d for k in keys[0] for d in differences(a[k], b[k], ignored, f"{prefix}{k}")]
        same = False
    elif isinstance(a, tuple | list):
        if len(a) == len(b):
            pairs = enumerate(zip(a, b, strict=True))
            return [d for i, (x, y) in pairs for d in differences(x, y, ignored, f"{path}[{i}]")]
        same = False
    else:
        # The text of a number shows each bit, also for nan and -0.0. Other objects are the same one.
        numbers = bool | int | float | str | np.generic
        same = a is b or (isinstance(a, numbers) and repr(a) == repr(b))
    return [] if same else [f"{path}: {a!s:.300} != {b!s:.300}"]


def _array_form(array: np.ndarray) -> tuple:
    flags = array.flags
    layout = (flags.c_contiguous, flags.f_contiguous, flags.writeable)
    return array.dtype, array.shape, layout, array.tobytes()


def _archived_result() -> SQDResult:
    document = json.loads((FIXTURES / "embedded_v1_sqd.json").read_text())["sqd_result"]
    attempts = [ReferenceAttempt(**attempt) for attempt in document["reference_attempts"]]
    return SQDResult(**{**document, "reference_attempts": attempts}).validate()


def _sampled_results() -> dict[str, SQDResult]:
    """One result for each record type and for each number type that a result can hold."""
    exact = _archived_result()
    energy = exact.baseline_energy
    inexact = {
        "ratio_sqd_over_sci": None,
        "baseline_uncertainty_mHa": None,
        "baseline_uncertainty_kind": "unknown",
        "baseline_downgrade_reason": "over_budget",
    }
    reasons = {**exact.null_reasons, "ratio_sqd_over_sci": "non_exact_reference"}
    return {
        "exact": exact,
        "selected": replace(
            exact,
            **inexact,
            baseline_tier="T1",
            baseline_method="selected_ci_pyscf",
            baseline_t1_residual=T1Residual(1e-4, 1e-5, energy + 1e-3, energy, 1.0, None),
            null_reasons={**reasons, "baseline_uncertainty_mHa": "tight_cutoff_error_unknown"},
        ).validate(),
        "coupled cluster": replace(
            exact,
            **inexact,
            baseline_tier="T2",
            baseline_method="ccsd_t",
            baseline_untrustworthy=True,
            t1_diagnostic=0.03,
            t2_diagnostics=T2Diagnostics(0.03, True, -0.001, -0.1, 0.01, True, False, False, None),
            null_reasons={**reasons, "baseline_uncertainty_mHa": "unknown"},
        ).validate(),
        "numpy numbers": replace(
            exact, sqd_energy=np.float64(exact.sqd_energy), seed=np.int64(7), warnings=()
        ).validate(),
    }


def _step_output(result, determinants) -> embedded.StepOutput:
    """An output in which all numbers and arrays are different."""
    arrays = [np.arange(n * n, dtype=float).reshape(n, n) / 7 for n in (4, 9)]
    arrays[1] = np.asfortranarray(arrays[1])
    if determinants is not None:
        determinants = tuple(np.array(s, dtype=np.int64) for s in determinants)
    for array in (*arrays, *(determinants or ())):
        array.flags.writeable = False
    parts = MappingProxyType({"qm": -0.1, "electrostatic": -0.0, "induction": 1 / 3})
    return embedded.StepOutput(-1.1, determinants, arrays[0], arrays[1], -2.2, parts, result)


def _written_and_read(root: Path, codec, value, *context):
    """Take the value through a file of the core."""
    meta, arrays = codec.encode(value)
    tcsir.write_sealed(root / "value", "v", meta, arrays)
    meta, arrays = tcsir.read_sealed(root / "value", "v")
    for array in arrays.values():
        array.flags.writeable = bool(context)  # the core protects only the arrays of a step
    return codec.decode(meta, arrays, *context)


@pytest.mark.parametrize(
    "name", ["no set", "fixed set", "exact", "selected", "coupled cluster", "numpy numbers"]
)
def test_step_is_read_back_exactly(tmp_path, name):
    result = None if name.endswith("set") else _sampled_results()[name]
    output = _step_output(result, None if name == "no set" else ([3, 5, 6], [3, 9]))
    assert differences(output, _written_and_read(tmp_path, checkpoint.StepCodec, output)) == []


class Text(str):
    """A string type that a file cannot name."""


UNREGISTERED = {
    "stand-in result": lambda result: SimpleNamespace(**vars(result)),
    "stand-in attempt": lambda result: _with_attempts(result, SimpleNamespace(tier="T0")),
    "other record": lambda result: _with_attempts(result, IntegralSpec.exact()),
    "bytes": lambda result: _with_field(result, "backend", b"ffsim"),
    "set": lambda result: _with_field(result, "warnings", {"a"}),
    "text type": lambda result: _with_field(result, "backend", Text("ffsim")),
    "complex number": lambda result: _with_field(result, "sqd_energy", np.complex128(1.0)),
    "long number": lambda result: _with_field(result, "sqd_energy", np.longdouble(1.0)),
    "date": lambda result: _with_field(result, "seed", np.datetime64("2026-12-30")),
    "number as key": lambda result: _with_field(result, "timings_s", {1: 0.0}),
    "array": lambda result: _with_field(result, "active_space", np.array([4, 4])),
}


def _with_attempts(result, attempt):
    return _with_field(result, "reference_attempts", (*result.reference_attempts, attempt))


@pytest.mark.parametrize("case", UNREGISTERED)
def test_only_registered_values_are_encoded(case):
    """A value that cannot be read back must stop the run at its first step."""
    output = _step_output(UNREGISTERED[case](_archived_result()), None)
    with pytest.raises(TypeError, match="no checkpoint form"):
        checkpoint.StepCodec.encode(output)


def test_decoded_result_is_checked(tmp_path):
    result = _with_field(_archived_result(), "shots", 1999)
    with pytest.raises(ValueError, match="total shots"):
        _written_and_read(tmp_path, checkpoint.StepCodec, _step_output(result, None))


@pytest.mark.parametrize("auxbasis", [None, "weigend"])
def test_frame_is_read_back_exactly(tmp_path, auxbasis):
    integrals = IntegralSpec.density_fitting(auxbasis) if auxbasis else IntegralSpec.exact()
    n_ao, n_active = 7, 3
    orbitals = np.asfortranarray(np.arange(n_ao**2, dtype=float).reshape(n_ao, n_ao) / 3)
    core = np.arange(n_ao**2, dtype=float).reshape(n_ao, n_ao) / 11
    h2 = np.arange(n_active**4, dtype=float).reshape((n_active,) * 4) / 13
    for array in (orbitals, core, h2):
        array.flags.writeable = False
    molecule, indices = object(), (2, 4, 5)
    vacuum = VacuumIntegrals(molecule, orbitals, indices, 2, core, h2, -3.3, integrals)
    frame = FrameData(orbitals, indices, 2, "pe_rhf", -4.4, vacuum, integrals)
    again = _written_and_read(tmp_path, checkpoint.FrameCodec, frame, molecule)
    assert differences(frame, again) == []
    assert again.vacuum.mo_coeff is again.mo_coeff


WORKER = str(Path(__file__).with_name("checkpoint_worker.py"))


def _work(function: str, *arguments, **variables):
    pytest.importorskip("cppe")
    return _run_script(function, *arguments, script=WORKER, **variables)["answer"]


def _kill(root: Path, *arguments, **variables) -> tuple[int, set[str]]:
    """Kill a new process. Return the number of saved steps and the saved reference frames."""
    pytest.importorskip("cppe")
    status = -signal.SIGKILL
    _run_script("kill", root, *arguments, script=WORKER, status=status, **variables)
    place = root / arguments[1]
    frames = {path.parent.name for path in place.rglob("reference_frame.prepared")}
    return len(list(place.rglob("*.step"))), frames


ONE, SAMPLED, FIXED = (
    ["converged"],
    ["active_coeff", "d_in"],
    ["active_coeff", "alpha", "beta", "d_in"],
)
# Status of the execution, status of each stage, and steps that a complete checkpoint calculates.
PROGRAMS = {
    "vacuum": ("converged", ONE, 0),
    "point charges": ("converged", ONE, 0),
    "frame loss": ("converged", ONE, 0),
    "sampled": ("converged", ONE, 0),
    "stages": ("converged", ["max_steps", "converged", "converged"], 0),
    "stages, last set fails": ("converged", ["max_steps", "converged", "failed"], 1),
    "stages, last set oscillates": ("converged", ["max_steps", "converged", "max_steps"], 0),
    "stages, first set oscillates": ("max_steps", ["max_steps", "max_steps"], 0),
    "oscillates": ("max_steps", ["max_steps"], 0),
    "dipoles fail": ("failed", ["failed"], 1),
}


@pytest.mark.sqd
@pytest.mark.parametrize("form", PROGRAMS)
def test_run_gives_the_result_of_the_workflow(tmp_path, form):
    """Compare every field with ``run_sqd_embedded``, for a new and for a complete checkpoint."""
    status, stages, recalculated = PROGRAMS[form]
    answer = _work("run", tmp_path / "run", form)
    assert answer["differences"] == []
    plain, first, again = answer["calls"]
    assert plain == first > 0 and again == recalculated
    assert answer["changed names"] == []
    assert answer["recipes"] is True
    records = answer["records"]
    assert list(records) == {"frame loss": ["vacuum", "relaxed"], "vacuum": ["vacuum"]}.get(
        form, ["relaxed"]
    )
    for record in records.values():
        assert (record["status"], [s[2] for s in record["stages"]]) == (status, stages)
        assert [s[0] for s in record["stages"]] == ["sampled_set", "fixed_set", "fixed_set"][
            : len(stages)
        ]
        states = [SAMPLED, FIXED, FIXED][: len(stages)]
        assert record["states"] == ([[]] if form == "dipoles fail" else states)
    if status == "converged":
        assert answer["last step"] == []
        solver, reference_scf = answer["again"]
        assert (solver is None, reference_scf) == (recalculated == 0, None)
        main = next(iter(records.values()))["stages"]
        assert [s[1] for s in main][: len(answer["history"])] == answer["history"]
        assert (answer["reason"] is None) == (recalculated == 0 and stages[-1] == "converged")
    else:
        assert record["detail"] == answer["error"]


@pytest.mark.sqd
@pytest.mark.parametrize(
    "form, limits", [("stages", (1, 9, 15, 17, 18)), ("frame loss", (1, 3, 4))]
)
def test_interrupted_run_continues(tmp_path, form, limits):
    """Only the missing steps are calculated, and the result does not change."""
    for limit, answer in zip(limits, _work("interrupt", tmp_path, form, *limits), strict=True):
        stopped, before, converged, repeated, found = answer
        assert (stopped, before) == ("KeyboardInterrupt: ", limit)
        # The main frame of the frame loss takes 3 steps.
        assert (converged, repeated, found) == (int(form == "frame loss" and limit >= 3), 0, [])


@pytest.mark.sqd
@pytest.mark.parametrize(
    "form",
    [
        "point charges",
        "polarizable",
        "sampled",
        pytest.param("stages", marks=pytest.mark.slow),  # 23 kills, about 2 minutes
        "frame loss",
    ],
)
def test_killed_run_continues_in_a_new_process(tmp_path, form):
    """Kill before the frame, before each step and after the last one. Then compare the results.

    The reference is a third process without a checkpoint.
    """
    total = _work("plain", tmp_path, form)
    frames = {"vacuum", "relaxed"} if form == "frame loss" else {"relaxed"}
    for number in range(total + 2):
        saved = max(number - 1, 0)
        steps, held = _kill(tmp_path, form, str(number), number)
        assert (number, steps) == (number, saved)
        # The first frame is saved before the first step, and all frames before the last one.
        assert (number, bool(held)) == (number, number > 0)
        assert held == frames or number < total
        answer = _work("resume", tmp_path, form, str(number))
        assert (number, answer["error"], answer["calls"]) == (number, None, total - saved)
        assert (number, answer["differences"]) == (number, [])
        assert answer["ends"] == {frame: ["converged", None] for frame in frames}
        # A saved frame is read and not calculated.
        assert (number, answer["times"]["reference_scf"] is None) == (number, held == frames)


@pytest.mark.sqd
def test_times_cover_only_the_current_call(tmp_path):
    """The first process waits 1 s in each of its two steps. The run has five steps."""
    _work("plain", tmp_path, "frame loss")
    assert _kill(tmp_path, "frame loss", "run", 3, 1.0) == (2, {"vacuum"})
    for calls in (3, 0):  # the second call finds a complete checkpoint
        answer = _work("resume", tmp_path, "frame loss", "run")
        assert (answer["error"], answer["calls"], answer["differences"]) == (None, calls, [])
        solver = answer["times"]["solver"]
        if calls:
            assert 0 < solver < 1
        else:
            for stage in ("solver", "reference_scf", "vacuum_integrals"):
                assert (stage, answer["times"][stage]) == (stage, None)
                assert answer["reasons"][f"timings_s.{stage}"] == "the stage did not run"
        wall_s, elapsed = answer["wall"]
        assert 0 < wall_s <= elapsed
        # The record holds the time of each step, so a reader can add them.
        sessions, times = zip(*answer["steps"], strict=True)
        assert sessions == (0, 0, 1)
        assert min(times[:2]) >= 1 > times[2] > 0


@pytest.mark.sqd
def test_four_threads_continue(tmp_path):
    """The bits of a new reference frame can change with four threads, so the saved one is used."""
    four = dict.fromkeys(THREADS, "4")
    total = _work("plain", tmp_path, "polarizable", **four)
    steps, _ = _kill(tmp_path, "polarizable", "run", 2, **four)
    assert steps == 1
    answer = _work("resume", tmp_path, "polarizable", "run", **four)
    assert (answer["error"], answer["calls"]) == (None, total - 1)
    assert answer["times"]["reference_scf"] is None
    plain, resumed = answer["energies"]
    assert abs(plain - resumed) <= 1e-10
    threads = [session for session in answer["threads"] if session]
    assert len(threads) == 2 and all(set(session.values()) == {"4"} for session in threads)


def _is_rejected(answer: dict, reason: str, text: str) -> bool:
    """Return whether the checkpoint rejects the call, without a new step or a changed file."""
    rejected = str(answer["error"]).startswith(f"TcsirError {reason}: {reason}: {text}")
    return rejected and answer["calls"] == 0 and answer["unchanged"]


@pytest.mark.sqd
@pytest.mark.parametrize("form, number", [("polarizable", 2), ("sampled", 3), ("frame loss", 4)])
def test_one_thread_run_continues_with_four_or_is_rejected(tmp_path, form, number):
    """Four threads can change the bits of the state. No result may be different."""
    total = _work("plain", tmp_path, form)
    steps, _ = _kill(tmp_path, form, "run", number)
    assert steps == number - 1
    answer = _work("resume", tmp_path, form, "run", **dict.fromkeys(THREADS, "4"))
    if answer["error"] is None:
        assert (answer["calls"], answer["distance"] <= 1e-10) == (total - steps, True), answer
    else:
        # The sampler itself accepts only one thread.
        sampler = "ValueError: SQD requires OMP_NUM_THREADS=1 before interpreter start"
        assert (form == "sampled" and answer["error"] == sampler) or _is_rejected(
            answer, "state_mismatch", "The program does not repeat step"
        ), answer
        answer = _work("resume", tmp_path, form, "run")
        assert (answer["error"], answer["calls"]) == (None, total - steps)
        assert answer["differences"] == []


@pytest.mark.sqd
@pytest.mark.parametrize("edit", ["module", "data"])
def test_run_of_another_source_is_rejected(tmp_path, package, edit):
    """One byte of the source changes and the version stays. The old source can continue."""
    total = _work("plain", tmp_path, "polarizable", package=package)
    steps, _ = _kill(tmp_path, "polarizable", "run", 2, package=package)
    original = tmp_path / "original"
    shutil.copytree(package, original)
    # This process runs the old source, so its new run would have a wrong identity.
    late = _work("resume", tmp_path, "polarizable", "new", edit, package, package=package)
    changed = "A source file of q2m3 changed after"
    assert _is_rejected(late, "software_mismatch", changed), late
    assert not (tmp_path / "new").exists()
    new = _work("resume", tmp_path, "polarizable", "run", package=package)
    assert _is_rejected(new, "software_mismatch", f"{tmp_path}"), new
    shutil.rmtree(package)
    shutil.copytree(original, package)
    late = _work("resume", tmp_path, "polarizable", "run", edit, package, package=package)
    assert _is_rejected(late, "software_mismatch", changed), late
    shutil.rmtree(package)
    shutil.copytree(original, package)
    answer = _work("resume", tmp_path, "polarizable", "run", package=package)
    assert (answer["error"], answer["calls"]) == (None, total - steps)
    assert answer["differences"] == []


@pytest.mark.sqd
@pytest.mark.parametrize(
    "change, form, saved, arrays",
    [
        ("set", "stages", 16, {"state.alpha"}),
        ("orbital", "polarizable", 1, {"mo_coeff", "h2"}),
    ],
)
def test_run_with_replaced_content_is_rejected(tmp_path, change, form, saved, arrays):
    """The file is valid and the density is the same, so only the saved state shows the change."""
    total = _work("plain", tmp_path, form)
    assert _kill(tmp_path, form, "run", saved + 1)[0] == saved
    if change == "set":
        assert _kill(tmp_path, form, "full", total + 1)[0] == total
    shutil.copytree(tmp_path / "run", tmp_path / "same")
    names = {
        name: _work("reseal", tmp_path, *name) for name in (("same", "nothing"), ("run", change))
    }
    answer = _work("resume", tmp_path, form, "run")
    text = f"The program does not repeat step {saved - 1} of"
    assert _is_rejected(answer, "state_mismatch", text), answer
    # The control: a file that was only written again is accepted.
    answer = _work("resume", tmp_path, form, "same")
    assert (answer["error"], answer["calls"], answer["differences"]) == (None, total - saved, [])
    same, changed = names.values()
    assert same == []
    assert {name for name in changed if not name.startswith("output.")} == arrays


@pytest.mark.sqd
@pytest.mark.parametrize("form", ["hydrogen", "polarizable"])
def test_contracted_energy_is_the_solver_energy(tmp_path, form):
    """Integrals and density matrices give the solver energy, which is not the total energy."""
    errors = _work("contraction", tmp_path / "run", form)
    for name in ("solver", "result", "independent solver"):
        assert (name, abs(errors[name]) <= 1e-10) == (name, True), errors
    if form == "hydrogen":
        assert abs(errors["total"]) <= 1e-10
    else:
        # The inputs show each mistake. Hydrogen does not show the wrong order of the integrals.
        assert min(abs(errors[name]) for name in ("total", "reordered", "swapped")) > 0.1, errors


@pytest.mark.sqd
def test_changed_input_is_solved_again(tmp_path):
    """The solver and the sampler are real here."""
    answers = _work("change", tmp_path)
    same, new = [None, 0, True, True], ["TcsirError request_mismatch", 0, True, True]
    # A complete checkpoint of the same input is written again: it records this process.
    assert answers.pop("nothing")[1:2] == same[1:2]
    assert answers == dict.fromkeys(("coordinates", "seed", "shots", "solver", "frame loss"), new)


@pytest.mark.sqd
@pytest.mark.parametrize(
    "case, statuses",
    [
        ("no scope", [None, None]),
        ("other frame", ["converged", None]),
        ("no step", ["failed"]),
        ("one step", ["converged", "converged"]),
    ],
)
def test_run_without_the_checkpoint_is_rejected(tmp_path, case, statuses):
    """The program calculates a result, but the directory does not hold its steps."""
    found, calculated, records = _work("unused", tmp_path / "run", case)
    assert found.startswith("RuntimeError: ") and calculated
    assert [record["status"] for record in records.values()][: len(statuses)] == statuses
    if case != "no step":
        assert "did not use its checkpoint" in found
        rejected = [r["detail"] for r in records.values() if r["status"] == "converged"]
        assert all(detail.endswith(found) for detail in rejected)


@pytest.mark.sqd
def test_rejected_result_is_named_in_the_record(tmp_path):
    """The loops converged, so only the detail tells the reader that the result is not valid."""
    answer = _work("reject", tmp_path / "run")
    text = "The workflow rejected the result: ValueError: late failure"
    late = {frame: ["converged", text] for frame in ("vacuum", "relaxed")}
    assert answer == {
        "late": ["ValueError: late failure", late],
        "full disk": "ValueError: late failure",
        "retry": [True, 0, {frame: ["converged", None] for frame in late}],
        # A checkpoint that rejects the program is no property of the saved result.
        "other state": ["TcsirError state_mismatch", {f: ["converged", None] for f in late}],
    }


@pytest.mark.sqd
def test_checkpoint_of_another_call_is_rejected(tmp_path):
    """One directory belongs to one call, also when the calls share no reference frame."""
    answers = _work("other", tmp_path / "run")
    assert answers == [["TcsirError request_mismatch", 0, True]] * 2


@pytest.mark.parametrize(
    "changes, error", [({"other": 1}, TypeError), ({"environment": None}, ValueError)]
)
def test_invalid_call_makes_no_directory(tmp_path, changes, error):
    pytest.importorskip("cppe")
    arguments = {**ARGUMENTS, **changes}
    with pytest.raises(error):
        checkpoint.run_sqd_embedded_checkpointed(tmp_path / "run", arguments.pop("qm"), **arguments)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("region", [(), 5, "ab"], ids=repr)
@pytest.mark.parametrize(
    "changes", [{}, {**VACUUM, "report_frame_loss": True}, {"cell": "cubic"}], ids=str
)
def test_wrong_region_raises_the_error_of_the_workflow(tmp_path, region, changes):
    """The entry reads the region first, but it must not report its error first."""
    regions = (iter(region) if region == () else region for _ in range(2))
    run = partial(checkpoint.run_sqd_embedded_checkpointed, tmp_path / "run")
    ours = _error(run, {**changes, "qm": next(regions)})
    theirs = _error(embedded.run_sqd_embedded, {**changes, "qm": next(regions)})
    assert (type(ours), str(ours)) == (type(theirs), str(theirs))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.sqd
def test_iterator_of_molecules_gives_the_same_result(tmp_path):
    """The recipe and the workflow both read the region."""
    assert _work("one_pass", tmp_path) == {"one molecule": [1, 1, 0, []], "two": [1, 1, 0, []]}


@pytest.mark.sqd
def test_names_are_restored_after_each_end(tmp_path):
    """A later ``run_sqd_embedded`` of the same process must not use the saved program."""
    answer = _work("restored", tmp_path)
    assert answer == {"KeyboardInterrupt": [], "SystemExit": [], "ValueError": []}


@pytest.mark.sqd
def test_rejected_frame_leaves_no_lock(tmp_path):
    """Each frame in turn has a broken file. The process can continue after the repair."""
    answer = _work("repaired", tmp_path / "run")
    assert answer == dict.fromkeys(("vacuum", "relaxed"), ["TcsirError corrupt", 0, []])


@pytest.mark.sqd
def test_another_package_version_is_rejected(tmp_path):
    """The entry gives the model and the solver to the software identity. This call uses both."""
    names = ["q2m3", "numpy", "scipy", "pyscf", "cppe", "ffsim", "qiskit-addon-sqd"]
    answer = _work("versions", tmp_path / "run", "sampled", *names)
    assert answer.pop("none") == ["a result", 0]
    assert answer == {name: ["TcsirError software_mismatch", 0, True] for name in names}


@pytest.mark.sqd
def test_stopping_rule_of_the_workflow_is_used(tmp_path):
    """The recipe holds the values of the module, so the program must stop by the same values."""
    answer = _work("limits", tmp_path)
    for name, (theirs, ours) in answer.items():
        assert (name, ours) == (name, theirs)
    calls = {name: ours[1] for name, (_, ours) in answer.items()}
    most = embedded._LOOP_MAX_ITER
    assert calls == {"default": 2, "3 steps": 3, "energy": most, "density": most, "loose": 2}
    ends = {name: ours[0].split(":")[0] for name, (_, ours) in answer.items()}
    stopped = dict.fromkeys(("3 steps", "energy", "density"), "PELoopConvergenceError")
    assert ends == {"default": "a result", **stopped, "loose": "a result"}


def test_reader_needs_an_execution(tmp_path):
    for path in (tmp_path / "missing", tmp_path):
        with pytest.raises(FileNotFoundError, match="holds no embedded execution"):
            checkpoint.read_embedded_checkpoint(path)
    (tmp_path / "relaxed").mkdir()
    (tmp_path / "relaxed" / "000000.step").touch()
    with pytest.raises(tcsir.TcsirError) as caught:
        checkpoint.read_embedded_checkpoint(tmp_path)
    assert caught.value.reason == "missing_field"


EXPORTS = """
import json
import sys

for name in json.loads(sys.argv[1]):
    sys.modules[name] = None
import q2m3.sqd as sqd

module = "q2m3.sqd.embedded_checkpoint"
names = ("run_sqd_embedded_checkpointed", "read_embedded_checkpoint", "read_v1_result")
answer = {"loaded": module in sys.modules, "listed": [n in sqd.__all__ for n in names], "found": []}
for name in names:
    try:
        answer["found"].append(getattr(sqd, name) is getattr(sys.modules[module], name))
    except (AttributeError, ImportError) as error:
        answer["found"].append("uv sync --extra sqd" in str(error) and name in str(error))
print(json.dumps(answer))
"""


@pytest.mark.parametrize(
    "blocked", [pytest.param((), marks=pytest.mark.sqd), ("ffsim", "qiskit_addon_sqd")]
)
def test_checkpoint_functions_are_lazy_exports(blocked):
    command = [sys.executable, "-c", EXPORTS, json.dumps(blocked)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=90)
    assert done.returncode == 0, done.stderr
    answer = json.loads(done.stdout.splitlines()[-1])
    assert answer == {"loaded": False, "listed": [not blocked] * 3, "found": [True] * 3}


def _identities_of_this_process() -> dict:
    from pyscf import lib

    return {"identities": _identities(), "threads": lib.num_threads()}


def _answers_after_edits(root: Path) -> dict:
    """Change the package on disk, ask for the software identity, and restore the package."""
    original = root.with_name("original")
    shutil.copytree(root, original)
    answers = {}
    for name, edit in EDITS.items():
        edit(root)
        try:
            checkpoint._software(None, "hf")
            answers[name] = None
        except tcsir.TcsirError as error:
            answers[name] = error.reason
        shutil.rmtree(root)
        shutil.copytree(original, root)
    return answers


if __name__ == "__main__":
    modes = {
        "identities": _identities_of_this_process,
        "software": lambda: checkpoint._software(None, "hf"),
        "edits": lambda: _answers_after_edits(Path(sys.argv[2])),
    }
    print(json.dumps({"__file__": checkpoint.__file__, **modes[sys.argv[1]]()}))
