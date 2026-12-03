# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Import boundaries of the optional polarizable-embedding backend."""

import importlib.util
import json
import subprocess
import sys

import pytest

needs_cppe = pytest.mark.skipif(
    importlib.util.find_spec("cppe") is None, reason="PE extra is not installed"
)

# Block cppe before any import to check the package itself. Block packaging only after
# the core imports, which need it. Drop its cached submodules, or the block has no effect.
CHECK_PROFILE = """
import json
import sys

blocked = sys.argv[1]
if blocked == "cppe":
    sys.modules["cppe"] = None

import q2m3
from q2m3.interfaces.polarizable_embedding import check_pe_environment

report = {"preloaded": "pyscf.solvent.pol_embed" in sys.modules, "message": None, "cause": None}
if blocked == "packaging":
    for name in [name for name in sys.modules if name.startswith("packaging.")]:
        del sys.modules[name]
    sys.modules["packaging"] = None
try:
    check_pe_environment()
except ImportError as error:
    report["message"] = str(error)
    report["cause"] = getattr(error.__cause__, "name", None)
report["loaded"] = "pyscf.solvent.pol_embed" in sys.modules
print(json.dumps(report))
"""


def run_check(blocked: str = "") -> dict:
    """Run the environment check in a new interpreter with one package blocked."""
    process = subprocess.run(
        [sys.executable, "-c", CHECK_PROFILE, blocked],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    report = json.loads(process.stdout.splitlines()[-1])
    assert not report["preloaded"]
    return report


def assert_missing(report: dict, package: str) -> None:
    """Require an installation command and a failure caused by the given package."""
    assert report["message"] is not None, "The environment check passed"
    assert "uv sync --extra pe" in report["message"]
    assert report["cause"].split(".")[0] == package


def test_missing_cppe_keeps_package_importable():
    assert_missing(run_check("cppe"), "cppe")


@needs_cppe
def test_missing_packaging_fails_environment_check():
    assert_missing(run_check("packaging"), "packaging")


@needs_cppe
def test_installed_dependencies_pass_environment_check():
    report = run_check()
    assert report["message"] is None
    assert report["loaded"]


# Block a whole extra on the meta path, then import the package and the public entry.
ENTRY_PROFILE = """
import importlib.abc
import json
import sys

blocked = {"sqd": ("ffsim", "qiskit_addon_sqd"), "cppe": ("cppe",), "none": ()}[sys.argv[1]]


class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in blocked:
            raise ModuleNotFoundError("blocked: " + fullname, name=fullname)


sys.meta_path.insert(0, Block())
import q2m3
import q2m3.sqd as sqd

names = {"run_sqd_embedded", "EmbeddedSQDResult"}
report = {"eager": "q2m3.sqd.embedded" in sys.modules, "all": sorted(names & set(sqd.__all__))}
report["error"] = report["modules"] = None
try:
    report["modules"] = sorted({getattr(sqd, name).__module__ for name in names})
except ImportError as error:
    report["error"] = str(error)
report["cppe"] = "cppe" in sys.modules
print(json.dumps(report))
"""

needs_sqd = pytest.mark.skipif(
    importlib.util.find_spec("ffsim") is None, reason="SQD extra is not installed"
)


@pytest.mark.parametrize(
    "blocked", [pytest.param("none", marks=needs_sqd), "sqd", pytest.param("cppe", marks=needs_sqd)]
)
def test_public_entry_import_boundary(blocked):
    process = subprocess.run(
        [sys.executable, "-c", ENTRY_PROFILE, blocked], capture_output=True, text=True, timeout=90
    )
    assert process.returncode == 0, process.stdout + process.stderr
    report = json.loads(process.stdout.splitlines()[-1])
    assert not report["eager"] and not report["cppe"]
    if blocked == "sqd":
        assert report["all"] == [] and report["modules"] is None
        assert "uv sync --extra sqd" in report["error"]
        assert "q2m3.sqd." in report["error"]
    else:
        assert report["all"] == ["EmbeddedSQDResult", "run_sqd_embedded"]
        assert report["modules"] == ["q2m3.sqd.embedded"] and report["error"] is None


# Valid PE arguments, so that only the missing backend can stop the call.
PE_ENTRY_PROFILE = """
import json
import sys

sys.modules["cppe"] = None
import numpy as np
import q2m3
from q2m3.environment import PE_WATER_PNA6W1, MMEnvironment, PlacedMolecule
from q2m3.interfaces.embedded_frame import ActiveSpaceSpec
from q2m3.molecule import MoleculeConfig
from q2m3.sqd import run_sqd_embedded

qm = MoleculeConfig("h2", ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], 0, 2, 2, "sto-3g")
water = PlacedMolecule(PE_WATER_PNA6W1, np.eye(3), np.array([0.0, 0.0, 4.0]))
report = {"error": None, "is_import_error": False, "message": None}
try:
    run_sqd_embedded(
        qm,
        active=ActiveSpaceSpec.contiguous(2, 2),
        environment=MMEnvironment((water,)),
        model="pe",
        frame="vacuum",
        solver="casci",
    )
except Exception as error:
    report["error"] = type(error).__name__
    report["is_import_error"] = isinstance(error, ImportError)
    report["message"] = str(error)
print(json.dumps(report))
"""


@needs_sqd
def test_pe_entry_names_extra_without_cppe():
    process = subprocess.run(
        [sys.executable, "-c", PE_ENTRY_PROFILE], capture_output=True, text=True, timeout=120
    )
    assert process.returncode == 0, process.stdout + process.stderr
    report = json.loads(process.stdout.splitlines()[-1])
    print(report)
    assert report["is_import_error"], report
    # A bare ModuleNotFoundError is also an ImportError: the message is the discriminator.
    assert "uv sync --extra pe" in report["message"]


def test_sqd_reexports_loop_exceptions():
    import q2m3.sqd as sqd
    from q2m3.interfaces import polarizable_embedding as pe
    from q2m3.sqd import exceptions

    expected = {
        "PELoopConvergenceError": exceptions.PELoopConvergenceError,
        "SubspaceDomainError": exceptions.SubspaceDomainError,
        "InducedDipoleConvergenceError": pe.InducedDipoleConvergenceError,
        "FrameConvergenceError": pe.FrameConvergenceError,
    }
    for name, cls in expected.items():
        assert name in sqd.__all__
        assert getattr(sqd, name) is cls, name
