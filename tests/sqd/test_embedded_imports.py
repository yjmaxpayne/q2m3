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
