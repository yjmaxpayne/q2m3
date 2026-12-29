"""The TCSIR core does not know any solver or application.

One core serves the embedded solver and the exciton model. An import or a name from one of them
would tie the stored files of the other to it.
"""

import ast
import csv
import inspect
import json
import re
import subprocess
import sys
from importlib.util import resolve_name
from pathlib import Path

import pytest

import q2m3.tcsir as core

NAME = "q2m3.tcsir"
CORE = Path(core.__file__).parent
FMO_TABLE = Path(__file__).parents[1] / "data" / "fmo_2013.csv"
DYNAMIC = {"import_module", "__import__"}
REGISTERED = re.compile(
    r"bchl|chlorophyll|pigment|fmo|3eni|a37\d|exciton"  # applications
    r"|pyscf|cppe|casci|sqd|lucj|ffsim|qiskit|pennylane|block2|dmrg|psi4",  # solvers
    re.IGNORECASE,
)


def sources(directory):
    """Read every module below ``directory``. A directory without the core is an error."""
    found = {path: path.read_text() for path in sorted(directory.rglob("*.py"))}
    assert Path(core.__file__) in found, f"{directory} does not hold the core"
    return found


def module_name(path, directory=CORE):
    parts = path.relative_to(directory).with_suffix("").parts
    return ".".join((NAME, *parts)).removesuffix(".__init__")


def package_of(path):
    return module_name(path.parent / "__init__.py")


def targets(source, package):
    """Yield the full path of each import, and each name that can import dynamically."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            yield from (f"{base}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Name | ast.Attribute):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if name in DYNAMIC:
                yield name


def allowed(target):
    top, last = target.partition(".")[0], target.rpartition(".")[2]
    if last in DYNAMIC:
        return False
    return top in sys.stdlib_module_names | {"numpy"} or f"{target}.".startswith(f"{NAME}.")


ISOLATED = r"""
import json, sys, types
parent = types.ModuleType("q2m3")
parent.__path__ = [sys.argv[1]]
sys.modules["q2m3"] = parent
before = set(sys.modules)
for name in sys.argv[2:]:
    __import__(name)
new = {name: getattr(sys.modules[name], "__file__", None) for name in set(sys.modules) - before}
print(json.dumps(new))
"""


def isolated_import(directory, paths):
    """Import the modules in a new process where an empty module replaces ``q2m3``."""
    names = [module_name(path, directory) for path in paths]
    done = subprocess.run(
        [sys.executable, "-I", "-c", ISOLATED, str(directory.parent), *names],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    return names, json.loads(done.stdout)


# --- Imports ----------------------------------------------------------------------------------


def test_core_imports_only_the_standard_library_and_numpy():
    wrong = [
        (path.name, target)
        for path, source in sources(CORE).items()
        for target in targets(source, package_of(path))
        if not allowed(target)
    ]
    assert wrong == []


ACCEPTED = [
    "import os.path",
    "import numpy as np",
    "import importlib.metadata",
    "from numpy import linalg",
    "from . import errors",
    "from .errors import TcsirError",
    "from ..tcsir import errors",
    "from q2m3.tcsir.errors import TcsirError",
]
REJECTED = [
    "import pyscf.gto",
    "import json, tqdm",
    "import scipy as numpy",
    "import q2m3",
    "import q2m3.tcsirx",
    "from scipy import linalg",
    "from q2m3 import sqd",
    "from q2m3.sqd.embedded import run_sqd_embedded",
    "from .. import sqd",
    "from .. import *",
    "from ..sqd import embedded",
    "def f():\n    import pyscf",
    "import importlib\nimportlib.import_module('pyscf')",
    "from importlib import import_module as load\nload('pyscf')",
    "__import__('pyscf')",
]


@pytest.mark.parametrize(
    "source, expected",
    [(source, True) for source in ACCEPTED] + [(source, False) for source in REJECTED],
)
def test_import_forms(source, expected):
    found = list(targets(source, NAME))
    assert found
    assert all(allowed(target) for target in found) is expected


def test_relative_import_in_a_subpackage():
    assert list(targets("from .. import errors", f"{NAME}.sub")) == [f"{NAME}.errors"]
    assert package_of(CORE / "sub" / "a.py") == f"{NAME}.sub"
    assert package_of(CORE / "__init__.py") == package_of(CORE / "errors.py") == NAME


def test_isolated_core_loads_only_the_standard_library_and_numpy():
    paths = list(sources(CORE))
    names, loaded = isolated_import(CORE, paths)
    assert sorted(name for name in loaded if not allowed(name)) == []
    assert {name: loaded[name] for name in names} == dict(zip(names, map(str, paths), strict=True))


def test_isolation_reports_other_packages(tmp_path):
    directory = tmp_path / "tcsir"
    directory.mkdir()
    (directory / "__init__.py").write_text("")
    (directory / "a.py").write_text("import scipy\n")
    _, loaded = isolated_import(directory, sorted(directory.glob("*.py")))
    assert "scipy" in {name for name in loaded if not allowed(name)}


# --- Names ------------------------------------------------------------------------------------


def test_core_has_no_registered_name():
    hits = [
        (path.name, hit)
        for path, source in sources(CORE).items()
        for hit in REGISTERED.findall(f"{path.relative_to(CORE)}\n{source}")
    ]
    assert hits == []


def test_registered_names_are_found():
    with FMO_TABLE.open() as table:
        labels = {row[side] for row in csv.DictReader(table) for side in ("bra", "ket")}
    assert len(labels) == 8
    spellings = "fmo_2013 run_sqd_embedded PySCF CASCI LUCJ ffsim cppe 3ENI A371 Exciton".split()
    missed = [text for text in [*labels, *spellings, "a pigment"] if not REGISTERED.search(text)]
    assert missed == []


@pytest.mark.parametrize("wrong", ["empty", "missing", "other package"])
def test_scan_rejects_a_directory_without_the_core(tmp_path, wrong):
    directory = {"empty": tmp_path, "missing": tmp_path / "tcsir"}.get(wrong, Path(__file__).parent)
    with pytest.raises(AssertionError, match="does not hold the core"):
        sources(directory)


def test_public_names():
    public = {
        name
        for name, value in vars(core).items()
        if not name.startswith("_") and not inspect.ismodule(value)
    }
    assert set(core.__all__) == public
    assert core.__all__ == sorted(set(core.__all__))
    assert {"read_sealed", "write_sealed"} <= public
