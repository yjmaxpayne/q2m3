"""Integrity checks of the 3ENI sample. Its README is the only authority for the digests."""

import hashlib
import json
import re
from pathlib import Path

DATA = Path(__file__).parent / "data"
SAMPLE = DATA / "fmo_3eni"
ARRAYS = {"A.npz", "image.npz", "evolution_unitary.npz", "evolution_imageU.npz"}
FILES = ARRAYS | {"manifest.json"}
SOURCE_MANIFEST = "manifest.json, as received"
ROW = re.compile(r"^\| `?([^|`]+)`? \| (\d+) \| `([0-9a-f]{64})` \|$", re.MULTILINE)


def _record(content: bytes) -> tuple[int, str]:
    return len(content), hashlib.sha256(content).hexdigest()


def _readme_rows() -> list[tuple[str, tuple[int, str]]]:
    text = (SAMPLE / "README.md").read_text(encoding="utf-8")
    return [(name, (int(size), digest)) for name, size, digest in ROW.findall(text)]


def test_directory_holds_only_the_sample_files():
    entries = {path.relative_to(SAMPLE).as_posix() for path in SAMPLE.rglob("*")}
    assert entries == FILES | {"README.md"}


def test_digests_match_the_readme():
    listed = [row for row in _readme_rows() if row[0] != SOURCE_MANIFEST]
    assert sorted(listed) == [
        (name, _record((SAMPLE / name).read_bytes())) for name in sorted(FILES)
    ]


def test_files_stay_under_the_size_limit():
    sizes = {path.name: path.stat().st_size for path in SAMPLE.iterdir()}
    assert sizes
    assert {name: size for name, size in sizes.items() if size > 1024 * 1024} == {}


def test_sample_is_stored_only_in_its_own_directory():
    """The q2m3 license covers the sample but not ``third_party``, so no copy may be there."""
    digests = {digest for _, (_, digest) in _readme_rows()}
    others = [p for p in DATA.rglob("*") if p.is_file() and SAMPLE not in p.parents]
    assert len(digests) == len(FILES) + 1 and others
    assert [p for p in others if _record(p.read_bytes())[1] in digests] == []


def test_manifest_adds_only_a_final_newline():
    content = (SAMPLE / "manifest.json").read_bytes()
    assert content.endswith(b"}\n")
    assert _record(content[:-1]) == dict(_readme_rows())[SOURCE_MANIFEST]


def test_manifest_digests_are_stale_for_the_extracted_files():
    """The manifest describes the full trajectories, not the four stored time points."""
    old = json.loads((SAMPLE / "manifest.json").read_text(encoding="utf-8"))["hashes"]
    stale = {n for n in ARRAYS if old[f"data/{n}"] != _record((SAMPLE / n).read_bytes())[1]}
    assert stale == {"evolution_unitary.npz", "evolution_imageU.npz"}
