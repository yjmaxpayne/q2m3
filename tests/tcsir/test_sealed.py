"""A sealed file returns exactly what was written, or it is rejected.

A resumed calculation trusts these files. A damaged, short or half-written file must never
return values.
"""

import hashlib
import io
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import q2m3
from q2m3.tcsir import TcsirError, read_sealed, write_sealed

VERSION = "tcsir.test.v1"
META = {"z": [1, 1.0, -0.0, 2**53 + 1, 0.1], "a": {"γ": None, "": True}, "n": "line\nbreak"}
ARRAYS = {
    "matrix": np.array([[1.5, -0.0], [float("nan"), float("inf")]]),
    "big endian": np.array([[1.0, 2.0, 3.0]], ">f8"),
    "Fortran order": np.asfortranarray(np.arange(6.0).reshape(2, 3)),
    "strided": np.arange(10)[::3],
    "scalar": np.array(2.5 - 1j),
    "empty": np.zeros((0, 3), "c8"),
    "bits": np.array([True, False, True]),
    "text": np.array(["a", "bcd"]),
    "record": np.array([(1, 2.0), (3, 4.0)], [("n", "<i2"), ("x", ">f4")]),
}
SHAPED_NAMES = "file allow_pickle arr_0 arr_1 __meta__ a a.npy a/b ../b γ".split() + [""]
NUMPY_TYPES = sorted(set(np.sctypeDict.values()), key=lambda t: t.__name__)


def seal(content, version=VERSION):
    """Build a file with a valid digest. It does not use the module under test."""
    body = version.encode() + b"\n" + content
    return hashlib.sha256(body).hexdigest().encode() + b"\n" + body


def rejection(path, version=VERSION):
    with pytest.raises(TcsirError) as caught:
        read_sealed(path, version)
    return caught.value.reason


def assert_same_arrays(found, expected):
    assert list(found) == list(expected)
    for name, array in expected.items():
        again = found[name]
        assert type(again) is np.ndarray
        assert (again.dtype, again.shape) == (array.dtype, array.shape), name
        assert again.tobytes() == array.tobytes(), name


@pytest.fixture
def path(tmp_path):
    return tmp_path / "000000.step"


@pytest.fixture
def small(path):
    write_sealed(path, VERSION, {"step": 0}, {"data": np.arange(3.0)})
    return path.read_bytes()


# --- Round trip -------------------------------------------------------------------------------


def test_round_trip_keeps_arrays(path):
    write_sealed(path, VERSION, META, ARRAYS)
    assert_same_arrays(read_sealed(path, VERSION)[1], ARRAYS)


@pytest.mark.parametrize("number", NUMPY_TYPES, ids=lambda t: t.__name__)
def test_every_numpy_type_is_kept_or_rejected(path, number):
    array = np.zeros(2, number)
    try:
        write_sealed(path, VERSION, None, {"data": array})
    except TypeError:
        assert number is np.object_ or number.__module__ != "numpy"
        assert not path.exists()
    else:
        assert number is not np.object_
        assert_same_arrays(read_sealed(path, VERSION)[1], {"data": array})


def test_round_trip_keeps_array_names(path):
    arrays = {name: np.array([i]) for i, name in enumerate(SHAPED_NAMES)}
    write_sealed(path, VERSION, None, arrays)
    assert_same_arrays(read_sealed(path, VERSION)[1], arrays)


@pytest.mark.parametrize("meta", [META, [], None, "text", 1.0, {"arrays": ["data"], "meta": 1}])
def test_round_trip_keeps_the_declaration(path, meta):
    write_sealed(path, VERSION, meta, {})
    found, arrays = read_sealed(path, VERSION)
    assert json.dumps(found) == json.dumps(meta)  # == joins 1 and 1.0
    assert arrays == {}


def test_file_layout(path):
    write_sealed(path, VERSION, META, ARRAYS)
    digest, version, content = path.read_bytes().split(b"\n", 2)
    assert digest.decode() == hashlib.sha256(version + b"\n" + content).hexdigest()
    assert version.decode() == VERSION
    with np.load(io.BytesIO(content), allow_pickle=False) as archive:
        stored = [archive[name] for name in archive.files]
    assert len(stored) == len(ARRAYS) + 1


# --- Rejections -------------------------------------------------------------------------------


def test_every_bit_flip_is_corrupt(path, small):
    reasons = set()
    for bit in range(8 * len(small)):
        damaged = bytearray(small)
        damaged[bit // 8] ^= 1 << bit % 8
        path.write_bytes(damaged)
        reasons.add(rejection(path))
    assert reasons == {"corrupt"}


def test_every_truncation_is_corrupt(path, small):
    reasons = set()
    for damaged in [small[:length] for length in range(len(small))] + [small + b"\0"]:
        path.write_bytes(damaged)
        reasons.add(rejection(path))
    assert reasons == {"corrupt"}


@pytest.mark.parametrize("version", ["tcsir.test.v10", "tcsir.test.v", "TCSIR.test.v1", "", "v1"])
def test_unknown_version_is_rejected(path, version):
    write_sealed(path, version, {"step": 0}, {})
    assert rejection(path) == "unknown_version"


def test_a_damaged_file_of_another_version_is_corrupt(path):
    path.write_bytes(seal(b"content", "tcsir.test.v2") + b"\0")
    assert rejection(path) == "corrupt"


@pytest.mark.parametrize("reason", ["corrupt", "unknown_version"], ids=["digest", "version"])
def test_content_is_not_read_before_the_checks(path, small, monkeypatch, reason):
    if reason == "corrupt":
        path.write_bytes(small + b"\0")
    else:
        path.write_bytes(seal(small.split(b"\n", 2)[2], "tcsir.test.v2"))
    calls = []
    monkeypatch.setattr(np, "load", lambda *a, **k: calls.append("arrays"))
    monkeypatch.setattr(json, "loads", lambda *a, **k: calls.append("declaration"))
    assert rejection(path) == reason
    assert calls == []


def npz(*arrays):
    buffer = io.BytesIO()
    np.savez(buffer, *arrays)
    return buffer.getvalue()


def npy(array):
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


UNREADABLE = {
    "empty": b"",
    "text": b"no archive",
    "npy": npy(np.arange(3)),
    "no declaration": npz(),
    "pickle": npz(np.array([{"a": 1}], object)),
    "bare pickle": pickle.dumps({"a": 1}),
    "invalid JSON": npz(np.frombuffer(b"{", np.uint8)),
}


@pytest.mark.parametrize("content", UNREADABLE.values(), ids=UNREADABLE)
def test_unreadable_content_is_corrupt(path, content):
    path.write_bytes(seal(content))
    with pytest.raises(TcsirError) as caught:
        read_sealed(path, VERSION)
    assert caught.value.reason == "corrupt"
    assert caught.value.__cause__ is not None


def test_missing_file_is_not_corrupt(path):
    with pytest.raises(FileNotFoundError):
        read_sealed(path, VERSION)


MASKED = np.ma.masked_array([1.0, 2.0], [True, False])
INEXACT = {
    "object": np.array([{"a": 1}], object),
    "object in a record": np.zeros(1, [("n", "i4"), ("x", object)]),
    "masked": MASKED,
    "matrix": np.eye(2).view(np.matrix),
    "list": [1.0, 2.0],
    "numpy scalar": np.float64(1.0),
}


@pytest.mark.parametrize("array", INEXACT.values(), ids=INEXACT)
def test_array_without_an_exact_form_is_rejected(path, array):
    with pytest.raises(TypeError, match="'occupations'"):
        write_sealed(path, VERSION, None, {"data": np.arange(2), "occupations": array})
    assert os.listdir(path.parent) == []


def test_custom_dtype_is_rejected(path):
    # NumPy stores bfloat16 as raw bytes of type V2. JAX depends on ml_dtypes.
    custom = pytest.importorskip("ml_dtypes").bfloat16
    with pytest.raises(TypeError, match="'data'"):
        write_sealed(path, VERSION, None, {"data": np.ones(2, custom)})
    assert os.listdir(path.parent) == []


# --- Writing ----------------------------------------------------------------------------------


def test_exclusive_keeps_the_existing_file(path, small):
    with pytest.raises(FileExistsError):
        write_sealed(path, VERSION, {"step": 1}, {}, exclusive=True)
    assert path.read_bytes() == small
    assert os.listdir(path.parent) == [path.name]


def test_exclusive_creates_the_file(path):
    write_sealed(path, VERSION, {"step": 1}, {}, exclusive=True)
    assert read_sealed(path, VERSION) == ({"step": 1}, {})
    assert os.listdir(path.parent) == [path.name]


def test_default_write_replaces_the_file(path, small):
    write_sealed(path, VERSION, {"step": 1}, {})
    assert read_sealed(path, VERSION) == ({"step": 1}, {})
    assert os.listdir(path.parent) == [path.name]


@pytest.mark.parametrize("rename", ["replace", "link"])
def test_data_reach_the_disk_before_the_final_name(path, monkeypatch, rename):
    events = []
    sync, move = os.fsync, getattr(os, rename)

    def fsync(descriptor):
        events.append(("fsync", os.fstat(descriptor).st_size, path.exists()))
        sync(descriptor)

    def final(source, target, **options):
        events.append((rename, Path(source).stat().st_size, path.exists()))
        assert Path(source).parent == path.parent
        assert Path(source).name.startswith(".")  # readers ignore these names
        move(source, target, **options)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, rename, final)
    write_sealed(path, VERSION, {"step": 1}, {}, exclusive=rename == "link")
    size = path.stat().st_size
    assert events == [("fsync", size, False), (rename, size, False)]


@pytest.mark.parametrize("step", ["fsync", "replace", "link"])
def test_failed_write_keeps_the_old_file(path, small, monkeypatch, step):
    def fail(*args, **options):
        raise OSError("no space left on the device")

    monkeypatch.setattr(os, step, fail)
    with pytest.raises(OSError, match="no space left"):
        write_sealed(path, VERSION, {"step": 1}, {}, exclusive=step == "link")
    assert path.read_bytes() == small
    assert os.listdir(path.parent) == [path.name]


def test_temporary_names_differ(path, monkeypatch):
    names = []
    move = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (names.append(Path(a).name), move(a, b)))
    for step in range(2):
        write_sealed(path, VERSION, {"step": step}, {})
    assert len(set(names)) == 2


TWO_WRITERS = r"""
import json, os, sys, threading
from pathlib import Path
import numpy as np
from q2m3.tcsir import read_sealed, write_sealed

path, exclusive = Path(sys.argv[1]), sys.argv[2] == "exclusive"
both = threading.Barrier(2, timeout=20)
sync, outcome = os.fsync, {}

def fsync(descriptor):
    sync(descriptor)
    both.wait()  # now each thread holds its own complete temporary file

def write(number):
    try:
        write_sealed(path, "v1", number, {"data": np.full(1000, number)}, exclusive=exclusive)
        outcome[number] = "written"
    except Exception as error:
        outcome[number] = type(error).__name__

os.fsync = fsync
threads = [threading.Thread(target=write, args=(number,)) for number in (1, 2)]
for thread in threads: thread.start()
for thread in threads: thread.join()
number, arrays = read_sealed(path, "v1")
same = bool((arrays["data"] == number).all())
print(json.dumps([sorted(outcome.values()), outcome[number], same, os.listdir(path.parent)]))
"""


@pytest.mark.parametrize("mode", ["default", "exclusive"])
def test_two_threads_write_one_file(path, mode):
    source = str(Path(q2m3.__file__).parents[1])
    done = subprocess.run(
        [sys.executable, "-c", TWO_WRITERS, str(path), mode],
        env=os.environ | {"PYTHONPATH": source},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    results = ["FileExistsError", "written"] if mode == "exclusive" else ["written", "written"]
    assert json.loads(done.stdout) == [results, "written", True, [path.name]]
