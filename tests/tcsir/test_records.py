"""Summaries count each result once, and only results that are complete.

A sample that counts twice, or a run that did not converge, changes a mean without an error. These
tests fix what a summary accepts.
"""

import math
import threading
from dataclasses import FrozenInstanceError, fields
from itertools import permutations
from types import MappingProxyType

import numpy as np
import pytest

from q2m3.tcsir.errors import TcsirError
from q2m3.tcsir.records import Batches, Result, Snapshot, collect, merge_snapshots

FIRST = [0.1, 0.7]
SECOND = [1.3, -2.9, 0.4]
THIRD = [5.5]


def result(name="run", status="converged", values=None):
    return Result(name, status, values or {})


# --- Results ----------------------------------------------------------------------------------


def test_result_keeps_a_deep_copy():
    values = {"nested": [[1], 2], "table": {"x": np.array([1.0, 2.0])}, "data": np.array([3.0])}
    missing = {"moments": "not stored"}
    kept = Result("run 1", "max_steps", values, missing)
    values["nested"][0].append(9)
    values["table"]["x"][0] = 9
    values["data"][0] = 9
    values["new"] = missing["new"] = "added later"
    assert (kept.execution_id, kept.status) == ("run 1", "max_steps")
    assert set(kept.values) == {"nested", "table", "data"}
    assert kept["nested"] == [[1], 2]
    assert kept["table"]["x"].tolist() == [1.0, 2.0]
    assert kept["data"].tolist() == [3.0]
    assert kept.missing == {"moments": "not stored"}


def test_result_is_read_only():
    source = np.array([1.0, 2.0])
    kept = Result("run", "converged", {"data": source}, {"moments": "not stored"})
    with pytest.raises(ValueError, match="read-only"):
        kept["data"][0] = 9
    for mapping in (kept.values, kept.missing):
        with pytest.raises(TypeError):
            mapping["new"] = "x"
    source[0] = 9  # the source stays writeable


@pytest.mark.parametrize(
    "make", [lambda: MappingProxyType({}), threading.Lock, lambda: (n for n in "ab")]
)
def test_result_rejects_a_value_without_a_deep_copy(make):
    with pytest.raises(TypeError):
        Result("run", "converged", {"data": [make()]})


def test_result_names_the_missing_quantity():
    kept = Result("run 1", "converged", {"energy": 1.0, "charge": None}, {"moments": "v1 file"})
    for name, reason in (("moments", "v1 file"), ("charge", "charge"), ("other", "other")):
        with pytest.raises(TcsirError) as caught:
            kept[name]
        assert caught.value.reason == "missing_field"
        assert name in str(caught.value) and reason in str(caught.value)


@pytest.mark.parametrize("value", [0, 0.0, "", False, [], np.zeros(0), np.zeros(2)])
def test_result_returns_values_that_are_false(value):
    found = result(values={"data": value})["data"]
    assert type(found) is type(value)
    assert np.array_equal(found, value)


@pytest.mark.parametrize("status", ["max_steps", "failed", None, "Converged"])
@pytest.mark.parametrize("position", [0, 1, 2])
def test_collect_rejects_every_other_status(status, position):
    results = [result("good a"), result("good b")]
    results.insert(position, result("bad one", status))
    with pytest.raises(TcsirError, match="bad one") as caught:
        collect(results)
    assert caught.value.reason == "not_converged"
    assert "good" not in str(caught.value)


def test_collect_keeps_the_results_and_their_order():
    results = [result("c"), result("a"), result("b")]
    kept = collect(iter(results))
    assert type(kept) is tuple and len(kept) == 3
    assert all(a is b for a, b in zip(kept, results, strict=True))
    assert collect([]) == ()


# --- Batches ----------------------------------------------------------------------------------


def three_batches():
    batches = Batches()
    for name, samples in (("a", FIRST), ("b", SECOND), ("c", THIRD)):
        batches.add(name, np.array(samples))
    return batches


def test_new_batch_changes_count_and_mean():
    batches, seen = Batches(), []
    for name, samples in (("a", FIRST), ("b", SECOND), ("c", THIRD)):
        batches.add(name, np.array(samples))
        seen += samples
        assert batches.count == len(seen)
        assert abs(batches.mean - math.fsum(seen) / len(seen)) <= 1e-12


def test_repeated_batch_changes_nothing():
    batches = three_batches()
    expected = math.fsum(FIRST + SECOND + THIRD) / 6
    for name, samples in (("a", FIRST), ("c", THIRD), ("b", SECOND), ("b", SECOND)):
        batches.add(name, np.array(samples))
        assert batches.count == 6
        assert abs(batches.mean - expected) <= 1e-12


ZEROS = np.zeros(4)
CONTENTS = {
    "last bit": (np.array(SECOND), np.array([1.3, np.nextafter(-2.9, 0), 0.4])),
    "order": (np.array(SECOND), np.array(SECOND[::-1])),
    "fewer samples": (np.array(SECOND), np.array(SECOND[:2])),
    "shape": (ZEROS, ZEROS.reshape(2, 2)),
    "dtype": (ZEROS, np.zeros(4, np.int64)),
}


@pytest.mark.parametrize("case", CONTENTS)
def test_batch_with_other_content_is_rejected(case):
    first, other = CONTENTS[case]
    batches = Batches()
    batches.add("batch 1", first)
    batches.add("batch 2", first)
    before = batches.mean
    with pytest.raises(TcsirError, match="batch 1") as caught:
        batches.add("batch 1", other)
    assert caught.value.reason == "batch_conflict"
    assert batches.count == 2 * len(first)
    assert batches.mean == before
    batches.add("batch 1", first)  # the first content is still the registered one


def test_repeated_batch_can_hold_nan():
    batches = Batches()
    for _ in range(2):
        batches.add("a", np.array([1.0, np.nan]))
    assert batches.count == 2
    assert np.isnan(batches.mean)


def test_batch_is_a_copy():
    batches, samples = Batches(), np.array(FIRST)
    batches.add("a", samples)
    samples[:] = 100
    assert abs(batches.mean - math.fsum(FIRST) / 2) <= 1e-12


def test_batches_of_rows():
    batches = Batches()
    batches.add("a", np.array([[1 + 1j, 2.0, 3.0]]))
    batches.add("b", np.array([[4 + 5j, 5.0, -3.0], [1.0, 2.0, 3j]]))
    assert batches.count == 3
    assert batches.mean.shape == (3,)
    assert np.abs(batches.mean - [2 + 2j, 3.0, 1j]).max() <= 1e-12


@pytest.mark.parametrize("number", [np.float32, np.float16, np.int8, bool])
def test_mean_uses_double_precision(number):
    samples = np.array([0.1, 0.7, 1.3], number)
    batches = Batches()
    batches.add("a", samples)
    assert batches.mean.dtype == np.float64
    assert abs(batches.mean - math.fsum(samples.tolist()) / 3) <= 1e-12


@pytest.mark.parametrize("order", [1, -1], ids=["as listed", "reversed"])
@pytest.mark.parametrize(
    "samples, mean",
    [
        ([np.array([1.0]), np.array([1j])], 0.5 + 0.5j),
        ([np.array([1], np.int8), np.array([0.5], np.float32)], 0.75),
        ([np.array([3], np.int8), np.array([1j], np.complex64)], 1.5 + 0.5j),
    ],
    ids=["real, complex", "integer, single", "integer, single complex"],
)
def test_mean_of_batches_with_different_types(samples, mean, order):
    batches = Batches()
    for number, values in enumerate(samples[::order]):
        batches.add(number, values)
    assert (batches.mean, batches.mean.dtype) == (mean, np.asarray(mean).dtype)


@pytest.mark.parametrize(
    "values",
    [
        np.array([1.0, None]),
        np.array(["1.0"]),
        np.ma.masked_array([1.0, 2.0], [True, False]),
        np.float64(1.0),
    ],
    ids=["object", "text", "masked", "scalar"],
)
def test_batches_reject_other_values(values):
    batches = Batches()
    batches.add("a", np.array(FIRST))
    with pytest.raises(TypeError):
        batches.add("b", values)
    assert batches.count == 2


def test_no_samples_have_no_mean():
    batches = Batches()
    assert batches.count == 0
    with pytest.raises(ValueError, match="no samples"):
        _ = batches.mean
    batches.add("empty", np.zeros(0))
    assert batches.count == 0
    with pytest.raises(ValueError, match="no samples"):
        _ = batches.mean


# --- Snapshots --------------------------------------------------------------------------------


def test_snapshots_are_ordered_by_time():
    # The order of the keys is the reverse of the time, and "10" sorts before "9" as a text.
    expected = [Snapshot("c", -1, object()), Snapshot("b", 9.0, object()), Snapshot("a", 10, None)]
    for arrival in permutations(expected):
        merged = merge_snapshots(iter(arrival))
        assert type(merged) is tuple
        assert [id(part) for part in merged] == [id(part) for part in expected]


@pytest.mark.parametrize("repeated_time", [2.0, 3.5], ids=["also the time", "only the key"])
def test_snapshots_reject_a_repeated_key(repeated_time):
    parts = [Snapshot("k 7", 1.0, 1), Snapshot("k 8", 2.0, 2), Snapshot("k 7", repeated_time, 1)]
    for arrival in permutations(parts):
        with pytest.raises(TcsirError, match="k 7") as caught:
            merge_snapshots(arrival)
        assert caught.value.reason == "duplicate_key"


def test_snapshots_reject_a_repeated_time():
    parts = [Snapshot("a", 1, 1), Snapshot("b", 1.0, 2), Snapshot("c", 0.5, 3)]
    for arrival in permutations(parts):
        with pytest.raises(TcsirError, match="1") as caught:
            merge_snapshots(arrival)
        assert caught.value.reason == "duplicate_time"


@pytest.mark.parametrize("time", [math.nan, math.inf, -math.inf])
def test_snapshots_reject_a_non_finite_time(time):
    with pytest.raises(TcsirError, match="late") as caught:
        merge_snapshots([Snapshot("a", 1.0, 1), Snapshot("late", time, 2), Snapshot("b", 0.0, 3)])
    assert caught.value.reason == "non_finite"


@pytest.mark.parametrize("record", [result(), Snapshot("a", 1.0, 2)], ids=["Result", "Snapshot"])
def test_records_are_immutable(record):
    for field in fields(record):
        with pytest.raises(FrozenInstanceError):
            setattr(record, field.name, None)
