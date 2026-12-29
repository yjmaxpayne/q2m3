# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT
"""Files that are read back exactly or rejected.

Line 1 is the SHA-256 digest of all that follows. Line 2 is the version. The rest is an npz archive
without pickled objects. Its first member is a JSON text with the declaration and the array names.
The digest finds accidental damage. It does not authenticate the author.
"""

import hashlib
import io
import json
import os
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib import format as npy

from .errors import TcsirError


def _is_exact(array: Any) -> bool:
    """Return whether an npy file keeps the type, the dtype and the bytes of ``array``."""
    if type(array) is not np.ndarray or array.dtype.hasobject:
        return False
    return npy.descr_to_dtype(npy.dtype_to_descr(array.dtype)) == array.dtype


def _pack(meta: Any, arrays: Mapping[str, np.ndarray]) -> bytes:
    for name, array in arrays.items():
        if not _is_exact(array):
            raise TypeError(
                f"Array {name!r} has no exact npy form. Give a plain NumPy array without objects."
            )
    text = json.dumps({"meta": meta, "arrays": list(arrays)}).encode()
    buffer = io.BytesIO()
    # Positional members, because savez() cannot store every name.
    np.savez(buffer, np.frombuffer(text, np.uint8), *arrays.values())
    return buffer.getvalue()


def _unpack(content: bytes) -> tuple[Any, dict[str, np.ndarray]]:
    with np.load(io.BytesIO(content), allow_pickle=False) as archive:
        head = json.loads(archive["arr_0"].tobytes())
        arrays = {name: archive[f"arr_{i}"] for i, name in enumerate(head["arrays"], 1)}
    return head["meta"], arrays


def write_sealed(
    path: Path,
    version: str,
    meta: Any,
    arrays: Mapping[str, np.ndarray],
    *,
    exclusive: bool = False,
) -> None:
    """Write a sealed file in one step. Other processes see the old file or the complete new one.

    Args:
        path: File to write. Its directory must exist and must support hard links for ``exclusive``.
        version: Version of the content, one line of text.
        meta: Declaration that ``json.dumps`` accepts. JSON changes tuples to lists and keys to
            strings.
        arrays: Arrays by name.
        exclusive: Keep an existing file and raise an error.

    Raises:
        FileExistsError: ``exclusive`` is set and the file exists.
        OSError: The file cannot be written. An existing file does not change.
        TypeError: An array contains objects, is a subclass or has a dtype that npy cannot store.
            ``meta`` contains a value that is not JSON.
    """
    body = version.encode() + b"\n" + _pack(meta, arrays)
    # Two threads, or two containers, can have the same process number.
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as file:
            file.write(hashlib.sha256(body).hexdigest().encode() + b"\n" + body)
            file.flush()
            os.fsync(file.fileno())
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_sealed(path: Path, version: str) -> tuple[Any, dict[str, np.ndarray]]:
    """Read a sealed file. The checks run in this order: digest, version, content.

    Args:
        path: File that ``write_sealed`` wrote.
        version: Version that the caller can read.

    Returns:
        The declaration and the arrays by name.

    Raises:
        TcsirError: ``corrupt`` when the digest does not match or the content cannot be read.
            ``unknown_version`` when the file has another version.
        OSError: The file cannot be opened.
    """
    digest, _, body = path.read_bytes().partition(b"\n")
    if hashlib.sha256(body).hexdigest().encode() != digest:
        raise TcsirError("corrupt", f"{path} does not match its digest.")
    found, _, content = body.partition(b"\n")
    if found != version.encode():
        raise TcsirError("unknown_version", f"{path} has version {found!r}, not {version!r}.")
    try:
        return _unpack(content)
    except Exception as error:
        raise TcsirError(
            "corrupt", f"{path} has a valid digest but no readable content."
        ) from error
