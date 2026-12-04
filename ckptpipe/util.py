"""Small, dependency-free persistence helpers.

All state transitions in the pipeline go through atomic replace: readers
either see the old complete file or the new complete file, never a torn one.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from typing import Any, Callable


DIGEST_EXCLUDED_KEYS = ("created_at", "snapshot_digest", "artifact_sha256")


def canonical_json(obj: Any) -> str:
    """Stable JSON encoding used for every digest and every file."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=True
    )


def digest(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def _atomic_write_text(path: str, text: str, fsync: bool = True) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".tmp-", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            if fsync:
                os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def atomic_write_text(path: str, text: str, fsync: bool = True) -> None:
    _atomic_write_text(path, text, fsync=fsync)


def atomic_write_json(path: str, obj: Any, fsync: bool = True) -> None:
    _atomic_write_text(path, canonical_json(obj), fsync=fsync)


def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_json_optional(path: str, default: Any = None) -> Any:
    try:
        return read_json(path)
    except FileNotFoundError:
        return default


def atomic_write_bytes(path: str, data: bytes) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".tmp-", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def append_jsonl(path: str, obj: Any) -> None:
    """Append one complete JSON line.

    The write is done under an O_APPEND file descriptor; individual records are
    small enough that the append is one syscall on POSIX.  This is what lets a
    training worker and a validation worker emit events concurrently.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    line = canonical_json(obj) + "\n"
    data = line.encode("utf-8")
    fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


def read_jsonl(path: str) -> list[dict]:
    events: list[dict] = []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    # A process killed in the middle of an append can leave at
                    # most the last line damaged.  Prior events remain valid.
                    continue
    except FileNotFoundError:
        pass
    return events


def file_size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def tree_size(root: str) -> int:
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            total += file_size(os.path.join(dirpath, name))
    return total


def utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


EventEmitter = Callable[..., None]
