"""Snapshot format, atomic writes and integrity checks.

A snapshot is a single JSON object.  Its digest covers *everything that
influences reproducibility*: parameters, optimizer state, the training RNG
state, the data-split digest and the run config digest.  Wall-clock fields are
excluded from the digest but remain in the file for auditing.

Checking a snapshot is done in three independent ways:

1. the raw bytes must hash to the sha256 recorded when the snapshot was saved;
2. the payload's recomputed digest must equal the recorded ``snapshot_digest``;
3. the embedded split/config digests must equal the run manifest's.

Any mismatch means the snapshot is not usable.  The pipeline never substitutes
another (e.g. newer) checkpoint for a missing one.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Any

from .util import atomic_write_text, canonical_json, digest, read_json, utc_iso

SNAPSHOT_SCHEMA = 1
_DIGEST_EXCLUDED = ("created_at", "snapshot_digest", "artifact_sha256")
_NAME_RE = re.compile(r"^step_(\d+)-([0-9a-f]{8})\.ckpt\.json$")
# NOTE: file names carry the snapshot digest prefix.  A file whose name prefix
# disagrees with its content digest is treated as invalid, not renamed.


class SnapshotUnavailable(Exception):
    """The exact snapshot is gone (cleaned up / never written)."""


class SnapshotInvalid(Exception):
    """The snapshot exists but fails integrity checks."""


def snapshot_digest(payload: dict[str, Any]) -> str:
    return digest({k: v for k, v in payload.items() if k not in _DIGEST_EXCLUDED})


def make_snapshot(
    *,
    config,
    step: int,
    params: dict[str, Any],
    optimizer: dict[str, Any],
    train_rng_state: int,
    split_digest: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "kind": "checkpoint",
        "schema": SNAPSHOT_SCHEMA,
        "run_id": config.run_id,
        "step": int(step),
        "config_digest": config.config_digest(),
        "split_digest": split_digest,
        "params": params,
        "optimizer": optimizer,
        "train_rng_state": int(train_rng_state),
        "extra": extra or {},
        "created_at": utc_iso(),
    }
    payload["snapshot_digest"] = snapshot_digest(payload)
    return payload


def write_snapshot(directory: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Atomically write ``payload`` and return its persisted record."""
    if "snapshot_digest" not in payload:
        payload = dict(payload, snapshot_digest=snapshot_digest(payload))
    step = int(payload["step"])
    sd = payload["snapshot_digest"]
    name = f"step_{step:06d}-{sd[:8]}.ckpt.json"
    path = os.path.join(directory, name)
    text = canonical_json(payload)
    atomic_write_text(path, text)
    size = os.path.getsize(path)
    return {
        "step": step,
        "name": name,
        "path": path,
        "size": size,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "snapshot_digest": sd,
        "split_digest": payload["split_digest"],
        "config_digest": payload["config_digest"],
    }


def rewrite_for_test_only(payload: dict[str, Any], path: str) -> None:
    """Test fixture helper: persist payload *without* refreshing its digest."""
    atomic_write_text(path, canonical_json(payload))


def list_snapshots(directory: str) -> list[dict[str, Any]]:
    """Sorted by step.  Records lack sha256 (recomputed lazily)."""
    records: list[dict[str, Any]] = []
    try:
        filenames = os.listdir(directory)
    except FileNotFoundError:
        return records
    for name in filenames:
        match = _NAME_RE.match(name)
        if not match:
            continue
        path = os.path.join(directory, name)
        records.append(
            {
                "step": int(match.group(1)),
                "digest_prefix": match.group(2),
                "name": name,
                "path": path,
                "size": os.path.getsize(path),
            }
        )
    records.sort(key=lambda r: (r["step"], r["name"]))
    return records


def load_and_verify(
    path: str,
    *,
    expected_sha256: str | None = None,
    expected_snapshot_digest: str | None = None,
    expected_step: int | None = None,
    expected_split_digest: str | None = None,
    expected_config_digest: str | None = None,
) -> dict[str, Any]:
    """Load a snapshot and prove it is the exact one the caller selected.

    Checks, in order:
      * file exists                -> else SnapshotUnavailable
      * raw bytes hash to expected -> else SnapshotInvalid (bytes changed)
      * embedded digest matches payload -> else SnapshotInvalid (tampered)
      * step / split / config digests match -> else SnapshotInvalid
    There is deliberately no "closest match" path: an unusable selection
    raises, it never degrades to a different step.
    """
    if not os.path.exists(path):
        raise SnapshotUnavailable(f"snapshot missing: {path}")
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
        payload = read_json(path)
    except (OSError, ValueError) as exc:
        raise SnapshotInvalid(f"snapshot unreadable: {path}: {exc}") from exc

    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise SnapshotInvalid(
            f"file bytes changed: expected sha256 {expected_sha256}, found {actual_sha}"
        )
    actual_sd = snapshot_digest(payload)
    if payload.get("snapshot_digest") != actual_sd:
        raise SnapshotInvalid("embedded snapshot_digest does not match payload")
    if expected_snapshot_digest is not None and actual_sd != expected_snapshot_digest:
        raise SnapshotInvalid(
            f"snapshot digest mismatch: expected {expected_snapshot_digest}, "
            f"found {actual_sd}"
        )
    if expected_step is not None and int(payload.get("step", -1)) != expected_step:
        raise SnapshotInvalid(
            f"snapshot is for step {payload.get('step')}, selection was for {expected_step}"
        )
    if (
        expected_split_digest is not None
        and payload.get("split_digest") != expected_split_digest
    ):
        raise SnapshotInvalid(
            "snapshot was trained on a different data split "
            f"({payload.get('split_digest')} != {expected_split_digest})"
        )
    if (
        expected_config_digest is not None
        and payload.get("config_digest") != expected_config_digest
    ):
        raise SnapshotInvalid("snapshot config digest mismatch")
    return payload
