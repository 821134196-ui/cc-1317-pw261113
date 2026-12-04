"""Queue-based asynchronous validation with at-most-once semantics per lease.

Jobs are files.  ``queue/pending/<job>.json`` becomes ``queue/inflight/...`` via
``os.rename``; whoever wins the rename owns that attempt.  A validator that
dies while holding a lease leaves the file in ``inflight``.  On startup the
next validator recovers such stale leases, increments the attempt counter and
re-queues them.  This is why "block the validator, then restart" still yields a
result for every selected step.

A job pins the *selection*: step, snapshot digest, exact file sha256, config
digest and split digest.  The validator is allowed to evaluate that one
snapshot, or to record ``unavailable``.  It may not look at a neighbouring/newer
checkpoint.
"""

from __future__ import annotations

import os
import re
from typing import Any, Callable

from .util import atomic_write_json, read_json, utc_iso

_STEP_RE = re.compile(r"^(?:job|result)_step_(\d+)_")

EMIT = Callable[..., None]


def _noop(**_kwargs) -> None:
    return None


def job_filename(step: int, snapshot_digest: str) -> str:
    return f"job_step_{step:06d}_{snapshot_digest[:10]}.json"


def make_job(record: dict[str, Any], *, config_digest: str, split_digest: str, run_id: str) -> dict[str, Any]:
    job = {
        "kind": "validation_job",
        "run_id": run_id,
        "step": int(record["step"]),
        "name": record["name"],
        "path": record["path"],
        "sha256": record["sha256"],
        "snapshot_digest": record["snapshot_digest"],
        "config_digest": config_digest,
        "split_digest": split_digest,
        "attempt": 0,
        "enqueued_at": utc_iso(),
        "attempts": [],
    }
    return job


def enqueue(run_dir, job: dict[str, Any], emit: EMIT = _noop) -> bool:
    """Idempotent: an already-pending or in-flight job is left untouched."""
    name = job_filename(job["step"], job["snapshot_digest"])
    pending_path = os.path.join(run_dir.pending, name)
    inflight_path = os.path.join(run_dir.inflight, name)
    if os.path.exists(pending_path) or os.path.exists(inflight_path):
        return False
    atomic_write_json(pending_path, job)
    emit(event="queued", step=job["step"], snapshot_digest=job["snapshot_digest"], name=name)
    return True


def enqueue_existing_selected(run_dir, config, emit: EMIT = _noop) -> int:
    """Re-enqueue selected checkpoints still on disk (used after a restart)."""
    from .checkpoint import list_snapshots

    manifest = run_dir.load_manifest()
    count = 0
    for record in list_snapshots(run_dir.checkpoints):
        if not config.is_selected(record["step"]):
            continue
        # Snapshot digest is parsed from the file name and verified later.
        digest_prefix = record["digest_prefix"]
        path = record["path"]
        try:
            payload = read_json(path)
        except ValueError:
            continue
        record.update(
            sha256=_sha256_file(path),
            snapshot_digest=payload.get("snapshot_digest", ""),
            split_digest=payload.get("split_digest", ""),
            config_digest=payload.get("config_digest", ""),
        )
        if not record["sha256"] or record["snapshot_digest"][:8] != digest_prefix:
            continue
        job = make_job(
            record,
            config_digest=manifest["config_digest"],
            split_digest=manifest["split"]["digest"],
            run_id=manifest["run_id"],
        )
        if enqueue(run_dir, job, emit=emit):
            count += 1
    return count


def _sha256_file(path: str) -> str:
    import hashlib

    try:
        with open(path, "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except OSError:
        return ""


def recover_inflight(run_dir, emit: EMIT = _noop) -> list[dict[str, Any]]:
    """Move stale in-flight leases back to pending, preserving attempt history."""
    recovered: list[dict[str, Any]] = []
    try:
        names = sorted(os.listdir(run_dir.inflight))
    except FileNotFoundError:
        names = []
    for name in names:
        if not name.endswith(".json"):
            continue
        src = os.path.join(run_dir.inflight, name)
        dst = os.path.join(run_dir.pending, name)
        try:
            job = read_json(src)
        except (OSError, ValueError):
            # Unreadable lease: keep a forensic copy, but do not guess.
            os.replace(src, os.path.join(run_dir.inflight, name + ".corrupt"))
            emit(event="lease_corrupt", name=name)
            continue
        last = (job.get("attempts") or [{}])[-1]
        job["attempt"] = int(job.get("attempt", 0))
        job.setdefault("attempts", []).append(
            {
                "attempt": job["attempt"],
                "outcome": "abandoned",
                "at": utc_iso(),
                "previous": last,
            }
        )
        os.replace(src, dst)
        emit(
            event="attempt_recovered",
            step=job["step"],
            snapshot_digest=job["snapshot_digest"],
            attempt=job["attempt"],
            note="lease was held by a validator that stopped; re-queued",
        )
        recovered.append(job)
    return recovered


def lease_next(run_dir) -> dict[str, Any] | None:
    """Claim the oldest pending job; returns it with an open attempt."""
    try:
        names = sorted(os.listdir(run_dir.pending))
    except FileNotFoundError:
        return None
    for name in names:
        if not name.endswith(".json"):
            continue
        src = os.path.join(run_dir.pending, name)
        dst = os.path.join(run_dir.inflight, name)
        try:
            os.rename(src, dst)
        except FileNotFoundError:
            continue  # another worker won the race
        job = read_json(dst)
        job["attempt"] = int(job.get("attempt", 0)) + 1
        job["lease_started_at"] = utc_iso()
        job["attempts"].append(
            {"attempt": job["attempt"], "outcome": "started", "at": job["lease_started_at"]}
        )
        atomic_write_json(dst, job)
        return job
    return None


def complete_job(
    run_dir,
    job: dict[str, Any],
    result: dict[str, Any],
    emit: EMIT = _noop,
) -> str:
    """Write the durable result, then release the lease.

    Result file name is keyed by step + snapshot digest, so a recovered attempt
    overwrites the same final record rather than creating a second selection.
    """
    name = job_filename(job["step"], job["snapshot_digest"])
    result_path = os.path.join(
        run_dir.results, f"result_step_{job['step']:06d}_{job['snapshot_digest'][:10]}.json"
    )
    final = dict(
        result,
        kind="validation_result",
        decision="selection",
        step=job["step"],
        snapshot_digest=job["snapshot_digest"],
        sha256=job["sha256"],
        job=name,
        attempt=job["attempt"],
        split_digest=job["split_digest"],
        config_digest=job["config_digest"],
        finished_at=utc_iso(),
    )
    atomic_write_json(result_path, final)
    job["attempts"][-1]["outcome"] = final["status"]
    job["attempts"][-1]["score"] = final.get("score")
    atomic_write_json(os.path.join(run_dir.inflight, name), job)
    os.remove(os.path.join(run_dir.inflight, name))
    emit(event="result", **{k: final[k] for k in final if k not in ("kind",)})
    return result_path


def pending_steps(run_dir) -> set[int]:
    steps: set[int] = set()
    for directory in (run_dir.pending, run_dir.inflight, run_dir.results):
        try:
            names = os.listdir(directory)
        except FileNotFoundError:
            continue
        for name in names:
            match = _STEP_RE.match(name)
            if match:
                steps.add(int(match.group(1)))
    return steps


def pending_count(run_dir) -> int:
    try:
        return len([n for n in os.listdir(run_dir.pending) if n.endswith(".json")])
    except FileNotFoundError:
        return 0


def inflight_count(run_dir) -> int:
    try:
        return len([n for n in os.listdir(run_dir.inflight) if n.endswith(".json")])
    except FileNotFoundError:
        return 0
