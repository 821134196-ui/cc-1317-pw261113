"""Out-of-process validator.

The validator is deliberately *not* able to retrain.  It loads the exact
snapshot the job pins, verifies its sha256 and digests, evaluates the metric on
the manifest's validation split, pins the bytes it scored, and updates the best
pointer.  If the snapshot no longer exists it records ``unavailable``; if the
bytes were altered it records ``invalid``.  In neither case does it pick another
step.

Because a job is a file that is renamed on lease, a single snapshot is scored
at most once per successful attempt; a crashed attempt is recovered by the next
validator with an incremented attempt counter and still produces the one final
result for that step.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import time
from contextlib import contextmanager
from typing import Any, Callable

from . import checkpoint
from .config import RunConfig, RunDir
from .queue import (
    complete_job,
    lease_next,
    pending_count,
    recover_inflight,
)
from .train import build_dataset_cached, subset_mse
from .util import (
    append_jsonl,
    atomic_write_bytes,
    atomic_write_json,
    read_json_optional,
    utc_iso,
)

Info = dict[str, Any]


def _emit(run_dir: RunDir) -> Callable[..., None]:
    return lambda **kw: append_jsonl(run_dir.ledger, {"source": "validator", **kw})


def evaluate_snapshot(run_dir: RunDir, config: RunConfig, job: dict[str, Any]) -> Info:
    """Verify and score one pinned snapshot.  Never substitutes a different file."""
    manifest = run_dir.verify_manifest()
    split = manifest["split"]
    path = job["path"]
    try:
        payload = checkpoint.load_and_verify(
            path,
            expected_sha256=job.get("sha256"),
            expected_snapshot_digest=job.get("snapshot_digest"),
            expected_step=int(job["step"]),
            expected_split_digest=split["digest"],
            expected_config_digest=manifest["config_digest"],
        )
    except checkpoint.SnapshotUnavailable as exc:
        return {
            "status": "unavailable",
            "score": None,
            "reason": "snapshot_evicted",
            "detail": str(exc),
            "expected_path": path,
        }
    except checkpoint.SnapshotInvalid as exc:
        return {
            "status": "invalid",
            "score": None,
            "reason": "integrity_failure",
            "detail": str(exc),
        }

    dataset = build_dataset_cached(config, run_dir)
    score = subset_mse(payload["params"], dataset.all_rows, split["val"])

    pinned_path = os.path.join(run_dir.pinned, job["name"].replace("job_", ""))
    if not os.path.exists(pinned_path):
        with open(path, "rb") as handle:
            atomic_write_bytes(pinned_path, handle.read())
    return {
        "status": "ok",
        "score": score,
        "metric": config.metric,
        "reason": None,
        "detail": None,
        "pinned_path": pinned_path,
        "train_mse_in_snapshot": payload.get("extra", {}).get("train_mse"),
        "train_rng_state": payload.get("train_rng_state"),
        "validated_split_digest": split["digest"],
        "validated_rows": len(split["val"]),
        "validated_at": utc_iso(),
    }


def _select_best(run_dir: RunDir, job: dict[str, Any], result: Info) -> bool:
    """Update best.json if this scored snapshot beats the incumbent.

    Ties keep the incumbent, so best is stable under validation latency.  Only a
    result whose step matches its job can become best.  The pointer is
    serialised with an exclusive file lock so several validators may run
    concurrently without losing an update.
    """
    if result["status"] != "ok":
        return False
    score = float(result["score"])
    lock = _best_lock(run_dir)
    with lock:
        current = read_json_optional(run_dir.best)
        if current and not current.get("unavailable"):
            incumbent = float(current["score"])
            if score >= incumbent:
                return False

        # best.json and pinned bytes are a pair; the pinned file was written
        # before the result, so publish the pointer only once the bytes exist.
        if not os.path.exists(result["pinned_path"]):
            raise checkpoint.SnapshotInvalid("pinned snapshot absent when publishing best")
        with open(result["pinned_path"], "rb") as handle:
            pinned_sha = hashlib.sha256(handle.read()).hexdigest()
        if pinned_sha != job["sha256"]:
            raise checkpoint.SnapshotInvalid("pinned bytes do not match selected sha256")

        best = {
            "kind": "best_selection",
            "step": int(job["step"]),
            "score": score,
            "metric": run_dir.config().metric,
            "higher_is_better": False,
            "snapshot_digest": job["snapshot_digest"],
            "sha256": pinned_sha,
            "pinned_path": result["pinned_path"],
            "source_path": job["path"],
            "selection": result.get("selection", "completed"),
            "validated_at": result.get("validated_at", utc_iso()),
            "previous_step": int(current["step"]) if current else None,
            "previous_score": float(current["score"]) if current else None,
        }
        atomic_write_json(run_dir.best, best)
    _emit(run_dir)(event="best_updated", step=best["step"], score=score,
                   previous_step=best["previous_step"])
    return True


@contextmanager
def _best_lock(run_dir: RunDir):
    """Exclusive advisory lock around best.json updates (multi-validator safe)."""
    path = os.path.join(run_dir.path, "best.lock")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    handle = open(path, "a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def process_one(
    run_dir: RunDir,
    config: RunConfig,
    *,
    hold_seconds: float = 0.0,
) -> dict[str, Any] | None:
    """Lease one job, evaluate it, persist the outcome.  Returns the result.

    ``hold_seconds`` keeps the lease open for a moment before evaluating, so
    crash tests can kill the validator while a specific selection is in flight.
    """
    job = lease_next(run_dir)
    if job is None:
        return None
    _emit(run_dir)(
        event="lease",
        step=job["step"],
        snapshot_digest=job["snapshot_digest"],
        attempt=job["attempt"],
    )
    try:
        if hold_seconds:
            time.sleep(hold_seconds)
        info = evaluate_snapshot(run_dir, config, job)
        if info["status"] == "ok":
            _select_best(run_dir, job, info)
            info["selection"] = "completed"
        else:
            info["selection"] = info["status"]
            _emit(run_dir)(
                event="selection_not_scored",
                step=job["step"],
                snapshot_digest=job["snapshot_digest"],
                status=info["status"],
                reason=info["reason"],
            )
        complete_job(run_dir, job, info, emit=_emit(run_dir))
        return dict(info, step=job["step"], snapshot_digest=job["snapshot_digest"])
    except BaseException:
        # Leave the lease in inflight on an unexpected failure; the next
        # validator recovers it and retries instead of losing the selection.
        raise


def recover_stale(run_dir: RunDir) -> int:
    emit = _emit(run_dir)
    recovered = recover_inflight(run_dir, emit=emit)
    return len(recovered)


def run(
    run_dir: RunDir,
    *,
    blocked: Callable[[], bool] | None = None,
    idle_timeout: float | None = None,
    poll_seconds: float = 0.1,
    max_jobs: int | None = None,
    job_sleep: float = 0.0,
    hold_seconds: float = 0.0,
    idle_grace: float | None = None,
) -> dict[str, Any]:
    """Validator loop.

    ``blocked`` is polled before leasing: while true, no job is touched and any
    pending selection simply waits.  This models a validation worker that is
    stalled (e.g. GPU contention); the queue is designed so the stall adds
    latency but not lost selections.

    ``job_sleep`` models the cost of one validation job that exceeds the
    trainer's save interval; the trainer fills the queue while the validator
    works through it slowly.

    ``idle_grace`` makes ``idle_timeout`` mean "no *new work appeared* for N
    seconds" rather than "no job was completed": while the queue is non-empty
    the validator keeps working (each job can take longer than the timeout).
    """
    config = run_dir.config()
    emit = _emit(run_dir)
    recovered = recover_stale(run_dir)
    emit(event="validator_started", recovered_stale_leases=recovered, at=utc_iso())
    processed = 0
    last_activity = time.time()
    was_blocked = False
    results: list[dict[str, Any]] = []

    while True:
        if blocked is not None and blocked():
            if not was_blocked:
                emit(
                    event="validator_blocked",
                    pending=pending_count(run_dir),
                    recovered_stale_leases=recovered,
                    at=utc_iso(),
                )
                was_blocked = True
            time.sleep(poll_seconds)
            if idle_timeout is not None and time.time() - last_activity > idle_timeout:
                break
            continue
        if was_blocked:
            emit(event="validator_unblocked", pending=pending_count(run_dir), at=utc_iso())
            was_blocked = False
        pending_before = pending_count(run_dir)
        result = process_one(run_dir, config, hold_seconds=hold_seconds)
        if result is None:
            if pending_before == 0 and idle_timeout is not None and time.time() - last_activity > idle_timeout:
                break
            time.sleep(poll_seconds)
            continue
        results.append(result)
        processed += 1
        last_activity = time.time()
        if job_sleep:
            time.sleep(job_sleep)
        if max_jobs is not None and processed >= max_jobs:
            break
    return {
        "processed": processed,
        "recovered_stale_leases": recovered,
        "results": results,
    }
