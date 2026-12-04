"""Gradient-descent trainer writing budgeted checkpoints and validation jobs.

Layout of a step:

1. sample a mini-batch (train RNG is part of the checkpoint state)
2. one optimization step
3. maybe save a checkpoint (atomic) and enqueue the selected ones for
   validation, all in one critical section: the checkpoint record and its job
   are produced from a single digest, so a worker can never pair a selection
   with the wrong bytes
4. enforce the disk budget by deleting old checkpoints

The trainer does not wait for the validator: once a snapshot and its job exist,
training continues.  This is what lets training outrun validation and forces
the pipeline to handle evicted-but-still-selected snapshots explicitly.
"""

from __future__ import annotations

import os
import time
from typing import Any

from . import checkpoint
from .config import Dataset, RunConfig, RunDir
from .queue import enqueue, make_job
from .rng import RNG, derive_seed
from .util import append_jsonl, atomic_write_json, read_json_optional, utc_iso

INIT_TAG = 0x1111
BATCH_TAG = 0xBA7C


def init_params(dim: int, seed: int) -> dict[str, Any]:
    rng = RNG(derive_seed(seed, INIT_TAG))
    return {
        "w": [rng.uniform(-0.05, 0.05) for _ in range(dim)],
        "b": 0.0,
        "momentum": [0.0] * dim,
        "momentum_b": 0.0,
    }


def forward(params: dict[str, Any], row: list[float]) -> float:
    w = params["w"]
    acc = params["b"]
    for wj, xj in zip(w, row):
        acc += wj * xj
    return acc


def batch_mse(params: dict[str, Any], rows: list[list[float]]) -> tuple[float, float]:
    """Mean squared error and the gradient scaling factor."""
    total = 0.0
    for row in rows:
        err = forward(params, row) - row[-1]
        total += err * err
    return total / len(rows), 2.0 / len(rows)


def subset_mse(params: dict[str, Any], rows: list[list[float]], indices: list[int]) -> float:
    """Evaluation on an explicit subset, in a fixed order (fully deterministic)."""
    total = 0.0
    for index in indices:
        row = rows[index]
        err = forward(params, row) - row[-1]
        total += err * err
    return total / len(indices)


def run_step(params: dict[str, Any], batch: list[list[float]], lr: float, momentum: float = 0.9) -> float:
    mse, scale = batch_mse(params, batch)
    gw = [0.0] * len(params["w"])
    gb = 0.0
    w = params["w"]
    for row in batch:
        err = forward(params, row) - row[-1]
        coef = scale * err
        gb += coef
        for j in range(len(w)):
            gw[j] += coef * row[j]
    mw = params["momentum"]
    for j in range(len(w)):
        mw[j] = momentum * mw[j] + gw[j]
        w[j] -= lr * mw[j]
    params["momentum_b"] = momentum * params["momentum_b"] + gb
    params["b"] -= lr * params["momentum_b"]
    return mse


def sample_batch(rng: RNG, train_rows: list[list[float]], batch_size: int) -> list[list[float]]:
    n = len(train_rows)
    return [train_rows[rng.randbelow(n)] for _ in range(batch_size)]


def _emit(run_dir: RunDir):
    return lambda **kw: append_jsonl(run_dir.ledger, {"source": "trainer", **kw})


def enqueue_selection(run_dir: RunDir, config: RunConfig, record: dict[str, Any]) -> bool:
    split_digest = run_dir.split_digest()
    job = make_job(
        record,
        config_digest=config.config_digest(),
        split_digest=split_digest,
        run_id=config.run_id,
    )
    created = enqueue(run_dir, job, emit=_emit(run_dir))
    if not created:
        append_jsonl(
            run_dir.ledger,
            {
                "source": "trainer",
                "event": "queue_duplicate",
                "step": record["step"],
                "snapshot_digest": record["snapshot_digest"],
            },
        )
    return created


def enforce_budget(
    run_dir: RunDir,
    config: RunConfig,
    *,
    protected_steps: set[int],
) -> list[dict[str, Any]]:
    """Delete oldest unprotected checkpoints until the checkpoint dir fits.

    Protection is computed by :func:`_protected_steps`: the save just made, the
    current ``best`` and the checkpoint training would resume from.  A selected
    step whose checkpoint gets evicted is never silently re-created; the
    validator records ``unavailable`` for it.  Pinned copies in ``pinned/`` are
    outside this directory and are never touched.
    """
    records = checkpoint.list_snapshots(run_dir.checkpoints)
    total = sum(r["size"] for r in records)
    budget = config.disk_budget_bytes
    deleted: list[dict[str, Any]] = []
    if total <= budget:
        return deleted
    for record in records:  # oldest first
        if total <= budget:
            break
        if record["step"] in protected_steps:
            continue
        try:
            os.remove(record["path"])
        except FileNotFoundError:
            continue
        evicted = {
            "step": record["step"],
            "name": record["name"],
            "size": record["size"],
            "at": utc_iso(),
        }
        deleted.append(evicted)
        total -= record["size"]
        append_jsonl(run_dir.ledger, {"source": "trainer", "event": "checkpoint_evicted", **evicted})
    if total > budget:
        append_jsonl(
            run_dir.ledger,
            {
                "source": "trainer",
                "event": "budget_exceeded",
                "bytes": total,
                "budget": budget,
                "at": utc_iso(),
            },
        )
    return deleted


def _protected_steps(run_dir: RunDir, current_step: int) -> set[int]:
    """Only what is needed to keep training resumable and the best usable.

    Queued-but-not-yet-validated steps are *not* protected: under disk pressure
    they can be evicted while still queued, and the validator must then record
    them as unavailable.  Protecting them would hide exactly the failure mode
    this pipeline is built to make explicit.
    """
    protected = {current_step}
    best = read_json_optional(run_dir.best)
    if best and not best.get("unavailable"):
        protected.add(int(best["step"]))
    state = read_json_optional(run_dir.trainer_state)
    if state and state.get("checkpoint"):
        protected.add(int(state["checkpoint"]["step"]))
    return protected


def train(
    run_dir: RunDir,
    config: RunConfig,
    *,
    stop_after_steps: int | None = None,
    sleep_seconds: float = 0.0,
    allow_fresh_after_eviction: bool = False,
) -> dict[str, Any]:
    """Run or resume training.

    Resumption uses ``trainer_state.json`` (written atomically after each save)
    and loads the *exact* snapshot it points at, verifying file sha256, payload
    digest and split digest.  If that snapshot has been evicted, training
    refuses to continue from a neighbouring checkpoint; callers must opt in to
    starting a fresh lineage explicitly.
    """
    # Cooperative stop: the driver creates queue/STOP to end a run at a save
    # boundary.  The most recent complete checkpoint remains resumable, so a
    # stopped run is indistinguishable from a killed one.
    manifest = run_dir.verify_manifest()
    split = manifest["split"]
    dataset = build_dataset_cached(config, run_dir)
    rows = dataset.rows(split["train"])

    state = read_json_optional(run_dir.trainer_state)
    params: dict[str, Any] = init_params(config.dim, config.seed)
    rng = RNG(derive_seed(config.seed, BATCH_TAG))
    start_step = 0
    lineage = "fresh"
    resume_note: dict[str, Any] | None = None

    if state is not None:
        rec = state["checkpoint"]
        path = rec["path"]
        if not os.path.exists(path):
            resume_note = {
                "event": "resume_unavailable",
                "next_step": state["next_step"],
                "detail": "trainer state points at a checkpoint that is no longer on disk",
            }
            append_jsonl(run_dir.ledger, {"source": "trainer", **resume_note})
            if not allow_fresh_after_eviction:
                raise checkpoint.SnapshotUnavailable(
                    "cannot resume: checkpoint for next_step "
                    f"{state['next_step']} was evicted; refusing to substitute a newer snapshot"
                )
            lineage = "fresh_after_eviction"
        else:
            payload = checkpoint.load_and_verify(
                path,
                expected_sha256=rec.get("sha256"),
                expected_snapshot_digest=rec.get("snapshot_digest"),
                expected_step=int(rec["step"]),
                expected_split_digest=split["digest"],
                expected_config_digest=manifest["config_digest"],
            )
            start_step = int(payload["step"])
            params = {
                "w": payload["params"]["w"],
                "b": payload["params"]["b"],
                "momentum": payload["params"]["momentum"],
                "momentum_b": payload["params"]["momentum_b"],
            }
            rng.set_state(payload["train_rng_state"])
            lineage = "resumed"
            append_jsonl(
                run_dir.ledger,
                {
                    "source": "trainer",
                    "event": "trained_resumed",
                    "resume_from_step": start_step,
                    "train_rng_state": rng.get_state(),
                },
            )

    steps_done = 0
    last_saved: dict[str, Any] | None = None
    loss: float | None = None
    started = time.time()

    for step_index in range(start_step, config.steps):
        batch = sample_batch(rng, rows, config.batch_size)
        loss = run_step(params, batch, config.lr)

        user_step = step_index + 1
        is_last = step_index == config.steps - 1
        should_save = user_step % config.save_every == 0 or (config.save_final and is_last)
        # A selected step is always materialised, even if it falls between save
        # intervals: the manifest promises a validation job for every selected
        # step, so the pipeline must be able to produce it.
        selected = config.is_selected(user_step)
        if should_save or selected:
            payload = checkpoint.make_snapshot(
                config=config,
                step=user_step,
                params={
                    "w": params["w"],
                    "b": params["b"],
                    "momentum": params["momentum"],
                    "momentum_b": params["momentum_b"],
                },
                optimizer={
                    "kind": "sgd_momentum",
                    "lr": config.lr,
                    "momentum": 0.9,
                },
                train_rng_state=rng.get_state(),
                split_digest=split["digest"],
                extra={"train_mse": loss},
            )
            record = checkpoint.write_snapshot(run_dir.checkpoints, payload)
            last_saved = record
            append_jsonl(
                run_dir.ledger,
                {
                    "source": "trainer",
                    "event": "checkpoint_saved",
                    "step": record["step"],
                    "name": record["name"],
                    "size": record["size"],
                    "snapshot_digest": record["snapshot_digest"],
                    "sha256": record["sha256"],
                },
            )
            atomic_write_json(
                run_dir.trainer_state,
                {"next_step": user_step, "checkpoint": record, "updated_at": utc_iso()},
            )
            if selected:
                enqueue_selection(run_dir, config, record)
            enforce_budget(
                run_dir,
                config,
                protected_steps=_protected_steps(run_dir, user_step),
            )
        steps_done += 1
        if os.path.exists(run_dir.stop_flag):
            append_jsonl(run_dir.ledger, {"source": "trainer", "event": "stopped_at_step", "step": user_step})
            break
        if sleep_seconds:
            time.sleep(sleep_seconds)
        if stop_after_steps is not None and steps_done >= stop_after_steps:
            break

    final_step = start_step + steps_done
    return {
        "steps_done": steps_done,
        "final_step": final_step,
        "elapsed_seconds": round(time.time() - started, 4),
        "lineage": lineage,
        "last_saved": last_saved,
        "resume_note": resume_note,
        "final_train_loss": loss,
        "config_digest": manifest["config_digest"],
        "split_digest": split["digest"],
    }


_DATASET_CACHE: dict[str, Dataset] = {}


def build_dataset_cached(config: RunConfig, run_dir: RunDir) -> Dataset:
    cached = _DATASET_CACHE.get(run_dir.path)
    if cached is None:
        from .config import build_dataset

        cached = build_dataset(config, run_dir.load_manifest()["split"])
        _DATASET_CACHE[run_dir.path] = cached
    return cached
