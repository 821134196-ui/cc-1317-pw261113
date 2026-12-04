"""End-to-end experiment driver.

Runs local training jobs and local validation jobs as real child processes and
records wall-clock observations.  Three families of experiments:

* calibration   - reference runs, completely validated, to establish which
                 step is best and to show scores are deterministic.
* cadence       - "save every N steps" with validation at a fixed cadence,
                 current best/reference must agree.
* blocking      - training finishes while the validator is blocked, the
                 blocked validator is killed, restarted, and the post-restart
                 score / best / step are audited.

Every run directory is self-describing; ``audit`` recomputes the answer from
written state only, and a pinned snapshot is scored a second time from
``pinned/`` to prove the reported best is reproducible.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def run_init(run_dir: str, config: dict[str, Any]) -> dict[str, str]:
    out = subprocess.run(
        [PY, "-m", "ckptpipe", "init", run_dir, "--config-json", json.dumps(config)],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    return json.loads(out.stdout)


def spawn(argv: list[str]) -> subprocess.Popen:
    return subprocess.Popen(argv, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def drain(proc: subprocess.Popen, timeout: float = 180.0) -> str:
    """Read remaining output without deadlocking on a killed child.

    The default timeout is generous: a slow validator must never be mistaken
    for a crash, and a long training run must never be killed by the driver.
    """
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        raise RuntimeError("child exceeded driver timeout and was killed")
    return (out or "") + (err or "")


def iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def wait_for_first_result(run_dir: str, timeout: float = 60.0) -> bool:
    deadline = time.time() + timeout
    results = os.path.join(run_dir, "results")
    while time.time() < deadline:
        try:
            if any(n.startswith("result_") for n in os.listdir(results)):
                return True
        except FileNotFoundError:
            pass
        time.sleep(0.05)
    return False


def count_checkpoints(run_dir: str) -> int:
    try:
        return len([n for n in os.listdir(os.path.join(run_dir, "checkpoints")) if n.endswith(".ckpt.json")])
    except FileNotFoundError:
        return 0


def train_and_validate(
    run_dir: str,
    config: dict[str, Any],
    *,
    block_after_first_result: bool = False,
    block_before_start: bool = False,
    kill_after_seconds: float | None = None,
    report_sink: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run training to completion while validator runs concurrently.

    Modes:
      * normal                    - validator waits on an empty queue, costs ~0 CPU
      * block_before_start        - validator held from t=0 through all training,
                                    then killed (validates blocking from start)
      * block_after_first_result  - one result let through, then blocked, killed
    """
    shutil.rmtree(run_dir, ignore_errors=True)
    meta = run_init(run_dir, config)
    block_file = os.path.join(run_dir, "VALIDATOR_BLOCKED")

    if block_before_start:
        open(block_file, "w").close()

    val_log = os.path.join(run_dir, "validator-process.log")
    # A blocked validator polls a file; a slow poll keeps its CPU cost near
    # zero.  The idle timeout lets the *unblocked* validator drain the queue and
    # exit once training has stopped producing jobs (it is killed anyway in the
    # blocked modes).
    validator = spawn([
        PY, "-m", "ckptpipe", "validate", run_dir,
        "--block-file", block_file, "--poll", "0.2",
        "--idle-timeout", "3", "--log", val_log,
    ])
    started = time.time()
    trainer = spawn([PY, "-m", "ckptpipe", "train", run_dir])
    train_out = drain(trainer)
    train_wall = time.time() - started
    train_payload = json.loads(train_out.strip().splitlines()[-1]) if train_out.strip() else {}

    kill_at: float | None = None
    if block_after_first_result:
        if not wait_for_first_result(run_dir, timeout=60):
            raise RuntimeError("validator never produced a first result; cannot block mid-run")
        open(block_file, "w").close()
        kill_at = time.time() + 0.25
    elif kill_after_seconds is not None:
        kill_at = started + kill_after_seconds

    if kill_at is not None:
        while time.time() < kill_at:
            time.sleep(0.02)
    if block_before_start:
        # The marker file is not a stop signal for training; make sure the
        # trainer really finished before the validator is killed.
        pass
    if block_before_start or block_after_first_result:
        validator.send_signal(signal.SIGKILL)
        validator.wait()
        val_out = ""
    else:
        val_out = drain(validator)

    observed = {
        "train_wall_s": round(train_wall, 2),
        "trainer_reported_elapsed_s": train_payload.get("elapsed_seconds"),
        "train_steps": train_payload.get("steps_done"),
        "trainer_last_saved_step": (train_payload.get("last_saved") or {}).get("step"),
        "validator_killed": bool(block_before_start or block_after_first_result),
        "validator_output": val_out.strip()[-200:],
        "blocked_file": os.path.exists(block_file),
        "results_at_block_end": count_results(run_dir),
        "pending_at_block_end": count_pending(run_dir),
        "inflight_at_block_end": count_inflight(run_dir),
        "checkpoints_on_disk": count_checkpoints(run_dir),
        "config_digest": meta["config_digest"],
        "split_digest": meta["split_digest"],
        "observed_at": iso(),
    }
    if report_sink is not None:
        report_sink.update(observed)
    return observed


def count_results(run_dir: str) -> int:
    try:
        return len([n for n in os.listdir(os.path.join(run_dir, "results")) if n.startswith("result_")])
    except FileNotFoundError:
        return 0


def count_pending(run_dir: str) -> int:
    try:
        return len([n for n in os.listdir(os.path.join(run_dir, "queue", "pending")) if n.endswith(".json")])
    except FileNotFoundError:
        return 0


def count_inflight(run_dir: str) -> int:
    try:
        return len([n for n in os.listdir(os.path.join(run_dir, "queue", "inflight")) if n.endswith(".json")])
    except FileNotFoundError:
        return 0


def unblock_and_restart(run_dir: str) -> dict[str, Any]:
    """Remove the block marker, start a new validator on the same run dir."""
    block_file = os.path.join(run_dir, "VALIDATOR_BLOCKED")
    blocked_was = os.path.exists(block_file)
    try:
        os.remove(block_file)
    except FileNotFoundError:
        pass
    val_log = os.path.join(run_dir, "validator-restart.log")
    started = time.time()
    proc = spawn([
        PY, "-m", "ckptpipe", "validate", run_dir,
        "--idle-timeout", "3", "--poll", "0.02", "--log", val_log,
    ])
    out = drain(proc)
    payload = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
    return {
        "blocked_before_restart": blocked_was,
        "restart_wall_s": round(time.time() - started, 2),
        "processed_after_restart": payload.get("processed"),
        "recovered_stale_leases": payload.get("recovered_stale_leases"),
        "results_after_restart": count_results(run_dir),
        "pending_after_restart": count_pending(run_dir),
        "inflight_after_restart": count_inflight(run_dir),
    }


def validate_all(run_dir: str) -> dict[str, Any]:
    proc = spawn([PY, "-m", "ckptpipe", "validate", run_dir, "--idle-timeout", "2", "--poll", "0.02"])
    out = drain(proc)
    return json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
