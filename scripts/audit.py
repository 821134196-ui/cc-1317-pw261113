"""Produce a run-level report from files on disk (the audit step).

Everything here re-reads persisted state.  It does not trust process exit
codes, in-memory results or the trainer's final parameters.  The core checks:

1. every selected step has exactly one durable result (no duplicates across
   restarts, no silently missing selection);
2. each result's status is one of ok / unavailable / invalid, and unavailable
   is only used when the pinned path recorded in the job is really gone;
3. ``best.json`` names the minimum scored selection, and the bytes it points at
   reproduce the recorded score when re-loaded through the verifier;
4. the training run's final ``trainer_state.json`` still refers to an intact
   snapshot at the expected step;
5. the "no substitution" property: no result has a score computed from a
   snapshot whose step differs from its job's step.

The report is printed as JSON and, optionally, stored next to the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from typing import Any

from ckptpipe import checkpoint
from ckptpipe.config import RunDir, build_dataset
from ckptpipe.train import subset_mse
from ckptpipe.util import read_json, read_json_optional, read_jsonl


def _load_results(run_dir: RunDir) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        names = sorted(os.listdir(run_dir.results))
    except FileNotFoundError:
        names = []
    for name in names:
        if name.startswith("result_") and name.endswith(".json"):
            out.append(read_json(os.path.join(run_dir.results, name)))
    return out


def _load_ledger(run_dir: RunDir) -> list[dict[str, Any]]:
    return read_jsonl(run_dir.ledger)


def audit(run_dir_path: str, reference_step: int | None = None) -> dict[str, Any]:
    run_dir = RunDir(run_dir_path)
    manifest = run_dir.verify_manifest()
    config = run_dir.config()
    split = manifest["split"]
    dataset = build_dataset(config, split)

    results = _load_results(run_dir)
    ledger = _load_ledger(run_dir)
    problems: list[str] = []

    # --- selections the manifest says must be evaluated -------------------
    expected_selected: list[int] = []
    for step in range(1, config.steps + 1):
        if config.is_selected(step) or (config.save_final and step == config.steps):
            expected_selected.append(step)

    # A selected step that lies between save intervals can still be evicted by
    # a crash *before* the trainer wrote its checkpoint; that is an
    # ``resume``-lineage event recorded as a lost selection, never a silent
    # substitution.  Steps not in this list were expected but were never saved.
    saved_steps = {
        int(e["step"])
        for e in ledger
        if e.get("event") == "checkpoint_saved" and e.get("source") == "trainer"
    }
    never_saved_selected = [s for s in expected_selected if s not in saved_steps]

    # --- one result per selection, no duplicates --------------------------
    by_step: dict[int, list[dict[str, Any]]] = {}
    for result in results:
        by_step.setdefault(int(result["step"]), []).append(result)
        if int(result["step"]) not in expected_selected:
            problems.append(f"result for step {result['step']} was never a selected step")
    missing = [s for s in expected_selected if s not in by_step]
    if never_saved_selected:
        note = (
            f"selected steps never saved before a trainer restart: {never_saved_selected}"
        )
        # This is a legitimate recovery outcome only when training resumed
        # from an earlier checkpoint; audit reports it, and the caller decides.
        problems.append(note)
    for step in expected_selected:
        entries = by_step.get(step, [])
        if len(entries) > 1:
            problems.append(f"selected step {step} has {len(entries)} results")

    # --- status semantics -------------------------------------------------
    ok_results = [r for r in results if r["status"] == "ok"]
    unavailable = [r for r in results if r["status"] == "unavailable"]
    invalid = [r for r in results if r["status"] == "invalid"]
    for result in unavailable:
        expected_path = result.get("expected_path")
        if expected_path and os.path.exists(expected_path):
            problems.append(
                f"step {result['step']} marked unavailable but {expected_path} exists"
            )
        if result.get("score") is not None:
            problems.append(f"step {result['step']} unavailable yet has a score")
    for result in ok_results:
        if result.get("step") in expected_selected and result.get("selection") != "completed":
            problems.append(f"step {result['step']} status ok but selection {result.get('selection')}")

    # --- result provenance: score must come from the pinned snapshot ------
    for result in ok_results:
        pinned = result.get("pinned_path")
        if not pinned or not os.path.exists(pinned):
            problems.append(f"step {result['step']} ok but pinned bytes missing")
            continue
        with open(pinned, "rb") as handle:
            pinned_sha = hashlib.sha256(handle.read()).hexdigest()
        if pinned_sha != result.get("sha256"):
            problems.append(f"step {result['step']} pinned bytes differ from the job's sha256")
        try:
            payload = checkpoint.load_and_verify(
                pinned,
                expected_sha256=result.get("sha256"),
                expected_step=int(result["step"]),
                expected_split_digest=split["digest"],
                expected_config_digest=manifest["config_digest"],
            )
        except (checkpoint.SnapshotUnavailable, checkpoint.SnapshotInvalid) as exc:
            problems.append(f"step {result['step']} ok result fails verification: {exc}")
            continue
        recomputed = subset_mse(payload["params"], dataset.all_rows, split["val"])
        if recomputed != result["score"]:
            problems.append(
                f"step {result['step']} score not reproducible: recorded {result['score']}, "
                f"recomputed {recomputed}"
            )

    # --- best pointer -----------------------------------------------------
    best = read_json_optional(run_dir.best)
    best_ok = True
    if ok_results:
        minimum = min(ok_results, key=lambda r: (float(r["score"]), int(r["step"])))
        if best is None:
            problems.append("scored results exist but best.json is absent")
            best_ok = False
        else:
            if int(best["step"]) != int(minimum["step"]):
                problems.append(
                    f"best.json names step {best['step']} but minimum scored step is {minimum['step']}"
                )
                best_ok = False
            if float(best["score"]) != float(minimum["score"]):
                problems.append("best.json score differs from the minimum scored result")
                best_ok = False
            if best.get("selection") != "completed":
                problems.append("best.json does not name a completed selection")
                best_ok = False
            pinned = best.get("pinned_path")
            if not pinned or not os.path.exists(pinned):
                problems.append("best.json pinned snapshot is missing")
                best_ok = False
            else:
                with open(pinned, "rb") as handle:
                    sha = hashlib.sha256(handle.read()).hexdigest()
                if sha != best.get("sha256"):
                    problems.append("best.json pinned bytes do not match its sha256")
                    best_ok = False
                try:
                    payload = checkpoint.load_and_verify(
                        pinned,
                        expected_step=int(best["step"]),
                        expected_split_digest=split["digest"],
                        expected_config_digest=manifest["config_digest"],
                    )
                    rescored = subset_mse(payload["params"], dataset.all_rows, split["val"])
                    if rescored != float(best["score"]):
                        problems.append(
                            f"best score not reproducible from pinned bytes: recorded "
                            f"{best['score']}, got {rescored}"
                        )
                        best_ok = False
                except (checkpoint.SnapshotUnavailable, checkpoint.SnapshotInvalid) as exc:
                    problems.append(f"best pinned snapshot fails verification: {exc}")
                    best_ok = False
    elif best is not None:
        problems.append("best.json exists but no selection was scored")

    # --- trainer state ----------------------------------------------------
    state = read_json_optional(run_dir.trainer_state)
    trainer_step = None
    trainer_verified = False
    if state:
        rec = state["checkpoint"]
        trainer_step = int(rec["step"])
        if trainer_step != config.steps:
            problems.append(
                f"trainer final state is step {trainer_step}, run config expects {config.steps}"
            )
        if os.path.exists(rec["path"]):
            checkpoint.load_and_verify(
                rec["path"],
                expected_sha256=rec.get("sha256"),
                expected_snapshot_digest=rec.get("snapshot_digest"),
                expected_step=trainer_step,
                expected_split_digest=split["digest"],
                expected_config_digest=manifest["config_digest"],
            )
            trainer_verified = True
        else:
            problems.append(
                f"trainer final checkpoint step {trainer_step} is no longer on disk "
                "(evicted even the latest save)"
            )
    elif expected_selected:
        problems.append("no trainer_state.json: cannot prove which step training reached")

    # --- ledger / disk ----------------------------------------------------
    evicted = [e for e in ledger if e.get("event") == "checkpoint_evicted"]
    budget_exceeded = [e for e in ledger if e.get("event") == "budget_exceeded"]
    checkpoint_dir = run_dir.checkpoints
    disk_checkpoints = checkpoint.list_snapshots(checkpoint_dir)
    disk_bytes = sum(c["size"] for c in disk_checkpoints)

    report = {
        "run_dir": run_dir.path,
        "run_id": manifest["run_id"],
        "config_digest": manifest["config_digest"],
        "split_digest": split["digest"],
        "steps": config.steps,
        "save_every": config.save_every,
        "validate_every": config.validate_every,
        "validate_steps": list(config.validate_steps) if config.validate_steps else None,
        "expected_selections": expected_selected,
        "never_saved_selected_steps": never_saved_selected,
        "missing_results": missing,
        "selected_count": len(expected_selected),
        "results_present": len(results),
        "scored": len(ok_results),
        "unavailable": len(unavailable),
        "invalid": len(invalid),
        "results_by_step": {
            str(step): [
                {"status": r["status"], "score": r.get("score"), "attempt": r.get("attempt"),
                 "snapshot_digest": r["snapshot_digest"][:12]}
                for r in entries
            ]
            for step, entries in sorted(by_step.items())
        },
        "unavailable_steps": sorted(int(r["step"]) for r in unavailable),
        "best": None if best is None else {
            "step": best["step"],
            "score": best["score"],
            "snapshot_digest": best["snapshot_digest"][:12],
            "pinned_path": best["pinned_path"],
            "previous_step": best.get("previous_step"),
            "previous_score": best.get("previous_score"),
        },
        "best_verified_from_pinned_bytes": best_ok,
        "trainer_final_step": trainer_step,
        "trainer_final_checkpoint_verified": trainer_verified,
        "trainer_resume_events": [
            e["event"] for e in ledger
            if e.get("event") in ("trained_resumed", "resume_unavailable", "resume_invalid")
        ],
        "validator_events": [
            {k: e.get(k) for k in ("event", "attempt", "recovered_stale_leases", "note")}
            for e in ledger if e.get("source") == "validator"
            and e.get("event") in ("validator_started", "validator_blocked",
                                    "validator_unblocked", "attempt_recovered")
        ],
        "evicted_steps": sorted(int(e["step"]) for e in evicted),
        "budget_exceeded_events": len(budget_exceeded),
        "checkpoints_on_disk": len(disk_checkpoints),
        "checkpoints_bytes_on_disk": disk_bytes,
        "disk_budget_bytes": config.disk_budget_bytes,
        "ledger_events": len(ledger),
        "problems": problems,
        "verdict": "PASS" if not problems else "FAIL",
    }
    if reference_step is not None:
        result = by_step.get(int(reference_step), [])
        report["reference_step"] = reference_step
        report["reference_present"] = bool(result)
        if result:
            report["reference_score"] = result[0].get("score")
            report["agrees_with_best"] = best is not None and int(best["step"]) == int(reference_step)
    return report


def _jobs_sha_values(run_dir: RunDir) -> list[dict[str, Any]]:
    """Every job ever queued (pending, in-flight, or archived via results)."""
    jobs: list[dict[str, Any]] = []
    for directory in (run_dir.pending, run_dir.inflight):
        try:
            names = os.listdir(directory)
        except FileNotFoundError:
            continue
        for name in names:
            if name.endswith(".json"):
                try:
                    jobs.append(read_json(os.path.join(directory, name)))
                except ValueError:
                    pass
    # Completed jobs are removed from the queue; results carry the digest.
    for result in _load_results(run_dir):
        jobs.append({"sha256": result.get("sha256"), "snapshot_digest": result.get("snapshot_digest")})
    return jobs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--reference-step", type=int, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    report = audit(args.run_dir, reference_step=args.reference_step)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    return 0 if report["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
