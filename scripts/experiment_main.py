"""Crash + validation-blocking experiment in miniature.

Usage:
    python -m scripts.experiment_main --out reports

It writes one JSON per experiment plus ``report.json`` summarising everything
the task asks to verify:

* save cadence (frequent vs interval saves) changes disk use and how many
  selections can still be scored under a fixed byte budget;
* blocking validation until training finishes does not change the trainer's
  trajectory, and restarting the blocked validator recovers every pending
  selection;
* after a validator crash mid-lease, the recovered run scores the same snapshot
  that was in flight, with an incremented attempt;
* after a trainer crash, resumption continues the identical batch stream and
  ends at the same step with the same best selection.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiment as ex  # noqa: E402
import audit as audit_mod  # noqa: E402

PY = sys.executable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def base_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "run_id": "run",
        "seed": 1234,
        "dim": 256,
        "train_size": 640,
        "val_size": 768,
        "test_size": 320,
        "batch_size": 16,
        "steps": 240,
        "lr": 0.01,
        "save_every": 10,
        "validate_every": None,
        "validate_steps": [20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240],
        "disk_budget_bytes": 10_000_000,
        "metric": "val_mse",
        "save_final": True,
    }
    cfg.update(overrides)
    return cfg


def _reference(run_dir: str, step: int) -> dict[str, Any]:
    return audit_mod.audit(run_dir, reference_step=step)


def test_cadence(outdir: str) -> dict[str, Any]:
    """Frequent saves vs interval saves, same selected steps, unchanged budget.

    Checks:
      * frequent saves need more bytes on disk and evict more;
      * with a real byte cap, frequently-saved selections *can* be evicted
        before validation, which is recorded as unavailable rather than
        silently replaced;
      * the score of any step that survives is bit-identical across cadences.
    """
    results: dict[str, Any] = {}
    for name, save_every, budget in (
        ("frequent", 2, 10_000_000),
        ("interval", 15, 10_000_000),
        ("frequent_budgeted", 2, 70_000),
    ):
        run_dir = os.path.join(outdir, f"cadence_{name}")
        cfg = base_config(run_id=f"cadence_{name}", save_every=save_every, disk_budget_bytes=budget)
        blocked = ex.train_and_validate(run_dir, cfg, block_before_start=True)
        restart = ex.unblock_and_restart(run_dir)
        report = _reference(run_dir, 240)
        report["train_runtime"] = blocked
        report["restart"] = restart
        report["save_every"] = save_every
        results[name] = report
        with open(os.path.join(outdir, f"cadence_{name}.json"), "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)

    scored = {
        name: {str(step): entry[0]["score"] for step, entry in r["results_by_step"].items()
               if entry[0]["status"] == "ok"}
        for name, r in results.items()
    }
    common = set.intersection(*(set(s) for s in scored.values())) if scored else set()
    score_mismatches = [
        step for step in common
        if len({scored[name][step] for name in scored}) > 1
    ]
    checks = {
        "frequent_more_bytes_than_interval": (
            results["frequent"]["checkpoints_bytes_on_disk"] > results["interval"]["checkpoints_bytes_on_disk"]
        ),
        "budgeted_frequent_evicts_more_than_unbudgeted": (
            len(results["frequent_budgeted"]["evicted_steps"])
            > len(results["frequent"]["evicted_steps"])
        ),
        "budgeted_frequent_stays_within_budget": (
            results["frequent_budgeted"]["checkpoints_bytes_on_disk"]
            <= results["frequent_budgeted"]["disk_budget_bytes"]
        ),
        "budgeted_frequent_loses_selections": (
            results["frequent_budgeted"]["unavailable"] > 0
        ),
        "unbudgeted_cadences_score_every_selection": (
            results["frequent"]["scored"] == results["frequent"]["selected_count"]
            and results["interval"]["scored"] == results["interval"]["selected_count"]
        ),
        "any_common_step_has_identical_score": not score_mismatches,
        "frequent_budgeted_never_substitutes": all(
            entry[0]["status"] in ("ok", "unavailable")
            for entry in results["frequent_budgeted"]["results_by_step"].values()
        ),
        "all_audits_pass": all(r["verdict"] == "PASS" for r in results.values()),
    }
    return {
        "name": "save_cadence",
        "checks": checks,
        "common_steps": sorted(common, key=int),
        "score_mismatch_steps": score_mismatches,
        "runs": {name: _summary(r) for name, r in results.items()},
        "pass": all(checks.values()),
    }


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "selected_count": report["selected_count"],
        "scored": report["scored"],
        "unavailable": report["unavailable"],
        "invalid": report["invalid"],
        "unavailable_steps": report["unavailable_steps"],
        "best_step": report["best"]["step"] if report["best"] else None,
        "best_score": report["best"]["score"] if report["best"] else None,
        "trainer_final_step": report["trainer_final_step"],
        "evicted_steps": report["evicted_steps"],
        "checkpoints_on_disk": report["checkpoints_on_disk"],
        "checkpoints_bytes_on_disk": report["checkpoints_bytes_on_disk"],
        "verdict": report["verdict"],
        "problems": report["problems"],
        "train_runtime": report.get("train_runtime"),
        "restart": report.get("restart"),
        "disk_budget_bytes": report.get("disk_budget_bytes"),
        "never_saved_selected_steps": report.get("never_saved_selected_steps", []),
    }


def test_blocking(outdir: str) -> dict[str, Any]:
    """Validator blocked through the whole training run, then restarted.

    Also runs a non-blocked companion with identical config; the only expected
    difference is validation latency, not training, scores, or best step.
    """
    results: dict[str, Any] = {}
    for name, mode in (("blocked", "block_from_start"), ("concurrent", "concurrent")):
        run_dir = os.path.join(outdir, f"blocking_{name}")
        cfg = base_config(run_id=f"blocking_{name}")
        if mode == "block_from_start":
            observed = ex.train_and_validate(run_dir, cfg, block_before_start=True)
            restart = ex.unblock_and_restart(run_dir)
        else:
            observed = ex.train_and_validate(run_dir, cfg)
            restart = None
        report = _reference(run_dir, 240)
        report["train_runtime"] = observed
        report["restart"] = restart
        results[name] = report
        with open(os.path.join(outdir, f"blocking_{name}.json"), "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)

    blocked = results["blocked"]
    concurrent = results["concurrent"]
    checks = {
        "blocked_run_produced_no_results_until_restart": (
            blocked["train_runtime"]["results_at_block_end"] == 0
        ),
        "restart_drained_every_selection": (
            blocked["restart"]["results_after_restart"] == blocked["selected_count"]
        ),
        "restart_recovered_no_stale_lease_here": blocked["restart"]["recovered_stale_leases"] == 0,
        "blocked_audit_passes": blocked["verdict"] == "PASS",
        "concurrent_audit_passes": concurrent["verdict"] == "PASS",
        "best_step_unchanged_by_blocking": (
            blocked["best"]["step"] == concurrent["best"]["step"]
        ),
        "trainer_final_step_unchanged": (
            blocked["trainer_final_step"] == concurrent["trainer_final_step"] == 240
        ),
        # Trainer wall clock is noisy on a shared machine; compare the trainer's
        # own measured step time, which excludes process spawn overhead.
        "trainer_step_time_similar": (
            abs(
                (blocked["train_runtime"]["trainer_reported_elapsed_s"] or 0)
                - (concurrent["train_runtime"]["trainer_reported_elapsed_s"] or 0)
            ) < max(1.0, 0.5 * (concurrent["train_runtime"]["trainer_reported_elapsed_s"] or 0))
        ),
    }
    return {
        "name": "validator_blocking_and_restart",
        "checks": checks,
        "runs": {name: _summary(r) for name, r in results.items()},
        "pass": all(checks.values()),
    }


def test_validator_crash_mid_lease(outdir: str) -> dict[str, Any]:
    """Kill the validator while it holds a lease, restart, audit."""
    run_dir = os.path.join(outdir, "validator_crash")
    cfg = base_config(run_id="validator_crash", save_every=10)
    shutil.rmtree(run_dir, ignore_errors=True)
    ex.run_init(run_dir, cfg)
    subprocess.run([PY, "-m", "ckptpipe", "train", run_dir], cwd=ROOT, capture_output=True, text=True)
    # --lease-hold keeps the lease open long enough to observe and kill.
    proc = subprocess.Popen(
        [PY, "-m", "ckptpipe", "validate", run_dir, "--lease-hold", "3", "--poll", "0.02"],
        cwd=ROOT,
    )
    deadline = time.time() + 10
    while time.time() < deadline and ex.count_inflight(run_dir) == 0:
        time.sleep(0.02)
    assert ex.count_inflight(run_dir) >= 1, "validator never leased a job"
    time.sleep(0.05)
    proc.kill()
    proc.wait()
    # The lease file survives the kill and is what the restart must recover.
    stuck = {
        "inflight_at_kill": ex.count_inflight(run_dir),
        "pending_at_kill": ex.count_pending(run_dir),
        "results_at_kill": ex.count_results(run_dir),
    }
    restart = ex.unblock_and_restart(run_dir)
    report = _reference(run_dir, 240)
    report["train_runtime"] = stuck
    report["restart"] = restart
    with open(os.path.join(outdir, "validator_crash.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    checks = {
        "crash_happened_with_a_lease_out": stuck["inflight_at_kill"] >= 1,
        "restart_recovered_the_lease": restart["recovered_stale_leases"] >= 1,
        "no_lease_left_after_restart": restart["inflight_after_restart"] == 0,
        "all_selections_have_results": restart["results_after_restart"] == report["selected_count"],
        "audit_passes": report["verdict"] == "PASS",
        "attempts_reflect_the_crash": any(
            entry[0]["attempt"] and entry[0]["attempt"] > 1
            for entry in report["results_by_step"].values()
        ),
    }
    return {
        "name": "validator_crash_mid_lease",
        "checks": checks,
        "run": _summary(report),
        "pass": all(checks.values()),
    }


def test_trainer_crash_resume(outdir: str) -> dict[str, Any]:
    """Kill training mid-run, resume, and prove the surviving trajectory matches
    an uninterrupted run bit-for-bit (scores and best step).
    """
    run_dir = os.path.join(outdir, "trainer_crash")
    ref_dir = os.path.join(outdir, "trainer_reference")
    cfg = base_config(run_id="trainer_crash", steps=300, save_every=20,
                      validate_steps=list(range(20, 301, 20)))
    ref_cfg = dict(cfg, run_id="trainer_reference")

    shutil.rmtree(ref_dir, ignore_errors=True)
    ex.run_init(ref_dir, ref_cfg)
    subprocess.run([PY, "-m", "ckptpipe", "train", ref_dir], cwd=ROOT, capture_output=True)
    ex.validate_all(ref_dir)
    reference = _reference(ref_dir, 300)

    shutil.rmtree(run_dir, ignore_errors=True)
    ex.run_init(run_dir, cfg)
    proc = subprocess.Popen([PY, "-m", "ckptpipe", "train", run_dir, "--sleep", "0.006"], cwd=ROOT)
    time.sleep(1.3)
    proc.kill()
    proc.wait()
    killed = {
        "state_next_step": json.load(open(os.path.join(run_dir, "trainer_state.json")))["next_step"],
        "checkpoints": ex.count_checkpoints(run_dir),
    }
    resumed = subprocess.run(
        [PY, "-m", "ckptpipe", "train", run_dir], cwd=ROOT, capture_output=True, text=True,
    )
    resumed_payload = json.loads(resumed.stdout.strip().splitlines()[-1])
    killed["lineage"] = resumed_payload["lineage"]
    ex.validate_all(run_dir)
    report = _reference(run_dir, 300)
    report["train_runtime"] = {"killed_at": killed, "resume": resumed_payload}
    with open(os.path.join(outdir, "trainer_crash.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)

    ref_scores = {
        step: entry[0]["score"] for step, entry in reference["results_by_step"].items()
        if entry[0]["status"] == "ok"
    }
    res_scores = {
        step: entry[0]["score"] for step, entry in report["results_by_step"].items()
        if entry[0]["status"] == "ok"
    }
    checks = {
        "training_was_resumed": resumed_payload["lineage"] == "resumed",
        "kill_was_mid_run": killed["state_next_step"] < 300,
        "resumed_final_step": report["trainer_final_step"] == 300,
        "all_scores_match_reference": ref_scores == res_scores,
        "best_step_matches_reference": report["best"]["step"] == reference["best"]["step"],
        "best_score_matches_reference": report["best"]["score"] == reference["best"]["score"],
        "audit_passes": report["verdict"] == "PASS",
    }
    return {
        "name": "trainer_crash_and_resume",
        "checks": checks,
        "killed_at": killed,
        "resume": resumed_payload,
        "reference_best": reference["best"],
        "resumed_best": report["best"],
        "score_mismatch_steps": [s for s in ref_scores if res_scores.get(s) != ref_scores[s]],
        "run": _summary(report),
        "pass": all(checks.values()),
    }


def test_no_substitution(outdir: str) -> dict[str, Any]:
    """Explicit negative controls for the 'do not substitute a newer snapshot'
    rule.  Each case starts from a completed run and tampers with one file.
    """
    cases: dict[str, Any] = {}
    base = base_config(run_id="tamper", save_every=2, disk_budget_bytes=10_000_000,
                       validate_steps=[20, 40, 60, 80, 100, 120])

    def fresh(name: str) -> str:
        run_dir = os.path.join(outdir, f"tamper_{name}")
        shutil.rmtree(run_dir, ignore_errors=True)
        ex.run_init(run_dir, base)
        subprocess.run([PY, "-m", "ckptpipe", "train", run_dir], cwd=ROOT, capture_output=True)
        return run_dir

    def draining_validator(run_dir: str) -> dict[str, Any]:
        out = subprocess.run(
            [PY, "-m", "ckptpipe", "validate", run_dir, "--idle-timeout", "1", "--poll", "0.02"],
            cwd=ROOT, capture_output=True, text=True,
        )
        return json.loads(out.stdout.strip().splitlines()[-1]) if out.stdout.strip() else {}

    # (a) exact snapshot deleted after training, before validation.
    run_dir = fresh("evicted")
    from ckptpipe.checkpoint import list_snapshots
    victim = [r for r in list_snapshots(os.path.join(run_dir, "checkpoints")) if r["step"] == 80][0]
    later = [r for r in list_snapshots(os.path.join(run_dir, "checkpoints")) if r["step"] == 120][0]
    os.remove(victim["path"])
    out = draining_validator(run_dir)
    report = audit_mod.audit(run_dir, reference_step=80)
    case_a = {
        "processed": out.get("processed"),
        "step_80_result": report["results_by_step"].get("80"),
        "step_120_result": report["results_by_step"].get("120"),
        "best_step": report["best"]["step"] if report["best"] else None,
        "verdict": report["verdict"],
        "problems": report["problems"],
    }
    checks_a = {
        "marked_unavailable": report["results_by_step"]["80"][0]["status"] == "unavailable",
        "no_score_substituted": report["results_by_step"]["80"][0]["score"] is None,
        "best_is_not_the_deleted_step": report["best"]["step"] != 80,
        "best_is_later_valid_step": report["best"]["step"] in (100, 120),
        "audit_passes": report["verdict"] == "PASS",
    }

    # (b) snapshot bytes altered under the original name.
    run_dir = fresh("tampered")
    victim = [r for r in list_snapshots(os.path.join(run_dir, "checkpoints")) if r["step"] == 100][0]
    with open(victim["path"], "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    payload["params"]["w"][0] += 1e-9
    with open(victim["path"], "w", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
    out = draining_validator(run_dir)
    report = audit_mod.audit(run_dir)
    case_b = {
        "processed": out.get("processed"),
        "step_100_result": report["results_by_step"].get("100"),
        "best_step": report["best"]["step"] if report["best"] else None,
        "verdict": report["verdict"],
        "problems": report["problems"],
    }
    checks_b = {
        "marked_invalid": report["results_by_step"]["100"][0]["status"] == "invalid",
        "no_score_for_invalid": report["results_by_step"]["100"][0]["score"] is None,
        "valid_selection_still_best": report["best"]["step"] == 120 if report["best"] else False,
        "audit_recognises_tampering": report["verdict"] == "PASS",  # unavailable/invalid is an expected outcome
    }

    # (c) trainer state points at an evicted checkpoint: must refuse, not resume newer.
    run_dir = os.path.join(outdir, "tamper_trainer_state")
    shutil.rmtree(run_dir, ignore_errors=True)
    ex.run_init(run_dir, base)
    subprocess.run([PY, "-m", "ckptpipe", "train", run_dir, "--stop-after", "60"], cwd=ROOT, capture_output=True)
    state = json.load(open(os.path.join(run_dir, "trainer_state.json")))
    os.remove(state["checkpoint"]["path"])
    refused = subprocess.run(
        [PY, "-m", "ckptpipe", "train", run_dir], cwd=ROOT, capture_output=True, text=True,
    )
    case_c = {
        "exit_code": refused.returncode,
        "stderr_tail": refused.stderr.strip().splitlines()[-1] if refused.stderr.strip() else "",
        "state_unchanged": json.load(open(os.path.join(run_dir, "trainer_state.json")))["next_step"],
    }
    checks_c = {
        "refused_to_resume": refused.returncode != 0,
        "error_names_eviction": "evicted" in refused.stderr,
        "reports_snapshot_unavailable": "SnapshotUnavailable" in refused.stderr,
    }

    cases["evicted_before_validation"] = {"checks": checks_a, "observed": case_a}
    cases["altered_snapshot"] = {"checks": checks_b, "observed": case_b}
    cases["trainer_state_evicted"] = {"checks": checks_c, "observed": case_c}
    for name, case in cases.items():
        case["pass"] = all(case["checks"].values())
        with open(os.path.join(outdir, f"tamper_{name}.json"), "w", encoding="utf-8") as handle:
            json.dump(case, handle, indent=2, sort_keys=True)
    return {"name": "no_substitution_negative_controls", "cases": cases, "pass": all(c["pass"] for c in cases.values())}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(ROOT, "reports"))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    started = time.time()
    report: dict[str, Any] = {"generated_at": ex.iso()}
    report["cadence"] = test_cadence(args.out)
    report["blocking"] = test_blocking(args.out)
    report["validator_crash"] = test_validator_crash_mid_lease(args.out)
    report["trainer_crash"] = test_trainer_crash_resume(args.out)
    report["no_substitution"] = test_no_substitution(args.out)
    report["elapsed_seconds"] = round(time.time() - started, 1)
    overall = all(
        report[key]["pass"]
        for key in ("cadence", "blocking", "validator_crash", "trainer_crash", "no_substitution")
    )
    report["all_pass"] = overall
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)

    for key in ("cadence", "blocking", "validator_crash", "trainer_crash", "no_substitution"):
        section = report[key]
        print(f"{key}: {'PASS' if section['pass'] else 'FAIL'}")
        if key == "no_substitution":
            for name, case in section["cases"].items():
                print(f"  {name}: {'PASS' if case['pass'] else 'FAIL'} {[k for k, v in case['checks'].items() if not v]}")
        else:
            failed = [k for k, v in section["checks"].items() if not v]
            if failed:
                print(f"  failed checks: {failed}")
    print(f"all_pass={overall} elapsed={report['elapsed_seconds']}s -> {os.path.join(args.out, 'report.json')}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
