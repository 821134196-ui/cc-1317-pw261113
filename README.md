# Checkpoint/validation pipeline with a disk budget

A small, dependency-free local pipeline that separates training from
validation. The trainer writes checkpoints to disk; selected checkpoints are
queued for an out-of-process validator. Training keeps going while validation
runs in the background. A validation worker can be blocked, slowed down or
killed and restarted; the queue guarantees that **every selected step ends with
exactly one durable record**, and that a record is either the score of the
exact snapshot that was selected or an `unavailable`/`invalid` marker. The
validator is never allowed to score a substitution (for example a newer
checkpoint) when the selected one is gone.

## Quick start

```bash
python3 -m ckptpipe init RUN_DIR --config-json '{"run_id":"r1","steps":240,"lr":0.01,"save_every":10,...}'
python3 -m ckptpipe train    RUN_DIR            # writer; does not wait for validation
python3 -m ckptpipe validate RUN_DIR --idle-timeout 2   # separate process(es)
python3 -m scripts.audit RUN_DIR                 # recompute the truth from disk only
```

Config fields (`ckptpipe/config.py:RunConfig`): `run_id, seed, dim, train_size,
val_size, test_size, batch_size, steps, lr, save_every, validate_every |
validate_steps, disk_budget_bytes, metric, save_final`. Exactly one of
`validate_every` (cadence) or `validate_steps` (explicit list) should be given.

## Layout of a run

```
manifest.json        immutable config + pinned split (digests)
checkpoints/         training snapshots, under the byte budget
queue/pending/       validation jobs waiting
queue/inflight/      jobs leased by a (possibly dead) validator
results/             one durable result per selected step
pinned/              exact bytes of every scored snapshot (never GC'd)
best.json            best step/score + pointer into pinned/
trainer_state.json   last complete save, used to resume training
ledger.jsonl         append-only event log from both processes
```

## Why a selected step is safe

* **Selection is pinned at the source.** When the trainer saves a checkpoint it
  computes its snapshot digest and enqueues a job in the same step. The job
  carries `step`, `snapshot_digest`, exact file `sha256`, `config_digest` and
  `split_digest`. Nothing downstream re-derives *which* file to score.
* **The score is reproducible from the pinned bytes.** The snapshot contains
  parameters, optimizer state, the training RNG state, the data-split digest and
  the config digest. The split itself is stored verbatim in the manifest, and
  both processes regenerate the same deterministic rows from the seed, so
  validation never reads a separate data file. Validation records the score;
  `pinned/` keeps the exact bytes, and `audit` re-scores them to prove it.
* **No substitution.** If the checkpoint is gone, the validator writes
  `status: unavailable` with the expected path, or `invalid` if the bytes changed.
  It never falls back to the next/newest checkpoint. A trainer restart refuses
  to resume if its `trainer_state.json` checkpoint was evicted; it does not
  silently continue from a newer one. `scripts/experiment_main.py` has
  negative-control tests for all three cases.
* **At-most-once per attempt.** Leasing is an atomic `rename` from `pending/`
  to `inflight/`. Completion writes the result then removes the lease. A
  validator killed mid-job leaves a lease that the next validator recovers into
  `pending/` with an incremented `attempt`, so a crash costs latency, not a
  selection and not a duplicate result.
* **Disk budget.** After each save the trainer evicts the oldest checkpoints
  until `checkpoints/` fits `disk_budget_bytes`, protecting only the newest save,
  the current best and the resumable trainer checkpoint. Selected-but-not-yet-
  validated snapshots are deliberately *not* protected, so the `unavailable`
  path is exercised rather than hidden.

## Save cadence: frequent vs interval

Measured with `python3 -m scripts.experiment_main` (seed 1234, 240 steps,
val every 20 steps, validator blocked until training ends, then restarted):

| run                  | save_every | budget  | ckpts on disk | bytes    | scored/selected   | unavailable |
|----------------------|-----------|---------|---------------|----------|-------------------|-------------|
| frequent             | 2         | 10 MB   | 120           | 1,360,721| 12/12             | 0           |
| interval             | 15        | 10 MB   | 24            | 272,263  | 12/12             | 0           |
| frequent, under cap  | 2         | 70 KB   | 6             | 68,275   | 1/12              | 11          |

Reading:

* Frequent saving costs ~5× the disk for the same trajectory; the scores of
  common steps are bit-identical, so the cadence affects storage, not accuracy.
* Under a real byte cap the frequent run evicts 114 staging checkpoints and
  **11 of its selections can no longer be scored** — they are reported as
  `unavailable`, not replaced by later checkpoints. This is the honest cost of
  saving faster than validation can read: either raise the cap, validate less
  often, or accept that some selections are unrecoverable.
* `best` still ends at the same step/score in all three runs (step 240,
  val MSE 0.01674), because the surviving selection set is identical at the top.

## Blocking, restart and crash recovery

* **Blocked through a whole training run, then restarted.** Training finished
  all 240 steps while 12 jobs sat in `pending/`. The blocked validator was
  `SIGKILL`ed; the restart drained all 12, with 0 stale leases. Best step and
  score match the concurrent (never-blocked) control run exactly.
* **Validator killed mid-lease.** 1 job was left in `inflight/`. The restart
  recovered it (`attempt_recovered`, attempt 1 → 2) and the run ended with
  exactly 12 results for 12 selections.
* **Trainer killed mid-run.** Training resumed from `trainer_state.json`
  (`lineage: resumed`) and finished at the same step. All 15 validation scores
  equal the uninterrupted reference run bit-for-bit, and the best step/score
  match (step 260, val MSE 0.01653).

The `audit` tool re-reads only files, checks every result's provenance by
re-scoring from `pinned/`, verifies `best.json` and the trainer's final
checkpoint, and reports `PASS`/`FAIL` plus any anomaly. See `reports/` after
running the suite for per-run JSON.

## Reproduce

```bash
python3 -m unittest discover -s tests          # 15 tests, no third-party deps
python3 -m scripts.experiment_main --out reports
```

The suite takes roughly 2–3 minutes because the experiments intentionally run
real training and validator subprocesses, including the kill/restart scenarios.
