"""Deterministic checkpoint/validation pipeline used for the local experiments.

The package is intentionally standard-library only.  A run is a directory on
disk containing:

    manifest.json          immutable run configuration + pinned data split
    checkpoints/           training snapshots, subject to a byte budget
    queue/pending/         validation jobs waiting for a validator
    queue/inflight/        jobs leased by a (possibly killed) validator
    results/               one durable record per selection (completed /
                           unavailable / skipped)
    pinned/                the exact snapshot chosen as "best"; never GC'd
    best.json              pointer + score of the best snapshot
    ledger.jsonl           append-only event log

A checkpoint is self-contained: parameters, optimizer state, the training
RNG state and the data-split fingerprint are written in one atomic file and
covered by one digest.  A validator only evaluates that digest.  If the file
is gone, the selection is recorded as ``unavailable``; there is no fallback to
a newer checkpoint.
"""

__version__ = "1.0.0"
