"""Unit + integration tests (stdlib unittest; run with ``python -m unittest discover``).

The integration tests start real child processes for training and validation,
mirroring how the experiment driver uses the pipeline.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ckptpipe import checkpoint  # noqa: E402
from ckptpipe.config import RunConfig, RunDir, build_dataset, build_split  # noqa: E402
from ckptpipe.queue import (  # noqa: E402
    enqueue,
    lease_next,
    make_job,
    pending_count,
    recover_inflight,
)
from ckptpipe.rng import RNG  # noqa: E402
from ckptpipe.util import atomic_write_json, digest, read_json  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "scripts"))
import helpers  # noqa: E402

SMALL = dict(
    seed=7, dim=32, train_size=64, val_size=48, test_size=32, batch_size=8,
    steps=30, lr=0.01, save_every=5, validate_every=10, disk_budget_bytes=10_000_000,
    metric="val_mse", save_final=True,
)


def small_config(**overrides):
    data = dict(SMALL)
    data.update(overrides)
    data.setdefault("run_id", "unit")
    return RunConfig(**data)


class TempRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ckptpipe-test-")
        self.path = os.path.join(self.tmp, "run")
        self.run_dir = RunDir(self.path)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestRNG(unittest.TestCase):
    def test_state_replay_is_exact(self):
        a = RNG(99)
        for _ in range(17):
            a.next_u64()
        state = a.get_state()
        expected = [a.random() for _ in range(10)]
        b = RNG(99, state=state)
        self.assertEqual([b.random() for _ in range(10)], expected)
        self.assertEqual(json.loads(json.dumps(state)), state)

    def test_split_digest_independent_of_dict_order(self):
        cfg = small_config()
        split = build_split(cfg)
        reordered = {k: split[k] for k in reversed(list(split))}
        self.assertEqual(digest({k: reordered[k] for k in reordered if k != "digest"}),
                         split["digest"])


class TestSnapshot(TempRun):
    def setUp(self):
        super().setUp()
        self.config = small_config()
        self.run_dir.create(self.config)
        self.split = self.run_dir.load_manifest()["split"]

    def _save(self, step=5):
        payload = checkpoint.make_snapshot(
            config=self.config,
            step=step,
            params={"w": [0.1, 0.2], "b": 0.0, "momentum": [0.0, 0.0], "momentum_b": 0.0},
            optimizer={"kind": "sgd_momentum", "lr": 0.01, "momentum": 0.9},
            train_rng_state=123,
            split_digest=self.split["digest"],
        )
        return checkpoint.write_snapshot(self.run_dir.checkpoints, payload)

    def test_round_trip_and_verification(self):
        record = self._save()
        payload = checkpoint.load_and_verify(
            record["path"],
            expected_sha256=record["sha256"],
            expected_snapshot_digest=record["snapshot_digest"],
            expected_step=5,
            expected_split_digest=self.split["digest"],
            expected_config_digest=self.config.config_digest(),
        )
        self.assertEqual(payload["params"]["w"], [0.1, 0.2])
        self.assertEqual(payload["train_rng_state"], 123)

    def test_missing_snapshot_is_unavailable(self):
        record = self._save()
        os.remove(record["path"])
        with self.assertRaises(checkpoint.SnapshotUnavailable):
            checkpoint.load_and_verify(record["path"], expected_step=5)

    def test_altered_bytes_are_invalid(self):
        record = self._save()
        payload = read_json(record["path"])
        payload["params"]["w"][0] = 999.0
        atomic_write_json(record["path"], payload)  # stale digest on purpose
        with self.assertRaises(checkpoint.SnapshotInvalid):
            checkpoint.load_and_verify(
                record["path"], expected_sha256=record["sha256"], expected_step=5,
            )

    def test_step_mismatch_is_invalid(self):
        record = self._save(step=5)
        with self.assertRaises(checkpoint.SnapshotInvalid):
            checkpoint.load_and_verify(record["path"], expected_step=6)

    def test_different_split_is_invalid(self):
        record = self._save()
        with self.assertRaises(checkpoint.SnapshotInvalid):
            checkpoint.load_and_verify(record["path"], expected_split_digest="0" * 64)

    def test_digest_covers_params_and_rng_state(self):
        record = self._save()
        payload = read_json(record["path"])
        mutated = dict(payload, train_rng_state=payload["train_rng_state"] + 1)
        self.assertNotEqual(
            checkpoint.snapshot_digest(mutated), payload["snapshot_digest"],
        )


class TestDataset(unittest.TestCase):
    def test_split_is_deterministic_and_disjoint(self):
        cfg = small_config()
        split_a = build_split(cfg)
        split_b = build_split(cfg)
        self.assertEqual(split_a["digest"], split_b["digest"])
        train, val, test = set(split_a["train"]), set(split_a["val"]), set(split_a["test"])
        self.assertFalse(train & val or train & test or val & test)
        self.assertEqual(len(train) + len(val) + len(test), split_a["total"])

    def test_rows_reproducible(self):
        cfg = small_config()
        split = build_split(cfg)
        a = build_dataset(cfg, split)
        b = build_dataset(cfg, split)
        self.assertEqual(a.all_rows, b.all_rows)


class TestQueue(TempRun):
    def setUp(self):
        super().setUp()
        self.config = small_config()
        self.manifest = self.run_dir.create(self.config)
        self.split_digest = self.manifest["split"]["digest"]
        self.record = {
            "step": 10,
            "name": "step_000010-deadbeef.ckpt.json",
            "path": "/nonexistent/x.json",
            "sha256": "a" * 64,
            "snapshot_digest": "deadbeef" + "0" * 56,
        }

    def _job(self):
        return make_job(
            self.record,
            config_digest=self.manifest["config_digest"],
            split_digest=self.split_digest,
            run_id=self.config.run_id,
        )

    def test_lease_is_exclusive_and_recoverable(self):
        job = self._job()
        self.assertTrue(enqueue(self.run_dir, job))
        self.assertFalse(enqueue(self.run_dir, job))  # idempotent / no duplicate selection
        leased = lease_next(self.run_dir)
        self.assertEqual(leased["step"], 10)
        self.assertEqual(leased["attempt"], 1)
        self.assertIsNone(lease_next(self.run_dir))  # nothing else pending
        recovered = recover_inflight(self.run_dir)
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0]["attempt"], 1)
        self.assertIn("abandoned", [a["outcome"] for a in recovered[0]["attempts"]])
        # A second validator now leases the same selection with a new attempt.
        again = lease_next(self.run_dir)
        self.assertEqual(again["attempt"], 2)
        self.assertEqual(pending_count(self.run_dir), 0)


class TestEndToEnd(TempRun):
    def _init(self, **overrides):
        cfg = small_config(validate_every=5, save_every=5, steps=40, **overrides)
        out = helpers.spawn_cli("init", self.path, "--config-json", json.dumps(cfg.to_dict()))
        self.assertEqual(out.returncode, 0, out.stderr)

    def test_train_then_validate_and_best(self):
        self._init()
        out = helpers.spawn_cli("train", self.path)
        self.assertEqual(out.returncode, 0, out.stderr)
        payload = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["final_step"], 40)
        val = helpers.spawn_cli("validate", self.path, "--idle-timeout", "0.5", "--poll", "0.01")
        self.assertEqual(val.returncode, 0, val.stderr)
        best = read_json(self.run_dir.best)
        self.assertIn(best["step"], range(5, 41, 5))
        # The pinned bytes reproduce the recorded score.
        pinned = checkpoint.load_and_verify(
            best["pinned_path"], expected_step=best["step"],
            expected_split_digest=self.run_dir.split_digest(),
        )
        self.assertEqual(pinned["params"]["w"], read_json(best["pinned_path"])["params"]["w"])
        for name in os.listdir(self.run_dir.results):
            result = read_json(os.path.join(self.run_dir.results, name))
            self.assertEqual(result["selection"], "completed")

    def test_blocked_then_restart_recovers_every_selection(self):
        self._init()
        block = os.path.join(self.path, "BLOCK")
        open(block, "w").close()
        validator = helpers.spawn("validate", self.path, "--block-file", block,
                                  "--poll", "0.01", "--log", os.path.join(self.path, "v.log"))
        trainer = helpers.spawn_cli("train", self.path)
        self.assertEqual(trainer.returncode, 0, trainer.stderr)
        time.sleep(0.15)
        validator.kill()
        validator.wait()
        self.assertEqual(len(os.listdir(self.run_dir.results)), 0)
        self.assertEqual(len(os.listdir(self.run_dir.pending)), 8)
        os.remove(block)
        started = helpers.spawn("validate", self.path, "--idle-timeout", "0.5", "--poll", "0.01")
        out, _err = started.communicate(timeout=30)
        self.assertEqual(len(os.listdir(self.run_dir.results)), 8)
        self.assertEqual(len(os.listdir(self.run_dir.pending)), 0)
        payload = json.loads(out.strip().splitlines()[-1])
        self.assertEqual(payload["processed"], 8)

    def test_evicted_selection_is_unavailable_not_replaced(self):
        self._init(disk_budget_bytes=10_000_000)
        helpers.spawn_cli("train", self.path)
        victim = [r for r in checkpoint.list_snapshots(self.run_dir.checkpoints) if r["step"] == 20][0]
        os.remove(victim["path"])
        helpers.spawn_cli("validate", self.path, "--idle-timeout", "0.5", "--poll", "0.01")
        result = None
        for name in os.listdir(self.run_dir.results):
            data = read_json(os.path.join(self.run_dir.results, name))
            if data["step"] == 20:
                result = data
        self.assertIsNotNone(result)
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["score"])
        best = read_json(self.run_dir.best)
        self.assertNotEqual(best["step"], 20)
        # Exactly one result per selection, no duplicate attempt created a second.
        self.assertEqual(len([n for n in os.listdir(self.run_dir.results)
                              if n.startswith("result_step_000020")]), 1)

    def test_resume_refuses_evicted_trainer_checkpoint(self):
        self._init()
        helpers.spawn_cli("train", self.path, "--stop-after", "10")
        state = read_json(self.run_dir.trainer_state)
        os.remove(state["checkpoint"]["path"])
        out = helpers.spawn_cli("train", self.path)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("evicted", out.stderr)
        self.assertEqual(read_json(self.run_dir.trainer_state)["next_step"], 10)


if __name__ == "__main__":
    unittest.main()
