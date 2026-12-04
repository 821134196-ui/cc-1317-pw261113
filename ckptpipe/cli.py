"""Process entry points: ``init``, ``train``, ``validate``.

These are thin wrappers so the experiment driver can start real OS processes,
which is required to make "block the validator, kill it, restart it" a genuine
crash-recovery test rather than an in-process simulation.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

from .config import RunConfig, RunDir
from .util import utc_iso
from . import train as trainer
from . import validator as validator_mod


def _add_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("run_dir")
    parser.add_argument("--block-file", default=None, help="validator blocks while this file exists")
    parser.add_argument("--idle-timeout", type=float, default=None)
    parser.add_argument("--poll", type=float, default=0.05)
    parser.add_argument("--max-jobs", type=int, default=None)
    parser.add_argument("--job-sleep", type=float, default=0.0)
    parser.add_argument("--lease-hold", type=float, default=0.0)
    parser.add_argument("--log", default=None, help="optional JSONL driver log")


def _log(path: str | None, **event: Any) -> None:
    if not path:
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"at": utc_iso(), **event}, sort_keys=True) + "\n")
        handle.flush()


def cmd_init(args: argparse.ArgumentParser) -> int:
    config = RunConfig(**json.loads(args.config_json))
    run_dir = RunDir(args.run_dir)
    manifest = run_dir.create(config)
    print(json.dumps({"run_dir": run_dir.path, "config_digest": manifest["config_digest"],
                      "split_digest": manifest["split"]["digest"]}))
    return 0


def cmd_train(args: argparse.ArgumentParser) -> int:
    run_dir = RunDir(args.run_dir)
    config = run_dir.config()
    kwargs: dict[str, Any] = {}
    if args.stop_after is not None:
        kwargs["stop_after_steps"] = args.stop_after
    if args.sleep is not None:
        kwargs["sleep_seconds"] = args.sleep
    if args.allow_fresh_after_eviction:
        kwargs["allow_fresh_after_eviction"] = True
    result = trainer.train(run_dir, config, **kwargs)
    _log(args.log, event="train_exit", **result)
    print(json.dumps(result))
    return 0 if result["lineage"] != "fresh_after_eviction" else 3


def cmd_validate(args: argparse.ArgumentParser) -> int:
    run_dir = RunDir(args.run_dir)
    blocked = None
    if args.block_file:
        def blocked() -> bool:  # type: ignore[misc]
            return os.path.exists(args.block_file)
    result = validator_mod.run(
        run_dir,
        blocked=blocked,
        idle_timeout=args.idle_timeout,
        poll_seconds=args.poll,
        max_jobs=args.max_jobs,
        job_sleep=args.job_sleep,
        hold_seconds=args.lease_hold,
    )
    _log(args.log, event="validator_exit", processed=result["processed"],
         recovered_stale_leases=result["recovered_stale_leases"])
    print(json.dumps({"processed": result["processed"],
                      "recovered_stale_leases": result["recovered_stale_leases"]}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ckptpipe")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("run_dir")
    p_init.add_argument("--config-json", required=True)
    p_init.set_defaults(func=cmd_init)

    p_train = sub.add_parser("train")
    _add_run_args(p_train)
    p_train.add_argument("--stop-after", type=int, default=None)
    p_train.add_argument("--sleep", type=float, default=None)
    p_train.add_argument("--allow-fresh-after-eviction", action="store_true")
    p_train.set_defaults(func=cmd_train)

    p_val = sub.add_parser("validate")
    _add_run_args(p_val)
    p_val.set_defaults(func=cmd_validate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
