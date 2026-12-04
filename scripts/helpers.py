"""Process helpers shared by the experiment and the test suite."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def spawn(*args: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "ckptpipe", *args],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )


def spawn_cli(*args: str) -> subprocess.run:
    return subprocess.run(
        [sys.executable, "-m", "ckptpipe", *args],
        cwd=ROOT, capture_output=True, text=True,
    )


def wait_for_dir_count(directory: str, prefix: str, minimum: int, timeout: float = 15.0) -> int:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            count = len([n for n in os.listdir(directory) if n.startswith(prefix)])
        except FileNotFoundError:
            count = 0
        if count >= minimum:
            return count
        time.sleep(0.01)
    raise TimeoutError(f"{directory} never reached {minimum} entries with prefix {prefix}")


def read_json(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
