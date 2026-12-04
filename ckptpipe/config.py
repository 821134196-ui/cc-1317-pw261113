"""Run configuration, immutable manifest and the pinned data split."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Any

from . import __version__
from .rng import RNG, derive_seed
from .util import atomic_write_json, digest, read_json, utc_iso

MANIFEST = "manifest.json"
SPLIT_TAG = 0x5511
DATA_TAG = 0xDA7A
WEIGHT_TAG = 0x1E1D


@dataclass(frozen=True)
class RunConfig:
    run_id: str
    seed: int = 1234
    dim: int = 256
    train_size: int = 640
    val_size: int = 768
    test_size: int = 320
    batch_size: int = 16
    steps: int = 240
    lr: float = 0.01
    save_every: int = 2
    validate_every: int | None = 30
    validate_steps: tuple[int, ...] | None = None
    disk_budget_bytes: int = 400_000
    metric: str = "val_mse"
    save_final: bool = True

    def config_digest(self) -> str:
        return digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunConfig":
        if data.get("validate_steps") is not None:
            data = dict(data, validate_steps=tuple(data["validate_steps"]))
        return cls(**data)

    def is_selected(self, step: int) -> bool:
        if self.validate_steps is not None:
            return step in self.validate_steps
        if self.validate_every is None or self.validate_every <= 0:
            return False
        return step % self.validate_every == 0


def build_split(config: RunConfig) -> dict[str, Any]:
    """Deterministic split from the run seed; stored verbatim in the manifest."""
    total = config.train_size + config.val_size + config.test_size
    rng = RNG(derive_seed(config.seed, SPLIT_TAG))
    ranking = rng.shuffled(list(range(total)))
    train = sorted(ranking[: config.train_size])
    val = sorted(ranking[config.train_size : config.train_size + config.val_size])
    test = sorted(ranking[config.train_size + config.val_size :])
    return {
        "seed": config.seed,
        "total": total,
        "train": train,
        "val": val,
        "test": test,
        "digest": digest(
            {
                "seed": config.seed,
                "total": total,
                "train": train,
                "val": val,
                "test": test,
            }
        ),
    }


class RunDir:
    """Paths of a run directory plus the immutable manifest."""

    def __init__(self, path: str) -> None:
        self.path = os.path.abspath(path)
        self.manifest_path = os.path.join(self.path, MANIFEST)
        self.checkpoints = os.path.join(self.path, "checkpoints")
        self.pending = os.path.join(self.path, "queue", "pending")
        self.inflight = os.path.join(self.path, "queue", "inflight")
        self.results = os.path.join(self.path, "results")
        self.pinned = os.path.join(self.path, "pinned")
        self.ledger = os.path.join(self.path, "ledger.jsonl")
        self.best = os.path.join(self.path, "best.json")
        self.trainer_state = os.path.join(self.path, "trainer_state.json")
        self.stop_flag = os.path.join(self.path, "queue", "STOP")
        self.validation_block = os.path.join(self.path, "VALIDATOR_BLOCKED")

    # -- manifest --------------------------------------------------------
    def exists(self) -> bool:
        return os.path.exists(self.manifest_path)

    def create(self, config: RunConfig) -> dict[str, Any]:
        if self.exists():
            raise FileExistsError(f"run already initialised: {self.path}")
        for directory in (
            self.checkpoints,
            self.pending,
            self.inflight,
            self.results,
            self.pinned,
        ):
            os.makedirs(directory, exist_ok=True)
        manifest = {
            "schema": 1,
            "pipeline_version": __version__,
            "run_id": config.run_id,
            "config": config.to_dict(),
            "config_digest": config.config_digest(),
            "split": build_split(config),
            "created_at": utc_iso(),
        }
        atomic_write_json(self.manifest_path, manifest)
        return manifest

    def load_manifest(self) -> dict[str, Any]:
        return read_json(self.manifest_path)

    def config(self) -> RunConfig:
        return RunConfig.from_dict(self.load_manifest()["config"])

    def split_digest(self) -> str:
        return self.load_manifest()["split"]["digest"]

    def verify_manifest(self) -> dict[str, Any]:
        manifest = self.load_manifest()
        config = RunConfig.from_dict(manifest["config"])
        if config.config_digest() != manifest.get("config_digest"):
            raise ValueError("manifest config digest mismatch")
        split = manifest["split"]
        expected = digest(
            {
                "seed": split["seed"],
                "total": split["total"],
                "train": split["train"],
                "val": split["val"],
                "test": split["test"],
            }
        )
        if expected != split.get("digest"):
            raise ValueError("manifest split digest mismatch")
        return manifest


@dataclass
class Dataset:
    """Deterministically generated feature rows, indexed by global row number.

    ``all_rows[i]`` is the row for global index ``i``; training and validation
    index the same table through the manifest's split lists, so a row can never
    appear in the wrong split.
    """

    dim: int
    all_rows: list[list[float]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def rows(self, indices: list[int]) -> list[list[float]]:
        return [self.all_rows[i] for i in indices]


def _feature(index: int, feature: int, seed: int) -> float:
    """Cheap deterministic feature in [-1, 1] (one arithmetic chain, no RNG)."""
    h = ((index * 0x9E3779B1) ^ (feature * 0x85EBCA6B) ^ (seed & 0xFFFFFFFF)) & 0xFFFFFFFF
    h = ((h ^ (h >> 15)) * 0x2C1B3C6D) & 0xFFFFFFFF
    h = ((h ^ (h >> 12)) * 0x297A2D39) & 0xFFFFFFFF
    h ^= h >> 15
    return h / 2147483648.0 - 1.0


def build_dataset(config: RunConfig, split: dict[str, Any]) -> Dataset:
    """Rebuild the exact data seen by training and validation.

    Features depend only on (row index, feature, seed); labels use a fixed true
    weight vector and a fixed noise stream.  Both processes regenerate the
    same bytes from the manifest, so validation never needs data files.
    """
    seed = config.seed
    weight_rng = RNG(derive_seed(seed, WEIGHT_TAG))
    dim = config.dim
    true_w = [weight_rng.uniform(-0.5, 0.5) for _ in range(dim)]
    noise_rng = RNG(derive_seed(seed, DATA_TAG))
    total = split["total"]
    noise = [noise_rng.uniform(-0.15, 0.15) for _ in range(total)]
    scale = dim**0.5

    rows: list[list[float]] = []
    for i in range(total):
        x = [_feature(i, j, seed) for j in range(dim)]
        y = 0.0
        for wj, xj in zip(true_w, x):
            y += wj * xj
        rows.append(x + [y / scale + noise[i]])

    return Dataset(
        dim=dim,
        all_rows=rows,
        metadata={"seed": seed, "dim": dim, "scale": scale},
    )
