"""A tiny serialisable PRNG.

The trainer's sampling state is written into every checkpoint, so a resumed
run continues the exact batch sequence of the uninterrupted run.  The
generator is SplitMix64: state is a single unsigned integer, which is trivially
JSON round-trippable.
"""

from __future__ import annotations

MASK64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
DEFAULT_SEED = 0xDEADBEEFCAFEF00D


def _mix(z: int) -> int:
    z = (z + GOLDEN) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


class RNG:
    """Deterministic PRNG with a JSON-serialisable state."""

    def __init__(self, seed: int, state: int | None = None) -> None:
        if state is None:
            state = _mix(seed & MASK64)
            if state == 0:
                state = DEFAULT_SEED
        self.state = int(state) & MASK64

    # -- state -----------------------------------------------------------
    def get_state(self) -> int:
        return self.state

    def set_state(self, state: int) -> None:
        self.state = int(state) & MASK64

    # -- raw draws -------------------------------------------------------
    def next_u64(self) -> int:
        self.state = (self.state + GOLDEN) & MASK64
        return _mix(self.state)

    def random(self) -> float:
        return (self.next_u64() >> 11) / float(1 << 53)

    def uniform(self, low: float, high: float) -> float:
        return low + (high - low) * self.random()

    def randbelow(self, bound: int) -> int:
        if bound <= 0:
            raise ValueError("bound must be positive")
        return self.next_u64() % bound

    def randint(self, low: int, high: int) -> int:
        """Inclusive on both ends, like random.randint."""
        return low + self.randbelow(high - low + 1)

    def shuffled(self, values: list) -> list:
        out = list(values)
        for index in range(len(out) - 1, 0, -1):
            swap = self.randbelow(index + 1)
            out[index], out[swap] = out[swap], out[index]
        return out


def derive_seed(seed: int, tag: int) -> int:
    """Independent stream for a different purpose (split, init, eval...)."""
    return _mix((seed ^ (tag * GOLDEN)) & MASK64)
