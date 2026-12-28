"""Data and known log odds for paired stress tests."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Scenario:
    kind: str
    strength: float = 0.95
    coverage: float = 1.0
    copy_probability: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in {"partial", "weak", "rare", "xor", "complement", "null"}:
            raise ValueError("Unknown scenario")
        if not all(
            0 <= p <= 1 for p in (self.strength, self.coverage, self.copy_probability)
        ):
            raise ValueError("Invalid probability")
        if self.kind != "partial" and self.copy_probability:
            raise ValueError("Copying only applies to partial redundancy")

    def draw(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        if n < 1:
            raise ValueError("Need positive sample count")
        y = rng.integers(2, size=n)
        sign = 2 * y - 1
        content = sign * np.where(rng.random(n) < 0.75, 1, -1)
        a, b, u, v = rng.choice([-1, 1], size=(4, n))
        signal = sign * np.where(rng.random(n) < self.strength, 1, -1)
        if self.kind == "xor":
            b = -a * signal
        elif self.kind == "complement":
            # Each cue is available on one disjoint half of the population.
            a, b = np.where(a > 0, signal, 0), np.where(a < 0, signal, 0)
        elif self.kind != "null":
            a = signal
            if self.kind == "partial":
                independent = sign * np.where(rng.random(n) < self.strength, 1, -1)
                b = np.where(rng.random(n) < self.copy_probability, a, independent)

        if self.kind == "complement":
            u, v = u * (a != 0), v * (b != 0)
        active = rng.random(n) < self.coverage
        return np.column_stack(
            [content, a * active, b * active, u * active, v * active]
        ).astype(float), y

    def score(self, x: np.ndarray) -> np.ndarray:
        content, a, b = x[:, :3].T
        match self.kind:
            case "xor":
                return content - 3 * a * b
            case "partial":
                return content + 2 * (a + b)
            case "complement":
                return content + 3 * (a + b)
            case "null":
                return content
            case _:
                return content + 3 * a

    @property
    def shift(self) -> tuple[int, ...]:
        # Negating both XOR inputs preserves parity.
        return (1, 2) if self.kind in {"partial", "complement"} else (1,)


def interval(values: list[float], seed: int = 42) -> dict:
    """Percentile bootstrap of independent run means."""
    x = np.asarray(values, float)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError("Need at least two finite run statistics")
    draws = np.random.default_rng(seed).choice(x, size=(5000, len(x)))
    return {
        "mean": float(x.mean()),
        "ci95": np.quantile(draws.mean(axis=1), [0.025, 0.975]).tolist(),
    }
