"""Signed cues with zero reserved for masking."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    train: int = 2000
    evaluation: int = 200
    content: float = 0.75
    metadata: float = 0.96
    positive: float = 0.5

    def __post_init__(self) -> None:
        if min(self.train, self.evaluation) < 1 or not all(
            0 <= p <= 1 for p in (self.content, self.metadata, self.positive)
        ):
            raise ValueError("Use positive sizes and probabilities in [0,1]")


def generate(
    config: Config, seed: int, copies: int
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Pair scenarios by seed, separate splits by spawned RNG streams."""
    if copies not in (0, 1, 2):
        raise ValueError("Use 0, 1 or 2 metadata columns")
    splits = []
    streams = np.random.SeedSequence(seed).spawn(2)
    for n, stream in zip((config.train, config.evaluation), streams, strict=True):
        rng = np.random.default_rng(stream)
        y = (rng.random(n) < config.positive).astype(int)
        sign = 2 * y - 1
        content = sign * np.where(rng.random(n) < config.content, 1, -1)
        metadata = sign * np.where(rng.random(n) < config.metadata, 1, -1)
        splits.append(
            (np.column_stack([content] + [metadata] * copies).astype(float), y)
        )
    return tuple(splits)


def edit(
    x: np.ndarray, columns: tuple[int, ...], *, reverse: bool = False
) -> np.ndarray:
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite matrix")
    if (
        not columns
        or len(set(columns)) != len(columns)
        or min(columns) < 0
        or max(columns) >= x.shape[1]
    ):
        raise ValueError("Choose distinct existing columns")
    result = x.copy()
    result[:, columns] *= -1 if reverse else 0
    return result
