from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QLearningConfig:
    buckets: tuple[int, int, int, int] = (6, 12, 6, 12)
    lower_bounds: tuple[float, float, float, float] = (-2.4, -3.0, -0.2095, -3.5)
    upper_bounds: tuple[float, float, float, float] = (2.4, 3.0, 0.2095, 3.5)
    learning_rate: float = 0.1
    discount_factor: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.999


def create_q_table(config: QLearningConfig, action_count: int) -> np.ndarray:
    return np.zeros((*config.buckets, action_count), dtype=np.float32)


def discretize_observation(
    observation: np.ndarray,
    config: QLearningConfig,
) -> tuple[int, int, int, int]:
    clipped = np.clip(observation, config.lower_bounds, config.upper_bounds)
    ratios = (
        (clipped - np.array(config.lower_bounds))
        / (np.array(config.upper_bounds) - np.array(config.lower_bounds))
    )
    bucket_indexes = (ratios * (np.array(config.buckets) - 1)).astype(int)
    return tuple(bucket_indexes)


def choose_action(
    q_table: np.ndarray,
    state: tuple[int, int, int, int],
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(q_table.shape[-1]))
    return int(np.argmax(q_table[state]))
