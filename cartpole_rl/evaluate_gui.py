from __future__ import annotations

import pickle
from pathlib import Path

import gymnasium as gym
import numpy as np

from cartpole_rl.q_learning import discretize_observation


MODEL_PATH = Path("models/q_table.pkl")


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH} not found. Run `python -m cartpole_rl.train` first."
        )

    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)

    config = model["config"]
    q_table = model["q_table"]
    episode_count = 3
    env = gym.make("CartPole-v1", render_mode="human")
    rewards: list[float] = []

    try:
        for episode in range(1, episode_count + 1):
            observation, _ = env.reset(seed=20_000 + episode)
            total_reward = 0.0

            while True:
                state = discretize_observation(observation, config)
                action = int(np.argmax(q_table[state]))
                observation, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward

                if terminated or truncated:
                    break

            rewards.append(total_reward)
            print(f"episode={episode}, total_reward={total_reward:.0f}")
    finally:
        env.close()

    print(f"mean_reward={np.mean(rewards):.1f}")


if __name__ == "__main__":
    main()

