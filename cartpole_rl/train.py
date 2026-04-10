from __future__ import annotations

import pickle
from pathlib import Path

import gymnasium as gym
import numpy as np

from cartpole_rl.q_learning import (
    QLearningConfig,
    choose_action,
    create_q_table,
    discretize_observation,
)


MODEL_PATH = Path("models/q_table.pkl")


def main() -> None:
    config = QLearningConfig()
    episode_count = 10_000
    rng = np.random.default_rng(seed=42)
    env = gym.make("CartPole-v1")
    q_table = create_q_table(config, env.action_space.n)
    epsilon = config.epsilon_start
    rewards: list[float] = []

    try:
        for episode in range(1, episode_count + 1):
            observation, _ = env.reset(seed=episode)
            state = discretize_observation(observation, config)
            total_reward = 0.0

            while True:
                action = choose_action(q_table, state, epsilon, rng)
                next_observation, reward, terminated, truncated, _ = env.step(action)
                next_state = discretize_observation(next_observation, config)

                best_next_q = 0.0 if terminated else np.max(q_table[next_state])
                current_q = q_table[state + (action,)]
                q_table[state + (action,)] = current_q + config.learning_rate * (
                    reward + config.discount_factor * best_next_q - current_q
                )

                state = next_state
                total_reward += reward

                if terminated or truncated:
                    break

            epsilon = max(config.epsilon_end, epsilon * config.epsilon_decay)
            rewards.append(total_reward)

            if episode % 100 == 0:
                mean_reward = np.mean(rewards[-100:])
                print(
                    f"episode={episode}, "
                    f"mean_reward_100={mean_reward:.1f}, "
                    f"epsilon={epsilon:.3f}"
                )
    finally:
        env.close()

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as file:
        pickle.dump({"config": config, "q_table": q_table}, file)

    print(f"saved_model={MODEL_PATH}")


if __name__ == "__main__":
    main()
