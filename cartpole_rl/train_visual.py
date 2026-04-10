from __future__ import annotations

import gymnasium as gym
import numpy as np

from cartpole_rl.q_learning import (
    QLearningConfig,
    choose_action,
    create_q_table,
    discretize_observation,
)


def run_episode(
    env: gym.Env,
    q_table: np.ndarray,
    config: QLearningConfig,
    epsilon: float,
    rng: np.random.Generator,
    seed: int,
) -> float:
    observation, _ = env.reset(seed=seed)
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
            return total_reward


def main() -> None:
    config = QLearningConfig()
    episode_count = 2_000
    render_interval = 100
    rng = np.random.default_rng(seed=42)

    train_env = gym.make("CartPole-v1")
    q_table = create_q_table(config, train_env.action_space.n)
    epsilon = config.epsilon_start
    rewards: list[float] = []

    try:
        for episode in range(1, episode_count + 1):
            render_this_episode = episode % render_interval == 0
            env = gym.make("CartPole-v1", render_mode="human") if render_this_episode else train_env

            try:
                total_reward = run_episode(
                    env=env,
                    q_table=q_table,
                    config=config,
                    epsilon=epsilon,
                    rng=rng,
                    seed=episode,
                )
            finally:
                if render_this_episode:
                    env.close()

            epsilon = max(config.epsilon_end, epsilon * config.epsilon_decay)
            rewards.append(total_reward)
            mean_reward_100 = np.mean(rewards[-100:])

            print(
                f"episode={episode}, "
                f"reward={total_reward:.0f}, "
                f"mean_reward_100={mean_reward_100:.1f}, "
                f"epsilon={epsilon:.3f}, "
                f"rendered={render_this_episode}"
            )
    finally:
        train_env.close()


if __name__ == "__main__":
    main()

