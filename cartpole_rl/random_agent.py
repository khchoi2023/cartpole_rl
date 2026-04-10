from __future__ import annotations

import gymnasium as gym


def main() -> None:
    episode_count = 5
    env = gym.make("CartPole-v1")

    try:
        for episode in range(1, episode_count + 1):
            _, _ = env.reset()
            total_reward = 0.0

            while True:
                action = env.action_space.sample()
                _, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward

                if terminated or truncated:
                    break

            print(f"episode={episode}, total_reward={total_reward:.0f}")
    finally:
        env.close()


if __name__ == "__main__":
    main()

