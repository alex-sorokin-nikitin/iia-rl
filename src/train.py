import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import SubprocVecEnv


def make_env(rank):
    return lambda: gym.make(
        "Humanoid-v5", exclude_current_positions_from_observation=False
    )


def main():
    env = SubprocVecEnv([make_env(i) for i in range(11)])

    model = SAC(
        policy="MlpPolicy",
        env=env,
        gradient_steps=-1,
        device="cuda",
        seed=2026,
    )

    model.learn(total_timesteps=10**6, progress_bar=True)

    model.save("config/sac.zip")

    env.close()


if __name__ == "__main__":
    main()
