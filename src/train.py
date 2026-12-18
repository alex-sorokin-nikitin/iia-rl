import argparse
from typing import Any

import gymnasium as gym
from yaml import safe_load

from iia_rl.algorithms import A2C, PPO, SAC, Algorithm

ALGORITHMS: dict[Any, Algorithm] = {
    "a2c": A2C,
    "ppo": PPO,
    "sac": SAC,
}


def main():
    parser = argparse.ArgumentParser(description="Training RL Agent")
    parser.add_argument("--algo", type=str, choices=["a2c", "ppo", "sac"])

    args = parser.parse_args()

    with open(f"config/{args.algo}/config_train.yaml") as file:
        config = safe_load(file)

    id = config["environment"].pop("id")
    num_envs = config["environment"].pop("number_of_environments")
    vectorization_mode = config["environment"].pop("vectorization_mode")
    env = gym.make_vec(
        id=id,
        num_envs=num_envs,
        vectorization_mode=vectorization_mode,
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
        **config["environment"]
    )

    model = ALGORITHMS[args.algo](env, **config["algorithm"])

    model.train(
        total_timesteps=config["training"]["total_timesteps"],
        seed=config["training"]["seed"],
        reward_threshold=2000,
        show_plot=True,
    )

    model.save(config["training"]["checkpoint_path"])

    env.close()


if __name__ == "__main__":
    main()
