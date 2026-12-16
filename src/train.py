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
    parser.add_argument("--sb3", action="store_true")

    args = parser.parse_args()

    with open(f"config/{args.algo}/config_train.yaml") as file:
        config = safe_load(file)

    config["algorithm"]["hidden_layer_sizes"] = tuple(
        config["algorithm"]["hidden_layer_sizes"]
    )

    env = gym.make_vec(
        config["environment"]["id"],
        num_envs=config["environment"]["number_of_environments"],
        vectorization_mode=config["environment"]["vectorization_mode"],
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
    )

    model = ALGORITHMS[args.algo](env, **config["algorithm"])

    model.train(total_timesteps=config["training"]["total_timesteps"])

    model.save(config["training"]["checkpoint_path"])

    env.close()


if __name__ == "__main__":
    main()
