import argparse
from typing import Any

import gymnasium as gym
from yaml import safe_load

from stable_baselines3 import A2C, PPO, SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.base_class import BaseAlgorithm

ALGORITHMS: dict[Any, BaseAlgorithm] = {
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

    config["algorithm"]["gamma"] = config["algorithm"].pop("discount_factor")
    config["algorithm"]["n_steps"] = config["algorithm"].pop("steps_per_rollout")
    config["algorithm"].pop("hidden_layer_sizes")

    config["algorithm"]["clip_range"] = config["algorithm"].pop("clip_coefficient")
    config["algorithm"]["batch_size"] = config["algorithm"].pop("minibatch_size")
    config["algorithm"]["n_epochs"] = config["algorithm"].pop("epochs_per_update")

    config["algorithm"]["buffer_size"] = config["algorithm"].pop("replay_buffer_size")
    config["algorithm"]["tau"] = config["algorithm"].pop("soft_update_coefficient")
    config["algorithm"]["learning_starts"] = config["algorithm"].pop("random_exploration_steps")

    env = make_vec_env(
        env_id=config["environment"]["id"],
        n_envs=config["environment"]["number_of_environments"],
        vec_env_cls=SubprocVecEnv,
    )

    model = ALGORITHMS[args.algo]("MlpPolicy", env, **config["algorithm"], device="cpu", gradient_steps=-1)

    model.learn(total_timesteps=config["training"]["total_timesteps"], progress_bar=True)

    model.save(config["training"]["checkpoint_path"])

    env.close()


if __name__ == "__main__":
    main()
