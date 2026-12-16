import argparse
from typing import Any

import gymnasium as gym
import numpy as np
from yaml import safe_load

from iia_rl.algorithms import A2C, PPO, SAC, Algorithm

ALGORITHMS: dict[Any, Algorithm] = {
    "a2c": A2C,
    "ppo": PPO,
    "sac": SAC,
}

parser = argparse.ArgumentParser(description="Training RL Agent")
parser.add_argument("--algo", type=str, choices=["a2c", "ppo", "sac"])
parser.add_argument("--sb3", action="store_true")

args = parser.parse_args()

with open(f"config/{args.algo}/config_test.yaml") as file:
    config = safe_load(file)

config["algorithm"]["hidden_layer_sizes"] = tuple(
    config["algorithm"]["hidden_layer_sizes"]
)

env = gym.make_vec(
    config["environment"]["id"],
    num_envs=1,
    vectorization_mode=gym.VectorizeMode.SYNC,
    vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
    render_mode="human",
)

model = ALGORITHMS[args.algo](env, **config["algorithm"])
model.load(path=config["testing"]["checkpoint_path"])

obs, _ = env.reset(seed=config["testing"]["seed"])
done = False

while not done:
    action = model.act(obs, deterministic=True)
    new_obs, reward, terminated, truncated, _ = env.step(np.asarray([action]))
    done = terminated or truncated
    obs = new_obs

env.close()
