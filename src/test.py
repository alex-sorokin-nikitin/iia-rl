import argparse
from pathlib import Path
from typing import Any

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")  # the figure is only saved to a file, never shown
import matplotlib.pyplot as plt
import numpy as np
from yaml import safe_load

from iia_rl.algorithms import A2C, PPO, SAC, Algorithm

ALGORITHMS: dict[Any, Algorithm] = {
    "a2c": A2C,
    "ppo": PPO,
    "sac": SAC,
}

NUMBER_OF_TEST_EPISODES = 10
REWARDS_PATH = "test_rewards.npy"  # the vector with the reward of every step
PLOT_PATH = "test_rewards.png"

parser = argparse.ArgumentParser(description="Training RL Agent")
parser.add_argument("--algorithm", type=str, choices=["a2c", "ppo", "sac"])
parser.add_argument("--config", type=str)

args = parser.parse_args()

with open(f"config/{args.algorithm}/{args.config}.yaml") as file:
    config = safe_load(file)

env = gym.make_vec(
    config["environment"]["id"],
    num_envs=1,
    vectorization_mode=gym.VectorizeMode.SYNC,
    vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
)

model = ALGORITHMS[args.algorithm](env, **config["algorithm"])
model.load(path=config["training"]["checkpoint_path"])

episode_rewards = []  # one array of per-step rewards for every test episode
for episode_index in range(NUMBER_OF_TEST_EPISODES):
    obs, _ = env.reset()
    step_rewards = []
    done = False
    while not done:
        action = model.act(
            obs, deterministic=True
        )  # single action: shape (action_dim,)
        # The vector env expects a batch of actions: shape (num_envs, action_dim)
        obs, reward, terminated, truncated, _ = env.step(np.asarray([action]))
        step_rewards.append(float(reward[0]))
        done = bool(terminated[0] or truncated[0])
    episode_rewards.append(np.asarray(step_rewards, dtype=np.float32))
    print(
        f"Episode {episode_index + 1}/{NUMBER_OF_TEST_EPISODES}: "
        f"return {episode_rewards[-1].sum():.1f} over {len(step_rewards)} steps"
    )

env.close()

test_results = Path(f"test_results/{args.algorithm}/{env.spec.id}")
test_results.mkdir(parents=True, exist_ok=True)

# Episodes can end at different steps (e.g. the humanoid falls over), so shorter episodes
# are padded with NaN up to the longest one. The statistics below ignore the NaN padding,
# which means that late steps are averaged over fewer episodes.
longest_episode_length = max(len(rewards) for rewards in episode_rewards)
reward_matrix = np.full(
    (NUMBER_OF_TEST_EPISODES, longest_episode_length), np.nan, dtype=np.float32
)
for episode_index, rewards in enumerate(episode_rewards):
    reward_matrix[episode_index, : len(rewards)] = rewards

episode_returns = np.array([rewards.sum() for rewards in episode_rewards])
print(
    f"Return over {NUMBER_OF_TEST_EPISODES} episodes: "
    f"{episode_returns.mean():.1f} +/- {episode_returns.std():.1f}"
)

# ---- save the reward vectors (one row per episode, NaN after the episode ended)
np.save(test_results / REWARDS_PATH, reward_matrix)
print(f"Saved the rewards to {REWARDS_PATH} (shape {reward_matrix.shape})")

# ---- save the plot: mean reward per step with a band of one standard deviation
mean_rewards = np.nanmean(reward_matrix, axis=0)
standard_deviation_rewards = np.nanstd(reward_matrix, axis=0)
steps = np.arange(1, longest_episode_length + 1)

figure, axes = plt.subplots(figsize=(9, 5))
axes.plot(steps, mean_rewards, label="Mean reward")
axes.fill_between(
    steps,
    mean_rewards - standard_deviation_rewards,
    mean_rewards + standard_deviation_rewards,
    alpha=0.3,
    label="± 1 standard deviation",
)
axes.set_xlabel("Step")
axes.set_ylabel("Reward per step")
axes.set_title(
    f"Test over {NUMBER_OF_TEST_EPISODES} episodes: "
    f"return {episode_returns.mean():.1f} ± {episode_returns.std():.1f}"
)
axes.grid(True, alpha=0.3)
axes.legend()
figure.tight_layout()
figure.savefig(test_results / PLOT_PATH, dpi=150)
print(f"Saved the reward plot to {PLOT_PATH}")
