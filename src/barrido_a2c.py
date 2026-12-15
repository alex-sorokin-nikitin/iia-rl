import os

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch

from iia_rl.algorithms import A2C

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ------------------------------------------------------------------ settings
ENVIRONMENT_ID = "Ant-v5"  # swap for "Humanoid-v5" if you have the compute budget
NUMBER_OF_ENVIRONMENTS = 16
TOTAL_TIMESTEPS = 5*10**4  # same environment-step budget for every grid cell
RUNS_PER_GRID_CELL = 3  # increase to average over several random initializations
# Score = mean return over the last fraction of the updates. A fraction (not a fixed
# number of updates) keeps the comparison fair, because steps_per_rollout changes how
# many updates fit into the same TOTAL_TIMESTEPS.
FINAL_FRACTION_OF_UPDATES_TO_AVERAGE = 0.1

# The two hyperparameters to scan (5 values each): rows and columns of the grid.
LEARNING_RATES = [1e-4, 3e-4, 7e-4, 2e-3, 5e-3]
STEPS_PER_ROLLOUT_VALUES = [4, 8, 16, 32, 64]

OUTPUT_IMAGE_PATH = "a2c_hyperparameter_scan.png"
OUTPUT_RESULTS_PATH = "a2c_hyperparameter_scan.npy"


def run_single_training(
    learning_rate: float, steps_per_rollout: int, seed: int
) -> float:
    """Train one A2C agent and return its final score (mean recent episode return)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    environment = gym.make_vec(
        ENVIRONMENT_ID,
        num_envs=NUMBER_OF_ENVIRONMENTS,
        vectorization_mode=gym.VectorizeMode.ASYNC,
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
    )
    model = A2C(
        environment,
        learning_rate=learning_rate,
        steps_per_rollout=steps_per_rollout,
        hidden_layer_sizes=(64, 64),
    )
    mean_episode_return_per_update = model.train(total_timesteps=TOTAL_TIMESTEPS)
    environment.close()

    number_of_final_updates = max(
        1,
        int(len(mean_episode_return_per_update) * FINAL_FRACTION_OF_UPDATES_TO_AVERAGE),
    )
    final_returns = mean_episode_return_per_update[-number_of_final_updates:]
    # nanmean would warn on an all-NaN slice (no episode ever finished), so check first
    return (
        float("nan")
        if np.all(np.isnan(final_returns))
        else float(np.nanmean(final_returns))
    )


def plot_grid(scores: np.ndarray) -> None:
    figure, axes = plt.subplots(figsize=(7, 6))
    image = axes.imshow(scores, cmap="viridis", origin="lower")

    axes.set_xticks(range(len(STEPS_PER_ROLLOUT_VALUES)))
    axes.set_xticklabels([f"{value:g}" for value in STEPS_PER_ROLLOUT_VALUES])
    axes.set_yticks(range(len(LEARNING_RATES)))
    axes.set_yticklabels([f"{value:g}" for value in LEARNING_RATES])
    axes.set_xlabel("Steps per rollout")
    axes.set_ylabel("Learning rate")
    axes.set_title(f"A2C on {ENVIRONMENT_ID}: final mean episode return")

    # print the score inside every cell, in a color that stays readable
    finite_scores = scores[np.isfinite(scores)]
    midpoint = (
        (finite_scores.min() + finite_scores.max()) / 2 if finite_scores.size else 0.0
    )
    for row_index in range(scores.shape[0]):
        for column_index in range(scores.shape[1]):
            score = scores[row_index, column_index]
            text_color = "black" if score > midpoint else "white"
            axes.text(
                column_index,
                row_index,
                "nan" if np.isnan(score) else f"{score:.0f}",
                ha="center",
                va="center",
                color=text_color,
            )

    figure.colorbar(image, ax=axes, label="Mean episode return")
    figure.tight_layout()
    figure.savefig(OUTPUT_IMAGE_PATH, dpi=150)
    plt.show()


if __name__ == "__main__":
    scores = np.full(
        (len(LEARNING_RATES), len(STEPS_PER_ROLLOUT_VALUES)), np.nan, dtype=np.float32
    )
    total_runs = scores.size * RUNS_PER_GRID_CELL
    completed_runs = 0

    for row_index, learning_rate in enumerate(LEARNING_RATES):
        for column_index, steps_per_rollout in enumerate(STEPS_PER_ROLLOUT_VALUES):
            scores_for_this_cell = []
            for seed in range(RUNS_PER_GRID_CELL):
                completed_runs += 1
                print(
                    f"\n[run {completed_runs}/{total_runs}] "
                    f"learning_rate={learning_rate:g}, steps_per_rollout={steps_per_rollout}, seed={seed}"
                )
                scores_for_this_cell.append(
                    run_single_training(learning_rate, steps_per_rollout, seed)
                )
            scores[row_index, column_index] = np.nanmean(scores_for_this_cell)

    np.save(OUTPUT_RESULTS_PATH, scores)
    plot_grid(scores)
