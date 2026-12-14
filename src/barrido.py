import os

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch

from iia_rl.algorithms import PPO

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ------------------------------------------------------------------ settings
ENVIRONMENT_ID = "Humanoid-v5"  # swap for "Humanoid-v5" if you have the compute budget
NUMBER_OF_ENVIRONMENTS = 16
STEPS_PER_ROLLOUT = 512
MINIBATCH_SIZE = 256
TOTAL_TIMESTEPS = 10**5
RUNS_PER_GRID_CELL = 1  # increase to average over several random initializations
FINAL_UPDATES_TO_AVERAGE = 5  # score = mean return over the last few updates

# The two hyperparameters to scan (5 values each): rows and columns of the grid.
LEARNING_RATES = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
CLIP_COEFFICIENTS = [0.05, 0.1, 0.2, 0.3, 0.4]

OUTPUT_IMAGE_PATH = "results/hyperparameter_plot.png"
OUTPUT_RESULTS_PATH = "results/hyperparameter_scan.npy"


def run_single_training(
    learning_rate: float, clip_coefficient: float, seed: int
) -> float:
    """Train one PPO agent and return its final score (mean recent episode return)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    environment = gym.make_vec(
        ENVIRONMENT_ID,
        num_envs=NUMBER_OF_ENVIRONMENTS,
        vectorization_mode=gym.VectorizeMode.ASYNC,
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
    )
    model = PPO(
        environment,
        learning_rate=learning_rate,
        clip_coefficient=clip_coefficient,
        steps_per_rollout=STEPS_PER_ROLLOUT,
        minibatch_size=MINIBATCH_SIZE,
    )
    mean_episode_return_per_update = model.train(total_timesteps=TOTAL_TIMESTEPS)
    environment.close()

    final_returns = mean_episode_return_per_update[-FINAL_UPDATES_TO_AVERAGE:]
    # nanmean: early updates can be NaN if no episode has finished yet
    return (
        float(np.nanmean(final_returns))
        if not np.all(np.isnan(final_returns))
        else float("nan")
    )


def plot_grid(scores: np.ndarray) -> None:
    figure, axes = plt.subplots(figsize=(7, 6))
    image = axes.imshow(scores, cmap="viridis", origin="lower")

    axes.set_xticks(range(len(CLIP_COEFFICIENTS)))
    axes.set_xticklabels([f"{value:g}" for value in CLIP_COEFFICIENTS])
    axes.set_yticks(range(len(LEARNING_RATES)))
    axes.set_yticklabels([f"{value:g}" for value in LEARNING_RATES])
    axes.set_xlabel("Clip coefficient")
    axes.set_ylabel("Learning rate")
    axes.set_title(f"PPO on {ENVIRONMENT_ID}: final mean episode return")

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
    scores = np.zeros(
        (len(LEARNING_RATES), len(CLIP_COEFFICIENTS)),
        dtype=np.float32,
    )
    total_runs = scores.size * RUNS_PER_GRID_CELL
    completed_runs = 0

    for row_index, learning_rate in enumerate(LEARNING_RATES):
        for column_index, clip_coefficient in enumerate(CLIP_COEFFICIENTS):
            scores_for_this_cell = []
            for seed in range(RUNS_PER_GRID_CELL):
                completed_runs += 1
                print(
                    f"\n[run {completed_runs}/{total_runs}] "
                    f"learning_rate={learning_rate:g}, clip_coefficient={clip_coefficient:g}, seed={seed}"
                )
                scores_for_this_cell.append(
                    run_single_training(learning_rate, clip_coefficient, seed)
                )
            scores[row_index, column_index] = np.nanmean(scores_for_this_cell)

    np.save(OUTPUT_RESULTS_PATH, scores)
    plot_grid(scores)
