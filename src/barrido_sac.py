import os

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch

from iia_rl.algorithms import SAC

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ------------------------------------------------------------------ settings
ENVIRONMENT_ID = (
    "Humanoid-v5"  # SAC needs a continuous action space (CartPole will not work)
)
NUMBER_OF_ENVIRONMENTS = 16
TOTAL_TIMESTEPS = 20_000  # same environment-step budget for every grid cell
REPLAY_BUFFER_SIZE = 50_000
RANDOM_EXPLORATION_STEPS = 1_000
RUNS_PER_GRID_CELL = 1  # increase to average over several random initializations
# Score = mean return over the last fraction of the training steps.
FINAL_FRACTION_OF_STEPS_TO_AVERAGE = 0.1

# The two hyperparameters to scan (5 values each): rows and columns of the grid.
LEARNING_RATES = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
SOFT_UPDATE_COEFFICIENTS = [0.001, 0.005, 0.01, 0.02, 0.05]

OUTPUT_IMAGE_PATH = "results/sac_hyperparameter_scan.png"
OUTPUT_RESULTS_PATH = "results/sac_hyperparameter_scan.npy"


def run_single_training(
    learning_rate: float, soft_update_coefficient: float, seed: int
) -> float:
    """Train one SAC agent and return its final score (mean recent episode return)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    environment = gym.make_vec(
        ENVIRONMENT_ID,
        num_envs=NUMBER_OF_ENVIRONMENTS,
        vectorization_mode=gym.VectorizeMode.ASYNC,
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
    )
    model = SAC(
        environment,
        learning_rate=learning_rate,
        soft_update_coefficient=soft_update_coefficient,
        replay_buffer_size=REPLAY_BUFFER_SIZE,
        random_exploration_steps=RANDOM_EXPLORATION_STEPS,
    )
    mean_episode_return_per_step = model.train(total_timesteps=TOTAL_TIMESTEPS)
    environment.close()

    number_of_final_steps = max(
        1, int(len(mean_episode_return_per_step) * FINAL_FRACTION_OF_STEPS_TO_AVERAGE)
    )
    final_returns = mean_episode_return_per_step[-number_of_final_steps:]
    # nanmean would warn on an all-NaN slice (no episode ever finished), so check first
    return (
        float("nan")
        if np.all(np.isnan(final_returns))
        else float(np.nanmean(final_returns))
    )


def plot_grid(scores: np.ndarray) -> None:
    figure, axes = plt.subplots(figsize=(7, 6))
    image = axes.imshow(scores, cmap="viridis", origin="lower")

    axes.set_xticks(range(len(SOFT_UPDATE_COEFFICIENTS)))
    axes.set_xticklabels([f"{value:g}" for value in SOFT_UPDATE_COEFFICIENTS])
    axes.set_yticks(range(len(LEARNING_RATES)))
    axes.set_yticklabels([f"{value:g}" for value in LEARNING_RATES])
    axes.set_xlabel("Soft update coefficient")
    axes.set_ylabel("Learning rate")
    axes.set_title(f"SAC on {ENVIRONMENT_ID}: final mean episode return")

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
        (len(LEARNING_RATES), len(SOFT_UPDATE_COEFFICIENTS)), np.nan, dtype=np.float32
    )
    total_runs = scores.size * RUNS_PER_GRID_CELL
    completed_runs = 0

    for row_index, learning_rate in enumerate(LEARNING_RATES):
        for column_index, soft_update_coefficient in enumerate(
            SOFT_UPDATE_COEFFICIENTS
        ):
            scores_for_this_cell = []
            for seed in range(RUNS_PER_GRID_CELL):
                completed_runs += 1
                print(
                    f"\n[run {completed_runs}/{total_runs}] "
                    f"learning_rate={learning_rate:g}, "
                    f"soft_update_coefficient={soft_update_coefficient:g}, seed={seed}"
                )
                scores_for_this_cell.append(
                    run_single_training(learning_rate, soft_update_coefficient, seed)
                )
            scores[row_index, column_index] = np.nanmean(scores_for_this_cell)

    np.save(OUTPUT_RESULTS_PATH, scores)
    plot_grid(scores)
