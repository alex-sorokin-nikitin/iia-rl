"""Grid scan of hyperparameters for PPO, A2C or SAC.

Examples:
    python hyperparameter_scan.py --algorithm ppo --env-id CartPole-v1 --scan learning_rate clip_range
    python hyperparameter_scan.py --algorithm sac --scan learning_rate --env-id Pendulum-v1
    python hyperparameter_scan.py --algorithm a2c --env-id CartPole-v1   # scans every hyperparameter
"""

import argparse
import itertools
import math
import warnings
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

ALGORITHM_NAMES = ("ppo", "a2c", "sac")
# A full scan of many hyperparameters multiplies the number of runs; warn above this size.
RUN_COUNT_WARNING_THRESHOLD = 200


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hyperparameter grid scan for PPO, A2C or SAC."
    )
    parser.add_argument(
        "--algorithm",
        required=True,
        choices=ALGORITHM_NAMES,
        help="algorithm to scan",
    )
    parser.add_argument(
        "--scan",
        nargs="*",
        default=None,
        metavar="HYPERPARAMETER",
        help="hyperparameters to scan (their values come from the config file). "
        "Every other hyperparameter is fixed to its default from the config file. "
        "If omitted, every hyperparameter is scanned.",
    )
    parser.add_argument(
        "--env-id",
        required=True,
        metavar="ENVIRONMENT_ID",
        help="Gymnasium environment id to train on (e.g. CartPole-v1 or Pendulum-v1)",
    )
    parser.add_argument(
        "--config",
        default="config_hpscan.yaml",
        help="path of the YAML configuration file (default: config_hpscan.yaml)",
    )
    return parser.parse_args()


def get_algorithm_class(algorithm_name: str):
    # Imported lazily so that --help and argument validation work without the package.
    from iia_rl import algorithms

    return getattr(algorithms, algorithm_name.upper())


def run_single_training(
    algorithm_class,
    environment_id: str,
    environment_configuration: dict,
    hyperparameters: dict,
    total_timesteps: int,
    final_fraction_to_average: float,
    seed: int,
) -> float:
    """Train one agent and return its final score (mean recent episode return)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    environment = gym.make_vec(
        environment_id,
        num_envs=environment_configuration["number_of_environments"],
        vectorization_mode=environment_configuration["vectorization_mode"],
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
    )
    model = algorithm_class(environment, **hyperparameters)
    # PPO and A2C return one value per update, SAC one value per vectorized step;
    # in all cases the mean recent episode return is logged once per entry.
    logged_returns = model.train(
        total_timesteps=total_timesteps,
        show_plot=False,
        seed=seed,
    )
    environment.close()

    number_of_final_entries = max(
        1, int(len(logged_returns) * final_fraction_to_average)
    )
    final_returns = logged_returns[-number_of_final_entries:]
    return safe_nanmean(final_returns)


def safe_nanmean(values) -> float:
    """Mean that ignores NaN and returns NaN (without a warning) if everything is NaN."""
    values = np.asarray(values, dtype=np.float64)
    return float("nan") if np.all(np.isnan(values)) else float(np.nanmean(values))


def format_value(value) -> str:
    return f"{value:g}" if isinstance(value, (int, float)) else str(value)


def run_scan(
    algorithm_class,
    environment_id: str,
    configuration: dict,
    scanned_names: list[str],
    scanned_values: list[list],
) -> np.ndarray:
    """Run every combination of the scanned values; returns an array with one axis per scanned hyperparameter."""
    scan_settings = configuration["scan"]
    runs_per_grid_cell = scan_settings["runs_per_grid_cell"]

    grid_shape = tuple(len(values) for values in scanned_values)
    scores = np.full(grid_shape, np.nan, dtype=np.float32)
    total_runs = scores.size * runs_per_grid_cell
    completed_runs = 0

    for grid_index in np.ndindex(*grid_shape):
        # Start from the defaults and overwrite the scanned hyperparameters for this grid cell.
        hyperparameters = dict(configuration["defaults"])
        for axis, name in enumerate(scanned_names):
            hyperparameters[name] = scanned_values[axis][grid_index[axis]]
        description = ", ".join(
            f"{name}={format_value(hyperparameters[name])}" for name in scanned_names
        )

        scores_for_this_cell = []
        for seed in range(runs_per_grid_cell):
            completed_runs += 1
            print(f"\n[run {completed_runs}/{total_runs}] {description}, seed={seed}")
            try:
                score = run_single_training(
                    algorithm_class,
                    environment_id,
                    configuration["environment"],
                    hyperparameters,
                    scan_settings["total_timesteps"],
                    scan_settings["final_fraction_to_average"],
                    seed,
                )
            except (AssertionError, ValueError) as error:
                # e.g. a minibatch size that does not divide the number of transitions per update
                print(f"  skipped invalid configuration: {error}")
                score = float("nan")
            scores_for_this_cell.append(score)
        scores[grid_index] = safe_nanmean(scores_for_this_cell)
    return scores


def reduce_with_maximum(
    scores: np.ndarray, axes_to_reduce: tuple[int, ...]
) -> np.ndarray:
    """Best score over the given axes (ignoring NaN)."""
    if not axes_to_reduce:
        return scores
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN slices
        return np.nanmax(scores, axis=axes_to_reduce)


def plot_bar_chart(scores, scanned_names, scanned_values, title, image_path) -> None:
    """One scanned hyperparameter: a bar per value."""
    figure, axes = plt.subplots(figsize=(7, 5))
    positions = range(len(scanned_values[0]))
    bars = axes.bar(positions, np.nan_to_num(scores, nan=0.0))
    axes.set_xticks(list(positions))
    axes.set_xticklabels([format_value(value) for value in scanned_values[0]])
    axes.set_xlabel(scanned_names[0])
    axes.set_ylabel("Mean episode return")
    axes.set_title(title)
    axes.bar_label(
        bars, labels=["nan" if np.isnan(score) else f"{score:.0f}" for score in scores]
    )
    figure.tight_layout()
    figure.savefig(image_path, dpi=150)


def plot_heatmaps(scores, scanned_names, scanned_values, title, image_path) -> None:
    """Two or more scanned hyperparameters: one heatmap for every pair.

    When more than two hyperparameters are scanned, each cell of a pair's heatmap shows the
    best score over all values of the remaining hyperparameters.
    """
    number_of_scanned = len(scanned_names)
    pairs = list(itertools.combinations(range(number_of_scanned), 2))
    number_of_columns = math.ceil(math.sqrt(len(pairs)))
    number_of_rows = math.ceil(len(pairs) / number_of_columns)
    figure, axes_grid = plt.subplots(
        number_of_rows,
        number_of_columns,
        figsize=(4.5 * number_of_columns + 1.5, 4.0 * number_of_rows),
        squeeze=False,
        constrained_layout=True,
    )

    # One shared color scale so that the heatmaps can be compared with each other.
    finite_scores = scores[np.isfinite(scores)]
    color_minimum, color_maximum = (
        (finite_scores.min(), finite_scores.max()) if finite_scores.size else (0.0, 1.0)
    )
    midpoint = (color_minimum + color_maximum) / 2

    for axes, (first_axis, second_axis) in zip(axes_grid.ravel(), pairs):
        other_axes = tuple(
            axis
            for axis in range(number_of_scanned)
            if axis not in (first_axis, second_axis)
        )
        matrix = reduce_with_maximum(scores, other_axes)  # rows: first, columns: second
        image = axes.imshow(
            matrix,
            cmap="viridis",
            origin="lower",
            vmin=color_minimum,
            vmax=color_maximum,
        )
        axes.set_xticks(range(len(scanned_values[second_axis])))
        axes.set_xticklabels(
            [format_value(v) for v in scanned_values[second_axis]], fontsize=8
        )
        axes.set_yticks(range(len(scanned_values[first_axis])))
        axes.set_yticklabels(
            [format_value(v) for v in scanned_values[first_axis]], fontsize=8
        )
        axes.set_xlabel(scanned_names[second_axis])
        axes.set_ylabel(scanned_names[first_axis])

        # print the score inside every cell, in a color that stays readable
        for row_index in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                score = matrix[row_index, column_index]
                axes.text(
                    column_index,
                    row_index,
                    "nan" if np.isnan(score) else f"{score:.0f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="black" if score > midpoint else "white",
                )

    for unused_axes in axes_grid.ravel()[len(pairs) :]:
        unused_axes.axis("off")

    suffix = " (best over the other hyperparameters)" if number_of_scanned > 2 else ""
    figure.suptitle(title + suffix)
    figure.colorbar(image, ax=axes_grid, label="Mean episode return")
    figure.savefig(image_path, dpi=150)


def report_best_hyperparameters(
    scores, scanned_names, scanned_values, defaults, algorithm_name, output_path
) -> None:
    if np.all(np.isnan(scores)):
        print(
            "\nNo run produced a score (no episode ever finished, or every configuration was invalid)."
        )
        return

    best_index = np.unravel_index(np.nanargmax(scores), scores.shape)
    best_score = float(scores[best_index])
    best_hyperparameters = dict(defaults)
    for axis, name in enumerate(scanned_names):
        best_hyperparameters[name] = scanned_values[axis][best_index[axis]]

    print(
        f"\n=== Best {algorithm_name.upper()} hyperparameters (mean episode return {best_score:.1f}) ==="
    )
    for name, value in best_hyperparameters.items():
        origin = "scanned" if name in scanned_names else "default"
        print(f"  {name}: {value}  ({origin})")

    with open(output_path, "w") as output_file:
        yaml.safe_dump(
            {
                "algorithm": algorithm_name,
                "best_score": best_score,
                "hyperparameters": best_hyperparameters,
                "scanned_values": dict(zip(scanned_names, scanned_values)),
            },
            output_file,
            sort_keys=False,
        )
    print(f"\nSaved to {output_path}")


def validate_environment(algorithm_name: str, environment_id: str) -> None:
    """Fail fast (before any training) if the environment cannot be used with the algorithm."""
    environment = gym.make(environment_id)  # raises immediately for an unknown id
    is_continuous = isinstance(environment.action_space, gym.spaces.Box)
    environment.close()
    if algorithm_name == "sac" and not is_continuous:
        raise SystemExit(
            f"SAC needs a continuous (Box) action space, but {environment_id} is not continuous."
        )


def main() -> None:
    arguments = parse_arguments()
    with open(Path("config") / arguments.config) as configuration_file:
        full_configuration = yaml.safe_load(configuration_file)
    configuration = full_configuration[arguments.algorithm]
    environment_id = arguments.env_id
    validate_environment(arguments.algorithm, environment_id)

    # Which hyperparameters to scan: the ones named on the command line, or all of them.
    available_names = list(configuration["values"])
    if arguments.scan:
        scanned_names = list(
            dict.fromkeys(arguments.scan)
        )  # drop duplicates, keep order
        unknown_names = [name for name in scanned_names if name not in available_names]
        if unknown_names:
            raise SystemExit(
                f"Unknown hyperparameter(s) for {arguments.algorithm}: {unknown_names}. "
                f"Available: {available_names}"
            )
    else:
        scanned_names = available_names
    scanned_values = [configuration["values"][name] for name in scanned_names]

    number_of_runs = int(np.prod([len(values) for values in scanned_values]))
    number_of_runs *= configuration["scan"]["runs_per_grid_cell"]
    print(
        f"Scanning {scanned_names} for {arguments.algorithm.upper()}: {number_of_runs} training runs"
    )
    if number_of_runs > RUN_COUNT_WARNING_THRESHOLD:
        print(
            "WARNING: this is a large number of runs; consider scanning fewer hyperparameters with --scan."
        )

    # One output folder per algorithm and environment, so that scans on different environments
    # do not overwrite each other ("/" in ids such as "ALE/Pong-v5" is replaced).
    output_directory = (
        Path(full_configuration["output_directory"])
        / arguments.algorithm
        / environment_id.replace("/", "_")
    )
    output_directory.mkdir(parents=True, exist_ok=True)

    scores = run_scan(
        get_algorithm_class(arguments.algorithm),
        environment_id,
        configuration,
        scanned_names,
        scanned_values,
    )

    title = (
        f"{arguments.algorithm.upper()} on {environment_id}: final mean episode return"
    )
    image_path = output_directory / "scan_plot.png"
    if len(scanned_names) == 1:
        plot_bar_chart(scores, scanned_names, scanned_values, title, image_path)
    else:
        plot_heatmaps(scores, scanned_names, scanned_values, title, image_path)

    report_best_hyperparameters(
        scores,
        scanned_names,
        scanned_values,
        configuration["defaults"],
        arguments.algorithm,
        output_directory / "best_hyperparameters.yaml",
    )
    plt.show()


if __name__ == "__main__":
    main()
