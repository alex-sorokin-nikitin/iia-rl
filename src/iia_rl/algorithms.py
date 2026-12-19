import copy
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal
from torch.nn import functional
from tqdm import tqdm

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# The actor predicts a log standard deviation; clamping it keeps the policy numerically stable.
MINIMUM_LOG_STANDARD_DEVIATION = -20.0
MAXIMUM_LOG_STANDARD_DEVIATION = 2.0

# Live training plot: redraw at most this often, and draw at most this many points.
MINIMUM_SECONDS_BETWEEN_REDRAWS = 0.5
MAXIMUM_PLOTTED_POINTS = 2000


def resolve_network_architecture(policy_kwargs, default_architecture, critic_key):
    """Read `net_arch` from Stable-Baselines3-style `policy_kwargs`.

    `net_arch` is either a list of hidden layer sizes shared by the actor and the critic,
    e.g. [64, 64], or a dict with separate lists, e.g. {"pi": [64, 64], "vf": [128, 128]}.
    Returns (actor_hidden_layer_sizes, critic_hidden_layer_sizes) as tuples.
    """
    remaining_policy_kwargs = dict(policy_kwargs or {})
    network_architecture = remaining_policy_kwargs.pop("net_arch", default_architecture)
    if remaining_policy_kwargs:
        raise ValueError(
            f"Unsupported policy_kwargs {list(remaining_policy_kwargs)}: only 'net_arch' is supported."
        )
    if isinstance(network_architecture, dict):
        unsupported_keys = set(network_architecture) - {"pi", "vf"}
        if unsupported_keys:
            raise ValueError(
                f"Unsupported net_arch keys {sorted(unsupported_keys)}; use 'pi' and 'vf'."
            )
        actor_sizes = network_architecture.get("pi", default_architecture)
        critic_sizes = network_architecture.get("vf", default_architecture)
    else:
        actor_sizes = critic_sizes = network_architecture
    return tuple(actor_sizes), tuple(critic_sizes)


def multilayer_perceptron(
    input_dimension: int,
    output_dimension: int,
    hidden_layer_sizes: tuple[int, ...] = (256, 256),
) -> nn.Sequential:
    layers = []
    previous_layer_size = input_dimension
    for hidden_layer_size in hidden_layer_sizes:
        layers += [nn.Linear(previous_layer_size, hidden_layer_size), nn.Tanh()]
        previous_layer_size = hidden_layer_size
    layers.append(nn.Linear(previous_layer_size, output_dimension))
    return nn.Sequential(*layers)


class Algorithm(ABC):
    @abstractmethod
    def act(self, observation, deterministic: bool = False):
        pass

    @abstractmethod
    def train(self, total_timesteps: int, recent_episode_window: int = 20):
        pass

    @abstractmethod
    def save(self, path):
        pass

    @abstractmethod
    def load(self, path):
        pass


class LiveReturnPlot:
    """Matplotlib window that starts empty and grows as training logs new returns.

    The x-axis (environment timesteps) is logarithmic with base 10 and spans the whole
    training budget from the start, so the curve visibly grows from left to right. To keep
    training fast, the window is redrawn at most every MINIMUM_SECONDS_BETWEEN_REDRAWS and at
    most MAXIMUM_PLOTTED_POINTS points are drawn. Longer logs are subsampled at log-spaced
    positions, which keeps the detail of early training that a log axis stretches out.

    If a reward threshold is given, it is drawn as a horizontal line, and the first timestep
    at which the plotted return reaches it is marked with a vertical line (sample efficiency).
    """

    def __init__(
        self,
        title,
        y_label,
        timesteps_per_entry,
        number_of_entries,
        reward_threshold=None,
    ):
        # Interactive mode lets the figure update while the training loop keeps running.
        plt.ion()
        self.figure, self.axes = plt.subplots(figsize=(8, 5))
        (self.line,) = self.axes.plot([], [], label="Mean return")
        # Logarithmic x-axis: the limits must be positive, so it starts at the first logged timestep.
        first_timestep = max(1, timesteps_per_entry)
        last_timestep = max(
            number_of_entries * timesteps_per_entry, 10 * first_timestep
        )
        self.axes.set_xscale("log")
        self.axes.set_xlim(first_timestep, last_timestep)
        self.axes.set_xlabel("Environment timesteps (log scale)")
        self.axes.set_ylabel(y_label)
        self.axes.set_title(title)
        self.axes.grid(True, alpha=0.3)
        # Environment timestep at which each logged entry was recorded, computed once.
        self.timesteps = np.arange(1, number_of_entries + 1) * timesteps_per_entry

        # Reward threshold: horizontal line now, vertical marker once the curve reaches it.
        self.reward_threshold = reward_threshold
        self.threshold_reached = False
        self.entries_checked_for_threshold = 0
        if reward_threshold is not None:
            self.axes.axhline(
                reward_threshold,
                color="gray",
                linestyle="--",
                label=f"Reward threshold ({reward_threshold:g})",
            )
            self.axes.legend(loc="upper left")

        self.last_redraw_time = 0.0
        plt.show(block=False)

    def _look_for_threshold(self, logged_returns, number_of_entries):
        """Mark the first logged entry that reaches the threshold (only new entries are checked)."""
        new_returns = logged_returns[
            self.entries_checked_for_threshold : number_of_entries
        ]
        with np.errstate(
            invalid="ignore"
        ):  # NaN entries (no finished episode yet) compare as False
            reaching_indices = np.flatnonzero(new_returns >= self.reward_threshold)
        if reaching_indices.size > 0:
            timestep = int(
                self.timesteps[self.entries_checked_for_threshold + reaching_indices[0]]
            )
            self.threshold_reached = True
            self.axes.axvline(
                timestep,
                color="tab:green",
                linestyle="--",
                label=f"Reached at {timestep:,} timesteps",
            )
            self.axes.plot([timestep], [self.reward_threshold], "o", color="tab:green")
            self.axes.legend(loc="upper left")
        self.entries_checked_for_threshold = number_of_entries

    def update(self, logged_returns, number_of_entries, force=False):
        """Add the entries logged so far to the plot (rate limited unless force=True)."""
        current_time = time.monotonic()
        if (
            not force
            and current_time - self.last_redraw_time < MINIMUM_SECONDS_BETWEEN_REDRAWS
        ):
            return
        self.last_redraw_time = current_time

        # Subsample long logs so that the cost of a redraw stays constant. On a log axis the
        # early entries are the ones spread far apart, so pick log-spaced entries (the newest
        # entry is always included) instead of every n-th one.
        if number_of_entries <= MAXIMUM_PLOTTED_POINTS:
            visible_indices = np.arange(number_of_entries)
        else:
            visible_indices = (
                np.unique(
                    np.round(
                        np.geomspace(1, number_of_entries, MAXIMUM_PLOTTED_POINTS)
                    ).astype(np.int64)
                )
                - 1
            )
        visible_timesteps = self.timesteps[visible_indices]
        visible_returns = logged_returns[visible_indices]
        self.line.set_data(visible_timesteps, visible_returns)

        # Fit the y-axis to the data seen so far (entries are NaN until the first episode ends),
        # making sure the threshold line stays visible.
        finite_returns = visible_returns[np.isfinite(visible_returns)]
        if finite_returns.size > 0:
            lowest, highest = finite_returns.min(), finite_returns.max()
            if self.reward_threshold is not None:
                lowest = min(lowest, self.reward_threshold)
                highest = max(highest, self.reward_threshold)
            margin = 0.05 * (highest - lowest) if highest > lowest else 1.0
            self.axes.set_ylim(lowest - margin, highest + margin)

        if self.reward_threshold is not None and not self.threshold_reached:
            self._look_for_threshold(logged_returns, number_of_entries)

        self.figure.canvas.draw_idle()
        self.figure.canvas.flush_events()

    def finish(self, logged_returns, plot_path=None):
        """Draw the final state, save the figure if a path is given, and leave interactive mode.

        The window stays open after this call."""
        self.update(logged_returns, len(logged_returns), force=True)
        if plot_path is not None:
            self.figure.savefig(plot_path, dpi=150)
            print(f"Saved training plot to {plot_path}")
        plt.ioff()


class A2C(Algorithm):
    """Advantage Actor-Critic (synchronous) on a vectorized environment.

    `env` must be a gymnasium VectorEnv created with SAME_STEP autoreset
    (use `make_vectorized_environment`). Supports Discrete actions (categorical
    policy) and Box actions (diagonal Gaussian). All rollout storage is
    preallocated once and reused every update.

    Each update collects `n_steps` steps from every environment,
    computes Generalized Advantage Estimates (GAE), and takes exactly one
    gradient step on the actor and one on the critic using the whole batch.
    Network sizes are set Stable-Baselines3-style via `policy_kwargs={"net_arch": [...]}`.
    """

    def __init__(
        self,
        env: gym.vector.VectorEnv,
        learning_rate: float = 7e-4,
        n_steps: int = 16,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        policy_kwargs: dict | None = None,
        device: str | None = None,
    ):
        # With SAME_STEP autoreset, an environment that finishes an episode is reset
        # immediately inside the same step() call, and the last observation of the
        # finished episode is returned in info["final_obs"]. The rollout code relies on this.
        autoreset_mode_enum = getattr(gym.vector, "AutoresetMode", None)
        autoreset_mode = env.metadata.get("autoreset_mode")
        if autoreset_mode_enum is None or autoreset_mode not in (
            autoreset_mode_enum.SAME_STEP,
            "SameStep",
        ):
            raise ValueError(
                "A2C needs a vector env with SAME_STEP autoreset (gymnasium >= 1.1). "
                "Create it with make_vectorized_environment(...)."
            )

        self.environment = env
        self.number_of_environments = env.num_envs
        self.discount_factor = gamma
        self.gae_lambda = gae_lambda
        self.steps_per_rollout = n_steps
        self.transitions_per_update = n_steps * self.number_of_environments
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        observation_space = env.single_observation_space
        action_space = env.single_action_space
        observation_dimension = int(np.prod(observation_space.shape))
        self.is_discrete = isinstance(action_space, gym.spaces.Discrete)

        # Hidden layer sizes follow the Stable-Baselines3 convention: policy_kwargs={"net_arch": [...]}
        actor_hidden_layer_sizes, critic_hidden_layer_sizes = (
            resolve_network_architecture(policy_kwargs, (64, 64), "vf")
        )

        # ---- networks
        # The actor outputs action logits (discrete) or the Gaussian mean (continuous).
        # For continuous actions the standard deviation is a learned, state-independent parameter.
        if self.is_discrete:
            action_dimension = int(action_space.n)
            self.actor_network = multilayer_perceptron(
                observation_dimension,
                action_dimension,
                actor_hidden_layer_sizes,
            ).to(self.device)
            self.log_standard_deviation = None
            actor_parameters = list(self.actor_network.parameters())
        else:
            action_dimension = int(np.prod(action_space.shape))
            self.actor_network = multilayer_perceptron(
                observation_dimension,
                action_dimension,
                actor_hidden_layer_sizes,
            ).to(self.device)
            self.log_standard_deviation = nn.Parameter(
                torch.zeros(action_dimension, device=self.device)
            )
            self.action_lower_bound = action_space.low
            self.action_upper_bound = action_space.high
            actor_parameters = list(self.actor_network.parameters()) + [
                self.log_standard_deviation
            ]
        # The critic estimates the state value V(s): a single scalar per observation.
        self.critic_network = multilayer_perceptron(
            observation_dimension,
            1,
            critic_hidden_layer_sizes,
        ).to(self.device)

        # One optimizer per network, so each network is updated only by its own loss.
        self.actor_optimizer = torch.optim.Adam(
            actor_parameters, lr=learning_rate, eps=1e-5
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic_network.parameters(), lr=learning_rate, eps=1e-5
        )

        # ---- preallocated rollout buffers, shape (n_steps, number_of_environments, ...)
        float32_tensor_options = {"dtype": torch.float32, "device": self.device}
        rollout_shape = (n_steps, self.number_of_environments)
        self.observation_buffer = torch.zeros(
            rollout_shape + (observation_dimension,), **float32_tensor_options
        )
        if self.is_discrete:
            self.action_buffer = torch.zeros(
                rollout_shape, dtype=torch.long, device=self.device
            )
        else:
            self.action_buffer = torch.zeros(
                rollout_shape + (action_dimension,), **float32_tensor_options
            )
        self.value_buffer = torch.zeros(rollout_shape, **float32_tensor_options)
        self.advantage_buffer = torch.zeros(rollout_shape, **float32_tensor_options)
        self.return_buffer = torch.zeros(rollout_shape, **float32_tensor_options)
        # Rewards / dones are written every step and the advantages are computed on the CPU,
        # so these live in NumPy (no GPU synchronization per step).
        self.reward_buffer = np.zeros(rollout_shape, dtype=np.float32)
        self.done_buffer = np.zeros(rollout_shape, dtype=np.float32)
        self.advantage_buffer_numpy = np.zeros(rollout_shape, dtype=np.float32)

        # Flat (n_steps * number_of_environments, ...) views that share storage
        # with the buffers above. The update uses the whole batch at once, so no shuffling
        # or minibatch indexing is needed.
        self.flat_observations = self.observation_buffer.view(
            self.transitions_per_update, observation_dimension
        )
        self.flat_actions = self.action_buffer.view(
            (self.transitions_per_update,) + self.action_buffer.shape[2:]
        )
        self.flat_advantages = self.advantage_buffer.view(-1)
        self.flat_returns = self.return_buffer.view(-1)

    # ------------------------------------------------------------------ utils
    def _observations_to_tensor(self, observations) -> torch.Tensor:
        """(number_of_environments, *observation_shape) numpy -> (number_of_environments, observation_dimension) tensor."""
        return torch.as_tensor(
            np.asarray(observations, dtype=np.float32).reshape(
                self.number_of_environments, -1
            ),
            device=self.device,
        )

    def _action_distribution(self, observations: torch.Tensor):
        # Turn the actor output into a probability distribution over actions.
        actor_output = self.actor_network(observations)
        if self.is_discrete:
            return Categorical(logits=actor_output)
        return Normal(actor_output, self.log_standard_deviation.exp())

    def _log_probability(self, distribution, actions: torch.Tensor) -> torch.Tensor:
        log_probabilities = distribution.log_prob(actions)
        # A multi-dimensional continuous action is a product of independent Gaussians,
        # so its log-probability is the sum over the action dimensions.
        return log_probabilities if self.is_discrete else log_probabilities.sum(-1)

    def act(self, observation, deterministic: bool = False):
        """Pick an action for a single (non-vectorized) observation."""
        with torch.no_grad():
            observation_tensor = torch.as_tensor(
                np.asarray(observation, dtype=np.float32).reshape(-1),
                device=self.device,
            )
            distribution = self._action_distribution(observation_tensor)
            if deterministic:
                # Greedy action: most likely action (discrete) or the Gaussian mean (continuous).
                action = (
                    distribution.probs.argmax()
                    if self.is_discrete
                    else distribution.mean
                )
            else:
                action = distribution.sample()
        if self.is_discrete:
            return int(action.item())
        return np.clip(
            action.cpu().numpy(), self.action_lower_bound, self.action_upper_bound
        )

    # ---------------------------------------------------------------- rollout
    def _collect_rollout(
        self,
        observations,
        running_episode_returns,
        recent_episode_returns,
        number_of_finished_episodes,
    ):
        """Fill the buffers with n_steps x number_of_environments transitions."""
        recent_episodes_window = len(recent_episode_returns)
        for step in range(self.steps_per_rollout):
            observation_tensor = self._observations_to_tensor(observations)

            # Sample one action per environment from the current policy (no gradients needed:
            # the update recomputes the log-probabilities with gradients enabled).
            with torch.no_grad():
                actions = self._action_distribution(observation_tensor).sample()
                # The critic's estimate V(s) of the current observations. GAE needs it at
                # every step to measure how much better or worse each outcome was than expected.
                state_values = self.critic_network(observation_tensor).squeeze(-1)

            # Save what the update needs: the observations, the raw sampled actions
            # and the value estimates.
            self.observation_buffer[step] = observation_tensor
            self.action_buffer[step] = actions
            self.value_buffer[step] = state_values

            # Move the actions to the CPU and step all environments at once.
            # The raw sample is stored, and only the copy sent to the environment is clipped.
            actions_numpy = actions.cpu().numpy()
            environment_actions = (
                actions_numpy
                if self.is_discrete
                else np.clip(
                    actions_numpy, self.action_lower_bound, self.action_upper_bound
                )
            )
            observations, rewards, terminated, truncated, info = self.environment.step(
                environment_actions
            )

            # Track the undiscounted return of the episode currently running in each environment.
            rewards = np.asarray(rewards, dtype=np.float32)
            running_episode_returns += rewards
            episode_finished = np.logical_or(terminated, truncated)

            # A time-limit truncation is not a real terminal state: the agent could have kept
            # collecting reward. So we bootstrap: add discount * V(final observation) to the reward.
            # (A true termination, e.g. falling over, correctly gets no bootstrap.)
            rewards_with_bootstrap = rewards.copy()
            timed_out = np.logical_and(truncated, np.logical_not(terminated))
            if timed_out.any():
                timed_out_environment_indices = np.flatnonzero(timed_out)
                final_observations = np.stack(
                    [
                        np.asarray(
                            info["final_obs"][environment_index], dtype=np.float32
                        ).reshape(-1)
                        for environment_index in timed_out_environment_indices
                    ]
                )
                with torch.no_grad():
                    final_state_values = self.critic_network(
                        torch.as_tensor(final_observations, device=self.device)
                    ).squeeze(-1)
                rewards_with_bootstrap[timed_out_environment_indices] += (
                    self.discount_factor * final_state_values.cpu().numpy()
                )

            self.reward_buffer[step] = rewards_with_bootstrap
            self.done_buffer[step] = episode_finished

            # Log the return of every episode that just finished, using a ring buffer
            # that keeps only the most recent ones, then restart the running total.
            for environment_index in np.flatnonzero(episode_finished):
                recent_episode_returns[
                    number_of_finished_episodes % recent_episodes_window
                ] = running_episode_returns[environment_index]
                number_of_finished_episodes += 1
                running_episode_returns[environment_index] = 0.0
        return observations, number_of_finished_episodes

    def _compute_generalized_advantages(self, last_observations):
        """Compute Generalized Advantage Estimates (GAE) for every step of the rollout.

        temporal_difference_error[t] = reward[t] + discount * V(s[t+1]) - V(s[t])
        advantage[t] = temporal_difference_error[t] + discount * gae_lambda * advantage[t+1]

        The temporal-difference error says how much better the next step turned out than
        the critic expected. GAE is an exponentially weighted sum of these errors:
        gae_lambda = 0 uses only the one-step error (low variance, more bias from the critic),
        gae_lambda = 1 sums all the errors until the end of the rollout (n-step returns:
        low bias, higher variance). Values in between trade one off against the other.
        """
        # V(observation after the last step) stands in for all the reward the agent would
        # collect after the rollout ends.
        with torch.no_grad():
            last_state_values = (
                self.critic_network(self._observations_to_tensor(last_observations))
                .squeeze(-1)
                .cpu()
                .numpy()
            )
        # One device-to-host transfer of all the stored value estimates.
        state_values = (
            self.value_buffer.cpu().numpy()
        )  # (n_steps, number_of_environments)

        # Walk backwards through time so each step can reuse the advantage of the following step.
        last_generalized_advantage = np.zeros(
            self.number_of_environments, dtype=np.float32
        )
        for step in reversed(range(self.steps_per_rollout)):
            # If the episode ended at this step, nothing after it belongs to the same
            # episode, so the next value and the next advantage are multiplied by 0.
            is_not_terminal = 1.0 - self.done_buffer[step]
            next_state_values = (
                last_state_values
                if step == self.steps_per_rollout - 1
                else state_values[step + 1]
            )
            temporal_difference_error = (
                self.reward_buffer[step]
                + self.discount_factor * next_state_values * is_not_terminal
                - state_values[step]
            )
            last_generalized_advantage = (
                temporal_difference_error
                + self.discount_factor
                * self.gae_lambda
                * is_not_terminal
                * last_generalized_advantage
            )
            self.advantage_buffer_numpy[step] = last_generalized_advantage

        # One host-to-device copy for the whole rollout.
        self.advantage_buffer.copy_(torch.from_numpy(self.advantage_buffer_numpy))
        # The critic's regression target: advantage + value is the GAE "lambda-return".
        self.return_buffer.copy_(self.advantage_buffer + self.value_buffer)

    # ----------------------------------------------------------------- update
    def _update_networks(self):
        # Re-evaluate the policy and the critic on the stored batch, this time with gradients.
        distribution = self._action_distribution(self.flat_observations)
        log_probabilities = self._log_probability(distribution, self.flat_actions)
        state_values = self.critic_network(self.flat_observations).squeeze(-1)

        # The GAE advantages were computed from the rollout (no gradients attached), so the
        # policy loss cannot send gradients into the critic.
        advantages = self.flat_advantages

        # Policy gradient: raise the log-probability of actions with positive advantage
        # and lower it for actions with negative advantage.
        policy_loss = -(log_probabilities * advantages).mean()

        # Critic regression: move V(s) toward the GAE lambda-return (advantage + old value).
        value_loss = 0.5 * (state_values - self.flat_returns).pow(2).mean()

        # The two losses touch disjoint sets of parameters, so each network gets its own step.
        self.actor_optimizer.zero_grad()
        policy_loss.backward()
        self.actor_optimizer.step()

        self.critic_optimizer.zero_grad()
        value_loss.backward()
        self.critic_optimizer.step()

        # One synchronization per update, only for logging.
        return policy_loss.item(), value_loss.item()

    # ------------------------------------------------------------------ train
    def train(
        self,
        total_timesteps: int,
        seed: int | None,
        recent_episodes_window: int = 20,
        show_plot: bool = True,
        reward_threshold: float | None = None,
        plot_path: str | None = "a2c_training_return.png",
    ):
        """Train for `total_timesteps` environment steps and return the logged mean recent return.

        show_plot: open the live return plot (needs a GUI backend).
        reward_threshold: if set, the plot marks the first timestep at which the mean recent
            return reached it, and that timestep is printed (a measure of sample efficiency).
        plot_path: where the plot is saved after training (None to skip). Only used when show_plot is True.
        """
        number_of_updates = total_timesteps // self.transitions_per_update

        # Preallocated logging storage: one slot per update, plus a ring buffer holding
        # the returns of the most recently finished episodes.
        mean_episode_return_per_update = np.full(
            number_of_updates, np.nan, dtype=np.float32
        )
        recent_episode_returns = np.zeros(recent_episodes_window, dtype=np.float32)
        running_episode_returns = np.zeros(
            self.number_of_environments, dtype=np.float32
        )
        number_of_finished_episodes = 0

        observations, _ = self.environment.reset(seed=seed)
        # Live plot of the return over time; starts empty and is filled in while training.
        live_plot = (
            LiveReturnPlot(
                title="A2C training",
                y_label=f"Mean return (last {recent_episodes_window} episodes)",
                timesteps_per_entry=self.transitions_per_update,
                reward_threshold=reward_threshold,
                number_of_entries=number_of_updates,
            )
            if show_plot
            else None
        )
        progress_bar = tqdm(
            total=number_of_updates * self.transitions_per_update,
            desc="Training",
            unit="step",
        )
        for update_index in range(number_of_updates):
            # 1) act in the environments with the current policy and record the transitions
            observations, number_of_finished_episodes = self._collect_rollout(
                observations,
                running_episode_returns,
                recent_episode_returns,
                number_of_finished_episodes,
            )
            # 2) turn the recorded rewards and value estimates into GAE advantages and returns
            self._compute_generalized_advantages(observations)
            # 3) one gradient step for the actor and one for the critic
            policy_loss, value_loss = self._update_networks()

            # Average over the recent episodes; stays NaN until the first episode finishes.
            if number_of_finished_episodes > 0:
                mean_episode_return_per_update[update_index] = recent_episode_returns[
                    : min(number_of_finished_episodes, recent_episodes_window)
                ].mean()
            if live_plot is not None:
                live_plot.update(mean_episode_return_per_update, update_index + 1)
            progress_bar.update(self.transitions_per_update)
            progress_bar.set_postfix(
                average_return=f"{mean_episode_return_per_update[update_index]:.1f}",
                policy_loss=f"{policy_loss:.3f}",
                value_loss=f"{value_loss:.2f}",
            )
        progress_bar.close()
        if reward_threshold is not None:
            with np.errstate(
                invalid="ignore"
            ):  # NaN entries (no finished episode yet) compare as False
                reaching_entries = np.flatnonzero(
                    mean_episode_return_per_update >= reward_threshold
                )
            if reaching_entries.size > 0:
                timesteps_to_threshold = int(
                    (reaching_entries[0] + 1) * self.transitions_per_update
                )
                print(
                    f"Mean return first reached {reward_threshold:g} after {timesteps_to_threshold:,} timesteps."
                )
            else:
                print(f"Mean return never reached {reward_threshold:g}.")
        save_plot_path = Path(f"train_results/a2c/{self.environment.spec.id}")
        save_plot_path.mkdir(parents=True, exist_ok=True)
        if live_plot is not None:
            live_plot.finish(
                mean_episode_return_per_update,
                save_plot_path / plot_path,
            )
        return mean_episode_return_per_update

    # --------------------------------------------------------------- save/load
    def save(self, path):
        torch.save(
            {
                "actor": self.actor_network.state_dict(),
                "critic": self.critic_network.state_dict(),
                "log_standard_deviation": (
                    None
                    if self.log_standard_deviation is None
                    else self.log_standard_deviation.detach().cpu()
                ),
            },
            path,
        )

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor_network.load_state_dict(checkpoint["actor"])
        self.critic_network.load_state_dict(checkpoint["critic"])
        if checkpoint["log_standard_deviation"] is not None:
            self.log_standard_deviation.data.copy_(
                checkpoint["log_standard_deviation"].to(self.device)
            )


class PPO(Algorithm):
    """PPO-Clip with GAE on a vectorized environment.

    `env` must be a gymnasium VectorEnv created with SAME_STEP autoreset
    (use `make_vectorized_environment`). Supports Discrete actions (categorical
    policy) and Box actions (diagonal Gaussian). All rollout/minibatch storage
    is preallocated once and reused every update.

    One update uses `n_steps * number_of_environments` transitions,
    split into minibatches of `batch_size` (which must divide that number).
    Network sizes are set Stable-Baselines3-style via `policy_kwargs={"net_arch": [...]}`.
    """

    def __init__(
        self,
        env: gym.vector.VectorEnv,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        learning_rate: float = 3e-4,
        n_steps: int = 256,
        batch_size: int = 512,
        n_epochs: int = 10,
        policy_kwargs: dict | None = None,
        device: str | None = None,
    ):
        autoreset_mode_enum = getattr(gym.vector, "AutoresetMode", None)
        autoreset_mode = env.metadata.get("autoreset_mode")
        if autoreset_mode_enum is None or autoreset_mode not in (
            autoreset_mode_enum.SAME_STEP,
            "SameStep",
        ):
            raise ValueError(
                "PPO needs a vector env with SAME_STEP autoreset (gymnasium >= 1.1). "
                "Create it with make_vectorized_environment(...)."
            )

        self.environment = env
        self.number_of_environments = env.num_envs
        self.discount_factor = gamma
        self.gae_lambda = gae_lambda
        self.clip_coefficient = clip_range
        self.learning_rate = learning_rate
        self.steps_per_rollout = n_steps
        self.transitions_per_update = n_steps * self.number_of_environments
        assert self.transitions_per_update % batch_size == 0, (
            f"n_steps * number_of_environments ({self.transitions_per_update}) "
            f"must be divisible by batch_size ({batch_size})"
        )
        self.minibatch_size = batch_size
        self.epochs_per_update = n_epochs
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        observation_space = env.single_observation_space
        action_space = env.single_action_space
        observation_dimension = int(np.prod(observation_space.shape))
        self.is_discrete = isinstance(action_space, gym.spaces.Discrete)

        # Hidden layer sizes follow the Stable-Baselines3 convention: policy_kwargs={"net_arch": [...]}
        actor_hidden_layer_sizes, critic_hidden_layer_sizes = (
            resolve_network_architecture(policy_kwargs, (64, 64), "vf")
        )

        # ---- networks
        if self.is_discrete:
            action_dimension = int(action_space.n)
            self.actor_network = multilayer_perceptron(
                observation_dimension,
                action_dimension,
                actor_hidden_layer_sizes,
            ).to(self.device)
            self.log_standard_deviation = None
            actor_parameters = list(self.actor_network.parameters())
        else:
            action_dimension = int(np.prod(action_space.shape))
            self.actor_network = multilayer_perceptron(
                observation_dimension,
                action_dimension,
                actor_hidden_layer_sizes,
            ).to(self.device)
            self.log_standard_deviation = nn.Parameter(
                torch.zeros(action_dimension, device=self.device)
            )
            self.action_lower_bound = action_space.low
            self.action_upper_bound = action_space.high
            actor_parameters = list(self.actor_network.parameters()) + [
                self.log_standard_deviation
            ]
        self.critic_network = multilayer_perceptron(
            observation_dimension,
            1,
            critic_hidden_layer_sizes,
        ).to(self.device)
        self.actor_optimizer = torch.optim.Adam(
            actor_parameters, lr=learning_rate, eps=1e-5
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic_network.parameters(), lr=learning_rate, eps=1e-5
        )

        # ---- preallocated rollout buffers, shape (n_steps, number_of_environments, ...)
        float32_tensor_options = {"dtype": torch.float32, "device": self.device}
        rollout_shape = (n_steps, self.number_of_environments)
        self.observation_buffer = torch.zeros(
            rollout_shape + (observation_dimension,), **float32_tensor_options
        )
        if self.is_discrete:
            self.action_buffer = torch.zeros(
                rollout_shape, dtype=torch.long, device=self.device
            )
        else:
            self.action_buffer = torch.zeros(
                rollout_shape + (action_dimension,), **float32_tensor_options
            )
        self.log_probability_buffer = torch.zeros(
            rollout_shape, **float32_tensor_options
        )
        self.value_buffer = torch.zeros(rollout_shape, **float32_tensor_options)
        self.advantage_buffer = torch.zeros(rollout_shape, **float32_tensor_options)
        self.return_buffer = torch.zeros(rollout_shape, **float32_tensor_options)
        self.shuffled_indices_buffer = torch.arange(
            self.transitions_per_update, device=self.device
        )
        # rewards / dones are written every step: keep them on CPU (no GPU syncs)
        self.reward_buffer = np.zeros(rollout_shape, dtype=np.float32)
        self.done_buffer = np.zeros(rollout_shape, dtype=np.float32)
        self.advantage_buffer_numpy = np.zeros(rollout_shape, dtype=np.float32)

        # flat (n_steps * number_of_environments, ...) views sharing storage
        self.flat_observations = self.observation_buffer.view(
            self.transitions_per_update, observation_dimension
        )
        self.flat_actions = self.action_buffer.view(
            (self.transitions_per_update,) + self.action_buffer.shape[2:]
        )
        self.flat_old_log_probabilities = self.log_probability_buffer.view(-1)
        self.flat_advantages = self.advantage_buffer.view(-1)
        self.flat_returns = self.return_buffer.view(-1)

    # ------------------------------------------------------------------ utils
    def _observations_to_tensor(self, observations) -> torch.Tensor:
        """(number_of_environments, *observation_shape) numpy -> (number_of_environments, observation_dimension) tensor."""
        return torch.as_tensor(
            np.asarray(observations, dtype=np.float32).reshape(
                self.number_of_environments, -1
            ),
            device=self.device,
        )

    def _action_distribution(self, observations: torch.Tensor):
        actor_output = self.actor_network(observations)
        if self.is_discrete:
            return Categorical(logits=actor_output)
        return Normal(actor_output, self.log_standard_deviation.exp())

    def _log_probability(self, distribution, actions: torch.Tensor) -> torch.Tensor:
        log_probabilities = distribution.log_prob(actions)
        return log_probabilities if self.is_discrete else log_probabilities.sum(-1)

    def act(self, observation, deterministic: bool = False):
        """Pick an action for a single (non-vectorized) observation."""
        with torch.no_grad():
            observation_tensor = torch.as_tensor(
                np.asarray(observation, dtype=np.float32).reshape(-1),
                device=self.device,
            )
            distribution = self._action_distribution(observation_tensor)
            if deterministic:
                action = (
                    distribution.probs.argmax()
                    if self.is_discrete
                    else distribution.mean
                )
            else:
                action = distribution.sample()
        if self.is_discrete:
            return int(action.item())
        return np.clip(
            action.cpu().numpy(), self.action_lower_bound, self.action_upper_bound
        )

    # ---------------------------------------------------------------- rollout
    def _collect_rollout(
        self,
        observations,
        running_episode_returns,
        recent_episode_returns,
        number_of_finished_episodes,
    ):
        """Fill the buffers with n_steps x number_of_environments transitions."""
        recent_episodes_window = len(recent_episode_returns)
        for step in range(self.steps_per_rollout):
            observation_tensor = self._observations_to_tensor(observations)
            with torch.no_grad():
                distribution = self._action_distribution(observation_tensor)
                actions = distribution.sample()
                log_probabilities = self._log_probability(distribution, actions)
                state_values = self.critic_network(observation_tensor).squeeze(-1)

            self.observation_buffer[step] = observation_tensor
            self.action_buffer[step] = actions
            self.log_probability_buffer[step] = log_probabilities
            self.value_buffer[step] = state_values

            actions_numpy = actions.cpu().numpy()
            # store the raw sample, clip only what the environment sees
            environment_actions = (
                actions_numpy
                if self.is_discrete
                else np.clip(
                    actions_numpy, self.action_lower_bound, self.action_upper_bound
                )
            )
            observations, rewards, terminated, truncated, info = self.environment.step(
                environment_actions
            )

            rewards = np.asarray(rewards, dtype=np.float32)
            running_episode_returns += rewards
            episode_finished = np.logical_or(terminated, truncated)

            # time-limit truncation is not a real terminal: bootstrap from V(final observation)
            rewards_with_bootstrap = rewards.copy()
            timed_out = np.logical_and(truncated, np.logical_not(terminated))
            if timed_out.any():
                timed_out_environment_indices = np.flatnonzero(timed_out)
                final_observations = np.stack(
                    [
                        np.asarray(
                            info["final_obs"][environment_index], dtype=np.float32
                        ).reshape(-1)
                        for environment_index in timed_out_environment_indices
                    ]
                )
                with torch.no_grad():
                    final_state_values = self.critic_network(
                        torch.as_tensor(final_observations, device=self.device)
                    ).squeeze(-1)
                rewards_with_bootstrap[timed_out_environment_indices] += (
                    self.discount_factor * final_state_values.cpu().numpy()
                )

            self.reward_buffer[step] = rewards_with_bootstrap
            self.done_buffer[step] = episode_finished

            for environment_index in np.flatnonzero(episode_finished):
                recent_episode_returns[
                    number_of_finished_episodes % recent_episodes_window
                ] = running_episode_returns[environment_index]
                number_of_finished_episodes += 1
                running_episode_returns[environment_index] = 0.0
        return observations, number_of_finished_episodes

    def _compute_generalized_advantages(self, last_observations):
        with torch.no_grad():
            last_state_values = (
                self.critic_network(self._observations_to_tensor(last_observations))
                .squeeze(-1)
                .cpu()
                .numpy()
            )
        state_values = (
            self.value_buffer.cpu().numpy()
        )  # (n_steps, number_of_environments)

        last_generalized_advantage = np.zeros(
            self.number_of_environments, dtype=np.float32
        )
        for step in reversed(range(self.steps_per_rollout)):
            is_not_terminal = 1.0 - self.done_buffer[step]
            next_state_values = (
                last_state_values
                if step == self.steps_per_rollout - 1
                else state_values[step + 1]
            )
            temporal_difference_error = (
                self.reward_buffer[step]
                + self.discount_factor * next_state_values * is_not_terminal
                - state_values[step]
            )
            last_generalized_advantage = (
                temporal_difference_error
                + self.discount_factor
                * self.gae_lambda
                * is_not_terminal
                * last_generalized_advantage
            )
            self.advantage_buffer_numpy[step] = last_generalized_advantage

        self.advantage_buffer.copy_(torch.from_numpy(self.advantage_buffer_numpy))
        self.return_buffer.copy_(self.advantage_buffer + self.value_buffer)

    # ----------------------------------------------------------------- update
    def _update_networks(self):
        for _ in range(self.epochs_per_update):
            self.shuffled_indices_buffer.copy_(
                torch.randperm(self.transitions_per_update, device=self.device)
            )

            for start_index in range(
                0, self.transitions_per_update, self.minibatch_size
            ):
                minibatch_indices = self.shuffled_indices_buffer[
                    start_index : start_index + self.minibatch_size
                ]
                observations = self.flat_observations[minibatch_indices]
                actions = self.flat_actions[minibatch_indices]
                old_log_probabilities = self.flat_old_log_probabilities[
                    minibatch_indices
                ]
                advantages = self.flat_advantages[minibatch_indices]
                returns = self.flat_returns[minibatch_indices]

                distribution = self._action_distribution(observations)
                new_log_probabilities = self._log_probability(distribution, actions)
                state_values = self.critic_network(observations).squeeze(-1)

                log_probability_ratio = new_log_probabilities - old_log_probabilities
                probability_ratio = log_probability_ratio.exp()
                normalized_advantages = (advantages - advantages.mean()) / (
                    advantages.std() + 1e-8
                )

                policy_loss = torch.max(
                    -normalized_advantages * probability_ratio,
                    -normalized_advantages
                    * probability_ratio.clamp(
                        1 - self.clip_coefficient, 1 + self.clip_coefficient
                    ),
                ).mean()
                value_loss = 0.5 * (state_values - returns).pow(2).mean()

                self.actor_optimizer.zero_grad()
                policy_loss.backward()
                self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                value_loss.backward()
                self.critic_optimizer.step()

        # stats from the last minibatch (one sync per update)
        return policy_loss.item(), value_loss.item()

    # ------------------------------------------------------------------ train
    def train(
        self,
        total_timesteps: int,
        seed: int | None,
        recent_episodes_window: int = 20,
        show_plot: bool = True,
        reward_threshold: float | None = None,
        plot_path: str | None = "ppo_training_return.png",
    ):
        """Train for `total_timesteps` environment steps and return the logged mean recent return.

        show_plot: open the live return plot (needs a GUI backend).
        reward_threshold: if set, the plot marks the first timestep at which the mean recent
            return reached it, and that timestep is printed (a measure of sample efficiency).
        plot_path: where the plot is saved after training (None to skip). Only used when show_plot is True.
        """
        number_of_updates = total_timesteps // self.transitions_per_update
        if number_of_updates == 0:
            raise ValueError(
                f"total_timesteps ({total_timesteps}) is smaller than one update "
                f"({self.transitions_per_update} = n_steps * number_of_environments), "
                "so no training would happen. Increase total_timesteps or reduce "
                "n_steps / number_of_environments."
            )
        mean_episode_return_per_update = np.full(
            number_of_updates, np.nan, dtype=np.float32
        )
        # ring buffer of the most recent finished-episode returns
        recent_episode_returns = np.zeros(recent_episodes_window, dtype=np.float32)
        running_episode_returns = np.zeros(
            self.number_of_environments, dtype=np.float32
        )
        number_of_finished_episodes = 0

        observations, _ = self.environment.reset(seed=seed)
        # Live plot of the return over time; starts empty and is filled in while training.
        live_plot = (
            LiveReturnPlot(
                title="PPO training",
                y_label=f"Mean return (last {recent_episodes_window} episodes)",
                timesteps_per_entry=self.transitions_per_update,
                reward_threshold=reward_threshold,
                number_of_entries=number_of_updates,
            )
            if show_plot
            else None
        )
        progress_bar = tqdm(
            total=number_of_updates * self.transitions_per_update,
            desc="Training",
            unit="step",
        )
        for update_index in range(number_of_updates):
            observations, number_of_finished_episodes = self._collect_rollout(
                observations,
                running_episode_returns,
                recent_episode_returns,
                number_of_finished_episodes,
            )
            self._compute_generalized_advantages(observations)
            policy_loss, value_loss = self._update_networks()

            if number_of_finished_episodes > 0:
                mean_episode_return_per_update[update_index] = recent_episode_returns[
                    : min(number_of_finished_episodes, recent_episodes_window)
                ].mean()
            if live_plot is not None:
                live_plot.update(mean_episode_return_per_update, update_index + 1)
            progress_bar.update(self.transitions_per_update)
            progress_bar.set_postfix(
                average_return=f"{mean_episode_return_per_update[update_index]:.1f}",
                policy_loss=f"{policy_loss:.3f}",
                value_loss=f"{value_loss:.2f}",
            )
        progress_bar.close()
        if reward_threshold is not None:
            with np.errstate(
                invalid="ignore"
            ):  # NaN entries (no finished episode yet) compare as False
                reaching_entries = np.flatnonzero(
                    mean_episode_return_per_update >= reward_threshold
                )
            if reaching_entries.size > 0:
                timesteps_to_threshold = int(
                    (reaching_entries[0] + 1) * self.transitions_per_update
                )
                print(
                    f"Mean return first reached {reward_threshold:g} after {timesteps_to_threshold:,} timesteps."
                )
            else:
                print(f"Mean return never reached {reward_threshold:g}.")
        save_plot_path = Path(f"train_results/ppo/{self.environment.spec.id}")
        save_plot_path.mkdir(parents=True, exist_ok=True)
        if live_plot is not None:
            live_plot.finish(
                mean_episode_return_per_update,
                save_plot_path / plot_path,
            )
        return mean_episode_return_per_update

    # --------------------------------------------------------------- save/load
    def save(self, path):
        torch.save(
            {
                "actor": self.actor_network.state_dict(),
                "critic": self.critic_network.state_dict(),
                "log_standard_deviation": (
                    None
                    if self.log_standard_deviation is None
                    else self.log_standard_deviation.detach().cpu()
                ),
            },
            path,
        )

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor_network.load_state_dict(checkpoint["actor"])
        self.critic_network.load_state_dict(checkpoint["critic"])
        if checkpoint["log_standard_deviation"] is not None:
            self.log_standard_deviation.data.copy_(
                checkpoint["log_standard_deviation"].to(self.device)
            )


class SAC(Algorithm):
    """Soft Actor-Critic with automatic entropy tuning, on a vectorized environment.

    `env` must be a gymnasium VectorEnv created with SAME_STEP autoreset
    (use `make_vectorized_environment`) and must have a continuous (Box) action space.

    The policy outputs a tanh-squashed Gaussian, so actions are always inside the
    environment's bounds. Two critics plus two slowly-moving target critics reduce
    Q-value overestimation. The entropy temperature is learned automatically (target
    entropy = -action_dimension), so it needs no hyperparameter.

    All transitions live in a replay buffer that is preallocated once on the device.
    After every step of the vectorized environment, `number_of_environments` gradient
    updates are made, i.e. one update per collected transition.
    Network sizes are set Stable-Baselines3-style via `policy_kwargs={"net_arch": [...]}`.
    """

    def __init__(
        self,
        env: gym.vector.VectorEnv,
        gamma: float = 0.99,
        learning_rate: float = 3e-4,
        buffer_size: int = 1_000_000,
        batch_size: int = 256,
        tau: float = 0.005,
        learning_starts: int = 5_000,
        policy_kwargs: dict | None = None,
        device: str | None = None,
    ):
        # With SAME_STEP autoreset, an environment that finishes an episode is reset
        # immediately inside the same step() call, and the last observation of the
        # finished episode is returned in info["final_obs"]. The rollout code relies on this.
        autoreset_mode_enum = getattr(gym.vector, "AutoresetMode", None)
        autoreset_mode = env.metadata.get("autoreset_mode")
        if autoreset_mode_enum is None or autoreset_mode not in (
            autoreset_mode_enum.SAME_STEP,
            "SameStep",
        ):
            raise ValueError(
                "SAC needs a vector env with SAME_STEP autoreset (gymnasium >= 1.1). "
                "Create it with make_vectorized_environment(...)."
            )
        action_space = env.single_action_space
        if not isinstance(action_space, gym.spaces.Box):
            raise TypeError(
                "This SAC implementation only supports continuous (Box) action spaces."
            )

        self.environment = env
        self.number_of_environments = env.num_envs
        self.discount_factor = gamma
        self.replay_buffer_size = buffer_size
        self.minibatch_size = batch_size
        self.soft_update_coefficient = tau
        self.random_exploration_steps = learning_starts
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        observation_dimension = int(np.prod(env.single_observation_space.shape))
        action_dimension = int(np.prod(action_space.shape))

        # The policy works in the normalized range [-1, 1]; these map it to the real bounds.
        # environment_action = center + scale * normalized_action
        self.action_center = (action_space.high + action_space.low) / 2.0
        self.action_scale = (action_space.high - action_space.low) / 2.0

        # Hidden layer sizes follow the Stable-Baselines3 convention: policy_kwargs={"net_arch": [...]}
        actor_hidden_layer_sizes, critic_hidden_layer_sizes = (
            resolve_network_architecture(policy_kwargs, (256, 256), "qf")
        )

        # ---- networks
        # The actor outputs the mean and the log standard deviation of the Gaussian
        # (hence 2 * action_dimension outputs) before the tanh squashing.
        self.actor_network = multilayer_perceptron(
            observation_dimension, 2 * action_dimension, actor_hidden_layer_sizes
        ).to(self.device)
        # Two independent critics Q1(s, a) and Q2(s, a); taking the minimum of the two
        # counters the tendency of Q-learning to overestimate values.
        self.critic_networks = nn.ModuleList(
            [
                multilayer_perceptron(
                    observation_dimension + action_dimension,
                    1,
                    critic_hidden_layer_sizes,
                )
                for _ in range(2)
            ]
        ).to(self.device)
        # Target critics: slow-moving copies of the critics, used to build stable learning targets.
        # They are never trained by gradient descent, only updated by the soft update.
        self.target_critic_networks = copy.deepcopy(self.critic_networks)
        for target_parameter in self.target_critic_networks.parameters():
            target_parameter.requires_grad_(False)
        self.critic_parameters = list(self.critic_networks.parameters())
        self.target_critic_parameters = list(self.target_critic_networks.parameters())

        # Entropy temperature, learned in log space so that it always stays positive.
        # The target entropy is the usual heuristic: minus the number of action dimensions.
        self.log_temperature = torch.zeros((), device=self.device, requires_grad=True)
        self.target_entropy = -float(action_dimension)

        # One optimizer per group of parameters, each updated only by its own loss.
        self.actor_optimizer = torch.optim.Adam(
            self.actor_network.parameters(), lr=learning_rate
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic_parameters, lr=learning_rate
        )
        self.temperature_optimizer = torch.optim.Adam(
            [self.log_temperature], lr=learning_rate
        )

        # ---- preallocated replay buffer, one row per stored transition
        float32_tensor_options = {"dtype": torch.float32, "device": self.device}
        self.observation_buffer = torch.zeros(
            (buffer_size, observation_dimension), **float32_tensor_options
        )
        self.action_buffer = torch.zeros(
            (buffer_size, action_dimension), **float32_tensor_options
        )
        self.reward_buffer = torch.zeros(buffer_size, **float32_tensor_options)
        self.next_observation_buffer = torch.zeros(
            (buffer_size, observation_dimension), **float32_tensor_options
        )
        # 1.0 only when the episode really ended (a time-limit truncation is NOT a termination).
        self.termination_buffer = torch.zeros(buffer_size, **float32_tensor_options)
        # The buffer is circular: once it is full, the oldest transitions are overwritten.
        self.replay_write_position = 0
        self.replay_size = 0
        # Offsets used to compute the rows that one vectorized step writes to.
        self.environment_offsets = torch.arange(
            self.number_of_environments, device=self.device
        )
        # Preallocated storage for the random indices of every sampled minibatch.
        self.sampled_indices_buffer = torch.zeros(
            batch_size, dtype=torch.long, device=self.device
        )

    # ------------------------------------------------------------------ utils
    def _observations_to_tensor(self, observations) -> torch.Tensor:
        """(number_of_environments, *observation_shape) numpy -> (number_of_environments, observation_dimension) tensor."""
        return torch.as_tensor(
            np.asarray(observations, dtype=np.float32).reshape(
                self.number_of_environments, -1
            ),
            device=self.device,
        )

    def _sample_actions(self, observations: torch.Tensor):
        """Sample normalized actions in [-1, 1] and their log-probabilities.

        Uses the reparameterization trick (rsample), so gradients flow from the
        actions back into the actor network.
        """
        mean, log_standard_deviation = self.actor_network(observations).chunk(2, dim=-1)
        log_standard_deviation = log_standard_deviation.clamp(
            MINIMUM_LOG_STANDARD_DEVIATION, MAXIMUM_LOG_STANDARD_DEVIATION
        )
        distribution = Normal(mean, log_standard_deviation.exp())

        # Sample an unbounded Gaussian value, then squash it into [-1, 1] with tanh.
        unsquashed_actions = distribution.rsample()
        actions = torch.tanh(unsquashed_actions)

        # Change of variables: squashing with tanh changes the density, so the log-probability
        # needs the correction  - log(1 - tanh(u)^2).  The expression below is the
        # numerically stable form of that term.
        log_probabilities = distribution.log_prob(unsquashed_actions).sum(-1)
        log_probabilities -= (
            2.0
            * (
                np.log(2.0)
                - unsquashed_actions
                - functional.softplus(-2.0 * unsquashed_actions)
            )
        ).sum(-1)
        return actions, log_probabilities

    def _critic_values(self, critic_networks, observations, actions):
        # Both critics see the same (observation, action) pair and each returns one Q-value.
        critic_input = torch.cat([observations, actions], dim=-1)
        return tuple(network(critic_input).squeeze(-1) for network in critic_networks)

    def act(self, observation, deterministic: bool = False):
        """Pick an action for a single (non-vectorized) observation, in the environment's bounds."""
        with torch.no_grad():
            observation_tensor = torch.as_tensor(
                np.asarray(observation, dtype=np.float32).reshape(1, -1),
                device=self.device,
            )
            if deterministic:
                # Greedy action: squash the mean of the Gaussian, no sampling noise.
                mean, _ = self.actor_network(observation_tensor).chunk(2, dim=-1)
                normalized_action = torch.tanh(mean)
            else:
                normalized_action, _ = self._sample_actions(observation_tensor)
        return (
            self.action_center + self.action_scale * normalized_action[0].cpu().numpy()
        )

    # ----------------------------------------------------------- replay buffer
    def _store_transitions(
        self, observations, actions, rewards, next_observations, terminations
    ):
        """Write one transition per environment into the circular replay buffer."""
        write_indices = (
            self.replay_write_position + self.environment_offsets
        ) % self.replay_buffer_size
        self.observation_buffer[write_indices] = observations
        self.action_buffer[write_indices] = actions
        self.reward_buffer[write_indices] = rewards
        self.next_observation_buffer[write_indices] = next_observations
        self.termination_buffer[write_indices] = terminations

        self.replay_write_position = (
            self.replay_write_position + self.number_of_environments
        ) % self.replay_buffer_size
        self.replay_size = min(
            self.replay_size + self.number_of_environments, self.replay_buffer_size
        )

    # ----------------------------------------------------------------- update
    def _update_networks(self):
        # Draw a random minibatch of past transitions (uniformly, with replacement).
        self.sampled_indices_buffer.random_(0, self.replay_size)
        indices = self.sampled_indices_buffer
        observations = self.observation_buffer[indices]
        actions = self.action_buffer[indices]
        rewards = self.reward_buffer[indices]
        next_observations = self.next_observation_buffer[indices]
        terminations = self.termination_buffer[indices]

        # The entropy temperature is treated as a constant inside the critic and actor losses.
        temperature = self.log_temperature.exp().detach()

        # ---- 1) critic update
        with torch.no_grad():
            # Soft Bellman target: reward + discount * (min target Q of the next state
            # - temperature * log-probability), where the next action is sampled from the
            # CURRENT policy. Subtracting temperature * log_prob adds the entropy bonus.
            next_actions, next_log_probabilities = self._sample_actions(
                next_observations
            )
            first_target_value, second_target_value = self._critic_values(
                self.target_critic_networks, next_observations, next_actions
            )
            soft_next_values = (
                torch.min(first_target_value, second_target_value)
                - temperature * next_log_probabilities
            )
            # (1 - termination) removes the future term when the episode really ended.
            # A truncated episode keeps it: the agent could have continued collecting reward.
            bellman_targets = (
                rewards + self.discount_factor * (1.0 - terminations) * soft_next_values
            )

        first_value, second_value = self._critic_values(
            self.critic_networks, observations, actions
        )
        critic_loss = functional.mse_loss(
            first_value, bellman_targets
        ) + functional.mse_loss(second_value, bellman_targets)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # ---- 2) actor update
        # Sample fresh actions from the current policy (with gradients) and evaluate them with the
        # critics. The actor wants actions with a high Q-value AND high entropy (low log-probability).
        new_actions, new_log_probabilities = self._sample_actions(observations)
        first_new_value, second_new_value = self._critic_values(
            self.critic_networks, observations, new_actions
        )
        actor_loss = (
            temperature * new_log_probabilities
            - torch.min(first_new_value, second_new_value)
        ).mean()
        # Only the actor optimizer steps here. The gradients this backward pass leaves in the
        # critics are discarded by critic_optimizer.zero_grad() at the next critic update.
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # ---- 3) temperature update
        # Raise the temperature when the policy's entropy is below the target (log-probability
        # too high), and lower it when the entropy is above the target.
        temperature_loss = -(
            self.log_temperature
            * (new_log_probabilities.detach() + self.target_entropy)
        ).mean()
        self.temperature_optimizer.zero_grad()
        temperature_loss.backward()
        self.temperature_optimizer.step()

        # ---- 4) soft update of the target critics:  target <- (1 - tau) * target + tau * critic
        with torch.no_grad():
            for target_parameter, parameter in zip(
                self.target_critic_parameters, self.critic_parameters
            ):
                target_parameter.lerp_(parameter, self.soft_update_coefficient)

        # Returned as detached tensors; they are only converted to Python numbers when logged.
        return critic_loss.detach(), actor_loss.detach(), temperature

    # ------------------------------------------------------------------ train
    def train(
        self,
        total_timesteps: int,
        seed: int | None,
        recent_episodes_window: int = 20,
        show_plot: bool = True,
        reward_threshold: float | None = None,
        plot_path: str | None = "sac_training_return.png",
    ):
        """Train for `total_timesteps` environment steps and return the logged mean recent return.

        show_plot: open the live return plot (needs a GUI backend).
        reward_threshold: if set, the plot marks the first timestep at which the mean recent
            return reached it, and that timestep is printed (a measure of sample efficiency).
        plot_path: where the plot is saved after training (None to skip). Only used when show_plot is True.
        """
        number_of_iterations = total_timesteps // self.number_of_environments
        action_dimension = self.action_buffer.shape[1]

        # Preallocated logging storage: one slot per vectorized step, plus a ring buffer
        # holding the returns of the most recently finished episodes.
        mean_episode_return_per_step = np.full(
            number_of_iterations, np.nan, dtype=np.float32
        )
        recent_episode_returns = np.zeros(recent_episodes_window, dtype=np.float32)
        running_episode_returns = np.zeros(
            self.number_of_environments, dtype=np.float32
        )
        number_of_finished_episodes = 0
        collected_transitions = 0
        critic_loss = actor_loss = temperature = torch.zeros(())

        observations, _ = self.environment.reset(seed=seed)
        # Live plot of the return over time; starts empty and is filled in while training.
        live_plot = (
            LiveReturnPlot(
                title="SAC training",
                y_label=f"Mean return (last {recent_episodes_window} episodes)",
                timesteps_per_entry=self.number_of_environments,
                reward_threshold=reward_threshold,
                number_of_entries=number_of_iterations,
            )
            if show_plot
            else None
        )
        progress_bar = tqdm(
            total=number_of_iterations * self.number_of_environments,
            desc="Training",
            unit="step",
        )
        for iteration in range(number_of_iterations):
            observation_tensor = self._observations_to_tensor(observations)

            # 1) choose actions in the normalized range [-1, 1]
            if collected_transitions < self.random_exploration_steps:
                # Warm-up: uniformly random actions fill the replay buffer with diverse data
                # before the (still untrained) policy is used.
                normalized_actions = (
                    torch.rand(
                        (self.number_of_environments, action_dimension),
                        device=self.device,
                    )
                    * 2.0
                    - 1.0
                )
            else:
                with torch.no_grad():
                    normalized_actions, _ = self._sample_actions(observation_tensor)

            # 2) step all environments; the actions are rescaled to the environment's real bounds
            environment_actions = (
                self.action_center
                + self.action_scale * normalized_actions.cpu().numpy()
            )
            new_observations, rewards, terminated, truncated, info = (
                self.environment.step(environment_actions)
            )
            rewards = np.asarray(rewards, dtype=np.float32)
            episode_finished = np.logical_or(terminated, truncated)

            # 3) build the "next observation" of every transition. np.array makes a copy, so
            # editing it does not touch the observations the policy sees on the next step.
            # For an environment that just finished, the new observation already belongs to the
            # NEXT episode (autoreset), so the true next observation is info["final_obs"].
            next_observations = np.array(new_observations, dtype=np.float32).reshape(
                self.number_of_environments, -1
            )
            for environment_index in np.flatnonzero(episode_finished):
                next_observations[environment_index] = np.asarray(
                    info["final_obs"][environment_index], dtype=np.float32
                ).reshape(-1)

            # 4) store the transitions. Only a real termination zeroes the future value;
            # truncation (time limit) keeps bootstrapping.
            self._store_transitions(
                observation_tensor,
                normalized_actions,
                torch.as_tensor(rewards, device=self.device),
                torch.as_tensor(next_observations, device=self.device),
                torch.as_tensor(terminated, dtype=torch.float32, device=self.device),
            )
            observations = new_observations
            collected_transitions += self.number_of_environments

            # 5) log the return of every episode that just finished, using the ring buffer
            running_episode_returns += rewards
            for environment_index in np.flatnonzero(episode_finished):
                recent_episode_returns[
                    number_of_finished_episodes % recent_episodes_window
                ] = running_episode_returns[environment_index]
                number_of_finished_episodes += 1
                running_episode_returns[environment_index] = 0.0

            # 6) learn: one gradient update per collected transition, once the warm-up is over
            # and the buffer holds at least one full minibatch
            if (
                collected_transitions >= self.random_exploration_steps
                and self.replay_size >= self.minibatch_size
            ):
                for _ in range(self.number_of_environments):
                    critic_loss, actor_loss, temperature = self._update_networks()

            if number_of_finished_episodes > 0:
                mean_episode_return_per_step[iteration] = recent_episode_returns[
                    : min(number_of_finished_episodes, recent_episodes_window)
                ].mean()
            if live_plot is not None:
                live_plot.update(mean_episode_return_per_step, iteration + 1)
            progress_bar.update(self.number_of_environments)
            # Converting the losses to Python numbers forces a GPU sync, so do it only occasionally.
            if iteration % 100 == 0:
                progress_bar.set_postfix(
                    average_return=f"{mean_episode_return_per_step[iteration]:.1f}",
                    critic_loss=f"{critic_loss.item():.3f}",
                    actor_loss=f"{actor_loss.item():.3f}",
                    temperature=f"{temperature.item():.3f}",
                )
        progress_bar.close()
        if reward_threshold is not None:
            with np.errstate(
                invalid="ignore"
            ):  # NaN entries (no finished episode yet) compare as False
                reaching_entries = np.flatnonzero(
                    mean_episode_return_per_step >= reward_threshold
                )
            if reaching_entries.size > 0:
                timesteps_to_threshold = int(
                    (reaching_entries[0] + 1) * self.number_of_environments
                )
                print(
                    f"Mean return first reached {reward_threshold:g} after {timesteps_to_threshold:,} timesteps."
                )
            else:
                print(f"Mean return never reached {reward_threshold:g}.")
        save_plot_path = Path(f"train_results/sac/{self.environment.spec.id}")
        save_plot_path.mkdir(parents=True, exist_ok=True)
        if live_plot is not None:
            live_plot.finish(
                mean_episode_return_per_step,
                save_plot_path / plot_path,
            )
        return mean_episode_return_per_step

    # --------------------------------------------------------------- save/load
    def save(self, path):
        torch.save(
            {
                "actor": self.actor_network.state_dict(),
                "critics": self.critic_networks.state_dict(),
                "target_critics": self.target_critic_networks.state_dict(),
                "log_temperature": self.log_temperature.detach().cpu(),
            },
            path,
        )

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor_network.load_state_dict(checkpoint["actor"])
        self.critic_networks.load_state_dict(checkpoint["critics"])
        self.target_critic_networks.load_state_dict(checkpoint["target_critics"])
        self.log_temperature.data.copy_(checkpoint["log_temperature"].to(self.device))
