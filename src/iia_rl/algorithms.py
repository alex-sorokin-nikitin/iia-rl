import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal
from tqdm import tqdm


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


class PPO:
    """PPO-Clip with GAE on a vectorized environment.

    `environment` must be a gymnasium VectorEnv created with SAME_STEP autoreset
    (use `make_vectorized_environment`). Supports Discrete actions (categorical
    policy) and Box actions (diagonal Gaussian). All rollout/minibatch storage
    is preallocated once and reused every update.

    One update uses `steps_per_rollout * number_of_environments` transitions,
    split into minibatches of `minibatch_size` (which must divide that number).
    """

    def __init__(
        self,
        environment: gym.vector.VectorEnv,
        discount_factor: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coefficient: float = 0.2,
        learning_rate: float = 3e-4,
        steps_per_rollout: int = 256,
        minibatch_size: int = 512,
        epochs_per_update: int = 10,
        hidden_layer_sizes: tuple[int, ...] = (64, 64),
        device: str | None = None,
    ):
        autoreset_mode_enum = getattr(gym.vector, "AutoresetMode", None)
        autoreset_mode = environment.metadata.get("autoreset_mode")
        if autoreset_mode_enum is None or autoreset_mode not in (
            autoreset_mode_enum.SAME_STEP,
            "SameStep",
        ):
            raise ValueError(
                "PPO needs a vector env with SAME_STEP autoreset (gymnasium >= 1.1). "
                "Create it with make_vectorized_environment(...)."
            )

        self.environment = environment
        self.number_of_environments = environment.num_envs
        self.discount_factor = discount_factor
        self.gae_lambda = gae_lambda
        self.clip_coefficient = clip_coefficient
        self.learning_rate = learning_rate
        self.steps_per_rollout = steps_per_rollout
        self.transitions_per_update = steps_per_rollout * self.number_of_environments
        assert self.transitions_per_update % minibatch_size == 0, (
            f"steps_per_rollout * number_of_environments ({self.transitions_per_update}) "
            f"must be divisible by minibatch_size ({minibatch_size})"
        )
        self.minibatch_size = minibatch_size
        self.epochs_per_update = epochs_per_update
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        observation_space = environment.single_observation_space
        action_space = environment.single_action_space
        observation_dimension = int(np.prod(observation_space.shape))
        self.is_discrete = isinstance(action_space, gym.spaces.Discrete)

        # ---- networks
        if self.is_discrete:
            action_dimension = int(action_space.n)
            self.actor_network = multilayer_perceptron(
                observation_dimension,
                action_dimension,
                hidden_layer_sizes,
                output_layer_gain=0.01,
            ).to(self.device)
            self.log_standard_deviation = None
            actor_parameters = list(self.actor_network.parameters())
        else:
            action_dimension = int(np.prod(action_space.shape))
            self.actor_network = multilayer_perceptron(
                observation_dimension,
                action_dimension,
                hidden_layer_sizes,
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
            hidden_layer_sizes,
        ).to(self.device)
        self.actor_optimizer = torch.optim.Adam(
            actor_parameters, lr=learning_rate, eps=1e-5
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic_network.parameters(), lr=learning_rate, eps=1e-5
        )

        # ---- preallocated rollout buffers, shape (steps_per_rollout, number_of_environments, ...)
        float32_tensor_options = {"dtype": torch.float32, "device": self.device}
        rollout_shape = (steps_per_rollout, self.number_of_environments)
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

        # flat (steps_per_rollout * number_of_environments, ...) views sharing storage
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
        """Fill the buffers with steps_per_rollout x number_of_environments transitions."""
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
        )  # (steps_per_rollout, number_of_environments)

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
    def train(self, total_timesteps: int, recent_episodes_window: int = 20):
        number_of_updates = total_timesteps // self.transitions_per_update
        mean_episode_return_per_update = np.zeros(number_of_updates, dtype=np.float32)
        # ring buffer of the most recent finished-episode returns
        recent_episode_returns = np.zeros(recent_episodes_window, dtype=np.float32)
        running_episode_returns = np.zeros(
            self.number_of_environments, dtype=np.float32
        )
        number_of_finished_episodes = 0

        observations, _ = self.environment.reset()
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
            progress_bar.update(self.transitions_per_update)
            progress_bar.set_postfix(
                average_return=f"{mean_episode_return_per_update[update_index]:.1f}",
                policy_loss=f"{policy_loss:.3f}",
                value_loss=f"{value_loss:.2f}",
            )
        progress_bar.close()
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


class A2C:
    """Advantage Actor-Critic (synchronous) on a vectorized environment.
 
    `environment` must be a gymnasium VectorEnv created with SAME_STEP autoreset
    (use `make_vectorized_environment`). Supports Discrete actions (categorical
    policy) and Box actions (diagonal Gaussian). All rollout storage is
    preallocated once and reused every update.
 
    Each update collects `steps_per_rollout` steps from every environment,
    computes Generalized Advantage Estimates (GAE), and takes exactly one
    gradient step on the actor and one on the critic using the whole batch.
    """
 
    def __init__(
        self,
        environment: gym.vector.VectorEnv,
        discount_factor: float = 0.99,
        gae_lambda: float = 0.95,
        learning_rate: float = 7e-4,
        steps_per_rollout: int = 16,
        hidden_layer_sizes: tuple[int, ...] = (256, 256),
        device: str | None = None,
    ):
        # With SAME_STEP autoreset, an environment that finishes an episode is reset
        # immediately inside the same step() call, and the last observation of the
        # finished episode is returned in info["final_obs"]. The rollout code relies on this.
        autoreset_mode_enum = getattr(gym.vector, "AutoresetMode", None)
        autoreset_mode = environment.metadata.get("autoreset_mode")
        if autoreset_mode_enum is None or autoreset_mode not in (
            autoreset_mode_enum.SAME_STEP,
            "SameStep",
        ):
            raise ValueError(
                "A2C needs a vector env with SAME_STEP autoreset (gymnasium >= 1.1). "
                "Create it with make_vectorized_environment(...)."
            )
 
        self.environment = environment
        self.number_of_environments = environment.num_envs
        self.discount_factor = discount_factor
        self.gae_lambda = gae_lambda
        self.steps_per_rollout = steps_per_rollout
        self.transitions_per_update = steps_per_rollout * self.number_of_environments
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
 
        observation_space = environment.single_observation_space
        action_space = environment.single_action_space
        observation_dimension = int(np.prod(observation_space.shape))
        self.is_discrete = isinstance(action_space, gym.spaces.Discrete)
 
        # ---- networks
        # The actor outputs action logits (discrete) or the Gaussian mean (continuous).
        # For continuous actions the standard deviation is a learned, state-independent parameter.
        if self.is_discrete:
            action_dimension = int(action_space.n)
            self.actor_network = multilayer_perceptron(
                observation_dimension, action_dimension, hidden_layer_sizes,
            ).to(self.device)
            self.log_standard_deviation = None
            actor_parameters = list(self.actor_network.parameters())
        else:
            action_dimension = int(np.prod(action_space.shape))
            self.actor_network = multilayer_perceptron(
                observation_dimension, action_dimension, hidden_layer_sizes,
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
            observation_dimension, 1, hidden_layer_sizes,
        ).to(self.device)
 
        # One optimizer per network, so each network is updated only by its own loss.
        self.actor_optimizer = torch.optim.Adam(
            actor_parameters, lr=learning_rate, eps=1e-5
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic_network.parameters(), lr=learning_rate, eps=1e-5
        )
 
        # ---- preallocated rollout buffers, shape (steps_per_rollout, number_of_environments, ...)
        float32_tensor_options = dict(dtype=torch.float32, device=self.device)
        rollout_shape = (steps_per_rollout, self.number_of_environments)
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
 
        # Flat (steps_per_rollout * number_of_environments, ...) views that share storage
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
                    distribution.probs.argmax() if self.is_discrete else distribution.mean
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
        self, observations, running_episode_returns, recent_episode_returns,
        number_of_finished_episodes,
    ):
        """Fill the buffers with steps_per_rollout x number_of_environments transitions."""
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
                else np.clip(actions_numpy, self.action_lower_bound, self.action_upper_bound)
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
                        np.asarray(info["final_obs"][environment_index], dtype=np.float32).reshape(-1)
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
        state_values = self.value_buffer.cpu().numpy()  # (steps_per_rollout, number_of_environments)
 
        # Walk backwards through time so each step can reuse the advantage of the following step.
        last_generalized_advantage = np.zeros(self.number_of_environments, dtype=np.float32)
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
                + self.discount_factor * self.gae_lambda * is_not_terminal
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
    def train(self, total_timesteps: int, recent_episodes_window: int = 20):
        number_of_updates = total_timesteps // self.transitions_per_update
 
        # Preallocated logging storage: one slot per update, plus a ring buffer holding
        # the returns of the most recently finished episodes.
        mean_episode_return_per_update = np.full(
            number_of_updates, np.nan, dtype=np.float32
        )
        recent_episode_returns = np.zeros(recent_episodes_window, dtype=np.float32)
        running_episode_returns = np.zeros(self.number_of_environments, dtype=np.float32)
        number_of_finished_episodes = 0
 
        observations, _ = self.environment.reset()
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
                    :min(number_of_finished_episodes, recent_episodes_window)
                ].mean()
            progress_bar.update(self.transitions_per_update)
            progress_bar.set_postfix(
                average_return=f"{mean_episode_return_per_update[update_index]:.1f}",
                policy_loss=f"{policy_loss:.3f}",
                value_loss=f"{value_loss:.2f}",
            )
        progress_bar.close()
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