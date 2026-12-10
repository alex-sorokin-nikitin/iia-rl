import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Distribution, Normal
from tqdm import tqdm, trange


def mlp_reinforce(in_dim: int, out_dim: int, hidden: int = 128) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, out_dim),
    )


class REINFORCE:
    """REINFORCE with a learned state-value baseline.

    Supports Discrete action spaces (categorical policy) and
    Box action spaces (diagonal Gaussian policy).
    """

    def __init__(
        self,
        env: gym.Env,
        gamma: float = 0.99,
        policy_lr: float = 1e-3,
        value_lr: float = 1e-3,
        hidden: int = 128,
        entropy_coef: float = 0.0,
        normalize_advantages: bool = True,
        max_steps: int | None = None,
        device: str | None = None,
    ):
        self.env = env
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.normalize_advantages = normalize_advantages
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        obs_dim = int(np.prod(env.observation_space.shape))
        self.discrete = isinstance(env.action_space, gym.spaces.Discrete)

        if self.discrete:
            act_dim = int(env.action_space.n)
            self.policy = mlp_reinforce(obs_dim, act_dim, hidden).to(self.device)
            self.log_std = None
            policy_params = list(self.policy.parameters())
        else:
            act_dim = int(np.prod(env.action_space.shape))
            self.policy = mlp_reinforce(obs_dim, act_dim, hidden).to(self.device)
            self.log_std = nn.Parameter(torch.zeros(act_dim, device=self.device))
            policy_params = list(self.policy.parameters()) + [self.log_std]
            self.act_low = env.action_space.low
            self.act_high = env.action_space.high

        self.value = mlp_reinforce(obs_dim, 1, hidden).to(self.device)

        # Preallocated per-episode buffers (reused every episode)
        self.max_steps = max_steps or (env.spec.max_episode_steps if env.spec else None)
        if self.max_steps is None:
            raise ValueError(
                "Env has no max_episode_steps; pass max_steps to REINFORCE(...)."
            )
        self.states_buf = torch.zeros(
            (self.max_steps, obs_dim), dtype=torch.float32, device=self.device
        )
        if self.discrete:
            self.actions_buf = torch.zeros(
                self.max_steps, dtype=torch.long, device=self.device
            )
        else:
            self.actions_buf = torch.zeros(
                (self.max_steps, act_dim), dtype=torch.float32, device=self.device
            )
        self.rewards_buf = np.zeros(self.max_steps, dtype=np.float32)

        self.policy_opt = torch.optim.Adam(policy_params, lr=policy_lr)
        self.value_opt = torch.optim.Adam(self.value.parameters(), lr=value_lr)

    # ------------------------------------------------------------------ utils
    def _obs(self, obs) -> torch.Tensor:
        return torch.as_tensor(
            np.asarray(obs, dtype=np.float32).reshape(-1), device=self.device
        )

    def _dist(self, obs: torch.Tensor):
        out = self.policy(obs)
        if self.discrete:
            return Categorical(logits=out)
        return Normal(out, self.log_std.exp())

    def act(self, obs, deterministic: bool = False):
        """Pick an action for a single observation (for evaluation / rollout)."""
        with torch.no_grad():
            dist = self._dist(self._obs(obs))
            if deterministic:
                a = dist.probs.argmax() if self.discrete else dist.mean
            else:
                a = dist.sample()
        if self.discrete:
            return int(a.item())
        return np.clip(a.cpu().numpy(), self.act_low, self.act_high)

    def _discounted_returns(self, rewards) -> torch.Tensor:
        returns = np.zeros(len(rewards), dtype=np.float32)
        g = 0.0
        for t in reversed(range(len(rewards))):
            g = rewards[t] + self.gamma * g
            returns[t] = g
        return torch.as_tensor(returns, device=self.device)

    # ------------------------------------------------------------------ train
    def train(self, total_episodes: int, avg_window: int = 50):
        episode_returns = np.zeros(total_episodes, dtype=np.float32)

        pbar = trange(1, total_episodes + 1, desc="Training", unit="ep")
        for ep in pbar:
            obs, _ = self.env.reset()
            done = False
            T = 0

            # --- collect one full episode with the current policy
            while not done and T < self.max_steps:
                s = self._obs(obs)
                with torch.no_grad():
                    a = self._dist(s).sample()
                env_a = (
                    int(a.item())
                    if self.discrete
                    else np.clip(a.cpu().numpy(), self.act_low, self.act_high)
                )
                obs, r, terminated, truncated, _ = self.env.step(env_a)
                done = terminated or truncated

                self.states_buf[T] = s
                self.actions_buf[T] = a
                self.rewards_buf[T] = r
                T += 1

            states_t = self.states_buf[:T]
            actions_t = self.actions_buf[:T]
            rewards = self.rewards_buf[:T]
            returns = self._discounted_returns(rewards)

            # --- value baseline update: regress V(s) toward the return G_t
            values = self.value(states_t).squeeze(-1)
            value_loss = nn.functional.mse_loss(values, returns)
            self.value_opt.zero_grad()
            value_loss.backward()
            self.value_opt.step()

            # --- policy update: grad log pi(a|s) * (G_t - V(s))
            advantages = returns - values.detach()
            if self.normalize_advantages and len(advantages) > 1:
                advantages = (advantages - advantages.mean()) / (
                    advantages.std() + 1e-8
                )

            dist = self._dist(states_t)
            log_probs = dist.log_prob(actions_t)
            entropy = dist.entropy()
            if not self.discrete:  # sum over action dimensions
                log_probs = log_probs.sum(-1)
                entropy = entropy.sum(-1)

            policy_loss = (
                -(log_probs * advantages).mean() - self.entropy_coef * entropy.mean()
            )
            self.policy_opt.zero_grad()
            policy_loss.backward()
            self.policy_opt.step()

            episode_returns[ep - 1] = rewards.sum()
            pbar.set_postfix(
                avg_return=f"{episode_returns[max(0, ep - avg_window) : ep].mean():.1f}",
                pi_loss=f"{policy_loss.item():.3f}",
                v_loss=f"{value_loss.item():.2f}",
            )

        return episode_returns

    # --------------------------------------------------------------- save/load
    def save(self, path):
        torch.save(
            {
                "policy": self.policy.state_dict(),
                "value": self.value.state_dict(),
                "log_std": None
                if self.log_std is None
                else self.log_std.detach().cpu(),
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(ckpt["policy"])
        self.value.load_state_dict(ckpt["value"])
        if ckpt["log_std"] is not None:
            self.log_std.data.copy_(ckpt["log_std"].to(self.device))


def mlp_ppo(
    in_dim: int,
    out_dim: int,
    hidden: tuple[int, ...] = (256, 256),
    out_gain: float = 1.0,
) -> nn.Sequential:
    layers = []
    prev = in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.Tanh()]
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    net = nn.Sequential(*layers)

    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(net[-1].weight, gain=out_gain)
    return net


class PPO:
    def __init__(
        self,
        env: gym.Env,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        lr: float = 3e-4,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        ent_coef: float = 0.0,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        target_kl: float | None = None,
        anneal_lr: bool = True,
        hidden: tuple[int, ...] = (256, 256),
        device: str | None = None,
    ):
        assert n_steps % batch_size == 0, "n_steps must be divisible by batch_size"
        self.env = env
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.lr = lr
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl
        self.anneal_lr = anneal_lr
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        obs_dim = int(np.prod(env.observation_space.shape))
        self.discrete = isinstance(env.action_space, gym.spaces.Discrete)

        # ---- networks
        if self.discrete:
            act_dim = int(env.action_space.n)
            self.actor = mlp_ppo(obs_dim, act_dim, hidden, out_gain=0.01).to(
                self.device
            )
            self.log_std = None
            params = list(self.actor.parameters())
        else:
            act_dim = int(np.prod(env.action_space.shape))
            self.actor = mlp_ppo(obs_dim, act_dim, hidden, out_gain=0.01).to(
                self.device
            )
            self.log_std = nn.Parameter(-torch.ones(act_dim, device=self.device))
            self.act_low = env.action_space.low
            self.act_high = env.action_space.high
            params = list(self.actor.parameters()) + [self.log_std]
        self.critic = mlp_ppo(obs_dim, 1, hidden, out_gain=1.0).to(self.device)
        params += list(self.critic.parameters())
        self.optimizer = torch.optim.Adam(params, lr=lr, eps=1e-5)
        self.params = params

        # ---- preallocated rollout buffers (reused every update)
        f32 = {"dtype": torch.float32, "device": self.device}
        self.obs_buf = torch.zeros((n_steps, obs_dim), **f32)
        if self.discrete:
            self.act_buf = torch.zeros(n_steps, dtype=torch.long, device=self.device)
        else:
            self.act_buf = torch.zeros((n_steps, act_dim), **f32)
        self.logp_buf = torch.zeros(n_steps, **f32)
        self.val_buf = torch.zeros(n_steps, **f32)
        self.adv_buf = torch.zeros(n_steps, **f32)
        self.ret_buf = torch.zeros(n_steps, **f32)
        self.idx_buf = torch.arange(n_steps, device=self.device)
        # rewards / dones are written every step: keep them on CPU to avoid GPU syncs
        self.rew_buf = np.zeros(n_steps, dtype=np.float32)
        self.done_buf = np.zeros(n_steps, dtype=np.float32)
        self.adv_np = np.zeros(n_steps, dtype=np.float32)

    # ------------------------------------------------------------------ utils
    def _to_obs(self, obs) -> torch.Tensor:
        return torch.as_tensor(
            np.asarray(obs, dtype=np.float32).reshape(-1), device=self.device
        )

    def _dist(self, obs: torch.Tensor):
        out = self.actor(obs)
        if self.discrete:
            return Categorical(logits=out)
        return Normal(out, self.log_std.exp())

    def _log_prob(self, dist, actions: torch.Tensor) -> torch.Tensor:
        lp = dist.log_prob(actions)
        return lp if self.discrete else lp.sum(-1)

    def _entropy(self, dist) -> torch.Tensor:
        ent = dist.entropy()
        return ent if self.discrete else ent.sum(-1)

    def act(self, obs, deterministic: bool = False):
        """Pick an action for a single observation (for evaluation)."""
        with torch.no_grad():
            dist = self._dist(self._to_obs(obs))
            if deterministic:
                a = dist.probs.argmax() if self.discrete else dist.mean
            else:
                a = dist.sample()
        if self.discrete:
            return int(a.item())
        return np.clip(a.cpu().numpy(), self.act_low, self.act_high)

    # ---------------------------------------------------------------- rollout
    def _collect_rollout(self, obs, ep_ret, ep_buf, n_eps):
        """Fill the buffers with n_steps of experience. Returns updated state."""
        ep_window = len(ep_buf)
        for t in range(self.n_steps):
            o = self._to_obs(obs)
            with torch.no_grad():
                dist = self._dist(o)
                a = dist.sample()
                lp = self._log_prob(dist, a)
                v = self.critic(o).squeeze(-1)

            self.obs_buf[t] = o
            self.act_buf[t] = a
            self.logp_buf[t] = lp
            self.val_buf[t] = v

            if self.discrete:
                env_a = int(a.item())
            else:  # store the raw sample, clip only what the env sees
                env_a = np.clip(a.cpu().numpy(), self.act_low, self.act_high)
            obs, r, terminated, truncated, _ = self.env.step(env_a)
            ep_ret += r

            # time-limit truncation is not a real terminal: bootstrap from V(s')
            if truncated and not terminated:
                with torch.no_grad():
                    r += self.gamma * self.critic(self._to_obs(obs)).item()

            self.rew_buf[t] = r
            done = terminated or truncated
            self.done_buf[t] = float(done)
            if done:
                ep_buf[n_eps % ep_window] = ep_ret
                n_eps += 1
                ep_ret = 0.0
                obs, _ = self.env.reset()
        return obs, ep_ret, n_eps

    def _compute_gae(self, last_obs):
        with torch.no_grad():
            last_value = self.critic(self._to_obs(last_obs)).item()
        values = self.val_buf.cpu().numpy()

        last_gae = 0.0
        for t in reversed(range(self.n_steps)):
            non_terminal = 1.0 - self.done_buf[t]
            next_value = last_value if t == self.n_steps - 1 else values[t + 1]
            delta = self.rew_buf[t] + self.gamma * next_value * non_terminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * non_terminal * last_gae
            self.adv_np[t] = last_gae

        self.adv_buf.copy_(torch.from_numpy(self.adv_np))
        self.ret_buf.copy_(self.adv_buf + self.val_buf)

    # ----------------------------------------------------------------- update
    def _update(self):
        n_mb = self.n_steps // self.batch_size
        for _ in range(self.n_epochs):
            self.idx_buf.copy_(torch.randperm(self.n_steps, device=self.device))
            kl_sum = torch.zeros((), device=self.device)

            for start in range(0, self.n_steps, self.batch_size):
                mb = self.idx_buf[start : start + self.batch_size]
                obs, actions = self.obs_buf[mb], self.act_buf[mb]
                old_logp, adv, ret = (
                    self.logp_buf[mb],
                    self.adv_buf[mb],
                    self.ret_buf[mb],
                )

                dist = self._dist(obs)
                new_logp = self._log_prob(dist, actions)
                entropy = self._entropy(dist).mean()
                value = self.critic(obs).squeeze(-1)

                log_ratio = new_logp - old_logp
                ratio = log_ratio.exp()
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                pg_loss = torch.max(
                    -adv * ratio,
                    -adv * ratio.clamp(1 - self.clip_coef, 1 + self.clip_coef),
                ).mean()
                v_loss = 0.5 * (value - ret).pow(2).mean()
                loss = pg_loss + self.vf_coef * v_loss - self.ent_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    kl_sum += ((ratio - 1) - log_ratio).mean()

            if self.target_kl is not None and (kl_sum / n_mb).item() > self.target_kl:
                break

        # stats from the last minibatch (one sync per update)
        return pg_loss.item(), v_loss.item(), (kl_sum / n_mb).item()

    # ------------------------------------------------------------------ train
    def train(self, total_timesteps: int, ep_window: int = 20):
        n_updates = total_timesteps // self.n_steps
        update_returns = np.full(n_updates, np.nan, dtype=np.float32)
        ep_buf = np.zeros(ep_window, dtype=np.float32)  # ring buffer of recent returns
        n_eps, ep_ret = 0, 0.0

        obs, _ = self.env.reset()
        pbar = tqdm(total=n_updates * self.n_steps, desc="Training", unit="step")
        for upd in range(n_updates):
            if self.anneal_lr:
                for g in self.optimizer.param_groups:
                    g["lr"] = self.lr * (1.0 - upd / n_updates)

            obs, ep_ret, n_eps = self._collect_rollout(obs, ep_ret, ep_buf, n_eps)
            self._compute_gae(obs)
            pg_loss, v_loss, kl = self._update()

            if n_eps > 0:
                update_returns[upd] = ep_buf[: min(n_eps, ep_window)].mean()
            pbar.update(self.n_steps)
            pbar.set_postfix(
                avg_return=f"{update_returns[upd]:.1f}",
                pi_loss=f"{pg_loss:.3f}",
                v_loss=f"{v_loss:.2f}",
                kl=f"{kl:.4f}",
            )
        pbar.close()
        return update_returns

    # --------------------------------------------------------------- save/load
    def save(self, path):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "log_std": None
                if self.log_std is None
                else self.log_std.detach().cpu(),
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if ckpt["log_std"] is not None:
            self.log_std.data.copy_(ckpt["log_std"].to(self.device))


def mlp(
    in_dim: int,
    out_dim: int,
    hidden: tuple[int, ...] = (64, 64),
    out_gain: float = 1.0,
) -> nn.Sequential:
    layers = []
    prev = in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.Tanh()]
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    net = nn.Sequential(*layers)

    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(net[-1].weight, gain=out_gain)
    return net


class VecPPO:
    """PPO-Clip with GAE on a vectorized environment.

    `env` must be a gymnasium VectorEnv created with SAME_STEP autoreset
    (use `make_vec_env`). Supports Discrete actions (categorical policy) and
    Box actions (diagonal Gaussian). All rollout/minibatch storage is
    preallocated once and reused every update.

    One update uses `n_steps * n_envs` transitions, split into minibatches of
    `batch_size` (which must divide `n_steps * n_envs`).
    """

    def __init__(
        self,
        env: gym.vector.VectorEnv,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        lr: float = 3e-4,
        n_steps: int = 256,
        batch_size: int = 512,
        n_epochs: int = 10,
        ent_coef: float = 0.0,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        target_kl: float | None = None,
        anneal_lr: bool = True,
        hidden: tuple[int, ...] = (256, 256),
        device: str | None = None,
    ):
        autoreset_cls = getattr(gym.vector, "AutoresetMode", None)
        mode = env.metadata.get("autoreset_mode")
        if autoreset_cls is None or mode not in (autoreset_cls.SAME_STEP, "SameStep"):
            raise ValueError(
                "PPO needs a vector env with SAME_STEP autoreset (gymnasium >= 1.1). "
                "Create it with make_vec_env(...)."
            )

        self.env = env
        self.n_envs = env.num_envs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.lr = lr
        self.n_steps = n_steps
        self.batch_total = n_steps * self.n_envs
        assert self.batch_total % batch_size == 0, (
            f"n_steps * n_envs ({self.batch_total}) must be divisible by batch_size ({batch_size})"
        )
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl
        self.anneal_lr = anneal_lr
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        obs_space, act_space = env.single_observation_space, env.single_action_space
        obs_dim = int(np.prod(obs_space.shape))
        self.discrete = isinstance(act_space, gym.spaces.Discrete)

        # ---- networks
        if self.discrete:
            act_dim = int(act_space.n)
            self.actor = mlp(obs_dim, act_dim, hidden, out_gain=0.01).to(self.device)
            self.log_std = None
            params = list(self.actor.parameters())
        else:
            act_dim = int(np.prod(act_space.shape))
            self.actor = mlp(obs_dim, act_dim, hidden, out_gain=0.01).to(self.device)
            self.log_std = nn.Parameter(-torch.ones(act_dim, device=self.device))
            self.act_low, self.act_high = act_space.low, act_space.high
            params = list(self.actor.parameters()) + [self.log_std]
        self.critic = mlp(obs_dim, 1, hidden, out_gain=1.0).to(self.device)
        params += list(self.critic.parameters())
        self.optimizer = torch.optim.Adam(params, lr=lr, eps=1e-5)
        self.params = params

        # ---- preallocated rollout buffers, shape (n_steps, n_envs, ...)
        f32 = {"dtype": torch.float32, "device": self.device}
        shape = (n_steps, self.n_envs)
        self.obs_buf = torch.zeros(shape + (obs_dim,), **f32)
        if self.discrete:
            self.act_buf = torch.zeros(shape, dtype=torch.long, device=self.device)
        else:
            self.act_buf = torch.zeros(shape + (act_dim,), **f32)
        self.logp_buf = torch.zeros(shape, **f32)
        self.val_buf = torch.zeros(shape, **f32)
        self.adv_buf = torch.zeros(shape, **f32)
        self.ret_buf = torch.zeros(shape, **f32)
        self.idx_buf = torch.arange(self.batch_total, device=self.device)
        # rewards / dones are written every step: keep them on CPU (no GPU syncs)
        self.rew_buf = np.zeros(shape, dtype=np.float32)
        self.done_buf = np.zeros(shape, dtype=np.float32)
        self.adv_np = np.zeros(shape, dtype=np.float32)

        # flat (n_steps * n_envs, ...) views sharing storage with the buffers above
        self.b_obs = self.obs_buf.view(self.batch_total, obs_dim)
        self.b_act = self.act_buf.view((self.batch_total,) + self.act_buf.shape[2:])
        self.b_logp = self.logp_buf.view(-1)
        self.b_adv = self.adv_buf.view(-1)
        self.b_ret = self.ret_buf.view(-1)

    # ------------------------------------------------------------------ utils
    def _to_obs(self, obs) -> torch.Tensor:
        """(n_envs, *obs_shape) numpy -> (n_envs, obs_dim) tensor on device."""
        return torch.as_tensor(
            np.asarray(obs, dtype=np.float32).reshape(self.n_envs, -1),
            device=self.device,
        )

    def _dist(self, obs: torch.Tensor):
        out = self.actor(obs)
        if self.discrete:
            return Categorical(logits=out)
        return Normal(out, self.log_std.exp())

    def _log_prob(self, dist, actions: torch.Tensor) -> torch.Tensor:
        lp = dist.log_prob(actions)
        return lp if self.discrete else lp.sum(-1)

    def _entropy(self, dist) -> torch.Tensor:
        ent = dist.entropy()
        return ent if self.discrete else ent.sum(-1)

    def act(self, obs, deterministic: bool = False):
        """Pick an action for a single (non-vectorized) observation."""
        with torch.no_grad():
            o = torch.as_tensor(
                np.asarray(obs, dtype=np.float32).reshape(-1), device=self.device
            )
            dist = self._dist(o)
            if deterministic:
                a = dist.probs.argmax() if self.discrete else dist.mean
            else:
                a = dist.sample()
        if self.discrete:
            return int(a.item())
        return np.clip(a.cpu().numpy(), self.act_low, self.act_high)

    # ---------------------------------------------------------------- rollout
    def _collect_rollout(self, obs, ep_ret, ep_buf, n_eps):
        """Fill the buffers with n_steps x n_envs transitions."""
        ep_window = len(ep_buf)
        for t in range(self.n_steps):
            o = self._to_obs(obs)
            with torch.no_grad():
                dist = self._dist(o)
                a = dist.sample()
                lp = self._log_prob(dist, a)
                v = self.critic(o).squeeze(-1)

            self.obs_buf[t] = o
            self.act_buf[t] = a
            self.logp_buf[t] = lp
            self.val_buf[t] = v

            a_np = a.cpu().numpy()
            # store the raw sample, clip only what the env sees
            env_a = (
                a_np if self.discrete else np.clip(a_np, self.act_low, self.act_high)
            )
            obs, r, terminated, truncated, info = self.env.step(env_a)

            r = np.asarray(r, dtype=np.float32)
            ep_ret += r
            done = np.logical_or(terminated, truncated)

            # time-limit truncation is not a real terminal: bootstrap from V(final obs)
            reward = r.copy()
            time_out = np.logical_and(truncated, np.logical_not(terminated))
            if time_out.any():
                idx = np.flatnonzero(time_out)
                final = np.stack(
                    [
                        np.asarray(info["final_obs"][i], dtype=np.float32).reshape(-1)
                        for i in idx
                    ]
                )
                with torch.no_grad():
                    fv = self.critic(
                        torch.as_tensor(final, device=self.device)
                    ).squeeze(-1)
                reward[idx] += self.gamma * fv.cpu().numpy()

            self.rew_buf[t] = reward
            self.done_buf[t] = done

            for i in np.flatnonzero(done):
                ep_buf[n_eps % ep_window] = ep_ret[i]
                n_eps += 1
                ep_ret[i] = 0.0
        return obs, n_eps

    def _compute_gae(self, last_obs):
        with torch.no_grad():
            last_value = self.critic(self._to_obs(last_obs)).squeeze(-1).cpu().numpy()
        values = self.val_buf.cpu().numpy()  # (n_steps, n_envs)

        last_gae = np.zeros(self.n_envs, dtype=np.float32)
        for t in reversed(range(self.n_steps)):
            non_terminal = 1.0 - self.done_buf[t]
            next_value = last_value if t == self.n_steps - 1 else values[t + 1]
            delta = self.rew_buf[t] + self.gamma * next_value * non_terminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * non_terminal * last_gae
            self.adv_np[t] = last_gae

        self.adv_buf.copy_(torch.from_numpy(self.adv_np))
        self.ret_buf.copy_(self.adv_buf + self.val_buf)

    # ----------------------------------------------------------------- update
    def _update(self):
        n_mb = self.batch_total // self.batch_size
        for _ in range(self.n_epochs):
            self.idx_buf.copy_(torch.randperm(self.batch_total, device=self.device))
            kl_sum = torch.zeros((), device=self.device)

            for start in range(0, self.batch_total, self.batch_size):
                mb = self.idx_buf[start : start + self.batch_size]
                obs, actions = self.b_obs[mb], self.b_act[mb]
                old_logp, adv, ret = self.b_logp[mb], self.b_adv[mb], self.b_ret[mb]

                dist = self._dist(obs)
                new_logp = self._log_prob(dist, actions)
                entropy = self._entropy(dist).mean()
                value = self.critic(obs).squeeze(-1)

                log_ratio = new_logp - old_logp
                ratio = log_ratio.exp()
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                pg_loss = torch.max(
                    -adv * ratio,
                    -adv * ratio.clamp(1 - self.clip_coef, 1 + self.clip_coef),
                ).mean()
                v_loss = 0.5 * (value - ret).pow(2).mean()
                loss = pg_loss + self.vf_coef * v_loss - self.ent_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    kl_sum += ((ratio - 1) - log_ratio).mean()

            if self.target_kl is not None and (kl_sum / n_mb).item() > self.target_kl:
                break

        # stats from the last minibatch (one sync per update)
        return pg_loss.item(), v_loss.item(), (kl_sum / n_mb).item()

    # ------------------------------------------------------------------ train
    def train(self, total_timesteps: int, ep_window: int = 20):
        n_updates = total_timesteps // self.batch_total
        update_returns = np.full(n_updates, np.nan, dtype=np.float32)
        ep_buf = np.zeros(ep_window, dtype=np.float32)  # ring buffer of recent returns
        ep_ret = np.zeros(self.n_envs, dtype=np.float32)
        n_eps = 0

        obs, _ = self.env.reset()
        pbar = tqdm(total=n_updates * self.batch_total, desc="Training", unit="step")
        for upd in range(n_updates):
            if self.anneal_lr:
                for g in self.optimizer.param_groups:
                    g["lr"] = self.lr * (1.0 - upd / n_updates)

            obs, n_eps = self._collect_rollout(obs, ep_ret, ep_buf, n_eps)
            self._compute_gae(obs)
            pg_loss, v_loss, kl = self._update()

            if n_eps > 0:
                update_returns[upd] = ep_buf[: min(n_eps, ep_window)].mean()
            pbar.update(self.batch_total)
            pbar.set_postfix(
                avg_return=f"{update_returns[upd]:.1f}",
                pi_loss=f"{pg_loss:.3f}",
                v_loss=f"{v_loss:.2f}",
                kl=f"{kl:.4f}",
            )
        pbar.close()
        return update_returns

    # --------------------------------------------------------------- save/load
    def save(self, path):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "log_std": None
                if self.log_std is None
                else self.log_std.detach().cpu(),
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if ckpt["log_std"] is not None:
            self.log_std.data.copy_(ckpt["log_std"].to(self.device))


def create_mlp(in_dim: int, hidden_dim: tuple[int, int], out_dim: int) -> nn.Sequential:
    layers = [nn.Linear(in_dim, hidden_dim[1])]
    for _ in range(hidden_dim[0]):
        layers += [nn.Linear(hidden_dim[1], hidden_dim[1]), nn.Tanh()]
    layers.append(nn.Linear(hidden_dim[1], out_dim))
    return nn.Sequential(*layers)


class PPOTest:
    def __init__(self, env: gym.vector.VectorEnv, **kwargs):
        self.env = env
        self.device = torch.device(
            kwargs.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )

        total_observation_dim = int(np.prod(self.env.single_observation_space))
        total_action_dim = int(np.prod(self.env.single_action_space))

        self.policy_net = create_mlp(
            total_observation_dim,
            (256, 256),
            total_action_dim,
        ).to(self.device)
        self.value_net = create_mlp(total_observation_dim, (256, 256), 1).to(
            self.device
        )
        self.log_std = nn.Parameter(
            kwargs.get("initial_std", -1.5)
            * torch.ones(total_action_dim, dtype=torch.float32, device=self.device)
        )

        self.optimizer = torch.optim.Adam(
            self.policy_net.parameters() + self.value_net.parameters() + [self.log_std],
            lr=kwargs.get("learning_rate", 0.003),
        )

        self.discount_rate: float = kwargs.get("discount_rate", 0.99)
        self.gae_lambda: float = kwargs.get("gae_lambda", 0.95)
        self.n_steps: int = kwargs.get("n_steps", 100)
        self.clip_coef: float = kwargs.get("clip_coef", 0.2)

    def train(self, total_timesteps: int):
        observation, _ = self.env.reset()
        n_updates = total_timesteps // (self.env.num_envs * self.n_steps)
        for update in range(n_updates):
            for step in range(self.n_steps):
                observation_tensor = self._tensorize_observation(observation)
                with torch.no_grad():
                    distribution = self._get_distribution(observation_tensor)
                    action_tensor = distribution.sample()
                    log_probs = self._get_log_probs(distribution, action_tensor)
                    values = self.value_net(observation_tensor)

                action = action_tensor.cpu().numpy()
                observation, reward, terminated, truncated, _ = self.env.step(action)

            self.update()

    def update(self):
        pass

    def _get_distribution(self, observation: torch.Tensor):
        return Normal(loc=self.policy_net(observation), scale=self.log_std.exp())

    def _get_log_probs(self, distribution: Distribution, action: torch.Tensor):
        return distribution.log_prob(action).sum(-1)

    def _tensorize_observation(self, observation) -> torch.Tensor:
        return torch.tensor(
            np.array(observation, dtype=np.float32).reshape(self.env.num_envs, -1),
            dtype=torch.float32,
            device=self.device,
        )
