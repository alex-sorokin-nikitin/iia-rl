import gymnasium as gym
from stable_baselines3 import SAC

env = gym.make(
    "Humanoid-v5",
    exclude_current_positions_from_observation=False,
    render_mode="human",
)

model = SAC.load(path="config/sac.zip", env=env)

obs, _ = env.reset(seed=2026)
done = False

while not done:
    action, _ = model.predict(obs, deterministic=True)
    new_obs, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated
    obs = new_obs

env.close()
