import gymnasium as gym
import numpy as np

from iia_rl.algorithms import PPO

env = gym.make_vec(
    "Humanoid-v5",
    num_envs=1,
    vectorization_mode=gym.VectorizeMode.SYNC,
    vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
    render_mode="human",
)

model = PPO(env, steps_per_rollout=1024, hidden_layer_sizes=(256, 256))
model.load(path="config/ppo.zip")

obs, _ = env.reset(seed=111)
done = False

while not done:
    action = model.act(obs, deterministic=True)
    new_obs, reward, terminated, truncated, _ = env.step(np.asarray([action]))
    done = terminated or truncated
    obs = new_obs

env.close()
