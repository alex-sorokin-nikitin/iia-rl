import gymnasium as gym

from iia_rl.algorithms import PPO

env = gym.make("Humanoid-v5", render_mode="human")

model = PPO(env)
model.load("config/ppo64.zip")

obs, _ = env.reset()
done = False

while not done:
    action = model.act(obs)
    new_obs, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated
    obs = new_obs

env.close()
