import gymnasium as gym

from iia_rl.algorithms import VecPPO

env = gym.make_vec(
    "Humanoid-v5",
    num_envs=16,
    vectorization_mode=gym.VectorizeMode.SYNC,
    vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
)

model = VecPPO(env, device="cuda", n_steps=512, batch_size=2048, lr=0.00001)

model.train(total_timesteps=10_000_000)

model.save("config/ppo_vec.zip")

env.close()
