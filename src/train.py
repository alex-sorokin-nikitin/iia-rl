import gymnasium as gym

from iia_rl.algorithms import A2C


def main():
    env = gym.make_vec(
        "Humanoid-v5",
        num_envs=16,
        vectorization_mode=gym.VectorizeMode.ASYNC,
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
    )

    model = A2C(env, hidden_layer_sizes=(256, 256), steps_per_rollout=1024)

    model.train(total_timesteps=10**8)

    model.save("config/a2c.zip")

    env.close()


if __name__ == "__main__":
    main()
