import numpy as np
import gym
import random
import time

# 查看所有环境
from gym import envs
print(list(envs.registry.keys()))

env = gym.make('FrozenLake-v1', is_slippery=False)
action_size = env.action_space.n
state_size = env.observation_space.n
qtable = np.zeros((state_size, action_size))

# 随机策略训练
episode_rewards = []
for i in range(10000):
    state, _ = env.reset()
    total_rewards = 0
    for step in range(50):
        action = env.action_space.sample()
        new_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        qtable[state, action] += 0.1 * (reward + 0.9 * np.max(qtable[new_state, :]) - qtable[state, action])
        state = new_state
        total_rewards += reward
        if done:
            break
    episode_rewards.append(total_rewards)
print(qtable)

# Q-learning 训练
episode_rewards = []
epsilon = 1.0
max_epsilon = 1.0
min_epsilon = 0.01
decay_rate = 0.005
for episode in range(1000):
    state, _ = env.reset()
    total_rewards = 0
    for step in range(50):
        exp_exp_tradeoff = random.uniform(0, 1)
        if exp_exp_tradeoff > epsilon:
            action = np.argmax(qtable[state, :])
        else:
            action = env.action_space.sample()
        new_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        qtable[state, action] += 0.9 * (reward + 0.9 * np.max(qtable[new_state, :]) - qtable[state, action])
        state = new_state
        total_rewards += reward
        if done:
            break
    episode_rewards.append(total_rewards)
    epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)
print(qtable)

# 测试
for episode in range(1):
    state, _ = env.reset()
    print("-----------------------")
    print("Episode", episode)
    for step in range(50):
        env.render()
        time.sleep(0.5)
        action = np.argmax(qtable[state, :])
        print("Action:", action)
        new_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if done:
            print("Number of Steps", step + 1)
            break
        state = new_state
env.close()