# Implementation of Q-Learning Control Algorithm using Gymnasium

---

## Aim

To implement the **Q-Learning control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an optimal action-value function that enables the agent to select suitable actions for reaching the goal state while avoiding holes.

---

## Problem Statement

The FrozenLake environment consists of frozen tiles, holes, a starting position, and a goal state. The agent must learn the best path to reach the goal without falling into holes.

The objective of this experiment is to:

1. Create an 8 × 8 FrozenLake environment using Gymnasium.
2. Initialize a Q-table with zeros.
3. Select actions using the epsilon-greedy policy.
4. Update Q-values using the Q-Learning update rule.
5. Train the agent over multiple episodes.
6. Learn an optimal policy to reach the goal.
7. Display the final Q-table, estimated state-value function, learned policy, and learning curve.

---

## Software Requirements

- Python 3.x
- Gymnasium
- NumPy
- Matplotlib

### Installation

```bash
pip install gymnasium numpy matplotlib
```

---

## Environment Description

**FrozenLake-v1** is a reinforcement learning environment provided by Gymnasium.

In this experiment, an 8 × 8 grid is used, which contains 64 states.

The environment consists of four types of tiles:

| Symbol | Description |
|---|---|
| S | Starting position |
| F | Frozen surface |
| H | Hole |
| G | Goal |

### Environment Grid (8 × 8)

```text
S F F F F F F F
F F F F F F F F
F H F F F F F F
F F F H F F F F
F F F F F H F F
F H F F F F H F
F H F F H F H F
F F F H F F F G
```

The agent can perform four actions:

| Action | Direction |
|---|---|
| 0 | Left |
| 1 | Down |
| 2 | Right |
| 3 | Up |

The agent receives:

- Reward 1 when it reaches the goal.
- Reward 0 when it moves on frozen tiles or falls into a hole.

In this experiment, `is_slippery=False` is used, meaning the agent moves in the selected direction without random slipping.

---

## Theory

Q-Learning is a model-free reinforcement learning algorithm that learns the optimal action-value function directly.

The action-value function \(Q(s,a)\) represents the expected return obtained when the agent takes action \(a\) in state \(s\) and follows the optimal policy afterward.

The Q-Learning update rule is:

\[
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+\alpha
\left[
R_{t+1}+\gamma\max_a Q(S_{t+1},a)-Q(S_t,A_t)
\right]
\]

### Parameters

| Symbol | Meaning |
|---|---|
| \(S_t\) | Current state |
| \(A_t\) | Current action |
| \(R_{t+1}\) | Reward received after taking an action |
| \(S_{t+1}\) | Next state |
| \(\alpha\) | Learning rate |
| \(\gamma\) | Discount factor |
| \(Q(s,a)\) | Action-value function |
| \(\max_a Q(S_{t+1},a)\) | Maximum action value in the next state |

---

## Epsilon-Greedy Action Selection

During training, the agent uses epsilon-greedy action selection.

- **Exploration:** With probability \(\epsilon\), the agent selects a random action.
- **Exploitation:** With probability \(1-\epsilon\), the agent selects the action with the highest Q-value.

The action selection rule is:

\[
a =
\begin{cases}
\text{Random action}, & \text{with probability }\epsilon\\
\arg\max_a Q(s,a), & \text{with probability }1-\epsilon
\end{cases}
\]

### Epsilon Decay

The epsilon value gradually decreases during training.

\[
\epsilon=\max(\epsilon_{\min},\epsilon\times\epsilon_{decay})
\]

Initially, the agent explores more actions. As training progresses, it gradually exploits the knowledge learned from previous episodes.

---

## Algorithm

1. Start the program.
2. Import Gymnasium, NumPy, and Matplotlib libraries.
3. Create the 8 × 8 FrozenLake environment.
4. Initialize the Q-table with zeros.
5. Set the learning rate, discount factor, epsilon, and number of episodes.
6. Reset the environment and obtain the initial state.
7. Select an action using the epsilon-greedy policy.
8. Perform the selected action in the environment.
9. Observe the next state and reward.
10. Update the Q-table using the Q-Learning update rule.
11. Repeat the process until the episode terminates or reaches the maximum number of steps.
12. Reduce epsilon after each episode.
13. Repeat the training process for 100000 episodes.
14. Extract the learned policy using the maximum Q-values.
15. Calculate the estimated state-value function.
16. Display the final Q-table, state-value function, and learned policy.
17. Calculate the average reward over the last 1000 episodes.
18. Plot the learning curve.
19. Stop the program.

---

## Python Program

```python
# -------------------------------------------------
# Q-Learning Training
# -------------------------------------------------

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------
# Create CliffWalking Environment
# -------------------------------------------------
env = gym.make("CliffWalking-v1")

n_states = env.observation_space.n
n_actions = env.action_space.n

# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------

alpha = 0.1
gamma = 0.99
epsilon = 1.0
epsilon_decay = 0.9995
epsilon_min = 0.01
episodes = 10000
max_steps = 200

# -------------------------------------------------
# Initialize Q-table
# -------------------------------------------------

Q = np.zeros((n_states, n_actions))
# -------------------------------------------------
# Epsilon-Greedy Action Selection
# -------------------------------------------------

def choose_action(state):
    if np.random.random() < epsilon:
        return env.action_space.sample()
    else:
        return np.argmax(Q[state])

# -------------------------------------------------
# Q-Learning Training
# -------------------------------------------------

episode_rewards = []

for episode in range(episodes):

    state, info = env.reset()
    total_reward = 0

    for step in range(max_steps):

        action = choose_action(state)

        next_state, reward, terminated, truncated, info = env.step(action)

        # Q-Learning Update
        Q[state, action] += alpha * (
            reward + gamma * np.max(Q[next_state]) - Q[state, action]
        )

        state = next_state
        total_reward += reward

        if terminated or truncated:
            break

    episode_rewards.append(total_reward)

    # Epsilon Decay
    epsilon = max(epsilon_min, epsilon * epsilon_decay)
    
# -------------------------------------------------
# Calculate State Values and Learned Policy
# -------------------------------------------------

state_values = np.max(Q, axis=1)
learned_policy = np.argmax(Q, axis=1)
# -------------------------------------------------
# Display Functions
# -------------------------------------------------

def print_value_function(values):

    print("\nEstimated State-Value Function:")
    print(np.round(values.reshape(4, 12), 2))


def print_policy(policy):

    action_symbols = {
        0: "U",
        1: "R",
        2: "D",
        3: "L"
    }

    policy_grid = np.array(
        [action_symbols[action] for action in policy]
    ).reshape(4, 12)

    print("\nLearned Policy:")
    print(policy_grid)


# -------------------------------------------------
# Output
# -------------------------------------------------
print("NAME: Rakisha R")
print("REG NO: 212225230223")
print("\nFinal Q-table:")
print(np.round(Q, 2))

print_value_function(state_values)
print_policy(learned_policy)

average_reward = np.mean(episode_rewards[-1000:])

print("\nAverage reward over last 1000 episodes:", average_reward)

# -------------------------------------------------
# Plot Learning Curve
# -------------------------------------------------

window = 500

moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(8, 5))
plt.plot(moving_average)
plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.title("Q-Learning Curve - CliffWalking")
plt.grid(True)
plt.show()

env.close()

```

---

## Hyperparameters

| Parameter | Value | Description |
|---|---:|---|
| Learning rate | 0.8 | Controls Q-value updates |
| Discount factor | 0.99 | Importance of future rewards |
| Initial epsilon | 0.3 | Initial exploration probability |
| Minimum epsilon | 0.05 | Minimum exploration probability |
| Epsilon decay | 0.9995 | Reduces exploration gradually |
| Episodes | 100000 | Total training episodes |
| Maximum steps | 200 | Maximum steps per episode |
| States | 64 | Number of environment states |
| Actions | 4 | Number of available actions |

---

## Output

<img width="442" height="746" alt="image" src="https://github.com/user-attachments/assets/b4f7ccdd-1f0a-4419-8ebe-aaf334f8380c" />

<img width="670" height="655" alt="image" src="https://github.com/user-attachments/assets/b7dae33a-3f6b-4146-a66e-1c417a1253ec" />


## Result

Thus, the **Q-Learning control algorithm** was successfully implemented using the Gymnasium `FrozenLake-v1` 8 × 8 environment.

The agent learned the action-value function through repeated interaction with the environment using the epsilon-greedy policy.

The final Q-table, estimated state-value function, learned policy, average reward, and learning curve were obtained.

---

## Inference

1. Q-Learning is a model-free reinforcement learning algorithm.
2. The Q-table stores the estimated values of state-action pairs.
3. Epsilon-greedy action selection balances exploration and exploitation.
4. The learning rate controls how quickly the Q-values are updated.
5. The discount factor determines the importance of future rewards.
6. Epsilon decay gradually reduces random action selection.
7. The learned policy helps the agent choose suitable actions to reach the goal while avoiding holes.
8. The learning curve helps to understand the improvement in the agent's performance.

**Conclusion:** Q-Learning enables an agent to learn an optimal action-value function through repeated interaction with the environment without requiring prior knowledge of its transition probabilities.

---

## References

1. [Gymnasium Documentation](https://gymnasium.farama.org/)
2. [FrozenLake Environment Documentation](https://gymnasium.farama.org/environments/toy_text/frozen_lake/)
3. Sutton and Barto, *Reinforcement Learning: An Introduction*, Second Edition.
4. [NumPy Documentation](https://numpy.org/doc/)
5. [Matplotlib Documentation](https://matplotlib.org/stable/contents.html)

---
