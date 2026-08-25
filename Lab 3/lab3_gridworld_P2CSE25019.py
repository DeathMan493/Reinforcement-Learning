import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


GRID_ROWS = 4
GRID_COLS = 4
START_STATE = (0, 0)
GOAL_STATE = (3, 3)
STEP_REWARD = -1.0
TERMINAL_REWARD = 0.0
DISCOUNT_FACTOR = 1.0
THETA = 1e-4
MAX_ITERATIONS = 1000
MAX_EPISODE_STEPS = 50
RANDOM_SEED = 42
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

ACTIONS = {
    "U": (-1, 0),
    "D": (1, 0),
    "L": (0, -1),
    "R": (0, 1),
}

ACTION_ARROWS = {
    "U": "^",
    "D": "v",
    "L": "<",
    "R": ">",
}


@dataclass
class EpisodeResult:
    """Stores the result of one GridWorld rollout."""

    policy_name: str
    path: list
    steps: int
    total_reward: float
    goal_reached: bool


class GridWorld:
    """Deterministic rectangular GridWorld with one start state and one goal state."""

    def __init__(self, rows, cols, start_state, goal_state):
        self.rows = rows
        self.cols = cols
        self.start_state = start_state
        self.goal_state = goal_state
        self.states = [(row, col) for row in range(rows) for col in range(cols)]
        self.actions = list(ACTIONS.keys())

    def is_terminal(self, state):
        """Return True when the state is the goal state."""
        return state == self.goal_state

    def state_number(self, state):
        """Convert a row-column state into a one-based state number."""
        row, col = state
        return row * self.cols + col + 1

    def state_label(self, state):
        """Return the assignment-style state name, such as S1 or S16."""
        return f"S{self.state_number(state)}"

    def step(self, state, action):
        """Apply one action and return next_state, reward, and terminal flag."""
        if self.is_terminal(state):
            return state, TERMINAL_REWARD, True

        row, col = state
        delta_row, delta_col = ACTIONS[action]
        next_row = min(max(row + delta_row, 0), self.rows - 1)
        next_col = min(max(col + delta_col, 0), self.cols - 1)
        next_state = (next_row, next_col)
        return next_state, STEP_REWARD, self.is_terminal(next_state)


def create_uniform_random_policy(env):
    """Create a policy that selects all actions with equal probability."""
    action_probability = 1.0 / len(env.actions)
    return {
        state: {action: action_probability for action in env.actions}
        for state in env.states
    }


def evaluate_policy(env, policy, gamma, theta, max_iterations):
    """Estimate V(s) for a fixed policy using iterative policy evaluation."""
    values = {state: 0.0 for state in env.states}
    history = []

    for iteration in range(1, max_iterations + 1):
        delta = 0.0
        new_values = values.copy()

        for state in env.states:
            if env.is_terminal(state):
                new_values[state] = 0.0
                continue

            state_value = 0.0
            for action, action_probability in policy[state].items():
                next_state, reward, _ = env.step(state, action)
                state_value += action_probability * (
                    reward + gamma * values[next_state]
                )

            new_values[state] = state_value
            delta = max(delta, abs(values[state] - state_value))

        values = new_values
        history.append((iteration, delta, values.copy()))

        if delta < theta:
            break

    return values, history


def value_iteration(env, gamma, theta, max_iterations):
    """Compute the optimal value function and greedy optimal policy."""
    values = {state: 0.0 for state in env.states}
    history = []

    for iteration in range(1, max_iterations + 1):
        delta = 0.0
        new_values = values.copy()

        for state in env.states:
            if env.is_terminal(state):
                new_values[state] = 0.0
                continue

            action_values = []
            for action in env.actions:
                next_state, reward, _ = env.step(state, action)
                action_values.append(reward + gamma * values[next_state])

            best_value = max(action_values)
            new_values[state] = best_value
            delta = max(delta, abs(values[state] - best_value))

        values = new_values
        history.append((iteration, delta, values.copy()))

        if delta < theta:
            break

    optimal_policy = greedy_policy_from_values(env, values, gamma)
    return values, optimal_policy, history


def greedy_policy_from_values(env, values, gamma):
    """Choose the best one-step action in every state using a value function."""
    policy = {}

    for state in env.states:
        if env.is_terminal(state):
            policy[state] = None
            continue

        best_action = None
        best_value = -float("inf")
        for action in env.actions:
            next_state, reward, _ = env.step(state, action)
            action_value = reward + gamma * values[next_state]
            if action_value > best_value:
                best_value = action_value
                best_action = action

        policy[state] = best_action

    return policy


def choose_policy_action(env, policy, state):
    """Sample an action from a stochastic policy or return a deterministic action."""
    action_spec = policy[state]
    if isinstance(action_spec, str):
        return action_spec

    actions = list(action_spec.keys())
    probabilities = list(action_spec.values())
    return random.choices(actions, weights=probabilities, k=1)[0]


def run_episode(env, policy, policy_name):
    """Execute one episode from the start state until goal or step limit."""
    state = env.start_state
    path = [state]
    total_reward = 0.0

    for step_count in range(1, MAX_EPISODE_STEPS + 1):
        if env.is_terminal(state):
            return EpisodeResult(policy_name, path, step_count - 1, total_reward, True)

        action = choose_policy_action(env, policy, state)
        next_state, reward, done = env.step(state, action)
        path.append(next_state)
        total_reward += reward
        state = next_state

        if done:
            return EpisodeResult(policy_name, path, step_count, total_reward, True)

    return EpisodeResult(policy_name, path, MAX_EPISODE_STEPS, total_reward, False)


def format_path(env, path):
    """Format a state path as S1 -> S2 -> ... labels."""
    return " -> ".join(env.state_label(state) for state in path)


def print_environment_formulation(env):
    """Print the RL formulation requested in Task 1."""
    print("Task 1: Formulating the GridWorld Environment")
    print(f"State Space: {len(env.states)} states, S1 to S{len(env.states)}")
    print(f"Action Space: {', '.join(env.actions)}")
    print(f"Reward Function: {STEP_REWARD:g} for each action until the goal is reached")
    print("Transition Dynamics: deterministic movement; boundary actions keep the agent in place")
    print(f"Start State: {env.state_label(env.start_state)}")
    print(f"Goal State: {env.state_label(env.goal_state)}")
    print()


def print_value_grid(env, values, title):
    """Print a value function in grid form."""
    print(title)
    for row in range(env.rows):
        row_values = []
        for col in range(env.cols):
            row_values.append(f"{values[(row, col)]:7.2f}")
        print(" ".join(row_values))
    print()


def print_policy_grid(env, policy, title):
    """Print a deterministic policy using direction arrows."""
    print(title)
    for row in range(env.rows):
        row_symbols = []
        for col in range(env.cols):
            state = (row, col)
            if env.is_terminal(state):
                row_symbols.append(" G ")
            else:
                row_symbols.append(f" {ACTION_ARROWS[policy[state]]} ")
        print(" ".join(row_symbols))
    print()


def print_policy_evaluation_observations(env, history):
    """Print the first few policy-evaluation iterations and final values."""
    print("Task 2: Policy Evaluation")
    print(f"{'Iteration':<12}{'Maximum Change (Delta)':<25}{'Convergence Status'}")
    for iteration, delta, values in history[:5]:
        status = "Converged" if delta < THETA else "Not converged"
        print(f"{iteration:<12}{delta:<25.6f}{status}")
        print_value_grid(env, values, f"Value Function after Iteration {iteration}")

    final_iteration, final_delta, final_values = history[-1]
    print(
        f"Policy evaluation converged after {final_iteration} iterations "
        f"with Delta = {final_delta:.6f}"
    )
    print_value_grid(env, final_values, "Final Evaluated Value Function")


def print_value_iteration_results(env, values, optimal_policy, history):
    """Print optimal values, optimal policy, and state-action table."""
    print("Task 3: Value Iteration and Optimal Policy Generation")
    print(f"Value iteration converged after {history[-1][0]} iterations")
    print_value_grid(env, values, "Optimal Value Function")
    print_policy_grid(env, optimal_policy, "Optimal Policy")

    print(f"{'State':<8}{'Optimal Action':<18}{'State Value'}")
    for state in env.states:
        action = "Goal" if env.is_terminal(state) else optimal_policy[state]
        print(f"{env.state_label(state):<8}{action:<18}{values[state]:.2f}")
    print()


def print_episode_comparison(env, episode_results):
    """Print path length, reward, goal status, and path for each policy."""
    print("Task 4: Optimal Path Analysis")
    print(f"{'Policy Type':<18}{'Path Length':<14}{'Total Reward':<15}{'Goal Reached'}")
    for result in episode_results:
        reached = "Yes" if result.goal_reached else "No"
        print(
            f"{result.policy_name:<18}{result.steps:<14}"
            f"{result.total_reward:<15.2f}{reached}"
        )
        print(f"Path: {format_path(env, result.path)}")
    print()


def values_to_matrix(env, values):
    """Convert a state-value dictionary into a 2D NumPy array."""
    return np.array(
        [[values[(row, col)] for col in range(env.cols)] for row in range(env.rows)]
    )


def save_convergence_plot(history, title, filename):
    """Save a line plot of maximum value change per iteration."""
    iterations = [item[0] for item in history]
    deltas = [item[1] for item in history]

    plt.figure(figsize=(8, 4.5))
    plt.plot(iterations, deltas, marker="o", markersize=3)
    plt.xlabel("Iteration")
    plt.ylabel("Maximum Change (Delta)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close()


def save_value_heatmap(env, values, title, filename):
    """Save a heatmap visualization of a value function."""
    value_matrix = values_to_matrix(env, values)

    plt.figure(figsize=(6, 5))
    image = plt.imshow(value_matrix, cmap="viridis")
    plt.colorbar(image, label="State Value")
    plt.title(title)
    plt.xticks(range(env.cols), [col + 1 for col in range(env.cols)])
    plt.yticks(range(env.rows), [row + 1 for row in range(env.rows)])

    for row in range(env.rows):
        for col in range(env.cols):
            state = (row, col)
            label = "G" if env.is_terminal(state) else f"{value_matrix[row, col]:.1f}"
            plt.text(col, row, label, ha="center", va="center", color="white")

    plt.xlabel("Column")
    plt.ylabel("Row")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close()


def save_visualizations(env, evaluated_values, optimal_values, evaluation_history, value_iteration_history):
    """Create graph and heatmap image files for report use."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    save_convergence_plot(
        evaluation_history,
        "Policy Evaluation Convergence",
        "policy_evaluation_convergence.png",
    )
    save_convergence_plot(
        value_iteration_history,
        "Value Iteration Convergence",
        "value_iteration_convergence.png",
    )
    save_value_heatmap(
        env,
        evaluated_values,
        "Evaluated Value Function",
        "evaluated_value_heatmap.png",
    )
    save_value_heatmap(
        env,
        optimal_values,
        "Optimal Value Function",
        "optimal_value_heatmap.png",
    )
    print("Visualizations saved:")
    for image_file in sorted(OUTPUT_DIR.glob("*.png")):
        print(f"- {image_file}")
    print()


def shortest_successful_policies(episode_results):
    """Return all policy results that reached the goal in the fewest steps."""
    successful_results = [result for result in episode_results if result.goal_reached]
    if not successful_results:
        return []
    shortest_steps = min(result.steps for result in successful_results)
    return [
        result for result in successful_results
        if result.steps == shortest_steps
    ]


def print_analysis_answers(env, episode_results):
    """Print analysis answers, including conclusions derived from the rollout."""
    best_results = shortest_successful_policies(episode_results)
    best_policy_names = ", ".join(result.policy_name for result in best_results)
    best_policy_answer = best_policy_names if best_policy_names else "No policy"

    print("Analysis Questions")
    print("1. A state in GridWorld is one cell position of the agent in the grid.")
    print(f"2. The agent can move {', '.join(env.actions)}.")
    print("3. Policy Evaluation estimates the state-value function for a fixed policy.")
    print("4. Value Iteration repeatedly applies the Bellman optimality update to find the optimal values and policy.")
    print("5. Bellman Optimality Equation: V*(s) = max_a sum P(s'|s,a)[R + gamma V*(s')].")
    print(f"6. {best_policy_answer} reached the goal using the fewest steps in this run.")
    print("7. The optimal policy is superior because it chooses actions that maximize expected return.")
    print("8. Obstacles would change transition dynamics and force the shortest safe path around blocked cells.")
    print()


def print_conclusion():
    """Print a brief final conclusion for the lab report."""
    print("Conclusion")
    print(
        "Policy Evaluation shows how good a fixed policy is by repeatedly updating state values "
        "until they stabilize. Value Iteration improves on this by directly computing the optimal "
        "value function and deriving the best action for each state. In the comparison, the random "
        "policy wanders and may take many steps, while the optimal policy follows the shortest path "
        "to the goal with the highest cumulative reward."
    )


def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    env = GridWorld(GRID_ROWS, GRID_COLS, START_STATE, GOAL_STATE)
    random_policy = create_uniform_random_policy(env)

    print_environment_formulation(env)

    evaluated_values, evaluation_history = evaluate_policy(
        env, random_policy, DISCOUNT_FACTOR, THETA, MAX_ITERATIONS
    )
    evaluated_policy = greedy_policy_from_values(
        env, evaluated_values, DISCOUNT_FACTOR
    )
    print_policy_evaluation_observations(env, evaluation_history)
    print_policy_grid(env, evaluated_policy, "Greedy Policy Derived from Evaluated Values")

    optimal_values, optimal_policy, value_iteration_history = value_iteration(
        env, DISCOUNT_FACTOR, THETA, MAX_ITERATIONS
    )
    print_value_iteration_results(
        env, optimal_values, optimal_policy, value_iteration_history
    )
    save_visualizations(
        env,
        evaluated_values,
        optimal_values,
        evaluation_history,
        value_iteration_history,
    )

    episode_results = [
        run_episode(env, random_policy, "Random Policy"),
        run_episode(env, evaluated_policy, "Evaluated Policy"),
        run_episode(env, optimal_policy, "Optimal Policy"),
    ]
    print_episode_comparison(env, episode_results)
    print_analysis_answers(env, episode_results)
    print_conclusion()


if __name__ == "__main__":
    main()



'''
Task 1: Formulating the GridWorld Environment
State Space: 16 states, S1 to S16
Action Space: U, D, L, R
Reward Function: -1 for each action until the goal is reached
Transition Dynamics: deterministic movement; boundary actions keep the agent in place
Start State: S1
Goal State: S16

Task 2: Policy Evaluation
Iteration   Maximum Change (Delta)   Convergence Status
1           1.000000                 Not converged
Value Function after Iteration 1
  -1.00   -1.00   -1.00   -1.00
  -1.00   -1.00   -1.00   -1.00
  -1.00   -1.00   -1.00   -1.00
  -1.00   -1.00   -1.00    0.00

2           1.000000                 Not converged
Value Function after Iteration 2
  -2.00   -2.00   -2.00   -2.00
  -2.00   -2.00   -2.00   -2.00
  -2.00   -2.00   -2.00   -1.75
  -2.00   -2.00   -1.75    0.00

3           1.000000                 Not converged
Value Function after Iteration 3
  -3.00   -3.00   -3.00   -3.00
  -3.00   -3.00   -3.00   -2.94
  -3.00   -3.00   -2.88   -2.44
  -3.00   -2.94   -2.44    0.00

4           1.000000                 Not converged
Value Function after Iteration 4
  -4.00   -4.00   -4.00   -3.98
  -4.00   -4.00   -3.95   -3.84
  -4.00   -3.95   -3.72   -3.06
  -3.98   -3.84   -3.06    0.00

5           1.000000                 Not converged
Value Function after Iteration 5
  -5.00   -5.00   -4.98   -4.95
  -5.00   -4.98   -4.89   -4.71
  -4.98   -4.89   -4.51   -3.66
  -4.95   -4.71   -3.66    0.00

Policy evaluation converged after 471 iterations with Delta = 0.000099
Final Evaluated Value Function
 -59.42  -57.42  -54.28  -51.71
 -57.42  -54.57  -49.71  -45.14
 -54.28  -49.71  -40.85  -30.00
 -51.71  -45.14  -30.00    0.00

Greedy Policy Derived from Evaluated Values
 v   >   v   v 
 v   v   v   v 
 >   >   v   v 
 >   >   >   G 

Task 3: Value Iteration and Optimal Policy Generation
Value iteration converged after 7 iterations
Optimal Value Function
  -6.00   -5.00   -4.00   -3.00
  -5.00   -4.00   -3.00   -2.00
  -4.00   -3.00   -2.00   -1.00
  -3.00   -2.00   -1.00    0.00

Optimal Policy
 v   v   v   v 
 v   v   v   v 
 v   v   v   v 
 >   >   >   G 

State   Optimal Action    State Value
S1      D                 -6.00
S2      D                 -5.00
S3      D                 -4.00
S4      D                 -3.00
S5      D                 -5.00
S6      D                 -4.00
S7      D                 -3.00
S8      D                 -2.00
S9      D                 -4.00
S10     D                 -3.00
S11     D                 -2.00
S12     D                 -1.00
S13     R                 -3.00
S14     R                 -2.00
S15     R                 -1.00
S16     Goal              0.00

Visualizations saved:
- E:\Amrita\Semester 3\RL\Tasks\Lab 3\output\evaluated_value_heatmap.png
- E:\Amrita\Semester 3\RL\Tasks\Lab 3\output\optimal_value_heatmap.png
- E:\Amrita\Semester 3\RL\Tasks\Lab 3\output\policy_evaluation_convergence.png
- E:\Amrita\Semester 3\RL\Tasks\Lab 3\output\value_iteration_convergence.png

Task 4: Optimal Path Analysis
Policy Type       Path Length   Total Reward   Goal Reached
Random Policy     50            -50.00         No
Path: S1 -> S1 -> S1 -> S5 -> S1 -> S1 -> S1 -> S2 -> S2 -> S6 -> S2 -> S2 -> S1 -> S1 -> S1 -> S1 -> S1 -> S1 -> S1 -> S2 -> S2 -> S3 -> S2 -> S6 -> S2 -> S3 -> S7 -> S3 -> S3 -> S4 -> S3 -> S4 -> S3 -> S2 -> S3 -> S7 -> S6 -> S7 -> S6 -> S7 -> S6 -> S5 -> S1 -> S1 -> S5 -> S1 -> S1 -> S1 -> S5 -> S5 -> S9
Evaluated Policy  6             -6.00          Yes
Path: S1 -> S5 -> S9 -> S10 -> S11 -> S15 -> S16
Optimal Policy    6             -6.00          Yes
Path: S1 -> S5 -> S9 -> S13 -> S14 -> S15 -> S16

Analysis Questions
1. A state in GridWorld is one cell position of the agent in the grid.
2. The agent can move U, D, L, R.
3. Policy Evaluation estimates the state-value function for a fixed policy.
4. Value Iteration repeatedly applies the Bellman optimality update to find the optimal values and policy.
5. Bellman Optimality Equation: V*(s) = max_a sum P(s'|s,a)[R + gamma V*(s')].
6. Evaluated Policy, Optimal Policy reached the goal using the fewest steps in this run.
7. The optimal policy is superior because it chooses actions that maximize expected return.
8. Obstacles would change transition dynamics and force the shortest safe path around blocked cells.

Conclusion
Policy Evaluation shows how good a fixed policy is by repeatedly updating state values until they stabilize. 
Value Iteration improves on this by directly computing the optimal value function and deriving the best action for each state. In the comparison, the random policy wanders and may take many steps, while the optimal policy follows the shortest path to the goal with the highest cumulative reward.

'''
