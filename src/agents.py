"""
RL Agents for FrozenLake
--------------------------
1. QLearningAgent   – Tabular Q-Learning (baseline)
2. QTreeAgent       – Q-Learning with tree-structured state partitioning
3. DecisionTreeAgent– Trains a Decision Tree on Q-Learning data (recommendation)
4. MCTSAgent        – Monte Carlo Tree Search
"""

import numpy as np
import pickle
import json
from copy import deepcopy
from typing import List, Tuple, Dict, Optional

from src.environment import FrozenLakeEnv
from src.tree_structures import (
    TreeNode, QTreeNode, MCTSNode, DecisionTreeNode
)


# ══════════════════════════════════════════════════════════
#  1. Tabular Q-Learning (Baseline)
# ══════════════════════════════════════════════════════════
class QLearningAgent:
    """Classic tabular Q-Learning."""

    def __init__(
        self,
        env: FrozenLakeEnv,
        alpha: float = 0.8,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
    ):
        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.Q = np.zeros((env.n_states, env.n_actions))
        self.episode_rewards: List[float] = []
        self.episode_successes: List[int] = []
        self.name = "Q-Learning (Baseline)"

    def choose_action(self, state: int) -> int:
        if np.random.random() < self.epsilon:
            return np.random.randint(self.env.n_actions)
        return int(np.argmax(self.Q[state]))

    def update(self, state, action, reward, next_state, done):
        best_next = 0.0 if done else np.max(self.Q[next_state])
        td_target = reward + self.gamma * best_next
        self.Q[state, action] += self.alpha * (td_target - self.Q[state, action])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def train(self, n_episodes: int = 5000, callback=None) -> Dict:
        for ep in range(n_episodes):
            state = self.env.reset()
            total_reward = 0.0
            done = False

            while not done:
                action = self.choose_action(state)
                next_state, reward, done, _ = self.env.step(action)
                self.update(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward

            self.decay_epsilon()
            self.episode_rewards.append(total_reward)
            self.episode_successes.append(int(total_reward > 0))

            if callback and ep % 100 == 0:
                callback(ep, self._stats())

        return self._stats()

    def evaluate(self, n_episodes: int = 500) -> Dict:
        successes = 0
        for _ in range(n_episodes):
            state = self.env.reset()
            done = False
            while not done:
                action = int(np.argmax(self.Q[state]))
                state, reward, done, _ = self.env.step(action)
                if done and reward > 0:
                    successes += 1
        accuracy = successes / n_episodes
        return {"accuracy": accuracy, "successes": successes, "episodes": n_episodes}

    def get_policy(self) -> List[int]:
        return [int(np.argmax(self.Q[s])) for s in range(self.env.n_states)]

    def _stats(self) -> Dict:
        window = min(100, len(self.episode_rewards))
        recent = self.episode_rewards[-window:]
        return {
            "episodes_trained": len(self.episode_rewards),
            "recent_avg_reward": float(np.mean(recent)),
            "recent_success_rate": float(np.mean(self.episode_successes[-window:])),
            "epsilon": round(self.epsilon, 4),
        }

    def q_table_json(self) -> List:
        return [[round(q, 4) for q in row] for row in self.Q.tolist()]


# ══════════════════════════════════════════════════════════
#  2. Q-Tree Agent (Tree-Structured Q-Learning)
# ══════════════════════════════════════════════════════════
class QTreeAgent:
    """
    Q-Learning where each state is a leaf in a tree.
    The tree is built by recursively splitting the state space
    on feature dimensions (like a k-d tree), and Q-values are
    stored at each leaf.  Recommendation = argmax Q at the leaf
    corresponding to the current state's features.
    """

    def __init__(
        self,
        env: FrozenLakeEnv,
        alpha: float = 0.8,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        max_depth: int = 4,
    ):
        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.max_depth = max_depth

        # Build a Q-node for every state (leaf tree)
        self.state_nodes: Dict[int, QTreeNode] = {}
        self.root = self._build_tree(0, depth=0)

        self.episode_rewards: List[float] = []
        self.episode_successes: List[int] = []
        self.name = "Q-Tree Agent"
        self._node_counter = [0]

    def _build_tree(self, state: int, depth: int, parent=None) -> QTreeNode:
        """Build a simple path tree rooted at state 0 → goal."""
        node = QTreeNode(state, n_actions=self.env.n_actions, parent=parent)
        self.state_nodes[state] = node
        return node

    def _ensure_node(self, state: int) -> QTreeNode:
        if state not in self.state_nodes:
            node = QTreeNode(state, n_actions=self.env.n_actions)
            self.state_nodes[state] = node
        return self.state_nodes[state]

    def choose_action(self, state: int) -> int:
        node = self._ensure_node(state)
        return node.best_action(epsilon=self.epsilon)

    def update(self, state, action, reward, next_state, done):
        node = self._ensure_node(state)
        next_node = self._ensure_node(next_state)

        best_next_q = 0.0 if done else float(np.max(next_node.q_values))
        target = reward + self.gamma * best_next_q
        node.update_q(action, target, self.alpha)
        node.visits += 1

        # Link in tree if not already a child
        if action not in node.children:
            child = self._ensure_node(next_state)
            node.children[action] = child
            child.parent = node

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def train(self, n_episodes: int = 5000, callback=None) -> Dict:
        for ep in range(n_episodes):
            state = self.env.reset()
            total_reward = 0.0
            done = False

            while not done:
                action = self.choose_action(state)
                next_state, reward, done, _ = self.env.step(action)
                self.update(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward

            self.decay_epsilon()
            self.episode_rewards.append(total_reward)
            self.episode_successes.append(int(total_reward > 0))

            if callback and ep % 100 == 0:
                callback(ep, self._stats())

        return self._stats()

    def evaluate(self, n_episodes: int = 500) -> Dict:
        successes = 0
        for _ in range(n_episodes):
            state = self.env.reset()
            done = False
            while not done:
                node = self._ensure_node(state)
                action = int(np.argmax(node.q_values))
                state, reward, done, _ = self.env.step(action)
                if done and reward > 0:
                    successes += 1
        accuracy = successes / n_episodes
        return {"accuracy": accuracy, "successes": successes, "episodes": n_episodes}

    def get_policy(self) -> List[int]:
        policy = []
        for s in range(self.env.n_states):
            node = self._ensure_node(s)
            policy.append(int(np.argmax(node.q_values)))
        return policy

    def get_tree_json(self, max_nodes: int = 200) -> dict:
        """Return a pruned tree suitable for visualization."""
        visited = set()
        def node_to_dict(node: QTreeNode, depth=0):
            if node.state in visited or depth > 6:
                return None
            visited.add(node.state)
            row, col = self.env.state_to_coords(node.state)
            cell = self.env.cell_types.get(node.state, "frozen")
            return {
                "id": node.state,
                "state": node.state,
                "row": row,
                "col": col,
                "cell_type": cell,
                "visits": node.visits,
                "q_values": [round(q, 3) for q in node.q_values],
                "best_action": int(np.argmax(node.q_values)),
                "depth": depth,
                "children": [
                    c for c in [
                        node_to_dict(child, depth + 1)
                        for child in node.children.values()
                    ] if c is not None
                ]
            }
        return node_to_dict(self._ensure_node(0))

    def _stats(self) -> Dict:
        window = min(100, len(self.episode_rewards))
        recent = self.episode_rewards[-window:]
        return {
            "episodes_trained": len(self.episode_rewards),
            "recent_avg_reward": float(np.mean(recent)),
            "recent_success_rate": float(np.mean(self.episode_successes[-window:])),
            "epsilon": round(self.epsilon, 4),
            "tree_nodes": len(self.state_nodes),
        }


# ══════════════════════════════════════════════════════════
#  3. Decision Tree Agent (RL → DT policy distillation)
# ══════════════════════════════════════════════════════════
class DecisionTreeAgent:
    """
    Trains a Q-Learning agent, collects (features, best_action) data,
    then fits a sklearn DecisionTreeClassifier to recommend actions.
    This is the core 'Recommendation System using Trees' concept.
    """

    def __init__(self, env: FrozenLakeEnv, max_depth: int = 8):
        from sklearn.tree import DecisionTreeClassifier, export_text
        self.env = env
        self.max_depth = max_depth
        self.clf = DecisionTreeClassifier(
            max_depth=max_depth,
            criterion="entropy",
            min_samples_leaf=2,
            random_state=42,
        )
        self.q_agent = QLearningAgent(env, alpha=0.8, gamma=0.99,
                                      epsilon_start=1.0, epsilon_end=0.001,
                                      epsilon_decay=0.9995)
        self.is_fitted = False
        self.episode_rewards: List[float] = []
        self.episode_successes: List[int] = []
        self.train_accuracy: float = 0.0
        self.name = "Decision Tree RL Agent"
        self._export_text = export_text

    def train(self, n_episodes: int = 5000, callback=None) -> Dict:
        # Phase 1: Q-Learning
        print("  [Phase 1] Training Q-Learning base agent...")
        self.q_agent.train(n_episodes, callback=callback)
        self.episode_rewards = self.q_agent.episode_rewards
        self.episode_successes = self.q_agent.episode_successes

        # Phase 2: Collect training data
        print("  [Phase 2] Collecting (state_features → best_action) samples...")
        X, y = [], []
        for s in range(self.env.n_states):
            if self.env.cell_types.get(s) in ("hole",):
                continue
            features = self.env.get_features(s)
            best_action = int(np.argmax(self.q_agent.Q[s]))
            # Oversample states with high Q values
            weight = max(1, int(10 * np.max(self.q_agent.Q[s]) + 1))
            for _ in range(weight):
                noise = np.random.normal(0, 0.02, features.shape)
                X.append(features + noise)
                y.append(best_action)

        X = np.array(X)
        y = np.array(y)

        # Phase 3: Fit Decision Tree
        print("  [Phase 3] Fitting Decision Tree classifier...")
        self.clf.fit(X, y)
        self.train_accuracy = float(self.clf.score(X, y))
        self.is_fitted = True
        print(f"  Decision Tree training accuracy: {self.train_accuracy:.2%}")
        return self._stats()

    def recommend(self, state: int) -> int:
        if not self.is_fitted:
            raise RuntimeError("Agent not trained yet.")
        features = self.env.get_features(state).reshape(1, -1)
        return int(self.clf.predict(features)[0])

    def evaluate(self, n_episodes: int = 500) -> Dict:
        successes = 0
        for _ in range(n_episodes):
            state = self.env.reset()
            done = False
            steps = 0
            while not done and steps < 100:
                action = self.recommend(state)
                state, reward, done, _ = self.env.step(action)
                if done and reward > 0:
                    successes += 1
                steps += 1
        accuracy = successes / n_episodes
        return {"accuracy": accuracy, "successes": successes, "episodes": n_episodes}

    def get_policy(self) -> List[int]:
        policy = []
        for s in range(self.env.n_states):
            if self.env.cell_types.get(s) == "hole":
                policy.append(0)
            else:
                policy.append(self.recommend(s))
        return policy

    def get_tree_structure(self) -> dict:
        """Export sklearn tree structure for visualization."""
        from sklearn.tree import _tree
        tree = self.clf.tree_
        feature_names = self.env.feature_names
        action_names = ["←", "↓", "→", "↑"]
        node_id_counter = [0]

        def recurse(node_idx, depth=0) -> dict:
            nid = node_id_counter[0]
            node_id_counter[0] += 1

            is_leaf = tree.children_left[node_idx] == _tree.TREE_LEAF
            samples = int(tree.n_node_samples[node_idx])
            impurity = round(float(tree.impurity[node_idx]), 4)
            values = tree.value[node_idx][0]
            predicted_class = int(np.argmax(values))

            node = {
                "id": nid,
                "depth": depth,
                "samples": samples,
                "impurity": impurity,
                "predicted_action": predicted_class,
                "predicted_action_label": action_names[predicted_class],
                "class_distribution": [int(v) for v in values],
                "is_leaf": is_leaf,
            }

            if not is_leaf:
                feat_idx = int(tree.feature[node_idx])
                threshold = round(float(tree.threshold[node_idx]), 4)
                node["feature"] = feature_names[feat_idx]
                node["feature_idx"] = feat_idx
                node["threshold"] = threshold
                node["label"] = f"{feature_names[feat_idx]} < {threshold:.3f}"
                node["left"] = recurse(tree.children_left[node_idx], depth + 1)
                node["right"] = recurse(tree.children_right[node_idx], depth + 1)
            else:
                node["label"] = f"→ {action_names[predicted_class]}"

            return node

        return recurse(0)

    def get_feature_importances(self) -> List[Dict]:
        importances = self.clf.feature_importances_
        names = self.env.feature_names
        result = [
            {"feature": names[i], "importance": round(float(importances[i]), 4)}
            for i in range(len(names))
        ]
        return sorted(result, key=lambda x: -x["importance"])

    def _stats(self) -> Dict:
        window = min(100, len(self.episode_rewards))
        return {
            "episodes_trained": len(self.episode_rewards),
            "recent_avg_reward": float(np.mean(self.episode_rewards[-window:])),
            "recent_success_rate": float(np.mean(self.episode_successes[-window:])),
            "tree_depth": self.max_depth,
            "train_accuracy": self.train_accuracy,
        }


# ══════════════════════════════════════════════════════════
#  4. MCTS Agent
# ══════════════════════════════════════════════════════════
class MCTSAgent:
    """
    Monte Carlo Tree Search for FrozenLake.
    At each step, runs N simulations to select the best action.
    """

    def __init__(self, env: FrozenLakeEnv, n_simulations: int = 200,
                 max_depth: int = 20, c: float = 1.414, gamma: float = 0.95):
        self.env = env
        self.n_simulations = n_simulations
        self.max_depth = max_depth
        self.c = c
        self.gamma = gamma
        self.episode_rewards: List[float] = []
        self.episode_successes: List[int] = []
        self.name = "MCTS Agent"
        self.last_tree: Optional[MCTSNode] = None

    def _simulate(self, root_state: int) -> MCTSNode:
        root = MCTSNode(root_state)

        for _ in range(self.n_simulations):
            node = root
            sim_env = deepcopy(self.env)
            sim_env.reset()

            # --- Selection ---
            while not node.is_leaf() and not node.untried_actions:
                node = node.best_child(self.c)

            # --- Expansion ---
            if node.untried_actions:
                action = node.untried_actions.pop()
                next_state, reward, done, _ = sim_env.step(action)
                child = MCTSNode(next_state, parent=node)
                node.add_child(action, child)
                node = child
            else:
                done = False
                reward = 0.0

            # --- Rollout ---
            rollout_reward = 0.0
            depth = 0
            while not done and depth < self.max_depth:
                action = np.random.randint(self.env.n_actions)
                _, r, done, _ = sim_env.step(action)
                rollout_reward += (self.gamma ** depth) * r
                depth += 1

            # --- Backpropagation ---
            while node is not None:
                node.visits += 1
                node.total_reward += rollout_reward
                node = node.parent

        return root

    def choose_action(self, state: int) -> int:
        root = self._simulate(state)
        self.last_tree = root
        if not root.children:
            return np.random.randint(self.env.n_actions)
        return max(root.children.items(), key=lambda kv: kv[1].visits)[0]

    def train(self, n_episodes: int = 200, callback=None) -> Dict:
        for ep in range(n_episodes):
            state = self.env.reset()
            total_reward = 0.0
            done = False
            steps = 0

            while not done and steps < 50:
                action = self.choose_action(state)
                state, reward, done, _ = self.env.step(action)
                total_reward += reward
                steps += 1

            self.episode_rewards.append(total_reward)
            self.episode_successes.append(int(total_reward > 0))

            if callback and ep % 10 == 0:
                callback(ep, self._stats())

        return self._stats()

    def evaluate(self, n_episodes: int = 100) -> Dict:
        successes = 0
        for _ in range(n_episodes):
            state = self.env.reset()
            done = False
            steps = 0
            while not done and steps < 50:
                action = self.choose_action(state)
                state, reward, done, _ = self.env.step(action)
                if done and reward > 0:
                    successes += 1
                steps += 1
        return {"accuracy": successes / n_episodes, "successes": successes, "episodes": n_episodes}

    def get_policy(self) -> List[int]:
        policy = []
        for s in range(self.env.n_states):
            if self.env.cell_types.get(s) in ("hole", "goal"):
                policy.append(0)
            else:
                policy.append(self.choose_action(s))
        return policy

    def _stats(self) -> Dict:
        window = min(50, len(self.episode_rewards))
        return {
            "episodes_trained": len(self.episode_rewards),
            "recent_avg_reward": float(np.mean(self.episode_rewards[-window:])),
            "recent_success_rate": float(np.mean(self.episode_successes[-window:])),
            "simulations_per_step": self.n_simulations,
        }