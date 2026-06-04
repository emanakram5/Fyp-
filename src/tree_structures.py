"""
Tree Structures for RL Recommendation
---------------------------------------
Implements:
  1. TreeNode       – generic node used in all tree types
  2. DecisionTreeNode – node with split condition
  3. QTreeNode      – node storing Q-values (Q-Tree hybrid)
  4. MCTSNode       – Monte Carlo Tree Search node
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


# ─────────────────────────────────────────────
#  Generic Tree Node
# ─────────────────────────────────────────────
class TreeNode:
    """Generic tree node with parent/children links."""

    def __init__(self, state: int, parent=None):
        self.state: int = state
        self.parent: Optional["TreeNode"] = parent
        self.children: Dict[int, "TreeNode"] = {}   # action → child
        self.visits: int = 0
        self.value: float = 0.0

    def add_child(self, action: int, child: "TreeNode"):
        child.parent = self
        self.children[action] = child

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def depth(self) -> int:
        d = 0
        node = self
        while node.parent is not None:
            d += 1
            node = node.parent
        return d

    def to_dict(self) -> dict:
        return {
            "state": self.state,
            "visits": self.visits,
            "value": round(self.value, 4),
            "depth": self.depth(),
            "children": {
                str(a): c.to_dict() for a, c in self.children.items()
            },
        }


# ─────────────────────────────────────────────
#  Decision Tree Node (for supervised policy)
# ─────────────────────────────────────────────
@dataclass
class DecisionTreeNode:
    """
    A node in a hand-crafted / learned decision tree.
    Leaf nodes store the recommended action.
    Internal nodes store a feature index and threshold.
    """
    is_leaf: bool = False
    action: Optional[int] = None        # only if leaf
    feature_idx: Optional[int] = None   # split feature
    threshold: Optional[float] = None   # split value
    left: Optional["DecisionTreeNode"] = None   # feature < threshold
    right: Optional["DecisionTreeNode"] = None  # feature >= threshold
    node_id: int = 0
    samples: int = 0
    impurity: float = 0.0
    label: str = ""

    def predict(self, features: np.ndarray) -> int:
        """Recursively traverse to get recommended action."""
        if self.is_leaf:
            return self.action
        if features[self.feature_idx] < self.threshold:
            return self.left.predict(features)
        return self.right.predict(features)

    def to_dict(self) -> dict:
        d = {
            "node_id": self.node_id,
            "is_leaf": self.is_leaf,
            "samples": self.samples,
            "impurity": round(self.impurity, 4),
            "label": self.label,
        }
        if self.is_leaf:
            d["action"] = self.action
        else:
            d["feature_idx"] = self.feature_idx
            d["threshold"] = round(self.threshold, 4)
            d["left"] = self.left.to_dict() if self.left else None
            d["right"] = self.right.to_dict() if self.right else None
        return d


# ─────────────────────────────────────────────
#  Q-Tree Node (stores Q-values at each node)
# ─────────────────────────────────────────────
class QTreeNode(TreeNode):
    """
    Tree node that stores a Q-value vector.
    Used by the QTree agent: each node in the tree
    represents a region of the state space and holds
    Q-values for each action.
    """

    def __init__(self, state: int, n_actions: int = 4, parent=None):
        super().__init__(state, parent)
        self.q_values: np.ndarray = np.zeros(n_actions, dtype=np.float64)
        self.n_actions = n_actions
        self.feature_range: Optional[tuple] = None  # (feature_idx, lo, hi)

    def best_action(self, epsilon: float = 0.0) -> int:
        if np.random.random() < epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.q_values))

    def update_q(self, action: int, target: float, alpha: float = 0.1):
        self.q_values[action] += alpha * (target - self.q_values[action])

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["q_values"] = [round(q, 4) for q in self.q_values]
        d["best_action"] = int(np.argmax(self.q_values))
        return d


# ─────────────────────────────────────────────
#  MCTS Node
# ─────────────────────────────────────────────
class MCTSNode(TreeNode):
    """Monte Carlo Tree Search node with UCB1 selection."""

    def __init__(self, state: int, parent=None, prior: float = 1.0):
        super().__init__(state, parent)
        self.prior = prior
        self.total_reward: float = 0.0
        self.untried_actions: List[int] = list(range(4))
        np.random.shuffle(self.untried_actions)

    @property
    def q(self) -> float:
        return self.total_reward / max(self.visits, 1)

    def ucb1(self, c: float = 1.414) -> float:
        if self.visits == 0:
            return float("inf")
        parent_visits = self.parent.visits if self.parent else self.visits
        return self.q + c * np.sqrt(np.log(parent_visits) / self.visits)

    def best_child(self, c: float = 1.414) -> "MCTSNode":
        return max(self.children.values(), key=lambda n: n.ucb1(c))

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["q"] = round(self.q, 4)
        d["total_reward"] = round(self.total_reward, 4)
        return d