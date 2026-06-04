"""
FrozenLake Environment Wrapper
-------------------------------
Wraps OpenAI Gymnasium FrozenLake-v1 and provides
helper utilities for state encoding and episode tracking.
"""

import gymnasium as gym
import numpy as np


class FrozenLakeEnv:
    """
    A wrapper around Gymnasium's FrozenLake-v1 that exposes
    extra information needed by tree-based RL agents.
    """

    MAP_4x4 = [
        "SFFF",
        "FHFH",
        "FFFH",
        "HFFG",
    ]

    MAP_8x8 = [
        "SFFFFFFF",
        "FFFFFFFF",
        "FFFHFFFF",
        "FFFFFHFF",
        "FFFHFFFF",
        "FHHFFFHF",
        "FHFFHFHF",
        "FFFHFFFG",
    ]

    ACTIONS = {0: "←", 1: "↓", 2: "→", 3: "↑"}

    def __init__(self, size: int = 4, is_slippery: bool = True, seed: int = 42):
        self.size = size
        self.is_slippery = is_slippery
        self.seed = seed
        self.n_states = size * size
        self.n_actions = 4

        desc = self.MAP_4x4 if size == 4 else self.MAP_8x8
        self.env = gym.make(
            "FrozenLake-v1",
            desc=desc,
            is_slippery=is_slippery,
            render_mode=None,
        )
        self.env.reset(seed=seed)

        # Build cell-type lookup: 0=S/F, 1=H, 2=G
        self.cell_types = self._build_cell_types(desc)

    def _build_cell_types(self, desc):
        types = {}
        for r, row in enumerate(desc):
            for c, ch in enumerate(row):
                state = r * self.size + c
                if ch == "H":
                    types[state] = "hole"
                elif ch == "G":
                    types[state] = "goal"
                elif ch == "S":
                    types[state] = "start"
                else:
                    types[state] = "frozen"
        return types

    def reset(self):
        obs, info = self.env.reset()
        return int(obs)

    def step(self, action: int):
        obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated
        return int(obs), float(reward), done, info

    def state_to_coords(self, state: int):
        return divmod(state, self.size)

    def coords_to_state(self, row: int, col: int):
        return row * self.size + col

    def get_features(self, state: int):
        """
        Convert state to a rich feature vector used by the decision tree.
        Features:
          [row, col, dist_to_goal_row, dist_to_goal_col,
           manhattan_to_goal, nearest_hole_dist,
           is_adjacent_hole_left, is_adjacent_hole_right,
           is_adjacent_hole_up, is_adjacent_hole_down]
        """
        row, col = self.state_to_coords(state)
        goal_state = self.n_states - 1
        goal_row, goal_col = self.state_to_coords(goal_state)

        dr = goal_row - row
        dc = goal_col - col
        manhattan = abs(dr) + abs(dc)

        # Nearest hole distance
        min_hole_dist = float("inf")
        for s, t in self.cell_types.items():
            if t == "hole":
                hr, hc = self.state_to_coords(s)
                d = abs(hr - row) + abs(hc - col)
                if d < min_hole_dist:
                    min_hole_dist = d
        if min_hole_dist == float("inf"):
            min_hole_dist = self.size * 2

        # Adjacent holes (L, R, U, D)
        def is_hole(r, c):
            if 0 <= r < self.size and 0 <= c < self.size:
                s = self.coords_to_state(r, c)
                return 1 if self.cell_types.get(s) == "hole" else 0
            return 0  # wall counts as safe

        features = np.array([
            row / self.size,
            col / self.size,
            dr / self.size,
            dc / self.size,
            manhattan / (self.size * 2),
            min_hole_dist / (self.size * 2),
            is_hole(row, col - 1),
            is_hole(row, col + 1),
            is_hole(row - 1, col),
            is_hole(row + 1, col),
        ], dtype=np.float32)
        return features

    @property
    def feature_names(self):
        return [
            "norm_row", "norm_col",
            "delta_row_to_goal", "delta_col_to_goal",
            "manhattan_to_goal", "nearest_hole_dist",
            "hole_left", "hole_right", "hole_up", "hole_down",
        ]

    def close(self):
        self.env.close()