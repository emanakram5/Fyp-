"""
Flask API Server
-----------------
Exposes endpoints for the FrozenLake RL FYP dashboard.
"""

import sys
import os
from urllib import response
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from src.environment import FrozenLakeEnv
from src.agents import QLearningAgent, QTreeAgent, DecisionTreeAgent, MCTSAgent

# """
# new code added to backend/app.py for the correct tree structure and decision tree agent."""
import json
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
# Convert NumPy objects to Python types for JSON
def convert_numpy(obj):
    if isinstance(obj, dict):
        return {k: convert_numpy(v) for k, v in obj.items()}

    elif isinstance(obj, list):
        return [convert_numpy(v) for v in obj]

    elif isinstance(obj, tuple):
        return tuple(convert_numpy(v) for v in obj)

    elif isinstance(obj, np.integer):
        return int(obj)

    elif isinstance(obj, np.floating):
        return float(obj)

    elif isinstance(obj, np.bool_):
        return bool(obj)

    elif isinstance(obj, np.ndarray):
        return obj.tolist()

    return obj
# """these above import added"""

app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)

# ── Global state ──────────────────────────────────────────
_env: FrozenLakeEnv = None
_agents: dict = {}
_training_logs: dict = {}
_eval_results: dict = {}


def get_env(size=4, slippery=True):
    global _env
    if _env is None or _env.size != size or _env.is_slippery != slippery:
        _env = FrozenLakeEnv(size=size, is_slippery=slippery)
    return _env


# ── Routes ────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("templates", "index.html")


@app.route("/api/env/info", methods=["GET"])
def env_info():
    size = int(request.args.get("size", 4))
    slippery = request.args.get("slippery", "true").lower() == "true"
    env = get_env(size, slippery)
    grid = []
    for s in range(env.n_states):
        r, c = env.state_to_coords(s)
        grid.append({
            "state": s, "row": r, "col": c,
            "type": env.cell_types.get(s, "frozen"),
        })
    return jsonify({
        "size": size,
        "n_states": env.n_states,
        "n_actions": env.n_actions,
        "is_slippery": slippery,
        "grid": grid,
        "actions": env.ACTIONS,
    })


@app.route("/api/train", methods=["POST"])
def train():
    data = request.json or {}
    size = int(data.get("size", 4))
    slippery = bool(data.get("slippery", True))
    agent_name = data.get("agent", "decision_tree")
    n_episodes = int(data.get("n_episodes", 3000))

    env = get_env(size, slippery)

    logs = []

    def log_callback(ep, stats):
        logs.append({"episode": ep, **stats})

    if agent_name == "qlearning":
        agent = QLearningAgent(env, alpha=0.8, gamma=0.99,
                               epsilon_start=1.0, epsilon_end=0.01,
                               epsilon_decay=0.995)
        stats = agent.train(n_episodes, callback=log_callback)
        result = {
            "agent": agent_name,
            "stats": stats,
            "policy": agent.get_policy(),
            "q_table": agent.q_table_json(),
            "episode_rewards": agent.episode_rewards[::max(1, n_episodes//200)],
            "episode_successes": agent.episode_successes[::max(1, n_episodes//200)],
            "logs": logs,
        }

    elif agent_name == "qtree":
        agent = QTreeAgent(env, alpha=0.8, gamma=0.99,
                           epsilon_start=1.0, epsilon_end=0.01,
                           epsilon_decay=0.995, max_depth=4)
        stats = agent.train(n_episodes, callback=log_callback)
        eval_res = agent.evaluate(500)
        result = {
            "agent": agent_name,
            "stats": stats,
            "eval": eval_res,
            "policy": agent.get_policy(),
            "tree": agent.get_tree_json(),
            "episode_rewards": agent.episode_rewards[::max(1, n_episodes//200)],
            "episode_successes": agent.episode_successes[::max(1, n_episodes//200)],
            "logs": logs,
        }

    elif agent_name == "decision_tree":
        agent = DecisionTreeAgent(env, max_depth=8)
        stats = agent.train(n_episodes, callback=log_callback)
        eval_res = agent.evaluate(500)
        result = {
            "agent": agent_name,
            "stats": stats,
            "eval": eval_res,
            "policy": agent.get_policy(),
            "tree_structure": agent.get_tree_structure(),
            "feature_importances": agent.get_feature_importances(),
            "episode_rewards": agent.episode_rewards[::max(1, n_episodes//200)],
            "episode_successes": agent.episode_successes[::max(1, n_episodes//200)],
            "logs": logs,
        }

    elif agent_name == "mcts":
        ep_count = min(n_episodes, 100)
        agent = MCTSAgent(env, n_simulations=150, max_depth=20)
        stats = agent.train(ep_count, callback=log_callback)
        eval_res = agent.evaluate(50)
        result = {
            "agent": agent_name,
            "stats": stats,
            "eval": eval_res,
            "policy": agent.get_policy(),
            "episode_rewards": agent.episode_rewards,
            "episode_successes": agent.episode_successes,
            "logs": logs,
        }

    else:
        return jsonify({"error": f"Unknown agent: {agent_name}"}), 400

    _agents[agent_name] = agent
    _training_logs[agent_name] = logs
    # this new line is added to backend/app.py for the correct tree structure and decision tree agent.
    result = convert_numpy(result)
    return jsonify(result)


@app.route("/api/compare", methods=["POST"])
def compare_all():
    data = request.json or {}
    size = int(data.get("size", 4))
    slippery = bool(data.get("slippery", True))
    n_episodes = int(data.get("n_episodes", 3000))

    env = get_env(size, slippery)
    results = {}

    # Q-Learning
    ql = QLearningAgent(env, epsilon_decay=0.9995)
    ql.train(n_episodes)
    results["qlearning"] = {
        "name": "Q-Learning",
        "eval": ql.evaluate(500),
        "rewards": ql.episode_rewards[::max(1, n_episodes//100)],
        "successes": ql.episode_successes[::max(1, n_episodes//100)],
    }
    _agents["qlearning"] = ql

    # Q-Tree
    qt = QTreeAgent(env, epsilon_decay=0.9995)
    qt.train(n_episodes)
    results["qtree"] = {
        "name": "Q-Tree",
        "eval": qt.evaluate(500),
        "rewards": qt.episode_rewards[::max(1, n_episodes//100)],
        "successes": qt.episode_successes[::max(1, n_episodes//100)],
    }
    _agents["qtree"] = qt

    # Decision Tree
    dt = DecisionTreeAgent(env, max_depth=8)
    dt.train(n_episodes)
    results["decision_tree"] = {
        "name": "Decision Tree RL",
        "eval": dt.evaluate(500),
        "rewards": dt.episode_rewards[::max(1, n_episodes//100)],
        "successes": dt.episode_successes[::max(1, n_episodes//100)],
        "feature_importances": dt.get_feature_importances(),
    }
    _agents["decision_tree"] = dt
# this new line is added to backend/app.py for the correct tree structure and decision tree agent.
    results = convert_numpy(results)
    return jsonify(results)


@app.route("/api/simulate", methods=["POST"])
def simulate_episode():
    """Run one greedy episode and return the cd."""
    data = request.json or {}
    agent_name = data.get("agent", "decision_tree")
    size = int(data.get("size", 4))
    slippery = bool(data.get("slippery", True))

    env = get_env(size, slippery)

    if agent_name not in _agents:
        return jsonify({"error": "Agent not trained. Train first."}), 400

    agent = _agents[agent_name]
    state = env.reset()
    path = [state]
    actions_taken = []
    rewards = []
    done = False
    steps = 0

    while not done and steps < 100:
        if agent_name == "qlearning":
            action = int(np.argmax(agent.Q[state]))
        elif agent_name == "qtree":
            node = agent._ensure_node(state)
            action = int(np.argmax(node.q_values))
        elif agent_name == "decision_tree":
            action = agent.recommend(state)
        elif agent_name == "mcts":
            action = agent.choose_action(state)
        else:
            action = 0

        next_state, reward, done, _ = env.step(action)
        path.append(next_state)
        actions_taken.append(action)
        rewards.append(reward)
        state = next_state
        steps += 1

    success = len(rewards) > 0 and rewards[-1] > 0
    # return jsonify({
    #     "path": path,
    #     "actions": actions_taken,
    #     "rewards": rewards,
    #     "success": success,
    #     "steps": steps,
    #     "action_symbols": [env.ACTIONS[a] for a in actions_taken],
    # }) replcing it with the new line below for the correct tree structure and decision tree agent.
    response = {
    "path": path,
    "actions": actions_taken,
    "rewards": rewards,
    "success": success,
    "steps": steps,
    "action_symbols": [env.ACTIONS[a] for a in actions_taken],
}

    return jsonify(convert_numpy(response))


@app.route("/api/recommend", methods=["POST"])
def recommend():
    """Get action recommendation for a given state."""
    data = request.json or {}
    state = int(data.get("state", 0))
    agent_name = data.get("agent", "decision_tree")
    size = int(data.get("size", 4))
    slippery = bool(data.get("slippery", True))

    env = get_env(size, slippery)

    if agent_name not in _agents:
        return jsonify({"error": "Agent not trained."}), 400

    agent = _agents[agent_name]
    features = env.get_features(state)

    if agent_name == "qlearning":
        action = int(np.argmax(agent.Q[state]))
        confidence = float(np.max(agent.Q[state]))
    elif agent_name == "qtree":
        node = agent._ensure_node(state)
        action = int(np.argmax(node.q_values))
        confidence = float(np.max(node.q_values))
    elif agent_name == "decision_tree":
        action = agent.recommend(state)
        proba = agent.clf.predict_proba(features.reshape(1, -1))[0]
        confidence = float(np.max(proba))
    else:
        action = 0
        confidence = 0.0

    row, col = env.state_to_coords(state)
    # return jsonify({
    #     "state": state,
    #     "row": row,
    #     "col": col,
    #     "recommended_action": action,
    #     "action_symbol": env.ACTIONS[action],
    #     "confidence": round(confidence, 4),
    #     "features": {env.feature_names[i]: round(float(features[i]), 4)
    #                  for i in range(len(env.feature_names))},
    # })replacing it with the new line below for the correct tree structure and decision tree agent.

    response = {
    "state": state,
    "row": row,
    "col": col,
    "recommended_action": action,
    "action_symbol": env.ACTIONS[action],
    "confidence": round(confidence, 4),
    "features": {
        env.feature_names[i]: round(float(features[i]), 4)
        for i in range(len(env.feature_names))
    },
}

    return jsonify(convert_numpy(response))


if __name__ == "__main__":
    print("=" * 60)
    print("  FrozenLake RL Recommendation System")
    print("  FYP Dashboard — http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, port=5000)