"""
Baseline-методы без обучения (раздел 4.2 диплома)

RandomPolicy - случайный выбор (нижняя граница)
NearestNeighborPolicy - жадный ближайший непосещённый waypoint
FarthestInsertionPolicy - наиболее удалённый от множества посещённых
CEMMPCPolicy - closed-loop CEM-MPC (планирование с моделью среды)

"""
import copy
import numpy as np


class RandomPolicy:
    def __init__(self, n_wp, seed=0):
        self.n_wp = n_wp
        self.rng = np.random.default_rng(seed)

    def predict(self, obs, deterministic=True):
        return self.rng.integers(self.n_wp), None


class NearestNeighborPolicy:
    """жадный выбор ближайшего непосещённого waypoint"""
    def __init__(self, n_wp):
        self.n_wp = n_wp

    def predict(self, obs, deterministic=True):
        pos = obs[:2]
        wps = obs[2:2 + self.n_wp * 2].reshape(self.n_wp, 2)
        visited = obs[2 + self.n_wp * 2: 2 + self.n_wp * 3]
        dists = np.linalg.norm(wps - pos, axis=1)
        dists = np.where(visited > 0.5, np.inf, dists)
        return int(np.argmin(dists)), None


class FarthestInsertionPolicy:
    """конструктивная эвристика: непосещённый waypoint, максимально удалённый
    от множества уже посещённых (первый - ближайший к старту как якорь)"""
    def __init__(self, n_wp):
        self.n_wp = n_wp

    def predict(self, obs, deterministic=True):
        pos = obs[:2]
        wps = obs[2:2 + self.n_wp * 2].reshape(self.n_wp, 2)
        visited = obs[2 + self.n_wp * 2: 2 + self.n_wp * 3]

        visited_mask = visited > 0.5
        unvisited_idx = np.where(~visited_mask)[0]
        if len(unvisited_idx) == 0:
            return 0, None
        if not visited_mask.any():
            dists = np.linalg.norm(wps[unvisited_idx] - pos, axis=1)
            return int(unvisited_idx[np.argmin(dists)]), None

        visited_points = wps[visited_mask]
        pair_dists = np.linalg.norm(
            wps[unvisited_idx][:, None, :] - visited_points[None, :, :], axis=2)
        min_dist_to_visited = pair_dists.min(axis=1)
        return int(unvisited_idx[np.argmax(min_dist_to_visited)]), None


# CEM-MPC

def _clone_env_state(env):
    return {
        "_pos": env._pos.copy(),
        "_waypoints": env._waypoints.copy(),
        "_obstacles": env._obstacles.copy(),
        "_visited": env._visited.copy(),
        "_fail_counts": env._fail_counts.copy(),
        "_step_count": env._step_count,
        "np_random_state": copy.deepcopy(env.np_random),
    }


def _restore_env_state(env, snap):
    env._pos = snap["_pos"].copy()
    env._waypoints = snap["_waypoints"].copy()
    env._obstacles = snap["_obstacles"].copy()
    env._visited = snap["_visited"].copy()
    env._fail_counts = snap["_fail_counts"].copy()
    env._step_count = snap["_step_count"]
    env.np_random = copy.deepcopy(snap["np_random_state"])


class CEMMPCPolicy:
    """Closed-loop CEM-MPC. На каждом predict() оптимизирует следующие H
    действий через CEM (с rollout'ами в клонированном состоянии среды) и
    возвращает первое"""

    def __init__(self, n_wp=8, n_obs=5, sigma=50.0,
                 horizon=8, n_samples=20, n_elite=4, n_iterations=8,
                 smoothing=0.5, waypoint_pool=None):
        self.n_wp = n_wp
        self.n_obs = n_obs
        self.sigma = sigma
        self.horizon = horizon
        self.n_samples = n_samples
        self.n_elite = n_elite
        self.n_iterations = n_iterations
        self.smoothing = smoothing
        self.waypoint_pool = waypoint_pool
        self._env = None
        self._rng = None

    def set_env(self, env, seed=0):
        self._env = env
        self._rng = np.random.default_rng(seed)

    def _rollout_in_env(self, action_seq):
        snap = _clone_env_state(self._env)
        total_r = 0.0
        for a in action_seq:
            _, r, done, trunc, _ = self._env.step(int(a))
            total_r += r
            if done or trunc:
                break
        _restore_env_state(self._env, snap)
        return total_r

    def _smart_action_sampler(self, probs, visited_mask):
        masked = probs * (1.0 - visited_mask)
        if masked.sum() < 1e-12:
            masked = np.ones_like(probs) / len(probs)
        else:
            masked = masked / masked.sum()
        return self._rng.choice(self.n_wp, p=masked)

    def predict(self, obs, deterministic=True):
        assert self._env is not None,

        visited_mask = self._env._visited.astype(np.float32)
        if visited_mask.sum() >= self.n_wp:
            return 0, None

        probs = np.ones((self.horizon, self.n_wp), dtype=np.float32) / self.n_wp
        best_first_action, best_reward = None, -np.inf

        for _ in range(self.n_iterations):
            samples = np.zeros((self.n_samples, self.horizon), dtype=np.int32)
            rewards = np.zeros(self.n_samples, dtype=np.float32)
            for s in range(self.n_samples):
                local_visited = visited_mask.copy()
                seq = []
                for t in range(self.horizon):
                    a = self._smart_action_sampler(probs[t], local_visited)
                    seq.append(a)
                    local_visited[a] = 1.0 
                samples[s] = seq
                rewards[s] = self._rollout_in_env(seq)

            elite_idx = rewards.argsort()[-self.n_elite:]
            elite = samples[elite_idx]
            if rewards[elite_idx[-1]] > best_reward:
                best_reward = rewards[elite_idx[-1]]
                best_first_action = int(elite[-1, 0])

            new_probs = np.zeros_like(probs)
            for t in range(self.horizon):
                counts = np.bincount(elite[:, t], minlength=self.n_wp).astype(np.float32)
                counts = counts / counts.sum() if counts.sum() > 0 else probs[t]
                new_probs[t] = self.smoothing * probs[t] + (1 - self.smoothing) * counts
            probs = new_probs

        return (best_first_action if best_first_action is not None else 0), None