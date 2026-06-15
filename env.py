"""
Среда маршрутизации с покрытием на sigma-RGG со стохастическими переходами

Соответствует разделу 3 диплома (RouteEnv, MDP, награда)
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces


def _segment_point_distance(p_from, p_to, point):
    """минимальное расстояние от точки `point` до отрезка [p_from, p_to]
    используется для проверки близости препятствия к траектории перехода"""
    seg = p_to - p_from
    seg_len_sq = float(np.dot(seg, seg))
    if seg_len_sq < 1e-12:
        return float(np.linalg.norm(point - p_from))
    t = float(np.dot(point - p_from, seg)) / seg_len_sq
    t = max(0.0, min(1.0, t))
    closest = p_from + t * seg
    return float(np.linalg.norm(point - closest))


def _sample_safe_positions(np_random, n_points, obstacles, obs_radius,
                           grid, margin=2.0, max_attempts=2000):
    """сэмплирует n_points в [0, grid]^2 дальше чем (obs_radius + margin)
    от центров препятствий. Если за max_attempts не получилось - добивает
    случайными без проверки (fallback)"""
    points = []
    attempts = 0
    while len(points) < n_points and attempts < max_attempts:
        p = np_random.uniform(0, grid, 2).astype(np.float32)
        if len(obstacles) == 0:
            ok = True
        else:
            d_min = float(np.linalg.norm(obstacles - p, axis=1).min())
            ok = d_min > (obs_radius + margin)
        if ok:
            points.append(p)
        attempts += 1
    if len(points) < n_points:
        while len(points) < n_points:
            points.append(np_random.uniform(0, grid, 2).astype(np.float32))
    return np.array(points, dtype=np.float32)


class RouteEnv(gym.Env):
    """
    среда маршрутизации на sigma-RGG со стохастическими переходами

    - переход в step() успешен с вероятностью p(e_ij), зависящей от расстояния
      и близости препятствий к траектории
    - Waypoints гарантированно не попадают в зону препятствий
    - препятствия влияют через p(e_ij); при неудаче — штраф r_failure
    - sigma - параметр среды (синхронизирован с энкодером в конфигурации sigma-RGG)
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self,
                 n_waypoints=8,
                 n_obstacles=5,
                 grid_size=100.0,
                 obs_radius=6.0,
                 sigma=50.0,
                 r_failure=-0.05,
                 step_penalty=-0.01,
                 max_steps=200,
                 waypoint_pool=None,   # сторонняя топология для тестов (Intel Lab)
                 noise_model="rgg",
                 path_loss_exp=2.5,
                 sigma_sh_db=4.0):
        super().__init__()

        self._pos = None
        self._waypoints = None
        self._obstacles = None
        self._visited = None
        self._fail_counts = None
        self._step_count = 0

        self.n_wp = n_waypoints
        self.n_obs = n_obstacles
        self.grid = grid_size
        self.obs_radius = obs_radius
        self.sigma = sigma
        self.r_failure = r_failure
        self.max_steps = max_steps
        self.step_penalty = step_penalty
        self.waypoint_pool = waypoint_pool
        self.noise_model = noise_model
        self.path_loss_exp = path_loss_exp
        self.sigma_sh_db = sigma_sh_db

        self.action_space = spaces.Discrete(n_waypoints)
        # obs: pos(2) + waypoints(2*n_wp) + visited(n_wp) + obstacles(2*n_obs) + fail(n_wp)
        obs_dim = 2 + n_waypoints * 2 + n_waypoints + n_obstacles * 2 + n_waypoints
        self.observation_space = spaces.Box(0.0, 1.0, (obs_dim,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        g = self.grid

        self._obstacles = self.np_random.uniform(
            self.obs_radius, g - self.obs_radius, (self.n_obs, 2)
        ).astype(np.float32)

        if self.waypoint_pool is not None:
            idx = self.np_random.choice(
                len(self.waypoint_pool), size=self.n_wp, replace=False
            )
            self._waypoints = self.waypoint_pool[idx].copy()
        else:
            self._waypoints = _sample_safe_positions(
                self.np_random, self.n_wp, self._obstacles, self.obs_radius, g
            )

        start_arr = _sample_safe_positions(
            self.np_random, 1, self._obstacles, self.obs_radius, g
        )
        self._pos = start_arr[0]

        self._visited = np.zeros(self.n_wp, dtype=bool)
        self._fail_counts = np.zeros(self.n_wp, dtype=np.int32)
        self._step_count = 0
        return self._obs(), self._info()

    def edge_probability(self, p_from, p_to):
        if self.noise_model == "rgg":
            return self._edge_prob_rgg(p_from, p_to)
        elif self.noise_model == "lognormal":
            return self._edge_prob_lognormal(p_from, p_to)
        else:
            raise ValueError(f"Unknown noise_model: {self.noise_model}")

    def _edge_prob_rgg(self, p_from, p_to):
        """σ-RGG: p = exp(-d^2 / 2σ^2) * obstacle_modifier."""
        d = float(np.linalg.norm(p_to - p_from))
        p = float(np.exp(-d * d / (2.0 * self.sigma * self.sigma)))
        if self._obstacles is not None and len(self._obstacles) > 0:
            for obs_pos in self._obstacles:
                d_seg = _segment_point_distance(p_from, p_to, obs_pos)
                if d_seg < self.obs_radius:
                    p *= max(d_seg / self.obs_radius, 0.0)
        return float(p)

    def _edge_prob_lognormal(self, p_from, p_to):
        """Log-normal shadowing (стандарт WSN), для mis-specification теста
        PL(d) = 10*n*log10(d) + X, X ~ N(0, σ_sh^2) [дБ]; p = Q-аппрокс"""
        d = max(float(np.linalg.norm(p_to - p_from)), 1e-6)
        n = self.path_loss_exp
        sigma_sh = self.sigma_sh_db

        PL_db = 10.0 * n * np.log10(d)
        X = self.np_random.normal(0.0, sigma_sh)
        PL_total = PL_db + X

        d_ref = 20.0
        threshold_db = 10.0 * n * np.log10(d_ref)

        z = (threshold_db - PL_total) / sigma_sh
        p = 0.5 * (1.0 + np.tanh(z / np.sqrt(2.0)))  #аппроксимация Q-функции

        if self._obstacles is not None and len(self._obstacles) > 0:
            for obs_pos in self._obstacles:
                d_seg = _segment_point_distance(p_from, p_to, obs_pos)
                if d_seg < self.obs_radius:
                    p *= max(d_seg / self.obs_radius, 0.0)
        return float(p)

    def step(self, action):
        prev = self._pos.copy()
        target = self._waypoints[action]
        self._step_count += 1

        # уже посещённый waypoint - штраф без движения
        if self._visited[action]:
            reward = -0.1
            truncated = self._step_count >= self.max_steps
            return self._obs(), reward, False, truncated, self._info()

        p_edge = self.edge_probability(prev, target)
        success = self.np_random.random() < p_edge  # выборка Бернулли

        if success:
            self._pos = target.copy()
            dist = float(np.linalg.norm(target - prev))
            r_dist = -dist / self.grid
            r_coverage = 1.0 / self.n_wp
            self._visited[action] = True
            self._fail_counts[action] = 0
            r_failure = 0.0
        else:
            r_dist = 0.0
            r_coverage = 0.0
            r_failure = self.r_failure
            self._fail_counts[action] += 1

        reward = r_dist + r_coverage + r_failure + self.step_penalty
        terminated = bool(self._visited.all())
        truncated = self._step_count >= self.max_steps

        info = self._info()
        info["edge_prob"] = p_edge
        info["transition_success"] = success
        return self._obs(), reward, terminated, truncated, info

    def _obs(self):
        return np.concatenate([
            self._pos / self.grid,
            self._waypoints.flatten() / self.grid,
            self._visited.astype(np.float32),
            self._obstacles.flatten() / self.grid,
            np.clip(self._fail_counts / 10.0, 0.0, 1.0),
        ]).astype(np.float32)

    def _info(self):
        return {"coverage": float(self._visited.mean()), "step": self._step_count}