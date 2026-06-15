"""
Калибровка σ под пространственную раскладку (раздел 4.4 диплома):
характерный масштаб = среднее nearest-neighbor расстояние между waypoints
σ_intel = σ_train * scale_intel / scale_uniform

"""
import numpy as np


def characteristic_scale(waypoint_pool, n_wp, n_samples=200, seed=0):
    """Среднее NN-расстояние между waypoints, усреднённое по случайным
    выборкам размера n_wp из пула (характерный масштаб топологии)"""
    rng = np.random.default_rng(seed)
    scales = []
    for _ in range(n_samples):
        idx = rng.choice(len(waypoint_pool), size=n_wp, replace=False)
        pts = waypoint_pool[idx]
        dists = np.linalg.norm(pts[:, None] - pts[None, :], axis=2)
        np.fill_diagonal(dists, np.inf)
        scales.append(dists.min(axis=1).mean())
    return float(np.mean(scales))


def uniform_pool_scale(grid=100.0, n_wp=8, n_samples=200, seed=0):
    """Эталонный масштаб для uniform-распределения (на нём обучалась модель)"""
    rng = np.random.default_rng(seed)
    scales = []
    for _ in range(n_samples):
        pts = rng.uniform(0, grid, size=(n_wp, 2))
        dists = np.linalg.norm(pts[:, None] - pts[None, :], axis=2)
        np.fill_diagonal(dists, np.inf)
        scales.append(dists.min(axis=1).mean())
    return float(np.mean(scales))


def rescaled_sigma(waypoint_pool, n_wp=8, grid=100.0, sigma_train=50.0):
    """σ для целевой раскладки через отношение характерных масштабов"""
    s_uniform = uniform_pool_scale(grid=grid, n_wp=n_wp)
    s_target = characteristic_scale(waypoint_pool, n_wp=n_wp)
    return sigma_train * s_target / s_uniform


if __name__ == "__main__":
    layout = np.load("intel_lab_layout.npy")
    s_u = uniform_pool_scale(grid=100.0, n_wp=8)
    s_i = characteristic_scale(layout, n_wp=8)
    print(f"Характерный масштаб (uniform): {s_u:.2f}")
    print(f"Характерный масштаб (Intel):   {s_i:.2f}")
    print(f"σ при обучении (uniform):      50.00")
    print(f"σ для Intel layout:            {50.0 * s_i / s_u:.2f}")