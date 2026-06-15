"""
Оценка политик (раздел 4.1 диплома): парное сравнение на 100 эпизодах с
фиксированными сидами среды
"""
import os
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from env import RouteEnv


def load_model(model_dir, tag, seed, which="best"):
    """Загружает обученную модель PPO с диска (which: 'best' или 'final')"""
    if which == "best":
        path = f"{model_dir}/{tag}_seed{seed}_best/best_model.zip"
    elif which == "final":
        path = f"{model_dir}/{tag}_seed{seed}_final.zip"
    else:
        raise ValueError("which: 'best' или 'final'")
    if not os.path.exists(path):
        return None
    return PPO.load(path, custom_objects={
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.0,
    })


def evaluate_policy(policy, n_episodes=100, sigma=50.0, n_wp=8, n_obs=5,
                    deterministic=False, waypoint_pool=None, noise_model="rgg"):
    """прогоняет политику n_episodes раз на фиксированных сидах среды
    передаёт waypoint_pool и noise_model в среду (для OOD/mis-spec срезов)"""
    results = []
    for ep_seed in range(n_episodes):
        env = RouteEnv(n_waypoints=n_wp, n_obstacles=n_obs, sigma=sigma,
                       waypoint_pool=waypoint_pool, noise_model=noise_model)

        if hasattr(policy, "set_env"):
            policy.set_env(env, seed=ep_seed)
        obs, _ = env.reset(seed=ep_seed)
        total_r = 0.0
        n_s = n_f = 0
        done = trunc = False
        while not (done or trunc):
            action, _ = policy.predict(obs, deterministic=deterministic)
            obs, r, done, trunc, info = env.step(int(action))
            total_r += r
            if "transition_success" in info:
                if info["transition_success"]:
                    n_s += 1
                else:
                    n_f += 1
        results.append({
            "reward": total_r,
            "coverage": float(env._visited.mean()),
            "steps": env._step_count,
            "success_rate": n_s / max(n_s + n_f, 1),
        })
    df = pd.DataFrame(results)
    return {
        "mean_reward": df["reward"].mean(),
        "std_reward": df["reward"].std(),
        "mean_coverage": df["coverage"].mean(),
        "mean_steps": df["steps"].mean(),
        "mean_success_rate": df["success_rate"].mean(),
    }