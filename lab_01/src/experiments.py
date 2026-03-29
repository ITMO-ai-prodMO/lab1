
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from functions import BlackBoxFunction, get_default_functions
from optimizers import (
    OptimizationResult,
    gradient_descent,
    nelder_mead,
    newton_method,
    tune_learning_rate,
)

from utils import seed_everything

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

EPSILONS = [1e-6, 1e-4, 1e-2]

START_POINTS = {
    "Quadratic-6D-good": np.array([4.0, -4.0, 2.0, 0.0, 0.0, 5.0]),
    "Quadratic-4D-bad": np.array([3.0, -3.0, 1.0, 4.0]),
    "Rosenbrock-3D": np.array([-1.2, 1.0, 0.8]),
}

LR_CANDIDATES = {
    "Quadratic-6D-good": [0.05, 0.1, 0.2, 0.5, 0.8, 1.0, 1.2],
    "Quadratic-4D-bad": [1e-4, 3e-4, 1e-3, 3e-3, 5e-3, 8e-3, 1e-2, 1.2e-2, 1.5e-2],
    "Rosenbrock-3D": [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4],
}

SIMPLEX_STEP = {
    "Quadratic-6D-good": 1.0,
    "Quadratic-4D-bad": 0.5,
    "Rosenbrock-3D": 0.5,
}

GD_MAX_ITER = {
    "Quadratic-6D-good": 80,
    "Quadratic-4D-bad": 300,
    "Rosenbrock-3D": 250,
}

NM_MAX_ITER = {
    "Quadratic-6D-good": 250,
    "Quadratic-4D-bad": 250,
    "Rosenbrock-3D": 250,
}

NEWTON_MAX_ITER = {
    "Quadratic-6D-good": 20,
    "Quadratic-4D-bad": 20,
    "Rosenbrock-3D": 80,
}


def _sanitize(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def _objective_grid(func: BlackBoxFunction, trajectory: np.ndarray):
    x_vals = trajectory[:, 0]
    y_vals = trajectory[:, 1]
    x_margin = max(1.0, 0.2 * (x_vals.max() - x_vals.min() + 1e-8))
    y_margin = max(1.0, 0.2 * (y_vals.max() - y_vals.min() + 1e-8))
    x_grid = np.linspace(x_vals.min() - x_margin, x_vals.max() + x_margin, 120)
    y_grid = np.linspace(y_vals.min() - y_margin, y_vals.max() + y_margin, 120)
    X, Y = np.meshgrid(x_grid, y_grid)
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i, j] = func.section_value(float(X[i, j]), float(Y[i, j]))
    return X, Y, Z


def plot_trajectory(func: BlackBoxFunction, result: OptimizationResult, epsilon: float) -> str:
    trajectory = np.array(result.history_points)
    if len(trajectory) < 2:
        return ""
    X, Y, Z = _objective_grid(func, trajectory)

    plt.figure(figsize=(7, 5))
    plt.contour(X, Y, Z, levels=20)
    plt.plot(trajectory[:, 0], trajectory[:, 1], marker="o", markersize=2)
    plt.scatter([func.optimum[0]], [func.optimum[1]], marker="x", s=100)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title(f"{func.name}: {result.method_name}, eps={epsilon:g}")
    filename = f"trajectory_{_sanitize(func.name)}_{_sanitize(result.method_name)}_eps_{epsilon:g}.png"
    path = RESULTS_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return filename


def plot_epsilon_dynamics(function_name: str, runs_for_function: Dict[float, List[OptimizationResult]]) -> str:
    fig, axes = plt.subplots(1, len(EPSILONS), figsize=(16, 4), sharey=False)
    for ax, epsilon in zip(axes, EPSILONS):
        for result in runs_for_function[epsilon]:
            ax.plot(result.history_point_eps, label=result.method_name)
        ax.set_title(f"{function_name}, eps={epsilon:g}")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Point epsilon")
        ax.set_yscale("symlog", linthresh=1e-8)
        ax.legend()
    fig.tight_layout()
    filename = f"epsilon_dynamics_{_sanitize(function_name)}.png"
    path = RESULTS_DIR / filename
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return filename


def plot_value_gap(function_name: str, runs_for_function: Dict[float, List[OptimizationResult]]) -> str:
    fig, axes = plt.subplots(1, len(EPSILONS), figsize=(16, 4), sharey=False)
    for ax, epsilon in zip(axes, EPSILONS):
        for result in runs_for_function[epsilon]:
            gaps = np.maximum(np.abs(np.array(result.history_values)), 1e-16)
            ax.plot(gaps, label=result.method_name)
        ax.set_title(f"{function_name}, eps={epsilon:g}")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("|f(x_k) - f(x*)|")
        ax.set_yscale("log")
        ax.legend()
    fig.tight_layout()
    filename = f"value_gap_{_sanitize(function_name)}.png"
    path = RESULTS_DIR / filename
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return filename


def run_all_experiments(seed: int = 42) -> pd.DataFrame:
    seed_everything(seed)
    functions = get_default_functions()
    summary_rows = []
    all_runs: Dict[str, Dict[float, List[OptimizationResult]]] = {}

    for func in functions:
        function_runs: Dict[float, List[OptimizationResult]] = {}
        x0 = START_POINTS[func.name]

        for epsilon in EPSILONS:
            tuned_lr = tune_learning_rate(
                func=func,
                x0=x0,
                epsilon=epsilon,
                candidates=LR_CANDIDATES[func.name],
                max_iter=min(120, GD_MAX_ITER[func.name]),
            )

            gd_result = gradient_descent(
                func=func,
                x0=x0,
                learning_rate=tuned_lr,
                epsilon=epsilon,
                max_iter=GD_MAX_ITER[func.name],
            )
            nm_result = nelder_mead(
                func=func,
                x0=x0,
                epsilon=epsilon,
                step=SIMPLEX_STEP[func.name],
                max_iter=NM_MAX_ITER[func.name],
            )
            newton_result = newton_method(
                func=func,
                x0=x0,
                epsilon=epsilon,
                max_iter=NEWTON_MAX_ITER[func.name],
            )

            results = [gd_result, nm_result, newton_result]
            function_runs[epsilon] = results

            for result in results:
                trajectory_file = plot_trajectory(func, result, epsilon)
                summary_rows.append(
                    {
                        "function": func.name,
                        "epsilon": epsilon,
                        "method": result.method_name,
                        "learning_rate": result.learning_rate,
                        "iterations": result.iterations,
                        "elapsed_time_sec": result.elapsed_time,
                        "value_calls": result.value_calls,
                        "gradient_calls": result.gradient_calls,
                        "hessian_calls": result.hessian_calls,
                        "final_value": result.final_value,
                        "distance_to_optimum": result.distance_to_optimum,
                        "final_point_eps": result.history_point_eps[-1],
                        "final_value_eps": result.history_value_eps[-1],
                        "trajectory_plot": trajectory_file,
                    }
                )
        all_runs[func.name] = function_runs

    df = pd.DataFrame(summary_rows)
    df.to_csv(RESULTS_DIR / "summary.csv", index=False)

    diagnostics = []
    for function_name, runs in all_runs.items():
        epsilon_plot = plot_epsilon_dynamics(function_name, runs)
        value_gap_plot = plot_value_gap(function_name, runs)
        diagnostics.append(
            {
                "function": function_name,
                "epsilon_plot": epsilon_plot,
                "value_gap_plot": value_gap_plot,
            }
        )

    with open(RESULTS_DIR / "diagnostic_plots.json", "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2, ensure_ascii=False)

    return df


if __name__ == "__main__":
    dataframe = run_all_experiments(seed=42)
    print(dataframe.to_string(index=False))
