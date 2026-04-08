from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .constructive_number import ConstructiveNumber
from .objectives import GoodConditionedQuadratic, PoorConditionedQuadratic, Rosenbrock3D
from .optimizers import gradient_descent, nelder_mead, newton_method, tune_learning_rate


sns.set_theme(style="whitegrid")

OBJECTIVES = {
    "good_quadratic_6d": GoodConditionedQuadratic,
    "poor_quadratic_4d": PoorConditionedQuadratic,
    "rosenbrock_3d": Rosenbrock3D,
}

START_POINTS = {
    "good_quadratic_6d": [-3.0, 3.5, -2.5, 5.0, 1.0, -4.0],
    "poor_quadratic_4d": [4.0, -3.0, 3.0, -4.0],
    "rosenbrock_3d": [-1.2, 1.0, 0.8],
}

EPS_VALUES = (1e-2, 1e-4, 1e-6)
LR_CANDIDATES = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1)


def make_constructive_vector(point: list[float], epsilon: float) -> list[ConstructiveNumber]:
    return [ConstructiveNumber.from_real(value, epsilon) for value in point]


def _slice_grid(objective, center: list[float], radius: float = 4.0, steps: int = 90):
    x = np.linspace(center[0] - radius, center[0] + radius, steps)
    y = np.linspace(center[1] - radius, center[1] + radius, steps)
    z = np.zeros((steps, steps))
    base = list(objective.optimum_point)
    for i, xi in enumerate(x):
        for j, yj in enumerate(y):
            point = base.copy()
            point[0] = xi
            point[1] = yj
            z[j, i] = float(objective.value(point))
    objective.reset_counters()
    return x, y, z


def _save_trajectory_plot(output_dir: Path, objective_name: str, traces: dict[str, list[dict[str, object]]]) -> None:
    objective = OBJECTIVES[objective_name]()
    start = START_POINTS[objective_name]
    x_grid, y_grid, z_grid = _slice_grid(objective, start)
    plt.figure(figsize=(8, 6))
    levels = np.geomspace(max(z_grid.min() + 1e-6, 1e-6), z_grid.max(), 20)
    plt.contour(x_grid, y_grid, z_grid, levels=levels, cmap="viridis")
    for label, history in traces.items():
        points = np.array([step["x"][:2] for step in history])
        plt.plot(points[:, 0], points[:, 1], marker="o", markersize=3, label=label)
    plt.title(f"Траектории оптимизации: {objective_name}")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"trajectory_{objective_name}.png", dpi=180)
    plt.close()


def _save_epsilon_plot(output_dir: Path, objective_name: str, traces: dict[str, list[dict[str, object]]]) -> None:
    plt.figure(figsize=(8, 5))
    for label, history in traces.items():
        iterations = [step["iteration"] for step in history]
        epsilons = [max(step["epsilon"], 1e-16) for step in history]
        plt.plot(iterations, epsilons, marker="o", markersize=3, label=label)
    plt.yscale("log")
    plt.title(f"Динамика epsilon: {objective_name}")
    plt.xlabel("Итерация")
    plt.ylabel("Средний epsilon")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"epsilon_{objective_name}.png", dpi=180)
    plt.close()


def run_all(output_dir: str | Path = "img") -> list[dict[str, object]]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    for objective_name, builder in OBJECTIVES.items():
        for epsilon in EPS_VALUES:
            x0 = make_constructive_vector(START_POINTS[objective_name], epsilon)
            tuning_iters = 50 if objective_name == "rosenbrock_3d" else 100
            learning_rate = tune_learning_rate(builder, x0, LR_CANDIDATES, max_iter=tuning_iters)

            objective_nm = builder()
            nm_result = nelder_mead(
                objective_nm,
                x0,
                initial_step=0.3 if objective_name == "rosenbrock_3d" else 0.5,
                max_iter=120 if objective_name == "rosenbrock_3d" else 220,
            )
            rows.append(
                {
                    "objective": objective_name,
                    "epsilon": epsilon,
                    "method": nm_result.method,
                    "iterations": nm_result.iterations,
                    "time_seconds": nm_result.elapsed_seconds,
                    "value": nm_result.resolved_value,
                    "distance_to_optimum": float(
                        np.linalg.norm(np.array(nm_result.resolved_point) - np.array(objective_nm.optimum_point))
                    ),
                    "value_calls": nm_result.value_calls,
                    "gradient_calls": nm_result.gradient_calls,
                    "hessian_calls": nm_result.hessian_calls,
                    "learning_rate": "",
                    "final_epsilon": nm_result.history[-1]["epsilon"],
                }
            )

            objective_gd = builder()
            gd_result = gradient_descent(
                objective_gd,
                x0,
                learning_rate=learning_rate,
                max_iter=200 if objective_name == "rosenbrock_3d" else 350,
            )
            rows.append(
                {
                    "objective": objective_name,
                    "epsilon": epsilon,
                    "method": gd_result.method,
                    "iterations": gd_result.iterations,
                    "time_seconds": gd_result.elapsed_seconds,
                    "value": gd_result.resolved_value,
                    "distance_to_optimum": float(
                        np.linalg.norm(np.array(gd_result.resolved_point) - np.array(objective_gd.optimum_point))
                    ),
                    "value_calls": gd_result.value_calls,
                    "gradient_calls": gd_result.gradient_calls,
                    "hessian_calls": gd_result.hessian_calls,
                    "learning_rate": learning_rate,
                    "final_epsilon": gd_result.history[-1]["epsilon"],
                }
            )

            objective_newton = builder()
            newton_result = newton_method(
                objective_newton,
                x0,
                max_iter=35 if objective_name == "rosenbrock_3d" else 20,
                damping=1.0,
            )
            rows.append(
                {
                    "objective": objective_name,
                    "epsilon": epsilon,
                    "method": newton_result.method,
                    "iterations": newton_result.iterations,
                    "time_seconds": newton_result.elapsed_seconds,
                    "value": newton_result.resolved_value,
                    "distance_to_optimum": float(
                        np.linalg.norm(np.array(newton_result.resolved_point) - np.array(objective_newton.optimum_point))
                    ),
                    "value_calls": newton_result.value_calls,
                    "gradient_calls": newton_result.gradient_calls,
                    "hessian_calls": newton_result.hessian_calls,
                    "learning_rate": "",
                    "final_epsilon": newton_result.history[-1]["epsilon"],
                }
            )

            if epsilon == 1e-4:
                _save_trajectory_plot(
                    output_path,
                    objective_name,
                    {
                        "nelder_mead": nm_result.history,
                        f"gradient_descent(lr={learning_rate})": gd_result.history,
                        "newton_method": newton_result.history,
                    },
                )
                _save_epsilon_plot(
                    output_path,
                    objective_name,
                    {
                        "nelder_mead": nm_result.history,
                        "gradient_descent": gd_result.history,
                        "newton_method": newton_result.history,
                    },
                )

    fieldnames = list(rows[0].keys())
    with (output_path / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with (output_path / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)

    return rows


if __name__ == "__main__":
    run_all(Path(__file__).resolve().parents[1] / "img")
