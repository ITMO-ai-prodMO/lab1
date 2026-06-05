from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiments import DEFAULT_LR, DEFAULT_STARTS, epsilon_dynamics, run_all_methods
from src.objectives import build_objectives, condition_number

ROOT = Path(__file__).resolve().parent
IMG = ROOT / "img"
IMG.mkdir(exist_ok=True)


def first_two_contour(ax, objective_name: str, x0_full: np.ndarray):
    obj = build_objectives()[objective_name]
    opt = obj.optimum
    x_min = min(float(x0_full[0]), float(opt[0])) - 1.0
    x_max = max(float(x0_full[0]), float(opt[0])) + 1.0
    y_min = min(float(x0_full[1]), float(opt[1])) - 1.0
    y_max = max(float(x0_full[1]), float(opt[1])) + 1.0
    grid_x = np.linspace(x_min, x_max, 160)
    grid_y = np.linspace(y_min, y_max, 160)
    xx, yy = np.meshgrid(grid_x, grid_y)
    zz = np.zeros_like(xx)
    base = opt.copy()
    for i in range(xx.shape[0]):
        for j in range(xx.shape[1]):
            point = base.copy()
            point[0] = xx[i, j]
            point[1] = yy[i, j]
            zz[i, j] = float(obj(point))
    ax.contour(xx, yy, zz, levels=18)
    ax.scatter([opt[0]], [opt[1]], marker="*", s=120, label="минимум")


def make_plots(all_results):
    for name, results in all_results.items():
        fig, ax = plt.subplots(figsize=(7, 5))
        first_two_contour(ax, name, DEFAULT_STARTS[name])
        for result in results:
            path = result.path
            ax.plot(path[:, 0], path[:, 1], label=result.method)
            ax.scatter([path[0, 0]], [path[0, 1]], marker="o", s=25)
        ax.set_title(f"Траектории на сечении x1-x2: {name}")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(IMG / f"trajectory_{name}.png", dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 5))
        for result in results:
            indices, widths = epsilon_dynamics(name, result.path, eps=1e-3)
            ax.plot(indices, widths, label=result.method)
        ax.set_yscale("log")
        ax.set_title(f"Динамика ширины интервала f(x), eps=1e-3: {name}")
        ax.set_xlabel("номер итерации")
        ax.set_ylabel("ширина интервала")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(IMG / f"epsilon_{name}.png", dpi=160)
        plt.close(fig)


def main():
    all_results = {}
    rows = []
    objectives = build_objectives()
    for name, objective in objectives.items():
        cond = condition_number(objective)
        results = run_all_methods(name)
        all_results[name] = results
        for result in results:
            row = result.as_dict(objective)
            row["condition_number"] = cond
            row["learning_rate"] = DEFAULT_LR[name] if result.method.startswith("gradient") else None
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results.csv", index=False)

    eps_rows = []
    for name, results in all_results.items():
        for result in results:
            for eps in [1e-1, 1e-3, 1e-5]:
                _, widths = epsilon_dynamics(name, result.path, eps=eps, max_points=50)
                eps_rows.append({
                    "function": name,
                    "method": result.method,
                    "initial_eps": eps,
                    "start_width": float(widths[0]),
                    "final_width": float(widths[-1]),
                    "max_width_on_sample": float(np.max(widths)),
                })
    eps_df = pd.DataFrame(eps_rows)
    eps_df.to_csv(ROOT / "epsilon_results.csv", index=False)

    make_plots(all_results)


if __name__ == "__main__":
    main()
