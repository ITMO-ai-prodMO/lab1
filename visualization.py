from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

from black_boxes import OBJECTIVES, STARTS
from experiments import PLOTS_DIR, create_output_dirs, run_methods


def save_trajectory_plot(f, results):
    x0 = STARTS[f.name]
    xstar = f.optimum.copy()
    if f.name == "Rosenbrock-3":
        lo, hi = np.array([-2.0, -0.5]), np.array([1.5, 2.5])
    else:
        lo = np.minimum(x0[:2], xstar[:2]) - 1
        hi = np.maximum(x0[:2], xstar[:2]) + 1

    xs = np.linspace(lo[0], hi[0], 80)
    ys = np.linspace(lo[1], hi[1], 80)
    X, Y = np.meshgrid(xs, ys)
    Z = np.empty_like(X)

    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            point = xstar.copy()
            point[0], point[1] = x, y
            Z[iy, ix] = f.value(point)

    positive = Z[Z > 0]
    levels = np.geomspace(max(positive.min(), 1e-10), max(positive.max(), 1e-8), 12)

    plt.figure(figsize=(8, 5.5))
    plt.contour(X, Y, Z, levels=levels)
    for method, result in results.items():
        trajectory = result["trajectory"]
        plt.plot(trajectory[:, 0], trajectory[:, 1], marker=".", markersize=1.5, label=method)
    plt.plot([xstar[0]], [xstar[1]], marker="*", markersize=10, label="Минимум")
    plt.xlabel("x₁")
    plt.ylabel("x₂")
    plt.title(f"Траектории: {f.name}")
    plt.legend()
    plt.tight_layout()

    filename = PLOTS_DIR / f"{f.name.replace(' ', '_').replace('≈', '')}_trajectory.png"
    plt.savefig(filename, dpi=150)
    plt.close()
    return filename


def save_epsilon_plot(f, results):
    plt.figure(figsize=(8, 5))
    for method, result in results.items():
        y = np.asarray(result["eps"], dtype=float)
        y = np.where(np.isfinite(y), np.maximum(y, 1e-30), np.nan)
        plt.semilogy(y, label=method)
    plt.xlabel("Итерация")
    plt.ylabel("ε результата")
    plt.title(f"Динамика ε: {f.name}")
    plt.legend()
    plt.tight_layout()

    filename = PLOTS_DIR / f"{f.name.replace(' ', '_').replace('≈', '')}_epsilon.png"
    plt.savefig(filename, dpi=150)
    plt.close()
    return filename


def create_all_plots(eps=1e-8):
    create_output_dirs()
    files = []
    for f in OBJECTIVES:
        results = run_methods(f, eps)
        files.append(save_trajectory_plot(f, results))
        files.append(save_epsilon_plot(f, results))
    return files
