from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from black_boxes import OBJECTIVES, STARTS, LEARNING_RATES
from optimization import gd, nelder_mead, newton

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "plots"


def create_output_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def run_methods(f, eps=1e-8):
    x0 = STARTS[f.name]
    return {
        "Gradient descent": gd(f, x0, lr=LEARNING_RATES[f.name], eps=eps),
        "Nelder-Mead": nelder_mead(f, x0, step=0.2, eps=eps, max_iter=10000),
        "Newton": newton(f, x0, eps=eps),
    }


def run_all(eps=1e-8):
    create_output_dirs()
    rows = []
    for f in OBJECTIVES:
        results = run_methods(f, eps)
        for method, r in results.items():
            error = np.linalg.norm(r["x"] - f.optimum)
            rows.append({
                "Функция": f.name,
                "Метод": method,
                "Итерации": r["iterations"],
                "Вызовы f": r["calls"],
                "Вызовы f (алгоритм)": r["algorithm_calls"],
                "Вызовы f (ε-диагностика)": r["diagnostic_calls"],
                "Вызовы ∇f": r["grad_calls"],
                "Вызовы ∇f (алгоритм)": r["grad_algorithm_calls"],
                "Вызовы H": r["hess_calls"],
                "Время, с": r["time"],
                "f(x)": r["fx"],
                "||x-x*||": error,
                "ε координат": r["final_eps"],
                "ε f(x)": r["final_f_eps"],
            })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "main_results.csv", index=False, encoding="utf-8-sig")
    return df


def study_learning_rates():
    grids = {
        OBJECTIVES[0].name: [0.1, 0.2, 0.3, 0.5],
        OBJECTIVES[1].name: [0.006, 0.008, 0.009, 0.0095, 0.0098],
        OBJECTIVES[2].name: [0.0012, 0.0013, 0.00135, 0.0014, 0.00142],
    }
    rows = []
    for f in OBJECTIVES:
        for lr in grids[f.name]:
            r = gd(f, STARTS[f.name], lr=lr, eps=1e-8)
            rows.append({
                "Функция": f.name,
                "learning rate": lr,
                "Итерации": r["iterations"],
                "f(x)": r["fx"],
                "Ошибка": np.linalg.norm(r["x"] - f.optimum),
                "Вызовы f": r["calls"],
            })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "learning_rates.csv", index=False, encoding="utf-8-sig")
    return df


def study_epsilon(eps_values=(1e-4, 1e-8, 1e-12)):
    rows = []
    for eps in eps_values:
        for f in OBJECTIVES:
            for method, r in run_methods(f, eps).items():
                finite_state = r["eps"][np.isfinite(r["eps"])]
                finite_f = r["f_eps"][np.isfinite(r["f_eps"])]
                rows.append({
                    "Начальная ε": eps,
                    "Функция": f.name,
                    "Метод": method,
                    "max ε координат": float(np.max(finite_state)) if finite_state.size else np.inf,
                    "Финальная ε координат": float(r["final_eps"]),
                    "max ε f(x)": float(np.max(finite_f)) if finite_f.size else np.inf,
                    "Финальная ε f(x)": float(r["final_f_eps"]),
                    "Потеря ограниченности ε": bool(np.any(~np.isfinite(r["eps"]))),
                    "Итерации": r["iterations"],
                })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "epsilon_results.csv", index=False, encoding="utf-8-sig")
    return df
