"""
Вспомогательные функции для исследования и визуализации.

Содержит:
  - run_with_cn: запуск функции с ConstrctiveNumber для отслеживания ε
  - plot_convergence: графики сходимости
  - plot_level_curves: линии уровня + траектория спуска
  - plot_eps_dynamics: динамика ε
  - compute_condition_number: вычислить κ гессиана
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from typing import List, Dict, Callable
import sys
import os

from .constructive_number import ConstructiveNumber
from .black_box import BlackBox


# ============================================================
#  Запуск функции с конструктивными числами
# ============================================================

def run_with_constructive(
    f: BlackBox,
    x_float: np.ndarray,
    eps: float,
) -> ConstructiveNumber:
    """
    Вычислить f(x) где x -- вектор конструктивных чисел.

    Каждый xi представлен как [xi - eps, xi + eps].
    Возвращает конструктивное число -- результат вычисления.

    Позволяет отследить как исходная погрешность ε накапливается
    при вычислении функции.
    """
    x_cn = [ConstructiveNumber.from_real(float(xi), eps) for xi in x_float]
    result = f._func(x_cn)  # вызываем напрямую, без счётчика
    return result


def track_eps_along_path(
    f: BlackBox,
    history: List[Dict],
    eps0: float,
) -> List[float]:
    """
    Отследить изменение ε вдоль траектории оптимизации.

    Для каждой точки истории вычисляет f с конструктивными числами
    и возвращает ε выходного значения.
    """
    eps_list = []
    for state in history:
        try:
            result = run_with_constructive(f, state['x'], eps0)
            eps_list.append(result.eps)
        except Exception:
            eps_list.append(float('nan'))
    return eps_list


# ============================================================
#  Вычисление числа обусловленности
# ============================================================

def compute_condition_number(f: BlackBox, x: np.ndarray) -> float:
    """Вычислить число обусловленности κ(H) = λ_max / λ_min гессиана в точке x."""
    H = f.hess(x)
    eigenvalues = np.linalg.eigvalsh(H)
    eigenvalues = np.abs(eigenvalues[eigenvalues > 1e-12])
    if len(eigenvalues) == 0:
        return float('inf')
    return float(eigenvalues.max() / eigenvalues.min())


# ============================================================
#  Визуализация сходимости
# ============================================================

def plot_convergence(histories: Dict[str, List[Dict]], title: str = "", ax=None):
    """
    Нарисовать сходимость (f vs итерация) для нескольких методов.

    histories: {имя_метода: список_состояний}
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    for name, hist in histories.items():
        fvals = [s['f'] for s in hist]
        ax.semilogy(fvals, label=name)

    ax.set_xlabel("Итерация")
    ax.set_ylabel("f(x) (log scale)")
    ax.set_title(title or "Сходимость методов")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax


def plot_func_calls(results: Dict[str, Dict], title: str = "", ax=None):
    """
    Столбчатая диаграмма числа вызовов функции/градиента для разных методов.
    results: {имя: {'f_calls': int, 'g_calls': int}}
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))

    names = list(results.keys())
    f_calls = [results[n].get('f_calls', 0) for n in names]
    g_calls = [results[n].get('g_calls', 0) for n in names]

    x_pos = np.arange(len(names))
    width = 0.35

    ax.bar(x_pos - width / 2, f_calls, width, label='Вызовы f')
    ax.bar(x_pos + width / 2, g_calls, width, label='Вызовы ∇f')

    ax.set_xticks(x_pos)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylabel("Число вызовов")
    ax.set_title(title or "Вызовы функции/градиента")
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    return ax


# ============================================================
#  Линии уровня + траектория спуска
# ============================================================

def plot_level_curves(
    f: BlackBox,
    history: List[Dict],
    axis_i: int = 0,
    axis_j: int = 1,
    fixed_vals: np.ndarray = None,
    n_grid: int = 100,
    title: str = "",
    ax=None,
):
    """
    Нарисовать линии уровня функции (сечение по осям axis_i и axis_j)
    и наложить траекторию спуска.

    Параметры:
        f          -- функция
        history    -- история шагов метода
        axis_i, j  -- индексы осей для отображения (остальные фиксируются)
        fixed_vals -- значения фиксированных координат (n,) или None
        n_grid     -- размер сетки
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))

    # определяем диапазон по траектории
    xs = np.array([s['x'][axis_i] for s in history])
    ys = np.array([s['x'][axis_j] for s in history])

    pad = max((xs.max() - xs.min()) * 0.3, 0.5)
    xi_range = np.linspace(xs.min() - pad, xs.max() + pad, n_grid)
    xj_range = np.linspace(ys.min() - pad, ys.max() + pad, n_grid)

    XI, XJ = np.meshgrid(xi_range, xj_range)
    Z = np.zeros_like(XI)

    # базовая точка для фиксированных координат
    if fixed_vals is None:
        fixed_vals = np.zeros(f.n_args)

    for ii in range(n_grid):
        for jj in range(n_grid):
            pt = fixed_vals.copy().astype(float)
            pt[axis_i] = XI[ii, jj]
            pt[axis_j] = XJ[ii, jj]
            try:
                Z[ii, jj] = float(f._func(pt))
            except Exception:
                Z[ii, jj] = float('nan')

    # рисуем линии уровня
    levels = np.percentile(Z[np.isfinite(Z)], np.linspace(5, 95, 20))
    try:
        cp = ax.contourf(XI, XJ, Z, levels=levels, cmap='viridis', alpha=0.6)
        plt.colorbar(cp, ax=ax)
        ax.contour(XI, XJ, Z, levels=levels, colors='white', linewidths=0.5, alpha=0.4)
    except Exception:
        pass

    # рисуем траекторию
    ax.plot(xs, ys, 'r.-', linewidth=1.5, markersize=4, label='траектория', zorder=5)
    ax.plot(xs[0], ys[0], 'go', markersize=8, label='старт', zorder=6)
    ax.plot(xs[-1], ys[-1], 'r*', markersize=12, label='финиш', zorder=6)

    ax.set_xlabel(f"x[{axis_i}]")
    ax.set_ylabel(f"x[{axis_j}]")
    ax.set_title(title or f"Линии уровня + траектория ({f.name})")
    ax.legend(fontsize=8)
    return ax


# ============================================================
#  Динамика ε
# ============================================================

def plot_eps_dynamics(
    eps_data: Dict[str, List[float]],
    eps0: float,
    title: str = "",
    ax=None,
):
    """
    Нарисовать как ε меняется вдоль траектории для разных методов.

    eps_data: {имя_метода: [eps_0, eps_1, ...]}
    eps0     -- начальная погрешность (для справки)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    for name, eps_list in eps_data.items():
        ax.semilogy(eps_list, label=name)

    ax.axhline(eps0, color='gray', linestyle='--', alpha=0.7, label=f'ε₀ = {eps0:.0e}')
    ax.set_xlabel("Итерация")
    ax.set_ylabel("ε (log scale)")
    ax.set_title(title or "Динамика погрешности ε")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax


# ============================================================
#  Сводная таблица результатов
# ============================================================

def summary_table(results: Dict[str, Dict]) -> None:
    """
    Вывести красивую сводную таблицу в stdout.
    results: {метод: {'x_opt', 'f_opt', 'iters', 'f_calls', 'g_calls', 'h_calls'}}
    """
    col_w = 16
    header = (
        f"{'Метод':<20} {'f*':>{col_w}} {'|∇f|':>{col_w}} "
        f"{'Итерации':>{col_w}} {'f calls':>{col_w}} {'∇f calls':>{col_w}}"
    )
    print(header)
    print('-' * len(header))

    for name, res in results.items():
        f_opt = res.get('f_opt', float('nan'))
        grad_n = res.get('grad_norm', float('nan'))
        iters = res.get('iters', '?')
        fc = res.get('f_calls', '?')
        gc = res.get('g_calls', '?')
        print(
            f"{name:<20} {f_opt:{col_w}.6e} {grad_n:{col_w}.3e} "
            f"{str(iters):>{col_w}} {str(fc):>{col_w}} {str(gc):>{col_w}}"
        )
