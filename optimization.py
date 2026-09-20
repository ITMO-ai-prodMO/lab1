from __future__ import annotations
import time
import numpy as np

from constructive_number import ConstructiveNumber
from black_boxes import Objective

# Если интервальная неопределённость становится больше масштаба задачи на много
# порядков, интервал уже практически не несёт полезной информации. После этого
# в истории ставим inf и не строим гигантские Fraction.
EPS_LIMIT = 1e6


def _eps_vector(eps, n):
    if np.isscalar(eps):
        return np.full(n, float(eps), dtype=float)
    arr = np.asarray(eps, dtype=float)
    if arr.shape != (n,):
        raise ValueError("epsilon must be scalar or vector of length n")
    return arr.copy()


def _cn_point(x, eps_vec):
    return [
        ConstructiveNumber.from_x_eps(float(v), float(e))
        for v, e in zip(x, eps_vec)
    ]


def _finite_eps(eps_vec):
    return np.all(np.isfinite(eps_vec)) and float(np.max(eps_vec)) <= EPS_LIMIT


def _state_eps(eps_vec):
    if not _finite_eps(eps_vec):
        return np.inf
    return float(np.max(eps_vec))


def _function_epsilon(f, x, eps_vec):
    if not _finite_eps(eps_vec):
        return np.inf, None
    value = f(_cn_point(x, eps_vec))
    return value.epsilon, value


def gd(f: Objective, x0, lr=1e-3, tol=1e-8, max_iter=20000, eps=1e-8):
    x = np.asarray(x0, dtype=float).copy()
    eps_vec = _eps_vector(eps, len(x))

    trajectory = [x.copy()]
    eps_hist, f_eps_hist, f_hist = [], [], []

    algorithm_calls = 0
    diagnostic_calls = 0
    grad_algorithm_calls = 0
    grad_diagnostic_calls = 0
    t0 = time.perf_counter()

    for k in range(max_iter):
        # Обычное значение функции нужно для истории сходимости.
        fx = f.value(x)
        algorithm_calls += 1
        f_hist.append(fx)

        # ε является состоянием метода и переносится на следующую итерацию.
        eps_hist.append(_state_eps(eps_vec))
        f_eps, _ = _function_epsilon(f, x, eps_vec)
        if np.isfinite(f_eps):
            diagnostic_calls += 1
        f_eps_hist.append(f_eps)

        # Центральная траектория оптимизации считается по серединам.
        gf = np.array([float(v) for v in f.gradient(x)], dtype=float)
        grad_algorithm_calls += 1
        x_new = x - lr * gf

        # Интервальная неопределённость переносится той же формулой шага.
        # После шага сохраняем только радиусы и заново центрируем интервалы на
        # фактической центральной траектории. Это не даёт Fraction бесконечно
        # разрастаться по числителю/знаменателю, но ε при этом не сбрасывается.
        if _finite_eps(eps_vec):
            x_cn = _cn_point(x, eps_vec)
            g_cn = f.gradient(x_cn)
            grad_diagnostic_calls += 1
            moved = [xi - lr * gi for xi, gi in zip(x_cn, g_cn)]
            new_eps = np.array([v.epsilon for v in moved], dtype=float)
            eps_vec = new_eps if _finite_eps(new_eps) else np.full(len(x), np.inf)
        else:
            eps_vec = np.full(len(x), np.inf)

        trajectory.append(x_new.copy())
        if np.linalg.norm(x_new - x) < tol:
            x = x_new
            break
        x = x_new

    final_fx = f.value(x)
    algorithm_calls += 1
    final_eps = _state_eps(eps_vec)
    final_f_eps, _ = _function_epsilon(f, x, eps_vec)
    if np.isfinite(final_f_eps):
        diagnostic_calls += 1

    return {
        "x": x,
        "fx": final_fx,
        "iterations": k + 1,
        "calls": algorithm_calls + diagnostic_calls,
        "algorithm_calls": algorithm_calls,
        "diagnostic_calls": diagnostic_calls,
        "grad_calls": grad_algorithm_calls + grad_diagnostic_calls,
        "grad_algorithm_calls": grad_algorithm_calls,
        "grad_diagnostic_calls": grad_diagnostic_calls,
        "hess_calls": 0,
        "time": time.perf_counter() - t0,
        "trajectory": np.array(trajectory),
        "eps": np.array(eps_hist, dtype=float),
        "f_eps": np.array(f_eps_hist, dtype=float),
        "final_eps": final_eps,
        "final_f_eps": final_f_eps,
        "f_hist": np.array(f_hist, dtype=float),
    }


def nelder_mead(f: Objective, x0, step=0.1, tol=1e-8, max_iter=5000, eps=1e-8):
    x0 = np.asarray(x0, dtype=float)
    n = len(x0)

    simplex = [x0.copy()]
    for i in range(n):
        y = x0.copy()
        y[i] += step
        simplex.append(y)
    simplex = np.array(simplex)

    # Каждая вершина симплекса имеет собственный вектор ε.
    simplex_eps = np.full_like(simplex, float(eps), dtype=float)

    trajectory = [x0.copy()]
    eps_hist, f_eps_hist, f_hist = [], [], []
    algorithm_calls = 0
    diagnostic_calls = 0
    t0 = time.perf_counter()

    for it in range(max_iter):
        vals = np.array([f.value(s) for s in simplex])
        algorithm_calls += n + 1

        order = np.argsort(vals)
        simplex, vals = simplex[order], vals[order]
        simplex_eps = simplex_eps[order]

        best = simplex[0]
        best_eps = simplex_eps[0]
        trajectory.append(best.copy())
        f_hist.append(float(vals[0]))
        eps_hist.append(_state_eps(best_eps))

        f_eps, _ = _function_epsilon(f, best, best_eps)
        if np.isfinite(f_eps):
            diagnostic_calls += 1
        f_eps_hist.append(f_eps)

        if np.max(np.linalg.norm(simplex[1:] - best, axis=1)) < tol:
            break

        centroid = np.mean(simplex[:-1], axis=0)
        centroid_eps = np.mean(simplex_eps[:-1], axis=0)
        worst = simplex[-1]
        worst_eps = simplex_eps[-1]

        # xr = 2*centroid - worst
        xr = centroid + (centroid - worst)
        xr_eps = 2 * centroid_eps + worst_eps
        fr = f.value(xr)
        algorithm_calls += 1

        if vals[0] <= fr < vals[-2]:
            simplex[-1] = xr
            simplex_eps[-1] = xr_eps
        elif fr < vals[0]:
            # xe = centroid + 2*(xr-centroid)
            xe = centroid + 2 * (xr - centroid)
            xe_eps = 2 * xr_eps + centroid_eps
            fe = f.value(xe)
            algorithm_calls += 1
            if fe < fr:
                simplex[-1], simplex_eps[-1] = xe, xe_eps
            else:
                simplex[-1], simplex_eps[-1] = xr, xr_eps
        else:
            if fr < vals[-1]:
                # xc = 0.5*centroid + 0.5*xr
                xc = centroid + 0.5 * (xr - centroid)
                xc_eps = 0.5 * centroid_eps + 0.5 * xr_eps
            else:
                # xc = 0.5*centroid + 0.5*worst
                xc = centroid + 0.5 * (worst - centroid)
                xc_eps = 0.5 * centroid_eps + 0.5 * worst_eps

            fc = f.value(xc)
            algorithm_calls += 1
            if fc < vals[-1]:
                simplex[-1], simplex_eps[-1] = xc, xc_eps
            else:
                for i in range(1, n + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    simplex_eps[i] = 0.5 * simplex_eps[0] + 0.5 * simplex_eps[i]

        simplex_eps = np.where(simplex_eps <= EPS_LIMIT, simplex_eps, np.inf)

    # После последней операции порядок симплекса мог измениться — выбираем лучшую
    # вершину ещё раз, чтобы возвращаемый x точно соответствовал fx.
    final_vals = np.array([f.value(s) for s in simplex])
    algorithm_calls += n + 1
    best_idx = int(np.argmin(final_vals))
    final_x = simplex[best_idx].copy()
    final_fx = float(final_vals[best_idx])
    final_eps_vec = simplex_eps[best_idx]
    final_eps = _state_eps(final_eps_vec)
    final_f_eps, _ = _function_epsilon(f, final_x, final_eps_vec)
    if np.isfinite(final_f_eps):
        diagnostic_calls += 1

    return {
        "x": final_x,
        "fx": final_fx,
        "iterations": it + 1,
        "calls": algorithm_calls + diagnostic_calls,
        "algorithm_calls": algorithm_calls,
        "diagnostic_calls": diagnostic_calls,
        "grad_calls": 0,
        "grad_algorithm_calls": 0,
        "grad_diagnostic_calls": 0,
        "hess_calls": 0,
        "time": time.perf_counter() - t0,
        "trajectory": np.array(trajectory),
        "eps": np.array(eps_hist, dtype=float),
        "f_eps": np.array(f_eps_hist, dtype=float),
        "final_eps": final_eps,
        "final_f_eps": final_f_eps,
        "f_hist": np.array(f_hist, dtype=float),
    }


def _interval_matrix_vector(matrix, vector_cn):
    result = []
    for i in range(matrix.shape[0]):
        value = 0
        for j in range(matrix.shape[1]):
            value = value + float(matrix[i, j]) * vector_cn[j]
        result.append(value)
    return result


def newton(f: Objective, x0, tol=1e-8, max_iter=100, damping=1.0, eps=1e-8):
    x = np.asarray(x0, dtype=float).copy()
    eps_vec = _eps_vector(eps, len(x))

    trajectory = [x.copy()]
    eps_hist, f_eps_hist, f_hist = [], [], []

    algorithm_calls = 0
    diagnostic_calls = 0
    grad_algorithm_calls = 0
    grad_diagnostic_calls = 0
    hess_calls = 0
    t0 = time.perf_counter()

    for k in range(max_iter):
        fx = f.value(x)
        algorithm_calls += 1
        f_hist.append(fx)

        eps_hist.append(_state_eps(eps_vec))
        f_eps, _ = _function_epsilon(f, x, eps_vec)
        if np.isfinite(f_eps):
            diagnostic_calls += 1
        f_eps_hist.append(f_eps)

        gradient = np.array([float(v) for v in f.gradient(x)], dtype=float)
        grad_algorithm_calls += 1
        hessian = f.hessian(x)
        hess_calls += 1

        try:
            direction = np.linalg.solve(hessian, gradient)
            h_inv = np.linalg.inv(hessian)
        except np.linalg.LinAlgError:
            h_inv = np.linalg.pinv(hessian)
            direction = h_inv @ gradient

        step = damping
        while step > 1e-10:
            candidate = x - step * direction
            candidate_fx = f.value(candidate)
            algorithm_calls += 1
            if candidate_fx < fx:
                break
            step *= 0.5

        x_new = x - step * direction

        # Перенос ε: используем интервальный градиент и ту же обратную матрицу
        # Гессе, вычисленную в центральной точке. Для квадратичных функций это
        # точно по H; для Rosenbrock это локальная интервальная аппроксимация.
        if _finite_eps(eps_vec):
            x_cn = _cn_point(x, eps_vec)
            g_cn = f.gradient(x_cn)
            grad_diagnostic_calls += 1
            direction_cn = _interval_matrix_vector(h_inv, g_cn)
            moved = [xi - step * di for xi, di in zip(x_cn, direction_cn)]
            new_eps = np.array([v.epsilon for v in moved], dtype=float)
            eps_vec = new_eps if _finite_eps(new_eps) else np.full(len(x), np.inf)
        else:
            eps_vec = np.full(len(x), np.inf)

        trajectory.append(x_new.copy())
        if np.linalg.norm(x_new - x) < tol:
            x = x_new
            break
        x = x_new

    final_fx = f.value(x)
    algorithm_calls += 1
    final_eps = _state_eps(eps_vec)
    final_f_eps, _ = _function_epsilon(f, x, eps_vec)
    if np.isfinite(final_f_eps):
        diagnostic_calls += 1

    return {
        "x": x,
        "fx": final_fx,
        "iterations": k + 1,
        "calls": algorithm_calls + diagnostic_calls,
        "algorithm_calls": algorithm_calls,
        "diagnostic_calls": diagnostic_calls,
        "grad_calls": grad_algorithm_calls + grad_diagnostic_calls,
        "grad_algorithm_calls": grad_algorithm_calls,
        "grad_diagnostic_calls": grad_diagnostic_calls,
        "hess_calls": hess_calls,
        "time": time.perf_counter() - t0,
        "trajectory": np.array(trajectory),
        "eps": np.array(eps_hist, dtype=float),
        "f_eps": np.array(f_eps_hist, dtype=float),
        "final_eps": final_eps,
        "final_f_eps": final_f_eps,
        "f_hist": np.array(f_hist, dtype=float),
    }
