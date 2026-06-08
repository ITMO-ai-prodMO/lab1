"""
Реализация "чёрных ящиков" -- целевых функций с единым интерфейсом.

Каждый ящик:
  - принимает вектор аргументов (list / np.ndarray / list[ConstructiveNumber])
  - возвращает значение функции
  - ведёт счёт вызовов f и ∇f
  - хранит аналитические градиент и гессиан

Совместим с ConstructiveNumber благодаря перегрузке операторов.
"""

import numpy as np
from typing import Callable, List, Optional, Union


class BlackBox:
    """
    Базовый класс чёрного ящика.

    Параметры:
        func    -- скалярная функция f(x), x -- список/массив
        grad    -- функция градиента ∇f(x) (возвращает список)
        hess    -- функция гессиана H(x)  (возвращает матрицу n×n)
        name    -- имя для отображения
        n_args  -- размерность входа
    """

    def __init__(
        self,
        func: Callable,
        grad: Callable,
        hess: Callable,
        name: str,
        n_args: int,
    ):
        self._func = func
        self._grad = grad
        self._hess = hess
        self.name = name
        self.n_args = n_args

        # счётчики вызовов
        self.n_func_calls = 0
        self.n_grad_calls = 0
        self.n_hess_calls = 0

    def __call__(self, x):
        """Вычислить f(x), инкрементировать счётчик."""
        self.n_func_calls += 1
        return self._func(x)

    def grad(self, x):
        """Вычислить ∇f(x), инкрементировать счётчик."""
        self.n_grad_calls += 1
        return self._grad(x)

    def hess(self, x):
        """Вычислить H(x), инкрементировать счётчик."""
        self.n_hess_calls += 1
        return self._hess(x)

    def reset_counters(self):
        """Обнулить счётчики вызовов."""
        self.n_func_calls = 0
        self.n_grad_calls = 0
        self.n_hess_calls = 0

    def __repr__(self):
        return (
            f"BlackBox('{self.name}', dim={self.n_args}, "
            f"calls: f={self.n_func_calls}, ∇f={self.n_grad_calls}, "
            f"H={self.n_hess_calls})"
        )


# ============================================================
# Функция 1: Квадратичная 6-арная, число обусловленности ≈ 1
# ============================================================
# f(x) = x1² + x2² + x3² + x4² + x5² + x6²
# Гессиан = 2·I  =>  λ_min = λ_max = 2  =>  κ = 1


def _quad_good_f(x):
    result = x[0] * x[0]
    for i in range(1, 6):
        result = result + x[i] * x[i]
    return result


def _quad_good_grad(x):
    return [2 * x[i] for i in range(6)]


def _quad_good_hess(x):
    return 2.0 * np.eye(6)


def make_quadratic_good() -> BlackBox:
    """6-арная квадратичная функция, κ(H) ≈ 1."""
    return BlackBox(
        func=_quad_good_f,
        grad=_quad_good_grad,
        hess=_quad_good_hess,
        name="Quadratic-6 (κ≈1)",
        n_args=6,
    )


# ============================================================
# Функция 2: Квадратичная 4-арная, число обусловленности ≈ 100
# ============================================================
# f(x) = x1² + 100·x2² + 10·x3² + x4²
# Гессиан = diag(2, 200, 20, 2)
# κ = λ_max / λ_min = 200 / 2 = 100

_BAD_COEF = [1.0, 100.0, 10.0, 1.0]   # коэффициенты при xi²


def _quad_bad_f(x):
    result = _BAD_COEF[0] * x[0] * x[0]
    for i in range(1, 4):
        result = result + _BAD_COEF[i] * x[i] * x[i]
    return result


def _quad_bad_grad(x):
    return [2.0 * _BAD_COEF[i] * x[i] for i in range(4)]


def _quad_bad_hess(x):
    return np.diag([2.0 * c for c in _BAD_COEF])


def make_quadratic_bad() -> BlackBox:
    """4-арная квадратичная функция, κ(H) ≈ 100."""
    return BlackBox(
        func=_quad_bad_f,
        grad=_quad_bad_grad,
        hess=_quad_bad_hess,
        name="Quadratic-4 (κ≈100)",
        n_args=4,
    )


# ============================================================
# Функция 3: Функция Розенброка, 3-арная
# ============================================================
# f(x,y,z) = (1-x)² + 100(y-x²)² + (1-y)² + 100(z-y²)²
# Минимум в точке (1,1,1), f*(1,1,1) = 0

def _rosenbrock_f(x):
    # через операции, совместимые с ConstructiveNumber
    t1 = (1 - x[0]) * (1 - x[0])
    t2_inner = x[1] - x[0] * x[0]
    t2 = 100 * t2_inner * t2_inner
    t3 = (1 - x[1]) * (1 - x[1])
    t4_inner = x[2] - x[1] * x[1]
    t4 = 100 * t4_inner * t4_inner
    return t1 + t2 + t3 + t4


def _rosenbrock_grad(x):
    # аналитический градиент для float-аргументов
    x0, x1, x2 = float(x[0]), float(x[1]), float(x[2])
    df_dx0 = -2 * (1 - x0) - 400 * x0 * (x1 - x0**2)
    df_dx1 = 200 * (x1 - x0**2) - 2 * (1 - x1) - 400 * x1 * (x2 - x1**2)
    df_dx2 = 200 * (x2 - x1**2)
    return [df_dx0, df_dx1, df_dx2]


def _rosenbrock_hess(x):
    x0, x1, x2 = float(x[0]), float(x[1]), float(x[2])
    H = np.zeros((3, 3))
    H[0, 0] = 2 - 400 * x1 + 1200 * x0**2
    H[0, 1] = H[1, 0] = -400 * x0
    H[1, 1] = 200 - 400 * x2 + 1200 * x1**2 + 2
    H[1, 2] = H[2, 1] = -400 * x1
    H[2, 2] = 200
    return H


def make_rosenbrock() -> BlackBox:
    """3-арная функция Розенброка."""
    return BlackBox(
        func=_rosenbrock_f,
        grad=_rosenbrock_grad,
        hess=_rosenbrock_hess,
        name="Rosenbrock-3",
        n_args=3,
    )
