import numpy as np
from constructive import ConstructiveNumber


def _to_cn(x, eps=1e-10):
    if isinstance(x, ConstructiveNumber):
        return x
    return ConstructiveNumber.from_real(float(x), eps)


# f(x) = sum(d_i * x_i^2), cond ~ 1
def quadratic_good(x):
    d = [1.0, 1.2, 0.9, 1.1, 1.05, 0.95]
    result = None
    for i, xi in enumerate(x):
        xi_cn = _to_cn(xi)
        term = xi_cn * xi_cn * d[i]
        result = term if result is None else result + term
    return result


# f(x) = sum(d_i * x_i^2), cond ~ 100
def quadratic_bad(x):
    d = [1.0, 3.0, 10.0, 100.0]
    result = None
    for i, xi in enumerate(x):
        xi_cn = _to_cn(xi)
        term = xi_cn * xi_cn * d[i]
        result = term if result is None else result + term
    return result


def rosenbrock(x):
    result = None
    for i in range(len(x) - 1):
        xi = _to_cn(x[i])
        xi1 = _to_cn(x[i + 1])
        t1 = (xi1 - xi * xi) * 100
        t2 = _to_cn(1.0) - xi
        term = t1 * t1 + t2 * t2
        result = term if result is None else result + term
    return result


def quadratic_good_grad(x):
    d = np.array([1.0, 1.2, 0.9, 1.1, 1.05, 0.95])
    return 2 * d * np.array(x, dtype=float)


def quadratic_bad_grad(x):
    d = np.array([1.0, 3.0, 10.0, 100.0])
    return 2 * d * np.array(x, dtype=float)


def rosenbrock_grad(x):
    x = np.array(x, dtype=float)
    grad = np.zeros_like(x)
    grad[0] = -400 * x[0] * (x[1] - x[0]**2) - 2 * (1 - x[0])
    grad[1] = (200 * (x[1] - x[0]**2)
               - 400 * x[1] * (x[2] - x[1]**2)
               - 2 * (1 - x[1]))
    grad[2] = 200 * (x[2] - x[1]**2)
    return grad
