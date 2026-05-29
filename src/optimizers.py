import numpy as np
from constructive import ConstructiveNumber


def _mid(x):
    if isinstance(x, ConstructiveNumber):
        return x.get(0.5)
    return float(x)


def gradient_descent(f, grad_f, x0, lr=0.01, max_iter=5000, tol=1e-6):
    x = np.array(x0, dtype=float)
    history = [x.copy()]
    f_calls = 0
    grad_calls = 0

    for _ in range(max_iter):
        g = grad_f(x)
        grad_calls += 1
        if np.linalg.norm(g) < tol:
            break
        x = x - lr * g
        history.append(x.copy())

    val = f(x)
    f_calls += 1

    return {
        "x": x,
        "f": _mid(val),
        "history": history,
        "f_calls": f_calls,
        "grad_calls": grad_calls,
        "iters": len(history) - 1,
    }


def nelder_mead(f, x0, max_iter=5000, tol=1e-6,
                alpha=1.0, gamma=2.0, rho=0.5, sigma=0.5):
    n = len(x0)
    f_calls = 0

    simplex = [np.array(x0, dtype=float)]
    for i in range(n):
        p = np.array(x0, dtype=float)
        p[i] += 0.05 if p[i] != 0 else 0.00025
        simplex.append(p)

    def fval(x):
        nonlocal f_calls
        f_calls += 1
        return _mid(f(x))

    scores = [fval(p) for p in simplex]
    history = [simplex[np.argmin(scores)].copy()]

    for _ in range(max_iter):
        order = np.argsort(scores)
        simplex = [simplex[i] for i in order]
        scores = [scores[i] for i in order]

        if np.std(scores) < tol:
            break

        centroid = np.mean(simplex[:-1], axis=0)

        xr = centroid + alpha * (centroid - simplex[-1])
        fr = fval(xr)

        if scores[0] <= fr < scores[-2]:
            simplex[-1] = xr
            scores[-1] = fr
        elif fr < scores[0]:
            xe = centroid + gamma * (xr - centroid)
            fe = fval(xe)
            if fe < fr:
                simplex[-1] = xe
                scores[-1] = fe
            else:
                simplex[-1] = xr
                scores[-1] = fr
        else:
            xc = centroid + rho * (simplex[-1] - centroid)
            fc = fval(xc)
            if fc < scores[-1]:
                simplex[-1] = xc
                scores[-1] = fc
            else:
                simplex = [simplex[0]] + [
                    simplex[0] + sigma * (s - simplex[0])
                    for s in simplex[1:]
                ]
                scores = [scores[0]] + [fval(p) for p in simplex[1:]]

        history.append(simplex[np.argmin(scores)].copy())

    best = simplex[np.argmin(scores)]
    return {
        "x": best,
        "f": min(scores),
        "history": history,
        "f_calls": f_calls,
        "grad_calls": 0,
        "iters": len(history) - 1,
    }
