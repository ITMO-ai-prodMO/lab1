import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from BlackBoxes import (
    QuadraticGood,
    QuadraticBad,
    Rosenbrock
)

from Optimization import (
    GradientDescent,
    RandomSearch
)

def run_experiment(
        function_class,
        start,
        gd_lr=0.05):

    # Gradient Descent
    start_time = time.time()

    gd = GradientDescent.optimize(
        function_class.func,
        start,
        lr=gd_lr,
        iterations=2000,
        eps= 1e-4
    )

    gd_time = time.time() - start_time

    # Random Search
    start_time = time.time()

    rs = RandomSearch.optimize(
        function_class.func,
        start,
        iterations=2000,
        eps=1e-4
    )

    rs_time = time.time() - start_time

    return {
        "Function": function_class.name(),

        "GD Value": gd["value"],
        "GD Calls": gd["calls"],
        "GD Time": gd_time,

        "RS Value": rs["value"],
        "RS Calls": rs["calls"],
        "RS Time": rs_time,

        "GD History": gd["values"],
        "RS History": rs["values"]
    }
results = []
results.append(
    run_experiment(
        QuadraticGood,
        [5, 5, 5, 5, 5, 5],
        gd_lr=0.05
    )
)

results.append(
    run_experiment(
        QuadraticBad,
        [5, 5, 5, 5],
        gd_lr=0.00001
    )
)

results.append(
    run_experiment(
        Rosenbrock,
        [-2, 2, -2],
        gd_lr=0.00001
    )
)


table = pd.DataFrame([
    {
        "Function": r["Function"],

        "GD Value": r["GD Value"],
        "GD Calls": r["GD Calls"],
        "GD Time": r["GD Time"],

        "RS Value": r["RS Value"],
        "RS Calls": r["RS Calls"],
        "RS Time": r["RS Time"]
    }
    for r in results
])

print(table)
for r in results:

    plt.figure(figsize=(8, 4))

    plt.plot(
        r["GD History"],
        label="Gradient Descent"
    )

    plt.plot(
        r["RS History"],
        label="Random Search"
    )

    plt.yscale("log")

    plt.title(
        r["Function"]
    )

    plt.xlabel("Iteration")
    plt.ylabel("Function value")

    plt.legend()

    plt.grid()

    plt.savefig(
        f"{r['Function']}.png"
    )

    plt.show()

    

