from Research import run_epsilon_experiment
import matplotlib.pyplot as plt

eps_1 = run_epsilon_experiment(1e-2)
eps_2 = run_epsilon_experiment(1e-4)
eps_3 = run_epsilon_experiment(1e-6)

print("Последний epsilon:")

print("1e-2 =", eps_1[-1])
print("1e-4 =", eps_2[-1])
print("1e-6 =", eps_3[-1])

plt.figure(figsize=(8, 5))

plt.plot(
    eps_1,
    label="eps = 1e-2"
)

plt.plot(
    eps_2,
    label="eps = 1e-4"
)

plt.plot(
    eps_3,
    label="eps = 1e-6"
)

plt.title(
    "Изменение неопределенности в процессе оптимизации"
)

plt.xlabel("Итерация")
plt.ylabel("Радиус интервала функции")

plt.legend()
plt.grid()

plt.savefig("epsilon_research.png")

plt.show()