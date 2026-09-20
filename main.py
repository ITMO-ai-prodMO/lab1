"""Главный файл: запуск расчётов, сохранение результатов и построение графиков."""

from experiments import create_output_dirs, run_all, study_learning_rates, study_epsilon
from visualization import create_all_plots


def main():
    create_output_dirs()

    print("1. Основные расчёты...")
    main_results = run_all(eps=1e-8)
    print(main_results.to_string(index=False))

    print("\n2. Подбор learning rate...")
    study_learning_rates()

    print("\n3. Исследование epsilon...")
    study_epsilon()

    print("\n4. Построение и сохранение графиков...")
    plot_files = create_all_plots(eps=1e-8)

    print("\nГотово.")
    print("Результаты: results/")
    print("Графики:    plots/")
    for path in plot_files:
        print(f"  {path}")


if __name__ == "__main__":
    main()
