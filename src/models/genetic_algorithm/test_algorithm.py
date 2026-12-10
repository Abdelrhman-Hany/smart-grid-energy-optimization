if __name__ == "__main__":

    from src.data_uploader import load_data
    from src.modeling.fitness import build_evaluation_context

    from .run_algorithm import run_ga

    data = load_data()

    for scenario in ["sunny", "cloudy", "rainy"]:

        print(
            f"\n========== {scenario.upper()} SCENARIO =========="
        )

        context = build_evaluation_context(
            data,
            solar_scenario=scenario,
        )

        result = run_ga(
            context,
            seed=42,
            verbose=False,
        )

        evaluation = result["best_eval"]

        if evaluation["violations"]:

            print("No feasible solution was found.")
            print(evaluation["violations"])
            continue

        cost_saving = (
            1 - evaluation["total_cost"]
            / context["baseline_cost"]
        ) * 100

        peak_reduction = (
            1 - evaluation["peak_grid_load"]
            / context["baseline_peak"]
        ) * 100

        print(
            f"Baseline cost:  "
            f"{context['baseline_cost']:.2f}"
        )

        print(
            f"GA cost:        "
            f"{evaluation['total_cost']:.2f}"
        )

        print(
            f"Cost saving:    "
            f"{cost_saving:.2f}%"
        )

        print(
            f"\nBaseline peak:  "
            f"{context['baseline_peak']:.2f}"
        )

        print(
            f"GA peak:        "
            f"{evaluation['peak_grid_load']:.2f}"
        )

        print(
            f"Peak reduction: "
            f"{peak_reduction:.2f}%"
        )

        print(
            f"\nBest fitness:   "
            f"{result['best_fitness']:.4f}"
        )

        print(
            f"Simulations:    "
            f"{result['evaluations_simulated']} / "
            f"{result['evaluations_requested']}"
        )

        print("\nBest Schedule:")

        print(
            result["best_schedule"].to_string(index=False)
        )

        print("\nNumber of runs per appliance:")

        print(
            result["best_schedule"]
            .groupby("appliance_name")
            .size()
            .to_string()
        )
