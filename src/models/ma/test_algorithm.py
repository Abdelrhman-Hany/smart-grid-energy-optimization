if __name__ == "__main__":

    from src.data_uploader import load_data
    from src.modeling.fitness import build_evaluation_context
    from .run_algorithm import run_ma

    data = load_data()

    for scenario in ["sunny", "cloudy", "rainy"]:

        context = build_evaluation_context(data, solar_scenario=scenario)
        result = run_ma(context, seed=42, verbose=False)
        ev = result["best_eval"]

        print(
            f"{scenario:7s} | cost {context['baseline_cost']:.2f} -> "
            f"{ev['total_cost']:.2f} | peak {context['baseline_peak']:.2f} -> "
            f"{ev['peak_grid_load']:.2f} | simulations "
            f"{result['evaluations_simulated']}"
        )
