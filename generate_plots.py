import argparse
from pathlib import Path

import pandas as pd

from src.data_uploader import load_data
from src.evaluation.visualization import (
    build_comparison_summary,
    get_best_seed,
    load_convergence_csv,
    load_results_csv,
    load_saved_schedule,
    plot_all_scenarios_load_profiles,
    plot_appliance_schedule_gantt,
    plot_convergence_comparison,
    plot_cost_and_peak_comparison,
    plot_execution_time_comparison,
    plot_load_profile_comparison,
    plot_parameter_sensitivity,
    plot_savings_and_reduction,
    plot_single_algo_convergence,
    plot_strategy_comparison,
    save_convergence_csv,
)
from src.modeling.fitness import build_evaluation_context


SCENARIOS = ("sunny", "cloudy", "rainy")
SEEDS = (1, 2, 3, 4, 5)
PLOTS_DIR = Path("results") / "plots"
SENSITIVITY_CSV = Path("results") / "sensitivity.csv"
STRATEGY_CSV = Path("results") / "strategy_comparison.csv"
CONVERGENCE_CSV = Path("results") / "convergence_history.csv"


#Fixed objective so GA and MA convergence histories share the exact same scale.
def fixed_fitness(evaluation, generation, generations, population_metrics):
    return float(evaluation["fitness"])


def main(run_convergence=False):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading datasets and experiment results...")
    data = load_data()
    results_df = load_results_csv("results/results.csv", seeds=SEEDS)

    # Build and save comparative summary table
    summary_df = build_comparison_summary(results_df, data, scenarios=SCENARIOS)
    summary_csv = PLOTS_DIR / "comparison_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\n COMPARATIVE RESULTS SUMMARY \n")
    print(summary_df.to_string(index=False))
    print(f"\nSaved summary table -> {summary_csv}")

    # Load best saved GA and MA schedules for each weather scenario
    best_schedules = {}
    best_seeds = {}
    for scenario in SCENARIOS:
        ga_seed = get_best_seed(results_df, scenario, "GA")
        ma_seed = get_best_seed(results_df, scenario, "MA")
        best_seeds[scenario] = (ga_seed, ma_seed)
        best_schedules[scenario] = {
            "GA": load_saved_schedule(scenario, "GA", ga_seed),
            "MA": load_saved_schedule(scenario, "MA", ma_seed),
        }

    # STEP 1: Parameter Sensitivity Plots (mutation_rate, crossover_rate, pop_size, tournament_k, elite)
    if SENSITIVITY_CSV.exists():
        sensitivity_df = pd.read_csv(SENSITIVITY_CSV)
        for param in sensitivity_df["param_name"].unique():
            plot_parameter_sensitivity(
                sensitivity_df,
                param_name=param,
                metric="fitness",
                save_path=PLOTS_DIR / f"sensitivity_{param}.png",
            )
            print(f"Saved -> {PLOTS_DIR / f'sensitivity_{param}.png'}")

    # STEP 2: GA Operator Strategy Comparison (Selection, Initialization, Crossover, Mutation)
    if STRATEGY_CSV.exists():
        strategy_df = pd.read_csv(STRATEGY_CSV)
        plot_strategy_comparison(
            strategy_df,
            save_path=PLOTS_DIR / "strategy_comparison.png",
        )
        print(f"Saved -> {PLOTS_DIR / 'strategy_comparison.png'}")

    # STEP 3: Convergence Curves across Generations (GA separate, MA separate, Combined)
    if run_convergence:
        from src.models.genetic_algorithm import run_ga
        from src.models.ma import run_ma

        print("\nRunning GA & MA once for Sunny scenario to record generation curves...")
        context = build_evaluation_context(data, solar_scenario="sunny")

        ga_res = run_ga(
            context,
            pop_size=50,
            generations=100,
            seed=42,
            fitness_function=fixed_fitness,
            verbose=False,
        )
        ma_res = run_ma(
            context,
            pop_size=50,
            generations=100,
            ls_rate=0.3,
            ls_radius=2,
            ls_mode="fast",
            ls_relocate=True,
            ls_tiebreak=True,
            ls_adaptive=True,
            seed=42,
            fitness_function=fixed_fitness,
            verbose=False,
        )

        save_convergence_csv(ga_res["history"], ma_res["history"], CONVERGENCE_CSV)
        print(f"Saved generation history -> {CONVERGENCE_CSV}")

    if CONVERGENCE_CSV.exists():
        ga_hist, ma_hist = load_convergence_csv(CONVERGENCE_CSV)

        plot_single_algo_convergence(
            ga_hist,
            algo_name="GA",
            solar_scenario="sunny",
            save_path=PLOTS_DIR / "convergence_GA_sunny.png",
        )
        print(f"Saved -> {PLOTS_DIR / 'convergence_GA_sunny.png'}")

        plot_single_algo_convergence(
            ma_hist,
            algo_name="MA",
            solar_scenario="sunny",
            save_path=PLOTS_DIR / "convergence_MA_sunny.png",
        )
        print(f"Saved -> {PLOTS_DIR / 'convergence_MA_sunny.png'}")

        plot_convergence_comparison(
            ga_hist,
            ma_hist,
            solar_scenario="sunny",
            save_path=PLOTS_DIR / "convergence_comparison_sunny.png",
        )
        print(f"Saved -> {PLOTS_DIR / 'convergence_comparison_sunny.png'}")
    else:
        print("\nNote: Run 'python generate_plots.py --convergence' once to generate & cache convergence curves.")

    # STEP 4: Appliance Schedule Gantt Timeline (Sunny, Cloudy, Rainy)
    for scenario in SCENARIOS:
        plot_appliance_schedule_gantt(
            data,
            best_schedules[scenario]["GA"],
            best_schedules[scenario]["MA"],
            solar_scenario=scenario,
            save_path=PLOTS_DIR / f"appliance_schedule_{scenario}.png",
        )
        print(f"Saved -> {PLOTS_DIR / f'appliance_schedule_{scenario}.png'}")

    # STEP 5: Detailed 24-hour Load Profiles (Sunny, Cloudy, Rainy)
    for scenario in SCENARIOS:
        ga_seed, ma_seed = best_seeds[scenario]
        plot_load_profile_comparison(
            data,
            best_schedules[scenario]["GA"],
            best_schedules[scenario]["MA"],
            solar_scenario=scenario,
            save_path=PLOTS_DIR / f"load_profile_{scenario}.png",
        )
        print(f"Saved -> {PLOTS_DIR / f'load_profile_{scenario}.png'} (GA seed={ga_seed}, MA seed={ma_seed})")

    # STEP 6: Combined 3-Scenario Load Profile Chart
    plot_all_scenarios_load_profiles(
        data,
        best_schedules,
        scenarios=SCENARIOS,
        save_path=PLOTS_DIR / "load_profiles_all_scenarios.png",
    )
    print(f"Saved -> {PLOTS_DIR / 'load_profiles_all_scenarios.png'}")

    # STEP 7: Total Electricity Cost & Peak Grid Load Bar Charts
    plot_cost_and_peak_comparison(
        summary_df,
        scenarios=SCENARIOS,
        save_path=PLOTS_DIR / "cost_and_peak_comparison.png",
    )
    print(f"Saved -> {PLOTS_DIR / 'cost_and_peak_comparison.png'}")

    # STEP 8: Cost Savings % & Peak Load Reduction % Bar Charts
    plot_savings_and_reduction(
        summary_df,
        scenarios=SCENARIOS,
        save_path=PLOTS_DIR / "savings_and_peak_reduction.png",
    )
    print(f"Saved -> {PLOTS_DIR / 'savings_and_peak_reduction.png'}")

    # STEP 9: Execution Time & Unique Simulations Comparison
    plot_execution_time_comparison(
        summary_df,
        scenarios=SCENARIOS,
        save_path=PLOTS_DIR / "execution_time_and_simulations.png",
    )
    print(f"Saved -> {PLOTS_DIR / 'execution_time_and_simulations.png'}")

    print("\nAll plots and comparative results generated successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Person 5 visualizations and comparative results.")
    parser.add_argument(
        "--convergence",
        action="store_true",
        help="Run GA and MA once to compute & save results/convergence_history.csv and plot generation curves.",
    )
    args = parser.parse_args()
    main(run_convergence=args.convergence)