import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from src.evaluation.simulator import simulate_day
from src.modeling.fitness import build_evaluation_context


COLORS = {
    "baseline": "#f25d71",
    "GA": "#6c569f",
    "MA": "#285493",
    "solar": "#ff7651",
    "price": "#d2528d",
    "accent": "#a3529e",
}


#Load results.csv, remove duplicated rows, and filter by seeds
# so GA and MA are compared across the exact same runs.
def load_results_csv(csv_path="results/results.csv", seeds=(1, 2, 3, 4, 5)):
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates(subset=["scenario", "seed", "algo"], keep="last")

    if seeds is not None:
        df = df[df["seed"].isin(seeds)]

    return df.reset_index(drop=True)


#Load a pickled schedule DataFrame produced by run_experiments.py.
def load_saved_schedule(scenario, algo, seed, schedules_dir="results/schedules"):
    path = Path(schedules_dir) / f"{scenario}_{algo}_{seed}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Saved schedule not found: {path}")
    return pd.read_pickle(path)


#Return the seed that achieved the lowest (best) fitness
def get_best_seed(df, scenario, algo):
    sub = df[(df["scenario"] == scenario) & (df["algo"] == algo)]
    if sub.empty:
        raise ValueError(f"No rows found for scenario='{scenario}', algo='{algo}'.")
    best_idx = sub["fitness"].idxmin()
    return int(sub.loc[best_idx, "seed"])


#Save GA and MA generation histories to CSV so plots do not need to re-run the algorithms every time.
def save_convergence_csv(ga_history, ma_history, csv_path="results/convergence_history.csv"):
    rows = []
    for algo_name, history in (("GA", ga_history), ("MA", ma_history)):
        best_vals = history["best_fitness"]
        mean_vals = history.get("mean_fitness", [None] * len(best_vals))
        for gen_idx, (best_f, mean_f) in enumerate(zip(best_vals, mean_vals), start=1):
            rows.append({
                "algo": algo_name,
                "generation": gen_idx,
                "best_fitness": best_f,
                "mean_fitness": mean_f,
            })
    pd.DataFrame(rows).to_csv(csv_path, index=False)


#Load saved GA and MA generation histories from CSV.
def load_convergence_csv(csv_path="results/convergence_history.csv"):
    df = pd.read_csv(csv_path)
    histories = {}
    for algo_name in ("GA", "MA"):
        sub = df[df["algo"] == algo_name].sort_values("generation")
        histories[algo_name] = {
            "best_fitness": sub["best_fitness"].tolist(),
            "mean_fitness": sub["mean_fitness"].tolist(),
        }
    return histories["GA"], histories["MA"]


#Build a comparative summary table (Baseline vs GA vs MA) with mean & std
# for Cost, Peak Load, Cost Savings %, Peak Reduction %, Fitness, and Execution Time.
def build_comparison_summary(df, data, scenarios=("sunny", "cloudy", "rainy")):
    rows = []

    for scenario in scenarios:
        context = build_evaluation_context(data, solar_scenario=scenario)
        baseline_cost = context["baseline_cost"]
        baseline_peak = context["baseline_peak"]

        for algo in ("GA", "MA"):
            sub = df[(df["scenario"] == scenario) & (df["algo"] == algo)]
            if sub.empty:
                continue

            rows.append({
                "scenario": scenario,
                "algo": algo,
                "runs": len(sub),
                "baseline_cost": round(baseline_cost, 4),
                "mean_cost": round(sub["cost"].mean(), 4),
                "std_cost": round(sub["cost"].std(ddof=1) if len(sub) > 1 else 0.0, 4),
                "mean_cost_saving_pct": round(sub["cost_saving_pct"].mean(), 2),
                "std_cost_saving_pct": round(
                    sub["cost_saving_pct"].std(ddof=1) if len(sub) > 1 else 0.0, 2
                ),
                "baseline_peak_kw": round(baseline_peak, 4),
                "mean_peak_kw": round(sub["peak"].mean(), 4),
                "std_peak_kw": round(sub["peak"].std(ddof=1) if len(sub) > 1 else 0.0, 4),
                "mean_peak_reduction_pct": round(sub["peak_reduction_pct"].mean(), 2),
                "std_peak_reduction_pct": round(
                    sub["peak_reduction_pct"].std(ddof=1) if len(sub) > 1 else 0.0, 2
                ),
                "mean_fitness": round(sub["fitness"].mean(), 4),
                "std_fitness": round(
                    sub["fitness"].std(ddof=1) if len(sub) > 1 else 0.0, 4
                ),
                "mean_simulations": round(sub["simulations"].mean(), 1),
                "std_simulations": round(
                    sub["simulations"].std(ddof=1) if len(sub) > 1 else 0.0, 1
                ),
                "mean_seconds": round(sub["seconds"].mean(), 1),
                "std_seconds": round(
                    sub["seconds"].std(ddof=1) if len(sub) > 1 else 0.0, 1
                ),
            })

    return pd.DataFrame(rows)


#Format numeric parameter values cleanly (e.g. 40.0 -> '40', 0.05 -> '0.05').
def _format_param_label(val):
    try:
        f = float(val)
        return str(int(f)) if f.is_integer() else f"{f:g}"
    except (ValueError, TypeError):
        return str(val)


#Place value labels cleanly above bars (and above error bars if present).
def _add_bar_labels(ax, bars, yerrs=None, fmt="{:.2f}"):
    if yerrs is None:
        yerrs = [0.0] * len(bars)

    ymin, ymax = ax.get_ylim()
    offset = (ymax - ymin) * 0.02

    for bar, err in zip(bars, yerrs):
        height = bar.get_height()
        y_pos = height + (err if err is not None and not np.isnan(err) else 0.0) + offset
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )


#Save figure if save_path is provided, optionally close it, and return fig (GUI-friendly).
def _finalize_figure(fig, save_path=None, close=True):
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    if close:
        plt.close(fig)
    return fig


#Plot 24-hour Grid Import (Before Optimization vs GA vs MA) + Solar Generation,
# along with Hourly Electricity Price & Hourly Cost in the lower panel.
def plot_load_profile_comparison(
    data,
    ga_schedule,
    ma_schedule,
    solar_scenario="sunny",
    save_path=None,
    close=True,
):
    context = build_evaluation_context(data, solar_scenario=solar_scenario)
    base_res = simulate_day(context["baseline_schedule"], data, solar_scenario=solar_scenario)
    ga_res = simulate_day(ga_schedule, data, solar_scenario=solar_scenario)
    ma_res = simulate_day(ma_schedule, data, solar_scenario=solar_scenario)

    hours = np.arange(24)
    solar = data[f"solar_{solar_scenario}"]["solar_generation_kw"].to_numpy()
    prices = data["elect_prices"]["price_per_kwh"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    ax1.fill_between(
        hours, solar, color=COLORS["solar"], alpha=0.22, label="Solar Generation (kW)"
    )
    ax1.plot(
        hours,
        base_res["grid_import"],
        linestyle="--",
        marker="^",
        linewidth=2,
        color=COLORS["baseline"],
        label=(
            f"Baseline (Peak: {base_res['peak_grid_load']:.2f} kW, "
            f"Cost: ${base_res['total_cost']:.2f})"
        ),
    )
    ax1.plot(
        hours,
        ga_res["grid_import"],
        linestyle="-",
        marker="o",
        linewidth=2,
        color=COLORS["GA"],
        label=(
            f"GA (Peak: {ga_res['peak_grid_load']:.2f} kW, "
            f"Cost: ${ga_res['total_cost']:.2f})"
        ),
    )
    ax1.plot(
        hours,
        ma_res["grid_import"],
        linestyle="-",
        marker="s",
        linewidth=2.2,
        color=COLORS["MA"],
        label=(
            f"MA (Peak: {ma_res['peak_grid_load']:.2f} kW, "
            f"Cost: ${ma_res['total_cost']:.2f})"
        ),
    )

    ax1.set_title(
        f"24-Hour Grid Load Profile Comparison - {solar_scenario.capitalize()} Weather",
        fontsize=13,
        fontweight="bold",
    )
    ax1.set_ylabel("Power (kW)", fontsize=11)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=9.5)

    # Bottom panel: Hourly Cost + Electricity Price (secondary y-axis)
    width = 0.27
    ax2.bar(
        hours - width,
        base_res["hourly_cost"],
        width=width,
        color=COLORS["baseline"],
        alpha=0.8,
        label="Baseline Hourly Cost ($)",
    )
    ax2.bar(
        hours,
        ga_res["hourly_cost"],
        width=width,
        color=COLORS["GA"],
        alpha=0.85,
        label="GA Hourly Cost ($)",
    )
    ax2.bar(
        hours + width,
        ma_res["hourly_cost"],
        width=width,
        color=COLORS["MA"],
        alpha=0.9,
        label="MA Hourly Cost ($)",
    )
    ax2.set_ylabel("Hourly Cost ($)", fontsize=11)
    ax2.set_xlabel("Hour of Day", fontsize=11)
    ax2.set_xticks(hours)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)

    ax2_price = ax2.twinx()
    ax2_price.step(
        hours,
        prices,
        where="mid",
        color=COLORS["price"],
        linewidth=2,
        linestyle="-.",
        label="Electricity Price ($/kWh)",
    )
    ax2_price.set_ylabel("Price ($/kWh)", fontsize=11, color=COLORS["price"])
    ax2_price.tick_params(axis="y", labelcolor=COLORS["price"])

    lines_1, labels_1 = ax2.get_legend_handles_labels()
    lines_2, labels_2 = ax2_price.get_legend_handles_labels()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left", fontsize=8.5, ncol=2)

    return _finalize_figure(fig, save_path=save_path, close=close)


def plot_all_scenarios_load_profiles(
    data,
    schedules_by_scenario,
    scenarios=("sunny", "cloudy", "rainy"),
    save_path=None,
    close=True,
):
    # Plot Sunny, Cloudy, and Rainy 24-hour load profiles together in one figure.
    # schedules_by_scenario format: {scenario: {"GA": df, "MA": df}}
    hours = np.arange(24)
    fig, axes = plt.subplots(1, len(scenarios), figsize=(17, 5), sharey=True)
    if len(scenarios) == 1:
        axes = [axes]

    for ax, scenario in zip(axes, scenarios):
        context = build_evaluation_context(data, solar_scenario=scenario)
        base_res = simulate_day(context["baseline_schedule"], data, solar_scenario=scenario)
        ga_res = simulate_day(schedules_by_scenario[scenario]["GA"], data, solar_scenario=scenario)
        ma_res = simulate_day(schedules_by_scenario[scenario]["MA"], data, solar_scenario=scenario)
        solar = data[f"solar_{scenario}"]["solar_generation_kw"].to_numpy()

        ax.fill_between(hours, solar, color=COLORS["solar"], alpha=0.22, label="Solar (kW)")
        ax.plot(
            hours, base_res["grid_import"], "--", color=COLORS["baseline"],
            linewidth=1.8, label=f"Baseline (Peak {base_res['peak_grid_load']:.2f} kW)"
        )
        ax.plot(
            hours, ga_res["grid_import"], "-o", markersize=3.5, color=COLORS["GA"],
            linewidth=1.8, label=f"GA (Peak {ga_res['peak_grid_load']:.2f} kW)"
        )
        ax.plot(
            hours, ma_res["grid_import"], "-s", markersize=3.5, color=COLORS["MA"],
            linewidth=2.0, label=f"MA (Peak {ma_res['peak_grid_load']:.2f} kW)"
        )

        ax.set_title(f"{scenario.capitalize()} Scenario", fontsize=12, fontweight="bold")
        ax.set_xlabel("Hour of Day")
        ax.set_xticks(range(0, 24, 3))
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right", fontsize=8.5)

    axes[0].set_ylabel("Grid Import Power (kW)", fontsize=11)
    fig.suptitle(
        "Grid Load Profile Across Weather Scenarios (Baseline vs GA vs MA)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    return _finalize_figure(fig, save_path=save_path, close=close)


def plot_cost_and_peak_comparison(
    summary_df,
    scenarios=("sunny", "cloudy", "rainy"),
    save_path=None,
    close=True,
):
    # Grouped bar charts comparing Baseline vs GA vs MA for:
    #   1) Total Daily Electricity Cost ($)
    #   2) Peak Grid Load (kW)
    x = np.arange(len(scenarios))
    width = 0.25

    base_costs, ga_costs, ga_cost_err, ma_costs, ma_cost_err = [], [], [], [], []
    base_peaks, ga_peaks, ga_peak_err, ma_peaks, ma_peak_err = [], [], [], [], []

    for s in scenarios:
        ga_row = summary_df[(summary_df["scenario"] == s) & (summary_df["algo"] == "GA")].iloc[0]
        ma_row = summary_df[(summary_df["scenario"] == s) & (summary_df["algo"] == "MA")].iloc[0]

        base_costs.append(ga_row["baseline_cost"])
        ga_costs.append(ga_row["mean_cost"])
        ga_cost_err.append(ga_row["std_cost"])
        ma_costs.append(ma_row["mean_cost"])
        ma_cost_err.append(ma_row["std_cost"])

        base_peaks.append(ga_row["baseline_peak_kw"])
        ga_peaks.append(ga_row["mean_peak_kw"])
        ga_peak_err.append(ga_row["std_peak_kw"])
        ma_peaks.append(ma_row["mean_peak_kw"])
        ma_peak_err.append(ma_row["std_peak_kw"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left: Total Cost
    b1 = ax1.bar(x - width, base_costs, width, color=COLORS["baseline"], label="Baseline")
    b2 = ax1.bar(x, ga_costs, width, yerr=ga_cost_err, capsize=4, color=COLORS["GA"], label="GA (Mean ± Std)")
    b3 = ax1.bar(x + width, ma_costs, width, yerr=ma_cost_err, capsize=4, color=COLORS["MA"], label="MA (Mean ± Std)")

    ax1.set_title("Total Daily Electricity Cost Comparison", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Total Cost ($)", fontsize=11)
    ax1.set_xticks(x)
    ax1.set_xticklabels([s.capitalize() for s in scenarios], fontsize=10.5)
    ax1.set_ylim(0, max(base_costs) * 1.18)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend()
    _add_bar_labels(ax1, b1, fmt="${:.2f}")
    _add_bar_labels(ax1, b2, yerrs=ga_cost_err, fmt="${:.2f}")
    _add_bar_labels(ax1, b3, yerrs=ma_cost_err, fmt="${:.2f}")

    # Right: Peak Grid Load
    p1 = ax2.bar(x - width, base_peaks, width, color=COLORS["baseline"], label="Baseline")
    p2 = ax2.bar(x, ga_peaks, width, yerr=ga_peak_err, capsize=4, color=COLORS["GA"], label="GA (Mean ± Std)")
    p3 = ax2.bar(x + width, ma_peaks, width, yerr=ma_peak_err, capsize=4, color=COLORS["MA"], label="MA (Mean ± Std)")

    ax2.set_title("Peak Grid Load Comparison", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Peak Grid Load (kW)", fontsize=11)
    ax2.set_xticks(x)
    ax2.set_xticklabels([s.capitalize() for s in scenarios], fontsize=10.5)
    ax2.set_ylim(0, max(base_peaks) * 1.18)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend()
    _add_bar_labels(ax2, p1, fmt="{:.2f}")
    _add_bar_labels(ax2, p2, yerrs=ga_peak_err, fmt="{:.2f}")
    _add_bar_labels(ax2, p3, yerrs=ma_peak_err, fmt="{:.2f}")

    return _finalize_figure(fig, save_path=save_path, close=close)


def plot_savings_and_reduction(
    summary_df,
    scenarios=("sunny", "cloudy", "rainy"),
    save_path=None,
    close=True,
):
    # Grouped bar charts comparing GA vs MA percentage improvements over Baseline:
    #   1) Cost Savings (%)
    #   2) Peak Load Reduction (%)
    x = np.arange(len(scenarios))
    width = 0.34

    ga_cs, ga_cs_err, ma_cs, ma_cs_err = [], [], [], []
    ga_pr, ga_pr_err, ma_pr, ma_pr_err = [], [], [], []

    for s in scenarios:
        ga_row = summary_df[(summary_df["scenario"] == s) & (summary_df["algo"] == "GA")].iloc[0]
        ma_row = summary_df[(summary_df["scenario"] == s) & (summary_df["algo"] == "MA")].iloc[0]

        ga_cs.append(ga_row["mean_cost_saving_pct"])
        ga_cs_err.append(ga_row["std_cost_saving_pct"])
        ma_cs.append(ma_row["mean_cost_saving_pct"])
        ma_cs_err.append(ma_row["std_cost_saving_pct"])

        ga_pr.append(ga_row["mean_peak_reduction_pct"])
        ga_pr_err.append(ga_row["std_peak_reduction_pct"])
        ma_pr.append(ma_row["mean_peak_reduction_pct"])
        ma_pr_err.append(ma_row["std_peak_reduction_pct"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left: Cost Savings %
    b1 = ax1.bar(x - width / 2, ga_cs, width, yerr=ga_cs_err, capsize=4, color=COLORS["GA"], label="GA (Mean ± Std)")
    b2 = ax1.bar(x + width / 2, ma_cs, width, yerr=ma_cs_err, capsize=4, color=COLORS["MA"], label="MA (Mean ± Std)")
    ax1.set_title("Electricity Cost Savings Over Baseline (%)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Cost Savings (%)", fontsize=11)
    ax1.set_xticks(x)
    ax1.set_xticklabels([s.capitalize() for s in scenarios], fontsize=10.5)
    ax1.set_ylim(0, max(max(ga_cs) + max(ga_cs_err), max(ma_cs) + max(ma_cs_err)) * 1.25)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend()
    _add_bar_labels(ax1, b1, yerrs=ga_cs_err, fmt="{:.1f}%")
    _add_bar_labels(ax1, b2, yerrs=ma_cs_err, fmt="{:.1f}%")

    # Right: Peak Reduction %
    p1 = ax2.bar(x - width / 2, ga_pr, width, yerr=ga_pr_err, capsize=4, color=COLORS["GA"], label="GA (Mean ± Std)")
    p2 = ax2.bar(x + width / 2, ma_pr, width, yerr=ma_pr_err, capsize=4, color=COLORS["MA"], label="MA (Mean ± Std)")
    ax2.set_title("Peak Load Reduction Over Baseline (%)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Peak Reduction (%)", fontsize=11)
    ax2.set_xticks(x)
    ax2.set_xticklabels([s.capitalize() for s in scenarios], fontsize=10.5)
    ax2.set_ylim(0, max(max(ga_pr) + max(ga_pr_err), max(ma_pr) + max(ma_pr_err)) * 1.2)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend()
    _add_bar_labels(ax2, p1, yerrs=ga_pr_err, fmt="{:.1f}%")
    _add_bar_labels(ax2, p2, yerrs=ma_pr_err, fmt="{:.1f}%")

    return _finalize_figure(fig, save_path=save_path, close=close)


def plot_execution_time_comparison(
    summary_df,
    scenarios=("sunny", "cloudy", "rainy"),
    save_path=None,
    close=True,
):
    # Grouped bar charts comparing GA vs MA efficiency:
    #   1) Execution Time (seconds)
    #   2) Unique Schedule Simulations
    x = np.arange(len(scenarios))
    width = 0.34

    ga_sec, ga_sec_err, ma_sec, ma_sec_err = [], [], [], []
    ga_sim, ga_sim_err, ma_sim, ma_sim_err = [], [], [], []

    for s in scenarios:
        ga_row = summary_df[(summary_df["scenario"] == s) & (summary_df["algo"] == "GA")].iloc[0]
        ma_row = summary_df[(summary_df["scenario"] == s) & (summary_df["algo"] == "MA")].iloc[0]

        ga_sec.append(ga_row["mean_seconds"])
        ga_sec_err.append(ga_row["std_seconds"])
        ma_sec.append(ma_row["mean_seconds"])
        ma_sec_err.append(ma_row["std_seconds"])

        ga_sim.append(ga_row["mean_simulations"])
        ga_sim_err.append(ga_row["std_simulations"])
        ma_sim.append(ma_row["mean_simulations"])
        ma_sim_err.append(ma_row["std_simulations"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left: Execution Time (s)
    b1 = ax1.bar(x - width / 2, ga_sec, width, yerr=ga_sec_err, capsize=4, color=COLORS["GA"], label="GA (Mean ± Std)")
    b2 = ax1.bar(x + width / 2, ma_sec, width, yerr=ma_sec_err, capsize=4, color=COLORS["MA"], label="MA (Mean ± Std)")
    ax1.set_title("Average Execution Time Comparison (Seconds)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Execution Time (s)", fontsize=11)
    ax1.set_xticks(x)
    ax1.set_xticklabels([s.capitalize() for s in scenarios], fontsize=10.5)
    ax1.set_ylim(0, max(max(ga_sec) + max(ga_sec_err), max(ma_sec) + max(ma_sec_err)) * 1.22)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend()
    _add_bar_labels(ax1, b1, yerrs=ga_sec_err, fmt="{:.1f}s")
    _add_bar_labels(ax1, b2, yerrs=ma_sec_err, fmt="{:.1f}s")

    # Right: Unique Simulations
    p1 = ax2.bar(x - width / 2, ga_sim, width, yerr=ga_sim_err, capsize=4, color=COLORS["GA"], label="GA (Mean ± Std)")
    p2 = ax2.bar(x + width / 2, ma_sim, width, yerr=ma_sim_err, capsize=4, color=COLORS["MA"], label="MA (Mean ± Std)")
    ax2.set_title("Unique Schedule Simulations (GA vs MA)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Unique Simulations", fontsize=11)
    ax2.set_xticks(x)
    ax2.set_xticklabels([s.capitalize() for s in scenarios], fontsize=10.5)
    ax2.set_ylim(0, max(max(ga_sim) + max(ga_sim_err), max(ma_sim) + max(ma_sim_err)) * 1.2)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend()
    _add_bar_labels(ax2, p1, yerrs=ga_sim_err, fmt="{:.0f}")
    _add_bar_labels(ax2, p2, yerrs=ma_sim_err, fmt="{:.0f}")

    return _finalize_figure(fig, save_path=save_path, close=close)


def plot_appliance_schedule_gantt(
    data,
    ga_schedule,
    ma_schedule,
    solar_scenario="sunny",
    save_path=None,
    close=True,
):
    #24-hour appliance operating timeline comparing Baseline, GA, and MA.
    #Highlights peak solar window (10:00-15:00) and peak tariff window (18:00-22:00).
    context = build_evaluation_context(data, solar_scenario=solar_scenario)
    shiftable = context["shiftable_appliances"].sort_values("appliance_id")
    appliance_ids = list(shiftable["appliance_id"])
    appliance_names = list(shiftable["appliance_name"])
    id_to_row = {aid: idx for idx, aid in enumerate(appliance_ids)}

    panels = [
        ("Before Optimization (Baseline)", context["baseline_schedule"], COLORS["baseline"]),
        ("After Genetic Algorithm (GA)", ga_schedule, COLORS["GA"]),
        ("After Memetic Algorithm (MA)", ma_schedule, COLORS["MA"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5), sharey=True)

    for ax, (title, sched, color) in zip(axes, panels):
        ax.axvspan(10, 15, color=COLORS["solar"], alpha=0.14, label="Peak Solar (10-15h)")
        ax.axvspan(18, 22, color=COLORS["price"], alpha=0.12, label="Peak Tariff (18-22h)")

        for _, run in sched.iterrows():
            aid = run["appliance_id"]
            if aid not in id_to_row:
                continue
            y = id_to_row[aid]

            if run["cycle_type"] == "uninterruptible":
                start = int(run["start_hour"])
                duration = math.ceil(run["duration_hours"])
                ax.barh(y, duration, left=start, height=0.6, color=color, edgecolor="white")
            else:
                for hour in run["operating_hours"]:
                    ax.barh(y, 1, left=int(hour), height=0.6, color=color, edgecolor="white")

        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Hour of Day")
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 4))
        ax.grid(True, axis="x", linestyle=":", alpha=0.5)
        ax.legend(loc="lower left", fontsize=8)

    axes[0].set_yticks(range(len(appliance_names)))
    axes[0].set_yticklabels(appliance_names, fontsize=9.5)
    axes[0].invert_yaxis()

    fig.suptitle(
        f"Shiftable Appliance Schedule Comparison - {solar_scenario.capitalize()} Weather",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    return _finalize_figure(fig, save_path=save_path, close=close)


def plot_single_algo_convergence(
    history,
    algo_name="GA",
    solar_scenario="sunny",
    save_path=None,
    close=True,
):
    #Separate generation performance plot for a single algorithm (GA or MA),
    #showing both Best Fitness and Mean Population Fitness across generations.
    fig, ax = plt.subplots(figsize=(9, 5))
    gens = np.arange(1, len(history["best_fitness"]) + 1)
    color = COLORS.get(algo_name, COLORS["MA"])

    ax.plot(
        gens,
        history["best_fitness"],
        color=color,
        linewidth=2.2,
        label=f"{algo_name} Best Fitness",
    )
    if "mean_fitness" in history and len(history["mean_fitness"]) == len(gens):
        ax.plot(
            gens,
            history["mean_fitness"],
            color=COLORS["accent"],
            linestyle="--",
            alpha=0.75,
            linewidth=1.6,
            label=f"{algo_name} Mean Fitness",
        )

    ax.set_title(
        f"{algo_name} Performance Across Generations - {solar_scenario.capitalize()} Weather",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Generation", fontsize=11)
    ax.set_ylabel("Fitness (Lower is Better)", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=10)

    return _finalize_figure(fig, save_path=save_path, close=close)


def plot_convergence_comparison(
    ga_history,
    ma_history,
    solar_scenario="sunny",
    save_path=None,
    close=True,
):
    #Combined convergence curve comparing GA vs MA best fitness across generations.
    fig, ax = plt.subplots(figsize=(10, 5))

    ga_gens = np.arange(1, len(ga_history["best_fitness"]) + 1)
    ma_gens = np.arange(1, len(ma_history["best_fitness"]) + 1)

    ax.plot(ga_gens, ga_history["best_fitness"], color=COLORS["GA"], linewidth=2, label="GA Best Fitness")
    ax.plot(ma_gens, ma_history["best_fitness"], color=COLORS["MA"], linewidth=2.2, label="MA Best Fitness")

    ax.set_title(
        f"Convergence Curve Comparison (GA vs MA) - {solar_scenario.capitalize()} Weather",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Generation", fontsize=11)
    ax.set_ylabel("Best Fitness (Lower is Better)", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=10.5)

    return _finalize_figure(fig, save_path=save_path, close=close)


#Plot how varying a parameter (pop_size, mutation_rate, crossover_rate, tournament_k, elite, ls_rate)
# affects GA and/or MA performance. Automatically shows Mean ± Std only when multiple runs exist.
def plot_parameter_sensitivity(
    sensitivity_df,
    param_name,
    metric="fitness",
    save_path=None,
    close=True,
):
    sub = sensitivity_df[sensitivity_df["param_name"] == param_name].copy()
    if sub.empty:
        raise ValueError(f"No rows found for param_name='{param_name}'.")

    fig, ax = plt.subplots(figsize=(9, 5))

    for algo in ("GA", "MA"):
        algo_df = sub[sub["algo"] == algo]
        if algo_df.empty:
            continue

        grouped = algo_df.groupby("param_value")[metric].agg(["mean", "std"]).reset_index()
        grouped["std"] = grouped["std"].fillna(0.0)
        x_labels = [_format_param_label(v) for v in grouped["param_value"]]
        y_vals = grouped["mean"].to_numpy()
        y_errs = grouped["std"].to_numpy()
        color = COLORS.get(algo, COLORS["accent"])
        has_std = bool((y_errs > 0).any())

        if has_std:
            ax.errorbar(
                x_labels,
                y_vals,
                yerr=y_errs,
                marker="o",
                capsize=4,
                linewidth=2.2,
                color=color,
                label=f"{algo} (Mean ± Std)",
            )
        else:
            ax.plot(
                x_labels,
                y_vals,
                marker="o",
                markersize=7,
                linewidth=2.2,
                color=color,
                label=algo,
            )

        for x_lbl, y_val in zip(x_labels, y_vals):
            ax.annotate(
                f"{y_val:.4f}",
                (x_lbl, y_val),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_title(
        f"Parameter Sensitivity: {param_name} vs {metric.capitalize()} (Lower is Better)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel(param_name, fontsize=11)
    ax.set_ylabel(metric.capitalize(), fontsize=11)
    ax.margins(y=0.22)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=10)

    return _finalize_figure(fig, save_path=save_path, close=close)


#Plot 2x2 comparison of GA operator strategies:
# Selection, Initialization, Crossover, and Mutation (Mean ± Std across 3 seeds).
def plot_strategy_comparison(
    strategy_df,
    save_path=None,
    close=True,
):
    categories = [
        ("selection_method", "Selection Method", ["Tournament", "Roulette"]),
        ("initialization_method", "Initialization Method", ["Random", "Hybrid"]),
        ("crossover_method", "Crossover Method", ["Uniform", "One-Point", "Two-Point"]),
        ("mutation_method", "Mutation Method", ["Current", "Shift-Only", "Add/Remove"]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
    axes = axes.flatten()

    for ax, (cat_key, title, order) in zip(axes, categories):
        sub = strategy_df[strategy_df["category"] == cat_key]
        if sub.empty:
            ax.set_visible(False)
            continue

        methods = [m for m in order if m in sub["method"].values]
        means, stds = [], []
        for m in methods:
            vals = sub[sub["method"] == m]["fitness"]
            means.append(vals.mean())
            stds.append(vals.std(ddof=1) if len(vals) > 1 else 0.0)

        best_idx = int(np.argmin(means))
        bar_colors = [
            COLORS["MA"] if i == best_idx else COLORS["GA"]
            for i in range(len(methods))
        ]

        x = np.arange(len(methods))
        bars = ax.bar(x, means, width=0.5, yerr=stds, capsize=5, color=bar_colors)

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel("Best Fitness (Lower is Better)", fontsize=10.5)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontsize=10.5)
        ax.set_ylim(0, max(m + s for m, s in zip(means, stds)) * 1.22)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        _add_bar_labels(ax, bars, yerrs=stds, fmt="{:.4f}")

    legend_handles = [
        Patch(facecolor=COLORS["MA"], label="Selected Best Strategy (Mean ± Std)"),
        Patch(facecolor=COLORS["GA"], label="Tested Alternatives (Mean ± Std)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=2,
        fontsize=10.5,
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.suptitle(
        "GA Operator Strategy Comparison (3 Seeds: 42, 123, 2026)",
        fontsize=14,
        fontweight="bold",
        y=1.04,
    )
    return _finalize_figure(fig, save_path=save_path, close=close)