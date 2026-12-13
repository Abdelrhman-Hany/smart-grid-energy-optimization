import argparse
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


# Load results.csv, remove duplicated rows, and filter by seeds
def load_results_csv(csv_path="results/results.csv", seeds=(1, 2, 3, 4, 5)):
    df = pd.read_csv(csv_path).drop_duplicates(subset=["scenario", "seed", "algo"], keep="last")
    if seeds is not None:
        df = df[df["seed"].isin(seeds)]
    return df.reset_index(drop=True)


# Load a pickled schedule DataFrame produced by run_experiments.py
def load_saved_schedule(scenario, algo, seed, schedules_dir="results/schedules"):
    path = Path(schedules_dir) / f"{scenario}_{algo}_{seed}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Saved schedule not found: {path}")
    return pd.read_pickle(path)


# Return the seed that achieved the lowest (best) fitness
def get_best_seed(df, scenario, algo):
    sub = df[(df["scenario"] == scenario) & (df["algo"] == algo)]
    if sub.empty:
        raise ValueError(f"No rows found for scenario='{scenario}', algo='{algo}'.")
    return int(sub.loc[sub["fitness"].idxmin(), "seed"])


# Save GA and MA generation histories to CSV
def save_convergence_csv(ga_history, ma_history, csv_path="results/convergence_history.csv"):
    rows = []
    for algo_name, history in (("GA", ga_history), ("MA", ma_history)):
        best_vals = history["best_fitness"]
        mean_vals = history.get("mean_fitness", [None] * len(best_vals))
        for gen_idx, (best_f, mean_f) in enumerate(zip(best_vals, mean_vals), start=1):
            rows.append({"algo": algo_name, "generation": gen_idx, "best_fitness": best_f, "mean_fitness": mean_f})
    pd.DataFrame(rows).to_csv(csv_path, index=False)


# Load saved GA and MA generation histories from CSV
def load_convergence_csv(csv_path="results/convergence_history.csv"):
    df = pd.read_csv(csv_path)
    histories = {}
    for algo_name in ("GA", "MA"):
        sub = df[df["algo"] == algo_name].sort_values("generation")
        histories[algo_name] = {"best_fitness": sub["best_fitness"].tolist(), "mean_fitness": sub["mean_fitness"].tolist()}
    return histories["GA"], histories["MA"]


# Build a comparative summary table (Baseline vs GA vs MA) with mean & std
def build_comparison_summary(df, data, scenarios=("sunny", "cloudy", "rainy")):
    rows = []
    for scenario in scenarios:
        ctx = build_evaluation_context(data, solar_scenario=scenario)
        for algo in ("GA", "MA"):
            sub = df[(df["scenario"] == scenario) & (df["algo"] == algo)]
            if sub.empty:
                continue
            stat = lambda col, d: (round(sub[col].mean(), d), round(sub[col].std(ddof=1) if len(sub) > 1 else 0.0, d))
            mc, sc = stat("cost", 4)
            mcs, scs = stat("cost_saving_pct", 2)
            mp, sp = stat("peak", 4)
            mpr, spr = stat("peak_reduction_pct", 2)
            mf, sf = stat("fitness", 4)
            msim, ssim = stat("simulations", 1)
            msec, ssec = stat("seconds", 1)
            rows.append({
                "scenario": scenario, "algo": algo, "runs": len(sub),
                "baseline_cost": round(ctx["baseline_cost"], 4), "mean_cost": mc, "std_cost": sc,
                "mean_cost_saving_pct": mcs, "std_cost_saving_pct": scs,
                "baseline_peak_kw": round(ctx["baseline_peak"], 4), "mean_peak_kw": mp, "std_peak_kw": sp,
                "mean_peak_reduction_pct": mpr, "std_peak_reduction_pct": spr,
                "mean_fitness": mf, "std_fitness": sf,
                "mean_simulations": msim, "std_simulations": ssim,
                "mean_seconds": msec, "std_seconds": ssec,
            })
    return pd.DataFrame(rows)


# Format numeric parameter values cleanly (e.g. 40.0 -> '40', 0.05 -> '0.05')
def _format_param_label(val):
    try:
        f = float(val)
        return str(int(f)) if f.is_integer() else f"{f:g}"
    except (ValueError, TypeError):
        return str(val)


# Place value labels cleanly above bars (and above error bars if present)
def _add_bar_labels(ax, bars, yerrs=None, fmt="{:.2f}"):
    yerrs = [0.0] * len(bars) if yerrs is None else yerrs
    ymin, ymax = ax.get_ylim()
    offset = (ymax - ymin) * 0.02
    for bar, err in zip(bars, yerrs):
        h = bar.get_height()
        y_pos = h + (err if err is not None and not np.isnan(err) else 0.0) + offset
        ax.text(bar.get_x() + bar.get_width() / 2.0, y_pos, fmt.format(h),
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")


# Save figure if save_path is provided, optionally close it, and return fig (GUI-friendly)
def _finalize_figure(fig, save_path=None, close=True):
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    if close:
        plt.close(fig)
    return fig


# Shared helper for side-by-side grouped bar charts (with optional Baseline bar)
def _plot_metric_bars(summary_df, panels, scenarios=("sunny", "cloudy", "rainy"), save_path=None, close=True):
    x = np.arange(len(scenarios))
    fig, axes = plt.subplots(1, len(panels), figsize=(14, 5.5))

    for ax, cfg in zip(axes, panels):
        ga_m, ga_s, ma_m, ma_s, base_v = [], [], [], [], []
        for s in scenarios:
            gr = summary_df[(summary_df["scenario"] == s) & (summary_df["algo"] == "GA")].iloc[0]
            mr = summary_df[(summary_df["scenario"] == s) & (summary_df["algo"] == "MA")].iloc[0]
            ga_m.append(gr[cfg["mean"]]); ga_s.append(gr[cfg["std"]])
            ma_m.append(mr[cfg["mean"]]); ma_s.append(mr[cfg["std"]])
            if cfg.get("base"):
                base_v.append(gr[cfg["base"]])

        if cfg.get("base"):
            w = 0.25
            b0 = ax.bar(x - w, base_v, w, color=COLORS["baseline"], label="Baseline")
            b1 = ax.bar(x, ga_m, w, yerr=ga_s, capsize=4, color=COLORS["GA"], label="GA (Mean ± Std)")
            b2 = ax.bar(x + w, ma_m, w, yerr=ma_s, capsize=4, color=COLORS["MA"], label="MA (Mean ± Std)")
            top_val = max(base_v + [m + s for m, s in zip(ga_m, ga_s)] + [m + s for m, s in zip(ma_m, ma_s)])
            ax.set_ylim(0, top_val * cfg.get("ylim_mult", 1.18))
            _add_bar_labels(ax, b0, fmt=cfg["fmt"])
        else:
            w = 0.34
            b1 = ax.bar(x - w / 2, ga_m, w, yerr=ga_s, capsize=4, color=COLORS["GA"], label="GA (Mean ± Std)")
            b2 = ax.bar(x + w / 2, ma_m, w, yerr=ma_s, capsize=4, color=COLORS["MA"], label="MA (Mean ± Std)")
            top_val = max([m + s for m, s in zip(ga_m, ga_s)] + [m + s for m, s in zip(ma_m, ma_s)])
            ax.set_ylim(0, top_val * cfg.get("ylim_mult", 1.22))

        ax.set_title(cfg["title"], fontsize=12, fontweight="bold")
        ax.set_ylabel(cfg["ylabel"], fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels([s.capitalize() for s in scenarios], fontsize=10.5)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        ax.legend()
        _add_bar_labels(ax, b1, yerrs=ga_s, fmt=cfg["fmt"])
        _add_bar_labels(ax, b2, yerrs=ma_s, fmt=cfg["fmt"])

    return _finalize_figure(fig, save_path=save_path, close=close)


# Plot 24-hour Grid Import (Before vs GA vs MA) + Solar, and Hourly Cost + Price below
def plot_load_profile_comparison(data, ga_schedule, ma_schedule, solar_scenario="sunny", save_path=None, close=True):
    ctx = build_evaluation_context(data, solar_scenario=solar_scenario)
    base_res = simulate_day(ctx["baseline_schedule"], data, solar_scenario=solar_scenario)
    ga_res = simulate_day(ga_schedule, data, solar_scenario=solar_scenario)
    ma_res = simulate_day(ma_schedule, data, solar_scenario=solar_scenario)

    hours = np.arange(24)
    solar = data[f"solar_{solar_scenario}"]["solar_generation_kw"].to_numpy()
    prices = data["elect_prices"]["price_per_kwh"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

    ax1.fill_between(hours, solar, color=COLORS["solar"], alpha=0.22, label="Solar Generation (kW)")
    for res, name, style, m, lw, col in (
        (base_res, "Baseline", "--", "^", 2.0, COLORS["baseline"]),
        (ga_res, "GA", "-", "o", 2.0, COLORS["GA"]),
        (ma_res, "MA", "-", "s", 2.2, COLORS["MA"]),
    ):
        ax1.plot(hours, res["grid_import"], linestyle=style, marker=m, linewidth=lw, color=col,
                 label=f"{name} (Peak: {res['peak_grid_load']:.2f} kW, Cost: ${res['total_cost']:.2f})")

    ax1.set_title(f"24-Hour Grid Load Profile Comparison - {solar_scenario.capitalize()} Weather", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Power (kW)", fontsize=11)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=9.5)

    w = 0.27
    ax2.bar(hours - w, base_res["hourly_cost"], width=w, color=COLORS["baseline"], alpha=0.8, label="Baseline Hourly Cost ($)")
    ax2.bar(hours, ga_res["hourly_cost"], width=w, color=COLORS["GA"], alpha=0.85, label="GA Hourly Cost ($)")
    ax2.bar(hours + w, ma_res["hourly_cost"], width=w, color=COLORS["MA"], alpha=0.9, label="MA Hourly Cost ($)")
    ax2.set_ylabel("Hourly Cost ($)", fontsize=11)
    ax2.set_xlabel("Hour of Day", fontsize=11)
    ax2.set_xticks(hours)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)

    ax2_p = ax2.twinx()
    ax2_p.step(hours, prices, where="mid", color=COLORS["price"], linewidth=2, linestyle="-.", label="Electricity Price ($/kWh)")
    ax2_p.set_ylabel("Price ($/kWh)", fontsize=11, color=COLORS["price"])
    ax2_p.tick_params(axis="y", labelcolor=COLORS["price"])

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_p.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.5, ncol=2)
    return _finalize_figure(fig, save_path=save_path, close=close)


# Plot Sunny, Cloudy, and Rainy 24-hour load profiles side by side
def plot_all_scenarios_load_profiles(data, schedules_by_scenario, scenarios=("sunny", "cloudy", "rainy"), save_path=None, close=True):
    hours = np.arange(24)
    fig, axes = plt.subplots(1, len(scenarios), figsize=(17, 5), sharey=True)
    axes = [axes] if len(scenarios) == 1 else axes

    for ax, sc in zip(axes, scenarios):
        ctx = build_evaluation_context(data, solar_scenario=sc)
        base_res = simulate_day(ctx["baseline_schedule"], data, solar_scenario=sc)
        ga_res = simulate_day(schedules_by_scenario[sc]["GA"], data, solar_scenario=sc)
        ma_res = simulate_day(schedules_by_scenario[sc]["MA"], data, solar_scenario=sc)
        solar = data[f"solar_{sc}"]["solar_generation_kw"].to_numpy()

        ax.fill_between(hours, solar, color=COLORS["solar"], alpha=0.22, label="Solar (kW)")
        ax.plot(hours, base_res["grid_import"], "--", color=COLORS["baseline"], linewidth=1.8, label=f"Baseline (Peak {base_res['peak_grid_load']:.2f} kW)")
        ax.plot(hours, ga_res["grid_import"], "-o", markersize=3.5, color=COLORS["GA"], linewidth=1.8, label=f"GA (Peak {ga_res['peak_grid_load']:.2f} kW)")
        ax.plot(hours, ma_res["grid_import"], "-s", markersize=3.5, color=COLORS["MA"], linewidth=2.0, label=f"MA (Peak {ma_res['peak_grid_load']:.2f} kW)")
        ax.set_title(f"{sc.capitalize()} Scenario", fontsize=12, fontweight="bold")
        ax.set_xlabel("Hour of Day")
        ax.set_xticks(range(0, 24, 3))
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right", fontsize=8.5)

    axes[0].set_ylabel("Grid Import Power (kW)", fontsize=11)
    fig.suptitle("Grid Load Profile Across Weather Scenarios (Baseline vs GA vs MA)", fontsize=14, fontweight="bold", y=1.02)
    return _finalize_figure(fig, save_path=save_path, close=close)


# Grouped bar charts: Total Cost ($) & Peak Grid Load (kW)
def plot_cost_and_peak_comparison(summary_df, scenarios=("sunny", "cloudy", "rainy"), save_path=None, close=True):
    panels = [
        {"title": "Total Daily Electricity Cost Comparison", "ylabel": "Total Cost ($)",
         "base": "baseline_cost", "mean": "mean_cost", "std": "std_cost", "fmt": "${:.2f}", "ylim_mult": 1.18},
        {"title": "Peak Grid Load Comparison", "ylabel": "Peak Grid Load (kW)",
         "base": "baseline_peak_kw", "mean": "mean_peak_kw", "std": "std_peak_kw", "fmt": "{:.2f}", "ylim_mult": 1.18},
    ]
    return _plot_metric_bars(summary_df, panels, scenarios=scenarios, save_path=save_path, close=close)


# Grouped bar charts: Cost Savings (%) & Peak Load Reduction (%)
def plot_savings_and_reduction(summary_df, scenarios=("sunny", "cloudy", "rainy"), save_path=None, close=True):
    panels = [
        {"title": "Electricity Cost Savings Over Baseline (%)", "ylabel": "Cost Savings (%)",
         "mean": "mean_cost_saving_pct", "std": "std_cost_saving_pct", "fmt": "{:.1f}%", "ylim_mult": 1.25},
        {"title": "Peak Load Reduction Over Baseline (%)", "ylabel": "Peak Reduction (%)",
         "mean": "mean_peak_reduction_pct", "std": "std_peak_reduction_pct", "fmt": "{:.1f}%", "ylim_mult": 1.20},
    ]
    return _plot_metric_bars(summary_df, panels, scenarios=scenarios, save_path=save_path, close=close)


# Grouped bar charts: Execution Time (s) & Unique Schedule Simulations
def plot_execution_time_comparison(summary_df, scenarios=("sunny", "cloudy", "rainy"), save_path=None, close=True):
    panels = [
        {"title": "Average Execution Time Comparison (Seconds)", "ylabel": "Execution Time (s)",
         "mean": "mean_seconds", "std": "std_seconds", "fmt": "{:.1f}s", "ylim_mult": 1.22},
        {"title": "Unique Schedule Simulations (GA vs MA)", "ylabel": "Unique Simulations",
         "mean": "mean_simulations", "std": "std_simulations", "fmt": "{:.0f}", "ylim_mult": 1.20},
    ]
    return _plot_metric_bars(summary_df, panels, scenarios=scenarios, save_path=save_path, close=close)


# 24-hour appliance operating timeline comparing Baseline, GA, and MA
def plot_appliance_schedule_gantt(data, ga_schedule, ma_schedule, solar_scenario="sunny", save_path=None, close=True):
    ctx = build_evaluation_context(data, solar_scenario=solar_scenario)
    shiftable = ctx["shiftable_appliances"].sort_values("appliance_id")
    appliance_names = list(shiftable["appliance_name"])
    id_to_row = {aid: idx for idx, aid in enumerate(shiftable["appliance_id"])}

    panels = [
        ("Before Optimization (Baseline)", ctx["baseline_schedule"], COLORS["baseline"]),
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
                ax.barh(y, math.ceil(run["duration_hours"]), left=int(run["start_hour"]), height=0.6, color=color, edgecolor="white")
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
    fig.suptitle(f"Shiftable Appliance Schedule Comparison - {solar_scenario.capitalize()} Weather", fontsize=14, fontweight="bold", y=1.02)
    return _finalize_figure(fig, save_path=save_path, close=close)


# Separate generation performance plot for GA or MA (Best & Mean Fitness)
def plot_single_algo_convergence(history, algo_name="GA", solar_scenario="sunny", save_path=None, close=True):
    fig, ax = plt.subplots(figsize=(9, 5))
    gens = np.arange(1, len(history["best_fitness"]) + 1)
    ax.plot(gens, history["best_fitness"], color=COLORS.get(algo_name, COLORS["MA"]), linewidth=2.2, label=f"{algo_name} Best Fitness")
    if "mean_fitness" in history and len(history["mean_fitness"]) == len(gens):
        ax.plot(gens, history["mean_fitness"], color=COLORS["accent"], linestyle="--", alpha=0.75, linewidth=1.6, label=f"{algo_name} Mean Fitness")
    ax.set_title(f"{algo_name} Performance Across Generations - {solar_scenario.capitalize()} Weather", fontsize=13, fontweight="bold")
    ax.set_xlabel("Generation", fontsize=11)
    ax.set_ylabel("Fitness (Lower is Better)", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=10)
    return _finalize_figure(fig, save_path=save_path, close=close)


# Combined convergence curve comparing GA vs MA best fitness across generations
def plot_convergence_comparison(ga_history, ma_history, solar_scenario="sunny", save_path=None, close=True):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(np.arange(1, len(ga_history["best_fitness"]) + 1), ga_history["best_fitness"], color=COLORS["GA"], linewidth=2, label="GA Best Fitness")
    ax.plot(np.arange(1, len(ma_history["best_fitness"]) + 1), ma_history["best_fitness"], color=COLORS["MA"], linewidth=2.2, label="MA Best Fitness")
    ax.set_title(f"Convergence Curve Comparison (GA vs MA) - {solar_scenario.capitalize()} Weather", fontsize=13, fontweight="bold")
    ax.set_xlabel("Generation", fontsize=11)
    ax.set_ylabel("Best Fitness (Lower is Better)", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=10.5)
    return _finalize_figure(fig, save_path=save_path, close=close)


# Plot how varying a parameter affects GA/MA performance (shows Mean ± Std only when multiple runs exist)
def plot_parameter_sensitivity(sensitivity_df, param_name, metric="fitness", save_path=None, close=True):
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
        y_vals, y_errs = grouped["mean"].to_numpy(), grouped["std"].to_numpy()
        color = COLORS.get(algo, COLORS["accent"])

        if bool((y_errs > 0).any()):
            ax.errorbar(x_labels, y_vals, yerr=y_errs, marker="o", capsize=4, linewidth=2.2, color=color, label=f"{algo} (Mean ± Std)")
        else:
            ax.plot(x_labels, y_vals, marker="o", markersize=7, linewidth=2.2, color=color, label=algo)

        for x_lbl, y_val in zip(x_labels, y_vals):
            ax.annotate(f"{y_val:.4f}", (x_lbl, y_val), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5, fontweight="bold")

    ax.set_title(f"Parameter Sensitivity: {param_name} vs {metric.capitalize()} (Lower is Better)", fontsize=13, fontweight="bold")
    ax.set_xlabel(param_name, fontsize=11)
    ax.set_ylabel(metric.capitalize(), fontsize=11)
    ax.margins(y=0.22)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=10)
    return _finalize_figure(fig, save_path=save_path, close=close)


# Plot 2x2 comparison of GA operator strategies (Selection, Initialization, Crossover, Mutation)
def plot_strategy_comparison(strategy_df, save_path=None, close=True):
    categories = [
        ("selection_method", "Selection Method", ["Tournament", "Roulette"]),
        ("initialization_method", "Initialization Method", ["Random", "Hybrid"]),
        ("crossover_method", "Crossover Method", ["Uniform", "One-Point", "Two-Point"]),
        ("mutation_method", "Mutation Method", ["Current", "Shift-Only", "Add/Remove"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))

    for ax, (cat_key, title, order) in zip(axes.flatten(), categories):
        sub = strategy_df[strategy_df["category"] == cat_key]
        if sub.empty:
            ax.set_visible(False)
            continue
        methods = [m for m in order if m in sub["method"].values]
        means = [sub[sub["method"] == m]["fitness"].mean() for m in methods]
        stds = [sub[sub["method"] == m]["fitness"].std(ddof=1) if len(sub[sub["method"] == m]) > 1 else 0.0 for m in methods]
        best_idx = int(np.argmin(means))
        bar_colors = [COLORS["MA"] if i == best_idx else COLORS["GA"] for i in range(len(methods))]

        bars = ax.bar(np.arange(len(methods)), means, width=0.5, yerr=stds, capsize=5, color=bar_colors)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel("Best Fitness (Lower is Better)", fontsize=10.5)
        ax.set_xticks(np.arange(len(methods)))
        ax.set_xticklabels(methods, fontsize=10.5)
        ax.set_ylim(0, max(m + s for m, s in zip(means, stds)) * 1.22)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        _add_bar_labels(ax, bars, yerrs=stds, fmt="{:.4f}")

    fig.legend(
        handles=[
            Patch(facecolor=COLORS["MA"], label="Selected Best Strategy (Mean ± Std)"),
            Patch(facecolor=COLORS["GA"], label="Tested Alternatives (Mean ± Std)"),
        ],
        loc="upper center", ncol=2, fontsize=10.5, bbox_to_anchor=(0.5, 0.99),
    )
    fig.suptitle("GA Operator Strategy Comparison (3 Seeds: 42, 123, 2026)", fontsize=14, fontweight="bold", y=1.04)
    return _finalize_figure(fig, save_path=save_path, close=close)


# Export all plots & summary CSV when run directly: python -m src.evaluation.visualization
def generate_all_plots(run_convergence=False):
    from src.data_uploader import load_data

    scenarios, seeds = ("sunny", "cloudy", "rainy"), (1, 2, 3, 4, 5)
    plots_dir = Path("results") / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    conv_csv = Path("results") / "convergence_history.csv"

    data = load_data()
    results_df = load_results_csv("results/results.csv", seeds=seeds)
    summary_df = build_comparison_summary(results_df, data, scenarios=scenarios)
    summary_df.to_csv(plots_dir / "comparison_summary.csv", index=False)
    print(summary_df.to_string(index=False))

    best_schedules = {
        sc: {
            "GA": load_saved_schedule(sc, "GA", get_best_seed(results_df, sc, "GA")),
            "MA": load_saved_schedule(sc, "MA", get_best_seed(results_df, sc, "MA")),
        }
        for sc in scenarios
    }

    if (Path("results") / "sensitivity.csv").exists():
        sens_df = pd.read_csv("results/sensitivity.csv")
        for param in sens_df["param_name"].unique():
            plot_parameter_sensitivity(sens_df, param_name=param, save_path=plots_dir / f"sensitivity_{param}.png")

    if (Path("results") / "strategy_comparison.csv").exists():
        plot_strategy_comparison(pd.read_csv("results/strategy_comparison.csv"), save_path=plots_dir / "strategy_comparison.png")

    if run_convergence:
        from src.models.genetic_algorithm import run_ga
        from src.models.ma import run_ma

        fixed_fn = lambda ev, *_: float(ev["fitness"])
        ctx = build_evaluation_context(data, solar_scenario="sunny")
        ga_res = run_ga(ctx, pop_size=50, generations=100, seed=42, fitness_function=fixed_fn, verbose=False)
        ma_res = run_ma(ctx, pop_size=50, generations=100, ls_rate=0.3, ls_radius=2, ls_mode="fast",
                        ls_relocate=True, ls_tiebreak=True, ls_adaptive=True, seed=42, fitness_function=fixed_fn, verbose=False)
        save_convergence_csv(ga_res["history"], ma_res["history"], conv_csv)

    if conv_csv.exists():
        ga_h, ma_h = load_convergence_csv(conv_csv)
        plot_single_algo_convergence(ga_h, "GA", "sunny", save_path=plots_dir / "convergence_GA_sunny.png")
        plot_single_algo_convergence(ma_h, "MA", "sunny", save_path=plots_dir / "convergence_MA_sunny.png")
        plot_convergence_comparison(ga_h, ma_h, "sunny", save_path=plots_dir / "convergence_comparison_sunny.png")

    for sc in scenarios:
        plot_appliance_schedule_gantt(data, best_schedules[sc]["GA"], best_schedules[sc]["MA"], sc, save_path=plots_dir / f"appliance_schedule_{sc}.png")
        plot_load_profile_comparison(data, best_schedules[sc]["GA"], best_schedules[sc]["MA"], sc, save_path=plots_dir / f"load_profile_{sc}.png")

    plot_all_scenarios_load_profiles(data, best_schedules, scenarios, save_path=plots_dir / "load_profiles_all_scenarios.png")
    plot_cost_and_peak_comparison(summary_df, scenarios, save_path=plots_dir / "cost_and_peak_comparison.png")
    plot_savings_and_reduction(summary_df, scenarios, save_path=plots_dir / "savings_and_peak_reduction.png")
    plot_execution_time_comparison(summary_df, scenarios, save_path=plots_dir / "execution_time_and_simulations.png")
    print("All plots and comparative results generated successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate all visualizations and comparative results.")
    parser.add_argument("--convergence", action="store_true", help="Re-run GA & MA once to update convergence_history.csv.")
    generate_all_plots(run_convergence=parser.parse_args().convergence)