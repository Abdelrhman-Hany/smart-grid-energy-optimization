import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.data_uploader import load_data
from src.evaluation.simulator import simulate_day
from src.evaluation.visualization import (
    COLORS,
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
)
from src.modeling.constraint_checker import check_hard_constraints
from src.modeling.fitness import build_evaluation_context
from src.models.genetic_algorithm import run_ga
from src.models.genetic_algorithm.a5_evaluation import evaluate_individual
from src.models.ma import run_ma


st.set_page_config(
    page_title="Smart Grid Energy Optimization (GA & MA)",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
        header[data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDeployButton"],
        [data-testid="stElementToolbar"],
        [data-testid="stHeaderActionElements"],
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stExpandSidebarButton"],
        [data-testid="collapsedControl"],
        [role="menu"],
        .gdg-menu,
        .gdg-context-menu,
        a.header-anchor,
        #MainMenu,
        footer {{
            display: none !important;
        }}
        .stApp {{
            background-color: #121317 !important;
            color: #f3f4f6 !important;
        }}
        .block-container {{
            padding-top: 1.25rem !important;
            padding-bottom: 2rem !important;
        }}
        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"][aria-expanded="false"],
        section[data-testid="stSidebar"][aria-expanded="true"] {{
            width: 265px !important;
            min-width: 265px !important;
            max-width: 265px !important;
            transform: none !important;
            margin-left: 0 !important;
            visibility: visible !important;
            display: flex !important;
            background-color: #1c1e24 !important;
            border-right: 1px solid #2e323d !important;
        }}
        section[data-testid="stSidebar"] > div {{
            padding-top: 1.2rem !important;
        }}
        section[data-testid="stSidebar"] button[kind="header"] {{
            display: none !important;
        }}
        .hero-banner {{
            background-color: {COLORS["MA"]};
            padding: 1.2rem 1.6rem;
            border-radius: 10px;
            color: #ffffff;
            margin-bottom: 1.15rem;
            border: 1px solid #3a68ab;
        }}
        .hero-banner h1 {{
            margin: 0;
            font-size: 1.5rem;
            font-weight: 700;
            color: #ffffff;
        }}
        .hero-banner p {{
            margin: 0.3rem 0 0 0;
            font-size: 0.92rem;
            color: #e5e7eb;
        }}
        .kpi-card {{
            background-color: #1c1e24;
            border: 1px solid #2e323d;
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            height: 100%;
        }}
        .kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            color: #9ca3af;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }}
        .kpi-value {{
            font-size: 1.35rem;
            font-weight: 700;
            color: #f9fafb;
            margin-bottom: 0.2rem;
        }}
        .kpi-sub {{
            font-size: 0.84rem;
            font-weight: 600;
        }}
        [data-testid="stImage"],
        [data-testid="stPyplot"] {{
            border-radius: 10px;
            overflow: hidden;
            border: 1px solid #2e323d;
        }}
        div.stButton > button[kind="primary"] {{
            background-color: {COLORS["GA"]};
            border-color: {COLORS["GA"]};
            color: #ffffff;
            font-weight: 600;
            border-radius: 8px;
        }}
        div.stButton > button[kind="primary"]:hover {{
            background-color: {COLORS["MA"]};
            border-color: {COLORS["MA"]};
            color: #ffffff;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


EDIT_COLS = [
    "appliance_name", "power_kw", "duration_hours", "cycle_type", "load_type",
    "earliest_start_hour", "latest_finish_hour", "max_daily_runs",
    "must_run_daily", "priority",
]

# Tuned project defaults used for live runs
LIVE_POP_SIZE = 30
LIVE_GENERATIONS = 30


def init_state():
    if "data" not in st.session_state:
        st.session_state["data"] = {k: v.copy(deep=True) for k, v in load_data().items()}
    if "live_results" not in st.session_state:
        st.session_state["live_results"] = None


def show_fig(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def kpi_card(label, value, sub="", color="#f3f4f6", border="#2e323d"):
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 4px solid {border};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub" style="color: {color};">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def rebuild_appliance_tables(edited_df):
    """Build clean temporary appliances & constraints DataFrames after add/remove/edit."""
    df = edited_df.dropna(subset=["appliance_name", "power_kw"], how="all").copy().reset_index(drop=True)
    df["appliance_id"] = np.arange(1, len(df) + 1)
    df["constraint_id"] = df["appliance_id"]
    df["allowed_days"] = "All"

    df["appliance_name"] = df["appliance_name"].fillna("New Appliance").astype(str).str.strip()
    df["power_kw"] = pd.to_numeric(df["power_kw"], errors="coerce").fillna(1.0)
    df["duration_hours"] = pd.to_numeric(df["duration_hours"], errors="coerce").fillna(1).astype(int)
    df["cycle_type"] = df["cycle_type"].fillna("uninterruptible")
    df["load_type"] = df["load_type"].fillna("shiftable")
    df["earliest_start_hour"] = pd.to_numeric(df["earliest_start_hour"], errors="coerce").fillna(8).astype(int)
    df["latest_finish_hour"] = pd.to_numeric(df["latest_finish_hour"], errors="coerce").fillna(22).astype(int)
    df["max_daily_runs"] = pd.to_numeric(df["max_daily_runs"], errors="coerce").fillna(1).astype(int)
    df["must_run_daily"] = df["must_run_daily"].fillna(True).astype(bool)
    df["priority"] = pd.to_numeric(df["priority"], errors="coerce").fillna(3).astype(int)

    appliances = df[["appliance_id", "appliance_name", "power_kw", "duration_hours", "cycle_type", "load_type"]].copy()
    constraints = df[[
        "constraint_id", "appliance_id", "earliest_start_hour", "latest_finish_hour",
        "allowed_days", "max_daily_runs", "must_run_daily", "priority",
    ]].copy()
    return appliances, constraints


def validate_data(data, scenario):
    merged = data["appliances"].merge(data["constraints"], on="appliance_id", how="left")
    shiftable = merged[merged["load_type"] == "shiftable"]
    if shiftable.empty:
        return "At least one shiftable appliance is required."

    for _, r in shiftable.iterrows():
        name = r["appliance_name"] or f"Appliance {r['appliance_id']}"
        e, l = int(r["earliest_start_hour"]), int(r["latest_finish_hour"])
        d, p = math.ceil(float(r["duration_hours"])), float(r["power_kw"])
        if p < 0:
            return f"{name}: Power (kW) cannot be negative."
        if d < 1 or not (0 <= e < l <= 24) or (l - e) < d:
            return f"{name}: Invalid window ({e}h-{l}h) for duration {d}h."

    if len(data["elect_prices"]) != 24 or len(data[f"solar_{scenario}"]) != 24:
        return "Prices and solar profiles must each have 24 hourly rows."
    return None


def plot_single_algo(data, schedule, label, color, scenario):
    """24-hour load profile & Gantt for single-algorithm mode (GA Only or MA Only)."""
    ctx = build_evaluation_context(data, solar_scenario=scenario)
    base_res = simulate_day(ctx["baseline_schedule"], data, solar_scenario=scenario)
    opt_res = simulate_day(schedule, data, solar_scenario=scenario)

    hours = np.arange(24)
    solar = data[f"solar_{scenario}"]["solar_generation_kw"].to_numpy()
    fig1, ax = plt.subplots(figsize=(12, 4.5))
    ax.fill_between(hours, solar, color=COLORS["solar"], alpha=0.22, label="Solar (kW)")
    ax.plot(hours, base_res["grid_import"], "--^", color=COLORS["baseline"], linewidth=2,
            label=f"Baseline (Peak {base_res['peak_grid_load']:.2f} kW, ${base_res['total_cost']:.2f})")
    ax.plot(hours, opt_res["grid_import"], "-o", color=color, linewidth=2.2,
            label=f"{label} (Peak {opt_res['peak_grid_load']:.2f} kW, ${opt_res['total_cost']:.2f})")
    ax.set_title(f"24-Hour Grid Load Profile - Baseline vs {label} ({scenario.capitalize()})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Power (kW)")
    ax.set_xticks(hours)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right")
    plt.tight_layout()

    shiftable = ctx["shiftable_appliances"].sort_values("appliance_id")
    id_to_row = {aid: i for i, aid in enumerate(shiftable["appliance_id"])}
    fig2, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    for g_ax, (title, sched, c) in zip(axes, [("Baseline", ctx["baseline_schedule"], COLORS["baseline"]), (label, schedule, color)]):
        g_ax.axvspan(10, 15, color=COLORS["solar"], alpha=0.14, label="Peak Solar (10-15h)")
        g_ax.axvspan(18, 22, color=COLORS["price"], alpha=0.12, label="Peak Tariff (18-22h)")
        for _, run in sched.iterrows():
            if run["appliance_id"] not in id_to_row:
                continue
            y = id_to_row[run["appliance_id"]]
            if run["cycle_type"] == "uninterruptible":
                g_ax.barh(y, math.ceil(run["duration_hours"]), left=int(run["start_hour"]), height=0.6, color=c, edgecolor="white")
            else:
                for h in run["operating_hours"]:
                    g_ax.barh(y, 1, left=int(h), height=0.6, color=c, edgecolor="white")
        g_ax.set_title(title, fontsize=11.5, fontweight="bold")
        g_ax.set_xlabel("Hour of Day")
        g_ax.set_xlim(0, 24)
        g_ax.set_xticks(range(0, 25, 4))
        g_ax.grid(True, axis="x", linestyle=":", alpha=0.5)
        g_ax.legend(loc="lower left", fontsize=8)
    axes[0].set_yticks(range(len(shiftable)))
    axes[0].set_yticklabels(list(shiftable["appliance_name"]), fontsize=9.5)
    axes[0].invert_yaxis()
    plt.tight_layout()
    return fig1, fig2


def format_schedule(schedule):
    df = schedule.copy()
    df["Active Hours"] = df.apply(
        lambda r: (
            f"{int(r['start_hour']):02d}:00 - {int(r['start_hour']) + math.ceil(r['duration_hours']):02d}:00"
            if r["cycle_type"] == "uninterruptible"
            else ", ".join(f"{int(h):02d}:00" for h in r["operating_hours"])
        ),
        axis=1,
    )
    return df[["appliance_id", "appliance_name", "cycle_type", "duration_hours", "Active Hours"]].rename(
        columns={"appliance_id": "ID", "appliance_name": "Appliance", "cycle_type": "Cycle Type", "duration_hours": "Duration (h)"}
    )


def main():
    init_state()

    st.markdown(
        """
        <div class="hero-banner">
            <h1>Smart Grid Energy Load Balancing - GA &amp; MA Optimizer</h1>
            <p>Demand Side Management over 24 hours with dynamic Time-of-Use pricing and solar generation</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # SIDEBAR: Only essential problem inputs
    with st.sidebar:
        st.subheader("Controls", anchor=False)
        scenario = st.selectbox(
            "Weather Scenario",
            ["sunny", "cloudy", "rainy"],
            format_func=lambda s: {"sunny": "Sunny (4.16 kW peak)", "cloudy": "Cloudy (1.54 kW peak)", "rainy": "Rainy (0.80 kW peak)"}[s],
        )
        run_mode = st.radio("Algorithm Mode", ["Compare GA vs MA", "GA Only", "MA Only"], index=0)
        run_clicked = st.button("Run Optimization", type="primary", use_container_width=True)

    if run_clicked:
        data = st.session_state["data"]
        err = validate_data(data, scenario)
        if err:
            st.error(f"Invalid input data: {err}")
        else:
            try:
                ctx = build_evaluation_context(data, solar_scenario=scenario)
                bundle = {"scenario": scenario, "context": ctx, "GA": None, "MA": None}
                with st.spinner(f"Running {run_mode} for '{scenario}' scenario..."):
                    if run_mode in ("Compare GA vs MA", "GA Only"):
                        t0 = time.time()
                        out = run_ga(ctx, pop_size=LIVE_POP_SIZE, generations=LIVE_GENERATIONS, seed=42, verbose=False)
                        bundle["GA"] = {
                            "raw": out,
                            "fixed_eval": evaluate_individual(out["best_individual"], out["space"], ctx, {}),
                            "violations": check_hard_constraints(out["best_schedule"], ctx),
                            "seconds": time.time() - t0,
                        }
                    if run_mode in ("Compare GA vs MA", "MA Only"):
                        t0 = time.time()
                        out = run_ma(ctx, pop_size=LIVE_POP_SIZE, generations=LIVE_GENERATIONS, seed=42, verbose=False)
                        bundle["MA"] = {
                            "raw": out,
                            "fixed_eval": evaluate_individual(out["best_individual"], out["space"], ctx, {}),
                            "violations": check_hard_constraints(out["best_schedule"], ctx),
                            "seconds": time.time() - t0,
                        }
                st.session_state["live_results"] = bundle
                st.success("Optimization complete. Open 'Live Results' or 'Convergence Curves' to view the updated plots.")
            except Exception as exc:
                st.error(f"Error during optimization: {exc}")

    tab_inputs, tab_live, tab_conv, tab_bench = st.tabs([
        "Inputs & Constraints", "Live Results", "Convergence Curves", "Benchmark & Sensitivity",
    ])

    # TAB 1: Inputs & Constraints (Add / Remove / Edit in temporary session memory)
    with tab_inputs:
        st.subheader("Appliances, Constraints, Prices & Solar Profile", anchor=False)
        st.caption("Edit cells, add a new appliance at the bottom row, or check a row on the left and press Delete to remove it. Original CSV files are never modified.")

        data = st.session_state["data"]
        merged = data["appliances"].merge(data["constraints"], on="appliance_id", how="left")[EDIT_COLS]

        edited = st.data_editor(
            merged,
            use_container_width=True,
            hide_index=True,
            num_rows="dynamic",
            column_config={
                "appliance_name": st.column_config.TextColumn("Appliance", required=True),
                "power_kw": st.column_config.NumberColumn("Power (kW)", min_value=0.0, step=0.05, format="%.2f", default=1.0),
                "duration_hours": st.column_config.NumberColumn("Duration (h)", min_value=1, max_value=24, step=1, default=1),
                "cycle_type": st.column_config.SelectboxColumn("Cycle Type", options=["uninterruptible", "interruptible"], default="uninterruptible"),
                "load_type": st.column_config.SelectboxColumn("Load Type", options=["shiftable", "fixed"], default="shiftable"),
                "earliest_start_hour": st.column_config.NumberColumn("Earliest Start", min_value=0, max_value=23, step=1, default=8),
                "latest_finish_hour": st.column_config.NumberColumn("Latest Finish", min_value=1, max_value=24, step=1, default=22),
                "max_daily_runs": st.column_config.NumberColumn("Max Runs/Day", min_value=1, max_value=5, step=1, default=1),
                "must_run_daily": st.column_config.CheckboxColumn("Must Run Daily", default=True),
                "priority": st.column_config.NumberColumn("Priority (1-5)", min_value=1, max_value=5, step=1, default=3),
            },
            key="editor_appliances",
        )
        apps_df, cons_df = rebuild_appliance_tables(edited)
        st.session_state["data"]["appliances"] = apps_df
        st.session_state["data"]["constraints"] = cons_df

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("##### Electricity Prices ($/kWh)")
            st.session_state["data"]["elect_prices"] = st.data_editor(
                data["elect_prices"], use_container_width=True, hide_index=True, height=300, disabled=["hour"],
                column_config={"price_per_kwh": st.column_config.NumberColumn("Price ($/kWh)", min_value=0.0, step=0.01, format="%.2f")},
                key="editor_prices",
            )
        with c_right:
            st.markdown(f"##### Solar Generation - {scenario.capitalize()} (kW)")
            solar_key = f"solar_{scenario}"
            st.session_state["data"][solar_key] = st.data_editor(
                data[solar_key], use_container_width=True, hide_index=True, height=300, disabled=["hour", "weather_state"],
                column_config={"solar_generation_kw": st.column_config.NumberColumn("Solar (kW)", min_value=0.0, step=0.1, format="%.2f")},
                key=f"editor_{solar_key}",
            )

    # TAB 2: Live Results
    with tab_live:
        live = st.session_state["live_results"]
        if live is None:
            st.info("Click Run Optimization in the sidebar to view live results and charts.")
        else:
            sc, ctx, ga_info, ma_info = live["scenario"], live["context"], live["GA"], live["MA"]
            base_cost, base_peak = ctx["baseline_cost"], ctx["baseline_peak"]

            st.subheader(f"Results - {sc.capitalize()} Scenario", anchor=False)
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                kpi_card("Baseline (Before)", f"${base_cost:.2f} | {base_peak:.2f} kW", "Fitness: 1.0000", "#fda4af", COLORS["baseline"])
            with k2:
                if ga_info:
                    ev = ga_info["fixed_eval"]
                    kpi_card("Genetic Algorithm (GA)", f"${ev['total_cost']:.2f} | {ev['peak_grid_load']:.2f} kW",
                             f"Cost -{(1 - ev['total_cost']/base_cost)*100:.1f}% | Peak -{(1 - ev['peak_grid_load']/base_peak)*100:.1f}% | Fit {ev['fitness']:.4f}",
                             "#c4b5fd", COLORS["GA"])
                else:
                    kpi_card("Genetic Algorithm (GA)", "Not Run", "Mode: MA Only", "#9ca3af")
            with k3:
                if ma_info:
                    ev = ma_info["fixed_eval"]
                    kpi_card("Memetic Algorithm (MA)", f"${ev['total_cost']:.2f} | {ev['peak_grid_load']:.2f} kW",
                             f"Cost -{(1 - ev['total_cost']/base_cost)*100:.1f}% | Peak -{(1 - ev['peak_grid_load']/base_peak)*100:.1f}% | Fit {ev['fitness']:.4f}",
                             "#93c5fd", COLORS["MA"])
                else:
                    kpi_card("Memetic Algorithm (MA)", "Not Run", "Mode: GA Only", "#9ca3af")
            with k4:
                times = ([f"GA: {ga_info['seconds']:.1f}s"] if ga_info else []) + ([f"MA: {ma_info['seconds']:.1f}s"] if ma_info else [])
                total_v = (len(ga_info["violations"]) if ga_info else 0) + (len(ma_info["violations"]) if ma_info else 0)
                kpi_card("Feasibility & Time", "0 Violations (Valid)" if total_v == 0 else f"{total_v} Violations",
                         " | ".join(times), "#86efac" if total_v == 0 else "#fca5a5", COLORS["solar"])

            st.markdown("")
            data = st.session_state["data"]
            if ga_info and ma_info:
                show_fig(plot_load_profile_comparison(data, ga_info["raw"]["best_schedule"], ma_info["raw"]["best_schedule"], solar_scenario=sc, close=False))
                show_fig(plot_appliance_schedule_gantt(data, ga_info["raw"]["best_schedule"], ma_info["raw"]["best_schedule"], solar_scenario=sc, close=False))
            elif ga_info:
                for f in plot_single_algo(data, ga_info["raw"]["best_schedule"], "GA", COLORS["GA"], sc):
                    show_fig(f)
            elif ma_info:
                for f in plot_single_algo(data, ma_info["raw"]["best_schedule"], "MA", COLORS["MA"], sc):
                    show_fig(f)

            st.markdown("#### Optimized Appliance Schedules")
            st_base, st_ga, st_ma = st.tabs(["Baseline Schedule", "GA Best Schedule", "MA Best Schedule"])
            with st_base:
                st.dataframe(format_schedule(ctx["baseline_schedule"]), use_container_width=True, hide_index=True)
            with st_ga:
                if ga_info:
                    st.dataframe(format_schedule(ga_info["raw"]["best_schedule"]), use_container_width=True, hide_index=True)
                else:
                    st.info("GA was not run in this mode.")
            with st_ma:
                if ma_info:
                    st.dataframe(format_schedule(ma_info["raw"]["best_schedule"]), use_container_width=True, hide_index=True)
                else:
                    st.info("MA was not run in this mode.")

    # TAB 3: Convergence Curves
    with tab_conv:
        live = st.session_state["live_results"]
        if live is None:
            st.info("Run an optimization from the sidebar to display generation convergence curves.")
        else:
            sc, ga_info, ma_info = live["scenario"], live["GA"], live["MA"]
            st.subheader(f"Generation Performance - {sc.capitalize()} Scenario", anchor=False)
            c1, c2 = st.columns(2)
            with c1:
                if ga_info:
                    show_fig(plot_single_algo_convergence(ga_info["raw"]["history"], algo_name="GA", solar_scenario=sc, close=False))
                else:
                    st.info("GA was not executed.")
            with c2:
                if ma_info:
                    show_fig(plot_single_algo_convergence(ma_info["raw"]["history"], algo_name="MA", solar_scenario=sc, close=False))
                else:
                    st.info("MA was not executed.")
            if ga_info and ma_info:
                show_fig(plot_convergence_comparison(ga_info["raw"]["history"], ma_info["raw"]["history"], solar_scenario=sc, close=False))

    # TAB 4: Saved Benchmark & Sensitivity (All Project Experiments — Instant Load)
    with tab_bench:
        st.subheader("Saved Benchmark Results (5 Seeds x 3 Weather Scenarios)", anchor=False)
        results_path = Path("results") / "results.csv"
        if not results_path.exists():
            st.warning("results/results.csv not found.")
        else:
            raw_data = load_data()
            results_df = load_results_csv(results_path, seeds=(1, 2, 3, 4, 5))
            summary_df = build_comparison_summary(results_df, raw_data, scenarios=("sunny", "cloudy", "rainy"))
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            b1, b2 = st.columns(2)
            with b1:
                show_fig(plot_cost_and_peak_comparison(summary_df, close=False))
            with b2:
                show_fig(plot_savings_and_reduction(summary_df, close=False))
            show_fig(plot_execution_time_comparison(summary_df, close=False))

            try:
                best_schedules = {
                    sc: {
                        "GA": load_saved_schedule(sc, "GA", get_best_seed(results_df, sc, "GA")),
                        "MA": load_saved_schedule(sc, "MA", get_best_seed(results_df, sc, "MA")),
                    }
                    for sc in ("sunny", "cloudy", "rainy")
                }
                st.markdown("#### 24-Hour Grid Load Profiles (Before vs GA vs MA)")
                show_fig(plot_all_scenarios_load_profiles(raw_data, best_schedules, close=False))
                for col, sc in zip(st.columns(3), ("sunny", "cloudy", "rainy")):
                    with col:
                        show_fig(plot_load_profile_comparison(raw_data, best_schedules[sc]["GA"], best_schedules[sc]["MA"], solar_scenario=sc, close=False))

                st.markdown("#### Shiftable Appliance Schedule Timelines (Gantt)")
                for sc in ("sunny", "cloudy", "rainy"):
                    show_fig(plot_appliance_schedule_gantt(raw_data, best_schedules[sc]["GA"], best_schedules[sc]["MA"], solar_scenario=sc, close=False))
            except Exception as exc:
                st.warning(f"Could not load saved schedules: {exc}")

            conv_path = Path("results") / "convergence_history.csv"
            if conv_path.exists():
                st.markdown("#### Saved Convergence Curves (Sunny, 100 Generations)")
                ga_h, ma_h = load_convergence_csv(conv_path)
                cc1, cc2 = st.columns(2)
                with cc1:
                    show_fig(plot_single_algo_convergence(ga_h, algo_name="GA", solar_scenario="sunny", close=False))
                with cc2:
                    show_fig(plot_single_algo_convergence(ma_h, algo_name="MA", solar_scenario="sunny", close=False))
                show_fig(plot_convergence_comparison(ga_h, ma_h, solar_scenario="sunny", close=False))

            strat_path = Path("results") / "strategy_comparison.csv"
            if strat_path.exists():
                st.markdown("#### GA Operator Strategy Comparison (Saved Experiments)")
                strat_df = pd.read_csv(strat_path)
                strat_summary = (
                    strat_df.groupby(["category", "method"], sort=False)["fitness"]
                    .agg(Mean_Fitness="mean", Std_Fitness="std")
                    .reset_index()
                )
                strat_summary["Mean_Fitness"] = strat_summary["Mean_Fitness"].round(4)
                strat_summary["Std_Fitness"] = strat_summary["Std_Fitness"].round(4)
                st.dataframe(strat_summary, use_container_width=True, hide_index=True)
                show_fig(plot_strategy_comparison(strat_df, close=False))

            sens_path = Path("results") / "sensitivity.csv"
            if sens_path.exists():
                st.markdown("#### Hyperparameter Sensitivity Analysis (Saved Experiments)")
                sens_df = pd.read_csv(sens_path)
                st.dataframe(sens_df[["param_name", "param_value", "algo", "fitness"]], use_container_width=True, hide_index=True)
                params = sens_df["param_name"].unique().tolist()
                for row_params in (params[:3], params[3:6]):
                    if row_params:
                        for col, param in zip(st.columns(3), row_params):
                            with col:
                                show_fig(plot_parameter_sensitivity(sens_df, param_name=param, metric="fitness", close=False))


if __name__ == "__main__":
    main()