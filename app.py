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
        /* Hide top header, deploy, menu, footer, and table/chart hover toolbars */
        header[data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDeployButton"],
        [data-testid="stElementToolbar"],
        /* Hide the popup menu shown from dataframe column headers. */
        [role="menu"],
        .gdg-menu,
        .gdg-context-menu,
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stExpandSidebarButton"],
        [data-testid="collapsedControl"],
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
        /* Keep sidebar permanently open and compact */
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
        /* Solid header box (no gradient) */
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


APPLIANCE_COLS = [
    "appliance_id", "appliance_name", "power_kw",
    "duration_hours", "cycle_type", "load_type",
]
CONSTRAINT_COLS = [
    "constraint_id", "appliance_id", "earliest_start_hour",
    "latest_finish_hour", "allowed_days", "max_daily_runs",
    "must_run_daily", "priority",
]


def _copy_dataset(raw):
    return {k: v.copy(deep=True) for k, v in raw.items()}


def init_session_state():
    if "data" not in st.session_state:
        st.session_state["data"] = _copy_dataset(load_data())
    if "live_results" not in st.session_state:
        st.session_state["live_results"] = None


def render_kpi_card(label, value, subtext="", accent_color="#f3f4f6", border_color="#2e323d"):
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 4px solid {border_color};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub" style="color: {accent_color};">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_fig(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def validate_user_data(data, scenario):
    """Validate user-edited tables before running the optimizer."""
    merged = data["appliances"].merge(data["constraints"], on="appliance_id", how="left")
    shiftable = merged[merged["load_type"] == "shiftable"]

    if shiftable.empty:
        return "At least one shiftable appliance is required."

    for _, row in shiftable.iterrows():
        name = row["appliance_name"]
        earliest = int(row["earliest_start_hour"])
        latest = int(row["latest_finish_hour"])
        duration = math.ceil(float(row["duration_hours"]))
        power = float(row["power_kw"])

        if power < 0:
            return f"{name}: Power (kW) cannot be negative."
        if duration < 1:
            return f"{name}: Duration must be at least 1 hour."
        if not (0 <= earliest < latest <= 24):
            return f"{name}: Time window must satisfy 0 <= earliest_start < latest_finish <= 24."
        if (latest - earliest) < duration:
            return (
                f"{name}: Available window ({earliest}h-{latest}h) is shorter than "
                f"duration ({duration}h)."
            )

    if len(data["elect_prices"]) != 24:
        return "Electricity prices must contain exactly 24 hourly rows."
    if len(data[f"solar_{scenario}"]) != 24:
        return f"Solar generation ({scenario}) must contain exactly 24 hourly rows."

    return None


def plot_single_run_profile(data, schedule, algo_label, algo_color, solar_scenario):
    """Load profile comparison for Baseline vs a single selected algorithm."""
    context = build_evaluation_context(data, solar_scenario=solar_scenario)
    base_res = simulate_day(context["baseline_schedule"], data, solar_scenario=solar_scenario)
    opt_res = simulate_day(schedule, data, solar_scenario=solar_scenario)

    hours = np.arange(24)
    solar = data[f"solar_{solar_scenario}"]["solar_generation_kw"].to_numpy()
    prices = data["elect_prices"]["price_per_kwh"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    ax1.fill_between(hours, solar, color=COLORS["solar"], alpha=0.22, label="Solar Generation (kW)")
    ax1.plot(
        hours, base_res["grid_import"], "--^", linewidth=2, color=COLORS["baseline"],
        label=f"Baseline (Peak: {base_res['peak_grid_load']:.2f} kW, Cost: ${base_res['total_cost']:.2f})",
    )
    ax1.plot(
        hours, opt_res["grid_import"], "-o", linewidth=2.2, color=algo_color,
        label=f"{algo_label} (Peak: {opt_res['peak_grid_load']:.2f} kW, Cost: ${opt_res['total_cost']:.2f})",
    )
    ax1.set_title(
        f"24-Hour Grid Load Profile - Baseline vs {algo_label} ({solar_scenario.capitalize()})",
        fontsize=13, fontweight="bold",
    )
    ax1.set_ylabel("Power (kW)", fontsize=11)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=9.5)

    width = 0.35
    ax2.bar(hours - width / 2, base_res["hourly_cost"], width=width, color=COLORS["baseline"], alpha=0.8, label="Baseline Hourly Cost ($)")
    ax2.bar(hours + width / 2, opt_res["hourly_cost"], width=width, color=algo_color, alpha=0.85, label=f"{algo_label} Hourly Cost ($)")
    ax2.set_ylabel("Hourly Cost ($)", fontsize=11)
    ax2.set_xlabel("Hour of Day", fontsize=11)
    ax2.set_xticks(hours)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)

    ax2_price = ax2.twinx()
    ax2_price.step(hours, prices, where="mid", color=COLORS["price"], linewidth=2, linestyle="-.", label="Electricity Price ($/kWh)")
    ax2_price.set_ylabel("Price ($/kWh)", fontsize=11, color=COLORS["price"])
    ax2_price.tick_params(axis="y", labelcolor=COLORS["price"])

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_price.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.5, ncol=2)

    plt.tight_layout()
    return fig


def plot_single_run_gantt(data, schedule, algo_label, algo_color, solar_scenario):
    """24-hour appliance schedule Gantt comparing Baseline vs a single algorithm."""
    context = build_evaluation_context(data, solar_scenario=solar_scenario)
    shiftable = context["shiftable_appliances"].sort_values("appliance_id")
    appliance_ids = list(shiftable["appliance_id"])
    appliance_names = list(shiftable["appliance_name"])
    id_to_row = {aid: idx for idx, aid in enumerate(appliance_ids)}

    panels = [
        ("Before Optimization (Baseline)", context["baseline_schedule"], COLORS["baseline"]),
        (f"After {algo_label}", schedule, algo_color),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)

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
    fig.suptitle(
        f"Shiftable Appliance Schedule - Baseline vs {algo_label} ({solar_scenario.capitalize()})",
        fontsize=13.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    return fig


def format_schedule_for_display(schedule):
    """Format schedule DataFrame into a clean, readable table."""
    disp = schedule.copy()
    disp["Active Hours"] = disp.apply(
        lambda r: (
            f"{int(r['start_hour']):02d}:00 - {int(r['start_hour']) + math.ceil(r['duration_hours']):02d}:00"
            if r["cycle_type"] == "uninterruptible"
            else ", ".join(f"{int(h):02d}:00" for h in r["operating_hours"])
        ),
        axis=1,
    )
    cols = ["appliance_id", "appliance_name", "cycle_type", "duration_hours", "Active Hours"]
    return disp[cols].rename(
        columns={
            "appliance_id": "ID",
            "appliance_name": "Appliance",
            "cycle_type": "Cycle Type",
            "duration_hours": "Duration (h)",
        }
    )


def main():
    init_session_state()

    st.markdown(
        """
        <div class="hero-banner">
            <h1>Smart Grid Energy Load Balancing - GA &amp; MA Optimizer</h1>
            <p>Demand Side Management over 24 hours with dynamic Time-of-Use pricing and solar generation</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # SIDEBAR: Simple Essential Controls
    with st.sidebar:
        st.subheader("Controls", anchor=False)

        scenario = st.selectbox(
            "Weather Scenario",
            options=["sunny", "cloudy", "rainy"],
            format_func=lambda s: {
                "sunny": "Sunny (4.16 kW peak)",
                "cloudy": "Cloudy (1.54 kW peak)",
                "rainy": "Rainy (0.80 kW peak)",
            }[s],
        )

        run_mode = st.radio(
            "Algorithm Mode",
            options=["Compare GA vs MA", "GA Only", "MA Only"],
            index=0,
        )

        pop_size = st.slider("Population Size", min_value=20, max_value=120, value=30, step=10)
        generations = st.slider("Generations", min_value=20, max_value=120, value=40, step=10)
        crossover_rate = st.slider("Crossover Rate", min_value=0.50, max_value=1.00, value=0.95, step=0.05)
        mutation_rate = st.slider("Mutation Rate", min_value=0.05, max_value=0.50, value=0.25, step=0.05)

        ls_rate = 0.30
        if run_mode != "GA Only":
            ls_rate = st.slider("Local Search Rate (MA)", min_value=0.00, max_value=1.00, value=0.30, step=0.05)

        seed = st.number_input("Seed", min_value=1, max_value=9999, value=42, step=1)

        run_clicked = st.button("Run Optimization", type="primary", use_container_width=True)

    # RUN OPTIMIZATION

    if run_clicked:
        data = st.session_state["data"]
        err = validate_user_data(data, scenario)
        if err:
            st.error(f"Invalid input data: {err}")
        else:
            try:
                context = build_evaluation_context(data, solar_scenario=scenario)
                res_bundle = {
                    "scenario": scenario,
                    "mode": run_mode,
                    "context": context,
                    "GA": None,
                    "MA": None,
                }

                with st.spinner(f"Running {run_mode} for '{scenario}' scenario..."):
                    if run_mode in ("Compare GA vs MA", "GA Only"):
                        t0 = time.time()
                        ga_out = run_ga(
                            context,
                            pop_size=pop_size,
                            generations=generations,
                            crossover_rate=crossover_rate,
                            mutation_rate=mutation_rate,
                            seed=int(seed),
                            verbose=False,
                        )
                        ga_time = time.time() - t0
                        ga_fixed = evaluate_individual(ga_out["best_individual"], ga_out["space"], context, {})
                        ga_violations = check_hard_constraints(ga_out["best_schedule"], context)
                        res_bundle["GA"] = {
                            "raw": ga_out,
                            "fixed_eval": ga_fixed,
                            "violations": ga_violations,
                            "seconds": ga_time,
                        }

                    if run_mode in ("Compare GA vs MA", "MA Only"):
                        t0 = time.time()
                        ma_out = run_ma(
                            context,
                            pop_size=pop_size,
                            generations=generations,
                            crossover_rate=crossover_rate,
                            mutation_rate=mutation_rate,
                            ls_rate=ls_rate,
                            seed=int(seed),
                            verbose=False,
                        )
                        ma_time = time.time() - t0
                        ma_fixed = evaluate_individual(ma_out["best_individual"], ma_out["space"], context, {})
                        ma_violations = check_hard_constraints(ma_out["best_schedule"], context)
                        res_bundle["MA"] = {
                            "raw": ma_out,
                            "fixed_eval": ma_fixed,
                            "violations": ma_violations,
                            "seconds": ma_time,
                        }

                st.session_state["live_results"] = res_bundle
                st.success("Optimization complete. Open 'Live Results' or 'Convergence Curves' to inspect the output.")
            except Exception as exc:
                st.error(f"Error during optimization: {exc}")

    # MAIN TABS
    tab_inputs, tab_live, tab_conv, tab_bench = st.tabs([
        "Inputs & Constraints",
        "Live Results",
        "Convergence Curves",
        "Benchmark & Sensitivity",
    ])

    # TAB 1: Inputs & Constraints
    with tab_inputs:
        st.subheader("Appliances, Constraints, Prices & Solar Profile", anchor=False)
        st.caption("Edit values directly in the tables below, then click Run Optimization in the sidebar.")

        data = st.session_state["data"]
        merged_app = data["appliances"].merge(data["constraints"], on="appliance_id", how="left")

        edited_merged = st.data_editor(
            merged_app,
            use_container_width=True,
            hide_index=True,
            disabled=["appliance_id", "constraint_id", "appliance_name", "allowed_days"],
            column_config={
                "power_kw": st.column_config.NumberColumn("Power (kW)", min_value=0.0, step=0.05, format="%.2f"),
                "duration_hours": st.column_config.NumberColumn("Duration (h)", min_value=1, max_value=24, step=1),
                "cycle_type": st.column_config.SelectboxColumn("Cycle Type", options=["uninterruptible", "interruptible"]),
                "load_type": st.column_config.SelectboxColumn("Load Type", options=["shiftable", "fixed"]),
                "earliest_start_hour": st.column_config.NumberColumn("Earliest Start", min_value=0, max_value=23, step=1),
                "latest_finish_hour": st.column_config.NumberColumn("Latest Finish", min_value=1, max_value=24, step=1),
                "max_daily_runs": st.column_config.NumberColumn("Max Runs/Day", min_value=1, max_value=5, step=1),
                "must_run_daily": st.column_config.CheckboxColumn("Must Run Daily"),
                "priority": st.column_config.NumberColumn("Priority (1-5)", min_value=1, max_value=5, step=1),
            },
            key="editor_appliances",
        )
        st.session_state["data"]["appliances"] = edited_merged[APPLIANCE_COLS].copy()
        st.session_state["data"]["constraints"] = edited_merged[CONSTRAINT_COLS].copy()

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("##### Electricity Prices ($/kWh)", anchors=False)
            edited_prices = st.data_editor(
                data["elect_prices"],
                use_container_width=True,
                hide_index=True,
                height=300,
                disabled=["hour"],
                column_config={
                    "price_per_kwh": st.column_config.NumberColumn("Price ($/kWh)", min_value=0.0, step=0.01, format="%.2f")
                },
                key="editor_prices",
            )
            st.session_state["data"]["elect_prices"] = edited_prices

        with c_right:
            st.markdown(f"##### Solar Generation - {scenario.capitalize()} (kW)", anchors=False)
            solar_key = f"solar_{scenario}"
            edited_solar = st.data_editor(
                data[solar_key],
                use_container_width=True,
                hide_index=True,
                height=300,
                disabled=["hour", "weather_state"],
                column_config={
                    "solar_generation_kw": st.column_config.NumberColumn("Solar (kW)", min_value=0.0, step=0.1, format="%.2f")
                },
                key=f"editor_{solar_key}",
            )
            st.session_state["data"][solar_key] = edited_solar

    # TAB 2: Live Results
    with tab_live:
        live = st.session_state["live_results"]
        if live is None:
            st.info("Click Run Optimization in the sidebar to view live results and charts.")
        else:
            sc = live["scenario"]
            ctx = live["context"]
            base_cost = ctx["baseline_cost"]
            base_peak = ctx["baseline_peak"]
            ga_info = live["GA"]
            ma_info = live["MA"]

            st.subheader(f"Results - {sc.capitalize()} Scenario", anchor=False)

            kpi_cols = st.columns(4)
            with kpi_cols[0]:
                render_kpi_card(
                    "Baseline (Before)",
                    f"${base_cost:.2f} | {base_peak:.2f} kW",
                    "Fitness: 1.0000 (Reference)",
                    accent_color="#fda4af",
                    border_color=COLORS["baseline"],
                )

            with kpi_cols[1]:
                if ga_info:
                    ev = ga_info["fixed_eval"]
                    cs = (1 - ev["total_cost"] / base_cost) * 100
                    pr = (1 - ev["peak_grid_load"] / base_peak) * 100
                    render_kpi_card(
                        "Genetic Algorithm (GA)",
                        f"${ev['total_cost']:.2f} | {ev['peak_grid_load']:.2f} kW",
                        f"Cost -{cs:.1f}% | Peak -{pr:.1f}% | Fit {ev['fitness']:.4f}",
                        accent_color="#c4b5fd",
                        border_color=COLORS["GA"],
                    )
                else:
                    render_kpi_card("Genetic Algorithm (GA)", "Not Run", "Mode set to MA Only", "#9ca3af")

            with kpi_cols[2]:
                if ma_info:
                    ev = ma_info["fixed_eval"]
                    cs = (1 - ev["total_cost"] / base_cost) * 100
                    pr = (1 - ev["peak_grid_load"] / base_peak) * 100
                    render_kpi_card(
                        "Memetic Algorithm (MA)",
                        f"${ev['total_cost']:.2f} | {ev['peak_grid_load']:.2f} kW",
                        f"Cost -{cs:.1f}% | Peak -{pr:.1f}% | Fit {ev['fitness']:.4f}",
                        accent_color="#93c5fd",
                        border_color=COLORS["MA"],
                    )
                else:
                    render_kpi_card("Memetic Algorithm (MA)", "Not Run", "Mode set to GA Only", "#9ca3af")

            with kpi_cols[3]:
                parts = []
                total_v = 0
                if ga_info:
                    parts.append(f"GA: {ga_info['seconds']:.1f}s")
                    total_v += len(ga_info["violations"])
                if ma_info:
                    parts.append(f"MA: {ma_info['seconds']:.1f}s")
                    total_v += len(ma_info["violations"])
                status_txt = "0 Violations (Valid)" if total_v == 0 else f"{total_v} Violations"
                render_kpi_card(
                    "Feasibility & Time",
                    status_txt,
                    " | ".join(parts),
                    accent_color="#86efac" if total_v == 0 else "#fca5a5",
                    border_color=COLORS["solar"],
                )

            st.markdown("")
            data = st.session_state["data"]
            if ga_info and ma_info:
                show_fig(
                    plot_load_profile_comparison(
                        data,
                        ga_info["raw"]["best_schedule"],
                        ma_info["raw"]["best_schedule"],
                        solar_scenario=sc,
                        save_path=None,
                        close=False,
                    )
                )
                show_fig(
                    plot_appliance_schedule_gantt(
                        data,
                        ga_info["raw"]["best_schedule"],
                        ma_info["raw"]["best_schedule"],
                        solar_scenario=sc,
                        save_path=None,
                        close=False,
                    )
                )
            elif ga_info:
                show_fig(plot_single_run_profile(data, ga_info["raw"]["best_schedule"], "GA", COLORS["GA"], sc))
                show_fig(plot_single_run_gantt(data, ga_info["raw"]["best_schedule"], "GA", COLORS["GA"], sc))
            elif ma_info:
                show_fig(plot_single_run_profile(data, ma_info["raw"]["best_schedule"], "MA", COLORS["MA"], sc))
                show_fig(plot_single_run_gantt(data, ma_info["raw"]["best_schedule"], "MA", COLORS["MA"], sc))

            st.markdown("#### Optimized Appliance Schedules", anchors=False)
            sched_tabs = st.tabs(["Baseline Schedule", "GA Best Schedule", "MA Best Schedule"])
            with sched_tabs[0]:
                st.dataframe(format_schedule_for_display(ctx["baseline_schedule"]), use_container_width=True, hide_index=True)
            with sched_tabs[1]:
                if ga_info:
                    ga_df = format_schedule_for_display(ga_info["raw"]["best_schedule"])
                    st.dataframe(ga_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download GA Schedule (CSV)",
                        ga_df.to_csv(index=False).encode("utf-8"),
                        file_name=f"ga_schedule_{sc}.csv",
                        mime="text/csv",
                    )
                else:
                    st.info("GA was not run in this mode.")
            with sched_tabs[2]:
                if ma_info:
                    ma_df = format_schedule_for_display(ma_info["raw"]["best_schedule"])
                    st.dataframe(ma_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download MA Schedule (CSV)",
                        ma_df.to_csv(index=False).encode("utf-8"),
                        file_name=f"ma_schedule_{sc}.csv",
                        mime="text/csv",
                    )
                else:
                    st.info("MA was not run in this mode.")

    # TAB 3: Convergence Curves
    with tab_conv:
        live = st.session_state["live_results"]
        if live is None:
            st.info("Run an optimization from the sidebar to display generation convergence curves.")
        else:
            sc = live["scenario"]
            ga_info = live["GA"]
            ma_info = live["MA"]

            st.subheader(f"Generation Performance - {sc.capitalize()} Scenario", anchor=False)
            c1, c2 = st.columns(2)

            with c1:
                if ga_info:
                    show_fig(
                        plot_single_algo_convergence(
                            ga_info["raw"]["history"],
                            algo_name="GA",
                            solar_scenario=sc,
                            save_path=None,
                            close=False,
                        )
                    )
                else:
                    st.info("GA was not executed.")

            with c2:
                if ma_info:
                    show_fig(
                        plot_single_algo_convergence(
                            ma_info["raw"]["history"],
                            algo_name="MA",
                            solar_scenario=sc,
                            save_path=None,
                            close=False,
                        )
                    )
                else:
                    st.info("MA was not executed.")

            if ga_info and ma_info:
                show_fig(
                    plot_convergence_comparison(
                        ga_info["raw"]["history"],
                        ma_info["raw"]["history"],
                        solar_scenario=sc,
                        save_path=None,
                        close=False,
                    )
                )

    # TAB 4: Saved Benchmark & Sensitivity (All Project Plots)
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
                show_fig(plot_cost_and_peak_comparison(summary_df, save_path=None, close=False))
            with b2:
                show_fig(plot_savings_and_reduction(summary_df, save_path=None, close=False))

            show_fig(plot_execution_time_comparison(summary_df, save_path=None, close=False))

            try:
                best_schedules = {}
                for sc in ("sunny", "cloudy", "rainy"):
                    ga_s = get_best_seed(results_df, sc, "GA")
                    ma_s = get_best_seed(results_df, sc, "MA")
                    best_schedules[sc] = {
                        "GA": load_saved_schedule(sc, "GA", ga_s),
                        "MA": load_saved_schedule(sc, "MA", ma_s),
                    }

                st.markdown("#### 24-Hour Grid Load Profiles (Before vs GA vs MA)", anchors=False)
                show_fig(plot_all_scenarios_load_profiles(raw_data, best_schedules, save_path=None, close=False))

                lp_cols = st.columns(3)
                for col, sc in zip(lp_cols, ("sunny", "cloudy", "rainy")):
                    with col:
                        show_fig(
                            plot_load_profile_comparison(
                                raw_data,
                                best_schedules[sc]["GA"],
                                best_schedules[sc]["MA"],
                                solar_scenario=sc,
                                save_path=None,
                                close=False,
                            )
                        )

                st.markdown("#### Shiftable Appliance Schedule Timelines (Gantt)", anchors=False)
                for sc in ("sunny", "cloudy", "rainy"):
                    show_fig(
                        plot_appliance_schedule_gantt(
                            raw_data,
                            best_schedules[sc]["GA"],
                            best_schedules[sc]["MA"],
                            solar_scenario=sc,
                            save_path=None,
                            close=False,
                        )
                    )
            except Exception as exc:
                st.warning(f"Could not load saved schedules: {exc}")

            conv_path = Path("results") / "convergence_history.csv"
            if conv_path.exists():
                st.markdown("#### Saved Convergence Curves (Sunny, 100 Generations)", anchors=False)
                ga_h, ma_h = load_convergence_csv(conv_path)
                cc1, cc2 = st.columns(2)
                with cc1:
                    show_fig(plot_single_algo_convergence(ga_h, algo_name="GA", solar_scenario="sunny", save_path=None, close=False))
                with cc2:
                    show_fig(plot_single_algo_convergence(ma_h, algo_name="MA", solar_scenario="sunny", save_path=None, close=False))
                show_fig(plot_convergence_comparison(ga_h, ma_h, solar_scenario="sunny", save_path=None, close=False))

            strat_path = Path("results") / "strategy_comparison.csv"
            if strat_path.exists():
                st.markdown("#### GA Operator Strategy Comparison", anchors=False)
                show_fig(plot_strategy_comparison(pd.read_csv(strat_path), save_path=None, close=False))

            sens_path = Path("results") / "sensitivity.csv"
            if sens_path.exists():
                st.markdown("#### Parameter Sensitivity Analysis", anchors=False)
                sens_df = pd.read_csv(sens_path)
                params = sens_df["param_name"].unique().tolist()

                # Display all sensitivity plots side by side
                row1 = st.columns(3)
                for col, param in zip(row1, params[:3]):
                    with col:
                        show_fig(plot_parameter_sensitivity(sens_df, param_name=param, metric="fitness", save_path=None, close=False))

                if len(params) > 3:
                    row2 = st.columns(3)
                    for col, param in zip(row2, params[3:6]):
                        with col:
                            show_fig(plot_parameter_sensitivity(sens_df, param_name=param, metric="fitness", save_path=None, close=False))


if __name__ == "__main__":
    main()