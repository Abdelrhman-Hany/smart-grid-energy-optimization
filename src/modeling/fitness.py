
import math

from src.modeling.appliance_model import build_appliance_model
from src.models.baseline import create_baseline_schedule
from src.evaluation.simulator import simulate_day
from src.modeling.constraint_checker import check_hard_constraints


def build_evaluation_context(data, solar_scenario="sunny"):

    appliance_model, shiftable_appliances, fixed_appliances = (
        build_appliance_model(
            data["appliances"],
            data["constraints"]
        )
    )

    baseline_schedule = create_baseline_schedule(data)

    baseline_results = simulate_day(
        baseline_schedule,
        data,
        solar_scenario=solar_scenario
    )

    baseline_cost = float(baseline_results["total_cost"])
    baseline_peak = float(baseline_results["peak_grid_load"])

    if baseline_cost <= 0 or baseline_peak <= 0:
        raise ValueError("Baseline metrics must be greater than zero.")

    context = {
        "data": data,
        "appliance_model": appliance_model,
        "shiftable_appliances": shiftable_appliances,
        "fixed_appliances": fixed_appliances,
        "baseline_schedule": baseline_schedule,
        "baseline_cost": baseline_cost,
        "baseline_peak": baseline_peak,
        "solar_scenario": solar_scenario
    }

    return context


def evaluate_schedule(schedule, context):

    violations = check_hard_constraints(schedule, context)

    if violations:
        return {
            "fitness": float("inf"),
            "total_cost": None,
            "peak_grid_load": None,
            "violations": violations
        }

    results = simulate_day(
        schedule,
        context["data"],
        solar_scenario=context["solar_scenario"]
    )

    total_cost = float(results["total_cost"])
    peak_grid_load = float(results["peak_grid_load"])

    if (
        not math.isfinite(total_cost)
        or not math.isfinite(peak_grid_load)
        or total_cost < 0
        or peak_grid_load < 0
    ):
        raise ValueError("Simulation returned invalid metrics.")

    normalized_cost = total_cost / context["baseline_cost"]
    normalized_peak = peak_grid_load / context["baseline_peak"]

    fitness = (
        0.5 * normalized_cost
        + 0.5 * normalized_peak
    )

    return {
        "fitness": fitness,
        "total_cost": total_cost,
        "peak_grid_load": peak_grid_load,
        "violations": []
    }


def calculate_fitness(schedule, context):

    evaluation = evaluate_schedule(schedule, context)

    return evaluation["fitness"]
