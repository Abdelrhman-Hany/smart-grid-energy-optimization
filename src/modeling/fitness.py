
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


def calculate_adaptive_weights(population_metrics):

    mean_cost = population_metrics["mean_cost"]
    best_cost = population_metrics["best_cost"]

    mean_peak = population_metrics["mean_peak"]
    best_peak = population_metrics["best_peak"]

    if (
        mean_cost is None
        or best_cost is None
        or best_cost <= 0
    ):
        cost_gap = 0.0
    else:
        cost_gap = max(
            0.0,
            (mean_cost - best_cost) / best_cost
        )

    if (
        mean_peak is None
        or best_peak is None
        or best_peak <= 0
    ):
        peak_gap = 0.0
    else:
        peak_gap = max(
            0.0,
            (mean_peak - best_peak) / best_peak
        )

    total_gap = cost_gap + peak_gap

    if total_gap == 0:
        return 0.5, 0.5

    cost_weight = cost_gap / total_gap
    peak_weight = peak_gap / total_gap

    return cost_weight, peak_weight


def create_adaptive_fitness(context):

    baseline_cost = context["baseline_cost"]
    baseline_peak = context["baseline_peak"]

    def adaptive_fitness(
        evaluation,
        generation,
        generations,
        population_metrics
    ):

        if evaluation["violations"]:
            return float(evaluation["fitness"])

        total_cost = evaluation["total_cost"]
        peak_grid_load = evaluation["peak_grid_load"]

        if total_cost is None or peak_grid_load is None:
            return float(evaluation["fitness"])

        cost_weight, peak_weight = calculate_adaptive_weights(
            population_metrics
        )

        normalized_cost = total_cost / baseline_cost
        normalized_peak = peak_grid_load / baseline_peak

        service_penalty = evaluation.get(
            "service_penalty",
            0.0
        )

        fitness = (
            cost_weight * normalized_cost
            + peak_weight * normalized_peak
            + service_penalty
        )

        return fitness

    return adaptive_fitness
