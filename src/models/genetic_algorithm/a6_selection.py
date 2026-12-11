
import math
import numbers

import numpy as np

from .a5_evaluation import evaluate_individual


def calculate_population_metrics(evaluations):

    costs = [
        evaluation["total_cost"]
        for evaluation in evaluations
        if evaluation["total_cost"] is not None
    ]

    peaks = [
        evaluation["peak_grid_load"]
        for evaluation in evaluations
        if evaluation["peak_grid_load"] is not None
    ]

    violation_counts = [
        len(evaluation["violations"])
        for evaluation in evaluations
    ]

    feasible_count = sum(
        not evaluation["violations"]
        for evaluation in evaluations
    )

    return {
        "mean_cost": float(np.mean(costs)) if costs else None,
        "best_cost": float(np.min(costs)) if costs else None,
        "mean_peak": float(np.mean(peaks)) if peaks else None,
        "best_peak": float(np.min(peaks)) if peaks else None,
        "mean_violation_count": float(
            np.mean(violation_counts)
        ),
        "feasible_ratio": (
            feasible_count / len(evaluations)
            if evaluations else 0.0
        ),
    }


def calculate_fitness(
    evaluation,
    generation,
    generations,
    population_metrics,
    fitness_function=None,
):
    """
    Fitness interface for the future adaptive fitness.

    fitness_function, when supplied, must accept:

        fitness_function(
            evaluation,
            generation,
            generations,
            population_metrics
        )

    It must return a finite numeric fitness.
    Lower fitness is better.
    """

    if fitness_function is None:
        return float(evaluation["fitness"])

    fitness = fitness_function(
        evaluation,
        generation,
        generations,
        population_metrics,
    )

    if (
        not isinstance(fitness, numbers.Real)
        or isinstance(fitness, bool)
        or not math.isfinite(float(fitness))
    ):
        raise ValueError(
            "fitness_function must return a finite numeric value."
        )

    return float(fitness)


def score_population(
    population,
    space,
    context,
    generation,
    generations,
    evaluation_cache,
    skip_penalty_per_priority,
    fitness_function=None,
):

    evaluations = [
        evaluate_individual(
            individual,
            space,
            context,
            evaluation_cache,
            skip_penalty_per_priority,
        )
        for individual in population
    ]

    population_metrics = calculate_population_metrics(
        evaluations
    )

    fitnesses = [
        calculate_fitness(
            evaluation,
            generation,
            generations,
            population_metrics,
            fitness_function,
        )
        for evaluation in evaluations
    ]

    return evaluations, fitnesses, population_metrics


def tournament_select(
    population,
    fitnesses,
    tournament_k,
    rng
):

    contenders = rng.sample(
        range(len(population)),
        tournament_k
    )

    winner_index = min(
        contenders,
        key=lambda index: fitnesses[index]
    )

    return population[winner_index]


def roulette_wheel_select(
    population,
    fitnesses,
    rng
):
    fitness_array = np.asarray(
        fitnesses,
        dtype=float
    )

    if len(population) != len(fitness_array):
        raise ValueError(
            "Population and fitnesses must have the same length."
        )

    if not np.all(np.isfinite(fitness_array)):
        raise ValueError(
            "Fitness values must be finite."
        )

    shifted_fitness = (
        fitness_array - np.min(fitness_array)
    )

    weights = 1.0 / (
        1.0 + shifted_fitness
    )

    probabilities = (
        weights / np.sum(weights)
    )

    selected_index = rng.choices(
        range(len(population)),
        weights=probabilities.tolist(),
        k=1
    )[0]

    return population[selected_index]