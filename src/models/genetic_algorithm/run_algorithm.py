
import random
import math
import numbers

import numpy as np

from src.modeling.fitness import (
    evaluate_schedule,
    create_adaptive_fitness,
)

from .a1_helpers import copy_individual
from .a2_gene_space import build_gene_space
from .a3_population import random_individual
from .a4_encoding import (
    decode,
    encode_baseline_schedule,
)
from .a5_evaluation import (
    DEFAULT_SKIP_PENALTY_PER_PRIORITY,
    evaluate_individual,
)
from .a6_selection import (
    calculate_fitness,
    score_population,
    tournament_select,
)
from .a7_crossover import crossover
from .a8_mutation import mutate
from .a9_validation import validate_parameters


def run_ga(
    context,
    pop_size=80,
    generations=120,
    tournament_k=3,
    crossover_rate=0.85,
    mutation_rate=0.15,
    elite=2,
    seed=42,
    seed_baseline=True,
    skip_penalty_per_priority=DEFAULT_SKIP_PENALTY_PER_PRIORITY,
    fitness_function=None,
    verbose=True,
):

    validate_parameters(
        pop_size,
        generations,
        tournament_k,
        crossover_rate,
        mutation_rate,
        elite,
    )

    if (
        not isinstance(skip_penalty_per_priority, numbers.Real)
        or isinstance(skip_penalty_per_priority, bool)
        or not math.isfinite(skip_penalty_per_priority)
        or skip_penalty_per_priority < 0
    ):
        raise ValueError(
            "skip_penalty_per_priority must be finite and >= 0."
        )

    if fitness_function is None:
        fitness_function = create_adaptive_fitness(context)

    rng = random.Random(seed)

    space = build_gene_space(context)

    evaluation_cache = {}

    # ------------------------------------------------------
    # Initial population
    # ------------------------------------------------------

    population = []

    if seed_baseline:

        baseline_evaluation = evaluate_schedule(
            context["baseline_schedule"],
            context,
        )

        if baseline_evaluation["violations"]:

            raise ValueError(
                "Baseline violates hard constraints: "
                f"{baseline_evaluation['violations']}"
            )

        population.append(
            encode_baseline_schedule(
                context["baseline_schedule"],
                space,
            )
        )

    while len(population) < pop_size:

        population.append(
            random_individual(
                space,
                rng,
            )
        )

    # ------------------------------------------------------
    # History
    # ------------------------------------------------------

    history = {
        "best_fitness": [],
        "mean_fitness": [],
        "best_cost": [],
        "mean_cost": [],
        "best_peak": [],
        "mean_peak": [],
        "mean_violations": [],
        "feasible_ratio": [],
    }

    best_individual = None
    best_fitness = float("inf")
    best_evaluation = None

    # ------------------------------------------------------
    # Evolution
    # ------------------------------------------------------

    for generation in range(generations):

        evaluations, fitnesses, population_metrics = (
            score_population(
                population,
                space,
                context,
                generation,
                generations,
                evaluation_cache,
                skip_penalty_per_priority,
                fitness_function,
            )
        )

        best_index = int(
            np.argmin(fitnesses)
        )

        current_best_fitness = fitnesses[best_index]

        if best_individual is not None:

            previous_best_evaluation = evaluate_individual(
                best_individual,
                space,
                context,
                evaluation_cache,
                skip_penalty_per_priority
            )

            previous_best_fitness = calculate_fitness(
                previous_best_evaluation,
                generation,
                generations,
                population_metrics,
                fitness_function
            )

        else:
            previous_best_fitness = float("inf")

        if (
            best_individual is None
            or current_best_fitness < previous_best_fitness
        ):

            best_fitness = current_best_fitness

            best_individual = copy_individual(
                population[best_index]
            )

            best_evaluation = dict(
                evaluations[best_index]
            )

        else:

            best_fitness = previous_best_fitness

            best_evaluation = dict(
                previous_best_evaluation
            )

            best_evaluation["fitness"] = best_fitness

        # Generation history
        history["best_fitness"].append(
            float(best_fitness)
        )

        history["mean_fitness"].append(
            float(np.mean(fitnesses))
        )

        history["best_cost"].append(
            population_metrics["best_cost"]
        )

        history["mean_cost"].append(
            population_metrics["mean_cost"]
        )

        history["best_peak"].append(
            population_metrics["best_peak"]
        )

        history["mean_peak"].append(
            population_metrics["mean_peak"]
        )

        history["mean_violations"].append(
            population_metrics["mean_violation_count"]
        )

        history["feasible_ratio"].append(
            population_metrics["feasible_ratio"]
        )

        if verbose and (
            generation % 20 == 0
            or generation == generations - 1
        ):

            print(
                f"Generation {generation:3d} | "
                f"Best fitness: {best_fitness:.4f} | "
                f"Mean fitness: {np.mean(fitnesses):.4f} | "
                f"Feasible: {population_metrics['feasible_ratio']:.2%}"
            )

        if generation == generations - 1:
            break

        # --------------------------------------------------
        # Elitism
        # --------------------------------------------------

        elite_indices = np.argsort(fitnesses)[:elite]

        new_population = [
            copy_individual(population[index])
            for index in elite_indices
        ]

        # --------------------------------------------------
        # Selection, crossover, mutation
        # --------------------------------------------------

        while len(new_population) < pop_size:

            parent1 = tournament_select(
                population,
                fitnesses,
                tournament_k,
                rng,
            )

            parent2 = tournament_select(
                population,
                fitnesses,
                tournament_k,
                rng,
            )

            if rng.random() < crossover_rate:

                child1, child2 = crossover(
                    parent1,
                    parent2,
                    rng,
                )

            else:

                child1 = copy_individual(parent1)
                child2 = copy_individual(parent2)

            child1 = mutate(
                child1,
                space,
                mutation_rate,
                rng,
            )

            new_population.append(child1)

            if len(new_population) < pop_size:

                child2 = mutate(
                    child2,
                    space,
                    mutation_rate,
                    rng,
                )

                new_population.append(child2)

        population = new_population

    if best_individual is None:
        raise RuntimeError(
            "GA did not produce a solution."
        )

    best_schedule = decode(
        best_individual,
        space,
    )

    return {
        "best_individual": best_individual,
        "best_schedule": best_schedule,
        "best_fitness": best_fitness,
        "best_eval": best_evaluation,
        "history": history,
        "space": space,
        "evaluations_simulated": len(evaluation_cache),
        "evaluations_requested": pop_size * generations,
    }
