import random

import numpy as np

from src.modeling.fitness import create_adaptive_fitness
from src.models.genetic_algorithm.a1_helpers import copy_individual
from src.models.genetic_algorithm.a2_gene_space import build_gene_space
from src.models.genetic_algorithm.a3_population import random_individual
from src.models.genetic_algorithm.a4_encoding import (
    encode_baseline_schedule,
    decode,
)
from src.models.genetic_algorithm.a5_evaluation import (
    DEFAULT_SKIP_PENALTY_PER_PRIORITY,
    evaluate_individual,
)
from src.models.genetic_algorithm.a6_selection import (
    score_population,
    tournament_select,
)
from src.models.genetic_algorithm.a7_crossover import crossover
from src.models.genetic_algorithm.a8_mutation import mutate
from src.models.genetic_algorithm.a9_validation import validate_parameters


from .local_search import (
    FastEvaluator,
    fast_local_search,
    local_search,
)


def run_ma(
    context,
    pop_size=80,
    generations=120,
    tournament_k=3,
    crossover_rate=0.85,
    mutation_rate=0.15,
    elite=2,
    ls_rate=0.3,
    ls_radius=2,
    ls_max_passes=3,
    ls_mode="fast",
    ls_relocate=True,
    ls_tiebreak=True,
    ls_max_iters=60,
    final_polish=True,
    seed=42,
    seed_baseline=True,
    skip_penalty_per_priority=DEFAULT_SKIP_PENALTY_PER_PRIORITY,
    fitness_function=None,
    verbose=True,
):
   

    validate_parameters(
        pop_size, generations, tournament_k,
        crossover_rate, mutation_rate, elite,
    )

    if not 0 <= ls_rate <= 1:
        raise ValueError("ls_rate must be between 0 and 1.")

    if fitness_function is None:
        fitness_function = create_adaptive_fitness(context)

    rng = random.Random(seed)
    space = build_gene_space(context)
    evaluation_cache = {}
    evaluator = FastEvaluator(context, space, skip_penalty_per_priority)

    # ---------------- initial population ----------------
    population = []

    if seed_baseline:
        population.append(
            encode_baseline_schedule(context["baseline_schedule"], space)
        )

    while len(population) < pop_size:
        population.append(random_individual(space, rng))

    history = {
        "best_fitness": [],      # best-so-far, fixed objective
        "mean_fitness": [],      # population mean, fixed objective
        "simulations": [],       # unique schedules simulated so far
    }

    best_individual = None
    best_fitness = float("inf")
    best_evaluation = None
    ls_calls = 0

    # ---------------- evolution ----------------
    for generation in range(generations):

        evaluations, fitnesses, _ = score_population(
            population, space, context, generation, generations,
            evaluation_cache, skip_penalty_per_priority, fitness_function,
        )

        # Track the best individual with the FIXED objective, so values from
        # different generations can be compared fairly.
        for individual, evaluation in zip(population, evaluations):
            if evaluation["fitness"] < best_fitness:
                best_fitness = evaluation["fitness"]
                best_individual = copy_individual(individual)
                best_evaluation = dict(evaluation)

        history["best_fitness"].append(float(best_fitness))
        history["mean_fitness"].append(
            float(np.mean([e["fitness"] for e in evaluations]))
        )
        history["simulations"].append(len(evaluation_cache))

        if verbose and (generation % 20 == 0 or generation == generations - 1):
            print(
                f"Generation {generation:3d} | "
                f"Best fitness: {best_fitness:.4f} | "
                f"Simulations: {len(evaluation_cache)}"
            )

        if generation == generations - 1:
            break

        # ---- elitism ----
        elite_indices = np.argsort(fitnesses)[:elite]
        new_population = [
            copy_individual(population[i]) for i in elite_indices
        ]

        # ---- selection, crossover, mutation (identical to the GA) ----
        while len(new_population) < pop_size:

            parent1 = tournament_select(population, fitnesses, tournament_k, rng)
            parent2 = tournament_select(population, fitnesses, tournament_k, rng)

            if rng.random() < crossover_rate:
                child1, child2 = crossover(parent1, parent2, rng)
            else:
                child1 = copy_individual(parent1)
                child2 = copy_individual(parent2)

            new_population.append(mutate(child1, space, mutation_rate, rng))

            if len(new_population) < pop_size:
                new_population.append(mutate(child2, space, mutation_rate, rng))

        # ---- NEW: local search on (some of) the children ----
        for i in range(elite, len(new_population)):

            if rng.random() < ls_rate:

                if ls_mode == "fast":
                    new_population[i], _ = fast_local_search(
                        new_population[i], evaluator, ls_radius,
                        ls_relocate, ls_tiebreak, ls_max_iters,
                    )
                else:
                    new_population[i], _ = local_search(
                        new_population[i], space, context, evaluation_cache,
                        skip_penalty_per_priority, ls_radius, ls_max_passes,
                    )
                ls_calls += 1

        population = new_population

    # ---------------- final polish of the best solution ----------------
    if final_polish:
        if ls_mode == "fast":
            polished, polished_fit = fast_local_search(
                best_individual, evaluator, ls_radius,
                ls_relocate, ls_tiebreak, max_iters=300,
            )
        else:
            polished, polished_fit = local_search(
                best_individual, space, context, evaluation_cache,
                skip_penalty_per_priority, ls_radius, max_passes=10,
            )

        if polished_fit < best_fitness:
            best_individual = polished
            best_fitness = polished_fit
            best_evaluation = evaluate_individual(
                polished, space, context, evaluation_cache,
                skip_penalty_per_priority,
            )

    return {
        "best_individual": best_individual,
        "best_schedule": decode(best_individual, space),
        "best_fitness": best_fitness,
        "best_eval": best_evaluation,
        "history": history,
        "space": space,
        "evaluations_simulated": len(evaluation_cache),
        "evaluations_requested": pop_size * generations,
        "local_search_calls": ls_calls,
    }
