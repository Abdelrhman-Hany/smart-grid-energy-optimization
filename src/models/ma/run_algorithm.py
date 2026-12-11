import random

import numpy as np

from src.modeling.fitness import (
    calculate_adaptive_weights,
    create_adaptive_fitness,
)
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
    calculate_fitness,
    score_population,
    tournament_select,
)
from src.models.genetic_algorithm.a7_crossover import (
    one_point_crossover,
    two_point_crossover,
    uniform_crossover,
)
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
    tournament_k=2,
    crossover_rate=0.95,
    mutation_rate=0.25,
    elite=4,
    crossover_method="one_point",
    mutation_method="shift_only",
    ls_rate=0.3,
    ls_radius=2,
    ls_max_passes=3,
    ls_mode="fast",
    ls_relocate=True,
    ls_tiebreak=True,
    ls_max_iters=60,
    ls_adaptive=True,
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

    crossover_functions = {
        "uniform": uniform_crossover,
        "one_point": one_point_crossover,
        "two_point": two_point_crossover,
    }

    if crossover_method not in crossover_functions:
        raise ValueError(
            "crossover_method must be 'uniform', 'one_point', or 'two_point'."
        )

    if mutation_method not in ("current", "shift_only", "add_remove"):
        raise ValueError(
            "mutation_method must be 'current', 'shift_only', or 'add_remove'."
        )

    crossover = crossover_functions[crossover_method]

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
        "best_fitness": [],      # best individual, adaptive fitness
        "mean_fitness": [],      # population mean, adaptive fitness
        "simulations": [],       # unique schedules simulated so far
    }

    best_individual = None
    best_fitness = float("inf")
    best_evaluation = None
    ls_calls = 0

    # ---------------- evolution ----------------
    for generation in range(generations):

        evaluations, fitnesses, population_metrics = score_population(
            population, space, context, generation, generations,
            evaluation_cache, skip_penalty_per_priority, fitness_function,
        )

        # Track the best individual with the ADAPTIVE fitness (same as the GA):
        # the previous best is re-scored with THIS generation's weights, so it
        # is compared with the new population on the same scale.
        best_index = int(np.argmin(fitnesses))
        current_best_fitness = fitnesses[best_index]

        if best_individual is not None:
            previous_best_evaluation = evaluate_individual(
                best_individual, space, context, evaluation_cache,
                skip_penalty_per_priority,
            )
            previous_best_fitness = calculate_fitness(
                previous_best_evaluation, generation, generations,
                population_metrics, fitness_function,
            )
        else:
            previous_best_fitness = float("inf")

        if best_individual is None or current_best_fitness < previous_best_fitness:
            best_fitness = current_best_fitness
            best_individual = copy_individual(population[best_index])
            best_evaluation = dict(evaluations[best_index])
        else:
            best_fitness = previous_best_fitness
            best_evaluation = dict(previous_best_evaluation)

        best_evaluation["fitness"] = best_fitness

        history["best_fitness"].append(float(best_fitness))
        history["mean_fitness"].append(float(np.mean(fitnesses)))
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

            new_population.append(mutate(child1, space, mutation_rate, rng, mutation_method=mutation_method))

            if len(new_population) < pop_size:
                new_population.append(mutate(child2, space, mutation_rate, rng, mutation_method=mutation_method))

        # ---- NEW: local search on (some of) the children ----
        # Adaptive: the local search uses the SAME weights as this
        # generation's fitness (computed from the population metrics).
        if ls_adaptive:
            cost_w, peak_w = calculate_adaptive_weights(population_metrics)
        else:
            cost_w, peak_w = 0.5, 0.5          # old fixed objective

        evaluator.set_weights(cost_w, peak_w)
        ls_fitness = fitness_function if ls_adaptive else None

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
                        ls_fitness, generation, generations,
                        population_metrics,
                    )
                ls_calls += 1

        population = new_population

    # ---------------- final polish of the best solution ----------------
    if final_polish:
        # The polish uses the same weights as the local search inside the
        # generations: adaptive weights of the LAST generation, or 0.5/0.5
        # when ls_adaptive=False.
        if ls_adaptive:
            polish_weights = calculate_adaptive_weights(population_metrics)
            polish_fitness = fitness_function
        else:
            polish_weights = (0.5, 0.5)
            polish_fitness = None

        evaluator.set_weights(*polish_weights)

        if ls_mode == "fast":
            polished, _ = fast_local_search(
                best_individual, evaluator, ls_radius,
                ls_relocate, ls_tiebreak, max_iters=300,
            )
        else:
            polished, _ = local_search(
                best_individual, space, context, evaluation_cache,
                skip_penalty_per_priority, ls_radius, max_passes=10,
                fitness_function=polish_fitness,
                generation=generations - 1, generations=generations,
                population_metrics=population_metrics,
            )

        # Accept the polished schedule only if it is better according to the
        # SAME fitness used to track best_fitness (fitness_function with the
        # last generation's metrics), whatever the local search used.
        polished_evaluation = evaluate_individual(
            polished, space, context, evaluation_cache,
            skip_penalty_per_priority,
        )
        polished_fit = calculate_fitness(
            polished_evaluation, generations - 1, generations,
            population_metrics, fitness_function,
        )

        if polished_fit < best_fitness:
            best_individual = polished
            best_fitness = polished_fit
            best_evaluation = polished_evaluation
            best_evaluation["fitness"] = best_fitness
            history["best_fitness"][-1] = float(best_fitness)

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