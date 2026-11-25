import random
import math
import numbers

import numpy as np
import pandas as pd

from src.modeling.fitness import (
    evaluate_schedule,
    create_adaptive_fitness
)
from src.modeling.feasibility import (
    get_feasible_start_times_uninterruptible,
    get_feasible_hours_interruptible,
)


PENALTY_BASE = 1000.0
PENALTY_PER_VIOLATION = 100.0

DEFAULT_SKIP_PENALTY_PER_PRIORITY = 0.05


# ==========================================================
# 1. HELPERS
# ==========================================================

def is_unint(cycle_type):
    if cycle_type not in ("uninterruptible", "interruptible"):
        raise ValueError(f"Invalid cycle type: {cycle_type}")

    return cycle_type == "uninterruptible"


def copy_gene(gene):
    if gene and isinstance(gene[0], list):
        return [list(run) for run in gene]

    return list(gene)


def copy_individual(individual):
    return [copy_gene(gene) for gene in individual]


def normalize_gene(gene):
    if gene and isinstance(gene[0], list):
        return sorted(sorted(run) for run in gene)

    return sorted(gene)


def individual_key(individual):
    normalized = []

    for gene in individual:
        gene = normalize_gene(gene)

        if gene and isinstance(gene[0], list):
            normalized.append(
                tuple(tuple(run) for run in gene
            )
            )
        else:
            normalized.append(tuple(gene))

    return tuple(normalized)


def runs_overlap(start1, start2, duration):
    return (
        start1 < start2 + duration
        and start2 < start1 + duration
    )


def used_hours(gene):
    return {
        hour
        for run in gene
        for hour in run
    }


# ==========================================================
# 2. GENE SPACE
# ==========================================================

def build_gene_space(context):

    space = []

    for _, appliance in context["shiftable_appliances"].iterrows():

        name = appliance["appliance_name"]
        cycle_type = appliance["cycle_type"]
        unint = is_unint(cycle_type)

        if unint:
            options = get_feasible_start_times_uninterruptible(
                appliance
            )
        else:
            options = get_feasible_hours_interruptible(
                appliance
            )

        duration = math.ceil(
            float(appliance["duration_hours"])
            )

        if duration <= 0:
            raise ValueError(
                f"Invalid duration for {name}."
            )

        if not options:
            raise ValueError(
                f"No feasible scheduling options for {name}."
            )

        must_run = bool(appliance["must_run_daily"])

        min_runs = 1 if must_run else 0

        max_runs = int(appliance["max_daily_runs"])

        # Calculate physical run capacity.
        if unint:

            capacity = 0
            last_finish = -1

            for start in sorted(options):

                if start >= last_finish:

                    capacity += 1
                    last_finish = start + duration

        else:

            capacity = len(options) // duration

        max_runs = min(max_runs, capacity)

        if max_runs < min_runs:
            raise ValueError(
                f"Insufficient feasible time for {name}."
            )

        space.append({
            "appliance_id": appliance["appliance_id"],
            "appliance_name": name,
            "cycle_type": cycle_type,
            "duration": duration,
            "options": list(options),
            "min_runs": min_runs,
            "max_runs": max_runs,
            "must_run": must_run,
            "priority": int(appliance["priority"]),
        })

    if not space:
        raise ValueError(
            "No shiftable appliances were found."
        )

    return space


# ==========================================================
# 3. RANDOM GENERATION
# ==========================================================

def sample_uninterruptible_starts(appliance, run_count, rng):

    duration = appliance["duration"]

    def search(available, remaining):

        if remaining == 0:
            return []

        if len(available) < remaining:
            return None

        candidates = list(available)
        rng.shuffle(candidates)

        for start in candidates:

            rest = [
                option
                for option in available
                if not runs_overlap(
                    start,
                    option,
                    duration
                )
            ]

            result = search(
                rest,
                remaining - 1
            )

            if result is not None:
                return [start] + result

        return None

    result = search(
        list(appliance["options"]),
        run_count
    )

    if result is None:
        raise ValueError(
            f"Could not generate {run_count} non-overlapping "
            f"runs for {appliance['appliance_name']}."
        )

    return sorted(result)


def random_gene(appliance, rng):

    run_count = rng.randint(
        appliance["min_runs"],
        appliance["max_runs"]
    )

    if run_count == 0:
        return []

    if is_unint(appliance["cycle_type"]):

        return sample_uninterruptible_starts(
            appliance,
            run_count,
            rng
        )

    duration = appliance["duration"]

    hours = rng.sample(
        appliance["options"],
        run_count * duration
    )

    runs = [
        hours[i * duration:(i + 1) * duration]
        for i in range(run_count)
    ]

    return normalize_gene(runs)


def random_individual(space, rng):

    return [
        random_gene(appliance, rng)
        for appliance in space
    ]


# ==========================================================
# 4. ENCODING / DECODING
# ==========================================================

SCHEDULE_COLUMNS = [
    "appliance_id",
    "appliance_name",
    "cycle_type",
    "start_hour",
    "duration_hours",
    "operating_hours",
]


def decode(individual, space):

    if len(individual) != len(space):
        raise ValueError(
            "Chromosome length does not match gene space."
        )

    rows = []

    for gene, appliance in zip(individual, space):

        unint = is_unint(appliance["cycle_type"])

        for run in gene:

            rows.append({
                "appliance_id": appliance["appliance_id"],
                "appliance_name": appliance["appliance_name"],
                "cycle_type": appliance["cycle_type"],
                "start_hour": int(run) if unint else None,
                "duration_hours": appliance["duration"],
                "operating_hours": None if unint else list(run),
            })

    return pd.DataFrame(
        rows,
        columns=SCHEDULE_COLUMNS
    )


def encode_baseline_schedule(baseline_schedule, space):

    genes = []

    for appliance in space:

        name = appliance["appliance_name"]

        rows = baseline_schedule[
            baseline_schedule["appliance_id"]
            == appliance["appliance_id"]
        ]

        run_count = len(rows)

        if not (
            appliance["min_runs"]
            <= run_count
            <= appliance["max_runs"]
        ):
            raise ValueError(
                f"Baseline run count is invalid for {name}."
            )

        runs = []

        for _, row in rows.iterrows():

            if is_unint(appliance["cycle_type"]):

                if pd.isna(row["start_hour"]):
                    raise ValueError(
                        f"Missing baseline start hour for {name}."
                    )

                start = int(row["start_hour"])

                if start not in appliance["options"]:
                    raise ValueError(
                        f"Infeasible baseline start hour for {name}."
                    )

                runs.append(start)

            else:

                hours = row["operating_hours"]

                if not isinstance(hours, (list, tuple)):
                    raise ValueError(
                        f"Invalid baseline operating hours for {name}."
                    )

                hours = sorted(
                    int(hour)
                    for hour in hours
                )

                if (
                    len(hours) != appliance["duration"]
                    or len(set(hours)) != len(hours)
                    or not all(
                        hour in appliance["options"]
                        for hour in hours
                    )
                ):
                    raise ValueError(
                        f"Infeasible baseline operating hours for {name}."
                    )

                runs.append(hours)

        if is_unint(appliance["cycle_type"]):

            for i in range(len(runs)):
                for j in range(i + 1, len(runs)):

                    if runs_overlap(
                        runs[i],
                        runs[j],
                        appliance["duration"]
                    ):
                        raise ValueError(
                            f"Overlapping baseline runs for {name}."
                        )

        else:

            flat_hours = [
                hour
                for run in runs
                for hour in run
            ]

            if len(flat_hours) != len(set(flat_hours)):
                raise ValueError(
                    f"Overlapping baseline hours for {name}."
                )

        genes.append(
            normalize_gene(runs)
        )

    return genes


# ==========================================================
# 5. EVALUATION AND CACHING
# ==========================================================

def service_penalty(
    individual,
    space,
    skip_penalty_per_priority
):

    return sum(
        skip_penalty_per_priority * appliance["priority"]
        for gene, appliance in zip(individual, space)
        if not gene
    )


def evaluate_individual(
    individual,
    space,
    context,
    evaluation_cache=None,
    skip_penalty_per_priority=DEFAULT_SKIP_PENALTY_PER_PRIORITY,
):
    """
    Returns raw schedule evaluation metrics.

    The cache stores only schedule-level evaluation results.
    Generation-dependent fitness is calculated separately.
    """

    key = (
        individual_key(individual)
        if evaluation_cache is not None
        else None
    )

    if (
        key is not None
        and key in evaluation_cache
    ):
        raw_evaluation = evaluation_cache[key]

    else:

        schedule = decode(
            individual,
            space
        )

        raw_evaluation = evaluate_schedule(
            schedule,
            context
        )

        if key is not None:
            evaluation_cache[key] = raw_evaluation

    evaluation = dict(raw_evaluation)

    if evaluation["violations"]:

        evaluation["base_fitness"] = float("inf")
        evaluation["service_penalty"] = 0.0
        evaluation["fitness"] = (
            PENALTY_BASE
            + PENALTY_PER_VIOLATION
            * len(evaluation["violations"])
        )

    else:

        penalty = service_penalty(
            individual,
            space,
            skip_penalty_per_priority
        )

        evaluation["base_fitness"] = evaluation["fitness"]
        evaluation["service_penalty"] = penalty
        evaluation["fitness"] += penalty

    return evaluation


# ==========================================================
# 6. POPULATION METRICS / FITNESS INTERFACE
# ==========================================================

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


# ==========================================================
# 7. SELECTION / CROSSOVER
# ==========================================================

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


def crossover(parent1, parent2, rng):

    child1 = []
    child2 = []

    for gene1, gene2 in zip(parent1, parent2):

        if rng.random() < 0.5:
            first, second = gene1, gene2
        else:
            first, second = gene2, gene1

        child1.append(
            copy_gene(first)
        )

        child2.append(
            copy_gene(second)
        )

    return child1, child2


# ==========================================================
# 8. MUTATION
# ==========================================================

def _mutate_unint(gene, appliance, rng):

    starts = list(gene)
    duration = appliance["duration"]
    options = appliance["options"]

    def free_starts(others):

        return [
            start
            for start in options
            if not any(
                runs_overlap(start, other, duration)
                for other in others
            )
        ]

    moves = ["shift"]

    if len(starts) < appliance["max_runs"]:
        moves.append("add")

    if len(starts) > appliance["min_runs"]:
        moves.append("remove")

    move = rng.choice(moves)

    if move == "add":

        free = free_starts(starts)

        if free:
            starts.append(
                rng.choice(free)
            )

    elif move == "remove":

        starts.pop(
            rng.randrange(len(starts))
        )

    elif starts:

        index = rng.randrange(len(starts))

        others = (
            starts[:index]
            + starts[index + 1:]
        )

        free = free_starts(others)

        nearby = [
            starts[index] + step
            for step in (-2, -1, 1, 2)
        ]

        nearby = [
            start
            for start in nearby
            if start in free
        ]

        if nearby and rng.random() < 0.5:

            starts[index] = rng.choice(nearby)

        elif free:

            starts[index] = rng.choice(free)

    return sorted(starts)


def _mutate_int(gene, appliance, rng):

    runs = [
        list(run)
        for run in gene
    ]

    duration = appliance["duration"]

    free = [
        hour
        for hour in appliance["options"]
        if hour not in used_hours(runs)
    ]

    moves = ["move_hour"]

    if (
        len(runs) < appliance["max_runs"]
        and len(free) >= duration
    ):
        moves.append("add")

    if len(runs) > appliance["min_runs"]:
        moves.append("remove")

    move = rng.choice(moves)

    if move == "add":

        runs.append(
            sorted(
                rng.sample(free, duration)
            )
        )

    elif move == "remove":

        runs.pop(
            rng.randrange(len(runs))
        )

    elif runs and free:

        run = runs[
            rng.randrange(len(runs))
        ]

        index = rng.randrange(len(run))

        run[index] = rng.choice(free)

        run.sort()

    return normalize_gene(runs)


def mutate(
    individual,
    space,
    mutation_rate,
    rng,
):

    mutated = []

    for gene, appliance in zip(individual, space):

        if rng.random() >= mutation_rate:

            mutated.append(
                copy_gene(gene)
            )

        elif is_unint(appliance["cycle_type"]):

            mutated.append(
                _mutate_unint(
                    gene,
                    appliance,
                    rng
                )
            )

        else:

            mutated.append(
                _mutate_int(
                    gene,
                    appliance,
                    rng
                )
            )

    return mutated


# ==========================================================
# 9. VALIDATION
# ==========================================================

def validate_parameters(
    pop_size,
    generations,
    tournament_k,
    crossover_rate,
    mutation_rate,
    elite,
):

    integer_parameters = {
        "pop_size": pop_size,
        "generations": generations,
        "tournament_k": tournament_k,
        "elite": elite,
    }

    for name, value in integer_parameters.items():

        if (
            not isinstance(value, numbers.Integral)
            or isinstance(value, bool)
        ):
            raise ValueError(
                f"{name} must be an integer."
            )

    if pop_size < 2:
        raise ValueError(
            "Population size must be at least 2."
        )

    if generations < 1:
        raise ValueError(
            "Generations must be at least 1."
        )

    if not 1 <= tournament_k <= pop_size:
        raise ValueError(
            "Tournament size must be between 1 and population size."
        )

    if not 0 <= elite < pop_size:
        raise ValueError(
            "Elite must be between 0 and population size - 1."
        )

    for name, value in [
        ("crossover_rate", crossover_rate),
        ("mutation_rate", mutation_rate),
    ]:

        if (
            not isinstance(value, numbers.Real)
            or isinstance(value, bool)
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(
                f"{name} must be between 0 and 1."
            )


# ==========================================================
# 10. MAIN GA
# ==========================================================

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


# ==========================================================
# 11. RUN DIRECTLY
# ==========================================================

if __name__ == "__main__":

    from src.data_uploader import load_data
    from src.modeling.fitness import build_evaluation_context

    data = load_data()

    for scenario in ["sunny", "cloudy", "rainy"]:

        print(
            f"\n========== {scenario.upper()} SCENARIO =========="
        )

        context = build_evaluation_context(
            data,
            solar_scenario=scenario,
        )

        result = run_ga(
            context,
            seed=42,
            verbose=False,
        )

        evaluation = result["best_eval"]

        if evaluation["violations"]:

            print("No feasible solution was found.")
            print(evaluation["violations"])
            continue

        cost_saving = (
            1 - evaluation["total_cost"]
            / context["baseline_cost"]
        ) * 100

        peak_reduction = (
            1 - evaluation["peak_grid_load"]
            / context["baseline_peak"]
        ) * 100

        print(
            f"Baseline cost:  "
            f"{context['baseline_cost']:.2f}"
        )

        print(
            f"GA cost:        "
            f"{evaluation['total_cost']:.2f}"
        )

        print(
            f"Cost saving:    "
            f"{cost_saving:.2f}%"
        )

        print(
            f"\nBaseline peak:  "
            f"{context['baseline_peak']:.2f}"
        )

        print(
            f"GA peak:        "
            f"{evaluation['peak_grid_load']:.2f}"
        )

        print(
            f"Peak reduction: "
            f"{peak_reduction:.2f}%"
        )

        print(
            f"\nBest fitness:   "
            f"{result['best_fitness']:.4f}"
        )

        print(
            f"Simulations:    "
            f"{result['evaluations_simulated']} / "
            f"{result['evaluations_requested']}"
        )

        print("\nBest Schedule:")

        print(
            result["best_schedule"].to_string(index=False)
        )

        print("\nNumber of runs per appliance:")

        print(
            result["best_schedule"]
            .groupby("appliance_name")
            .size()
            .to_string()
        )
