"""
Genetic Algorithm for Smart-Grid Appliance Scheduling (multi-run chromosome).

CHROMOSOME DESIGN
-----------------
One gene per shiftable appliance.

Uninterruptible appliance:
    gene = sorted list of start hours            e.g. [8, 16]  (two runs)

Interruptible appliance:
    gene = list of runs, each a sorted hour list e.g. [[8, 9], [16, 17]]

Number of runs per appliance:
    min_runs .. max_runs   (max_runs comes from max_daily_runs, limited by
    what physically fits in the appliance's time window)

    min_runs follows the CSV directly:
        must_run_daily = True   -> at least 1 run
        must_run_daily = False  -> 0 runs allowed (the appliance may be skipped)

    SERVICE PENALTY: the shared fitness has no reward for running an appliance,
    so skipping an optional one would look like a free "saving". To stop the
    GA from just switching appliances off, every skipped optional appliance
    adds   skip_penalty_per_priority * priority   to the fitness.
    This must be the same rule in the baseline, GA and MA comparison
    (ideally it lives in fitness.py). Set it to 0 to see the raw effect.

    Interruptible runs may use NON-consecutive hours (the appliance can pause).
    This matches the constraint checker, which only requires distinct hours
    inside the allowed window.

Rules guaranteed by construction (genes and mutations):
    - every run is inside the appliance's feasible window
    - runs of the same appliance never overlap
    - every run has the required duration
    - interruptible runs never reuse an operating hour

Lower fitness is better. The baseline schedule has fitness 1.0.
"""

import random
import math
import numbers
import numpy as np
import pandas as pd

from src.modeling.fitness import evaluate_schedule
from src.modeling.feasibility import (
    get_feasible_start_times_uninterruptible,
    get_feasible_hours_interruptible,
)

# Large practical penalty for infeasible schedules (feasible fitness values
# are around 0.4-1.0, so 1000+ always ranks an infeasible schedule last).
PENALTY_BASE = 1000.0
PENALTY_PER_VIOLATION = 100.0

# Fitness cost of skipping an optional appliance = this value * its priority.
DEFAULT_SKIP_PENALTY_PER_PRIORITY = 0.05


# --------------------------------------------------
# 1. Helper Functions
# --------------------------------------------------

def is_unint(cycle_type):
    """Validate and identify the appliance cycle type."""
    if cycle_type not in ("uninterruptible", "interruptible"):
        raise ValueError(f"Invalid cycle type: {cycle_type}")
    return cycle_type == "uninterruptible"


def copy_gene(gene):
    """Copy a gene, including nested run lists."""
    if gene and isinstance(gene[0], list):
        return [list(run) for run in gene]
    return list(gene)


def copy_individual(individual):
    return [copy_gene(gene) for gene in individual]


def normalize_gene(gene):
    """Sort runs so equal schedules always have the same representation
    (makes the fitness cache work better)."""
    if gene and isinstance(gene[0], list):
        return sorted(sorted(run) for run in gene)
    return sorted(gene)


def individual_key(individual):
    """Hashable cache key for a chromosome (genes are normalized first, so
    identical schedules always share one key)."""
    return tuple(
        tuple(tuple(run) for run in normalize_gene(gene))
        if gene and isinstance(gene[0], list) else tuple(normalize_gene(gene))
        for gene in individual
    )


def runs_overlap(start1, start2, duration):
    """Do two uninterruptible runs (same duration) overlap?"""
    return start1 < start2 + duration and start2 < start1 + duration


def used_hours(gene):
    """All operating hours already used by an interruptible gene."""
    return {hour for run in gene for hour in run}


# --------------------------------------------------
# 2. Build the Gene Space
# --------------------------------------------------

def build_gene_space(context):
    """Feasible options and run limits for every shiftable appliance."""

    space = []

    for _, appliance in context["shiftable_appliances"].iterrows():

        name = appliance["appliance_name"]
        cycle_type = appliance["cycle_type"]
        unint = is_unint(cycle_type)

        if unint:
            options = get_feasible_start_times_uninterruptible(appliance)
        else:
            options = get_feasible_hours_interruptible(appliance)

        duration = math.ceil(appliance["duration_hours"])
        if duration <= 0:
            raise ValueError(f"Invalid duration for {name}.")
        if not options:
            raise ValueError(f"No feasible scheduling options for {name}.")

        must_run = bool(appliance["must_run_daily"])
        min_runs = 1 if must_run else 0
        max_runs = int(appliance["max_daily_runs"])

        # How many runs physically fit in the window?
        if unint:
            capacity, last_finish = 0, -1
            for start in sorted(options):          # greedy interval packing
                if start >= last_finish:
                    capacity += 1
                    last_finish = start + duration
        else:
            capacity = len(options) // duration

        max_runs = min(max_runs, capacity)

        if max_runs < min_runs:
            raise ValueError(
                f"Not enough feasible time to schedule the required "
                f"number of runs for {name}."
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
        raise ValueError("No shiftable appliances were found.")

    return space


# --------------------------------------------------
# 3. Random Genes and Individuals
# --------------------------------------------------

def sample_uninterruptible_starts(appliance, run_count, rng):
    """Random non-overlapping start hours (randomized backtracking)."""

    duration = appliance["duration"]

    def search(available, remaining):
        if remaining == 0:
            return []
        if len(available) < remaining:
            return None
        candidates = list(available)
        rng.shuffle(candidates)
        for start in candidates:
            rest = [o for o in available
                    if not runs_overlap(start, o, duration)]
            result = search(rest, remaining - 1)
            if result is not None:
                return [start] + result
        return None

    result = search(list(appliance["options"]), run_count)
    if result is None:
        raise ValueError(
            f"Could not generate {run_count} non-overlapping runs "
            f"for {appliance['appliance_name']}."
        )
    return sorted(result)


def random_gene(appliance, rng):
    """All runs for one appliance, with a random number of runs."""

    run_count = rng.randint(appliance["min_runs"], appliance["max_runs"])

    if run_count == 0:
        return []

    if is_unint(appliance["cycle_type"]):
        return sample_uninterruptible_starts(appliance, run_count, rng)

    hours = rng.sample(appliance["options"], run_count * appliance["duration"])
    d = appliance["duration"]
    return normalize_gene([hours[i * d:(i + 1) * d] for i in range(run_count)])


def random_individual(space, rng):
    return [random_gene(appliance, rng) for appliance in space]


# --------------------------------------------------
# 4. Decode / Encode
# --------------------------------------------------

SCHEDULE_COLUMNS = [
    "appliance_id", "appliance_name", "cycle_type",
    "start_hour", "duration_hours", "operating_hours",
]


def decode(individual, space):
    """Chromosome -> schedule DataFrame (one row per run)."""

    if len(individual) != len(space):
        raise ValueError("Chromosome length does not match gene space.")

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

    return pd.DataFrame(rows, columns=SCHEDULE_COLUMNS)


def encode_baseline_schedule(baseline_schedule, space):
    """Convert the baseline schedule into a chromosome (with validation)."""

    genes = []

    for appliance in space:
        name = appliance["appliance_name"]
        rows = baseline_schedule[
            baseline_schedule["appliance_id"] == appliance["appliance_id"]
        ]

        if not appliance["min_runs"] <= len(rows) <= appliance["max_runs"]:
            raise ValueError(f"Baseline run count is invalid for {name}.")

        runs = []
        for _, row in rows.iterrows():

            if is_unint(appliance["cycle_type"]):
                if pd.isna(row["start_hour"]):
                    raise ValueError(f"Missing baseline start hour for {name}.")
                start = int(row["start_hour"])
                if start not in appliance["options"]:
                    raise ValueError(f"Infeasible baseline start hour for {name}.")
                runs.append(start)

            else:
                hours = row["operating_hours"]
                if not isinstance(hours, (list, tuple)):
                    raise ValueError(f"Invalid baseline operating hours for {name}.")
                hours = sorted(int(h) for h in hours)
                if (len(hours) != appliance["duration"]
                        or len(set(hours)) != len(hours)
                        or not all(h in appliance["options"] for h in hours)):
                    raise ValueError(f"Infeasible baseline operating hours for {name}.")
                runs.append(hours)

        if is_unint(appliance["cycle_type"]):
            for i in range(len(runs)):
                for j in range(i + 1, len(runs)):
                    if runs_overlap(runs[i], runs[j], appliance["duration"]):
                        raise ValueError(f"Overlapping baseline runs for {name}.")
        else:
            flat = [h for run in runs for h in run]
            if len(flat) != len(set(flat)):
                raise ValueError(f"Overlapping baseline hours for {name}.")

        genes.append(normalize_gene(runs))

    return genes


# --------------------------------------------------
# 5. Fitness (penalty + cache)
# --------------------------------------------------

def service_penalty(individual, space, skip_penalty_per_priority):
    """Penalty for every optional appliance that is not run at all."""
    return sum(
        skip_penalty_per_priority * appliance["priority"]
        for gene, appliance in zip(individual, space)
        if not gene
    )


def fitness_with_penalty(individual, space, context, cache=None,
                         skip_penalty_per_priority=DEFAULT_SKIP_PENALTY_PER_PRIORITY):
    """
    Lower is better.
      * Violations receive a large FINITE penalty:
            PENALTY_BASE + PENALTY_PER_VIOLATION * number_of_violations
      * Feasible schedules get evaluate_schedule()'s fitness plus the
        service penalty for skipped optional appliances.
    The cache avoids re-simulating identical chromosomes (the penalty is
    constant within one run, so cached values stay valid).
    """

    key = individual_key(individual) if cache is not None else None
    if key is not None and key in cache:
        return cache[key]

    evaluation = evaluate_schedule(decode(individual, space), context)

    if evaluation["violations"]:
        fitness = (PENALTY_BASE
                   + PENALTY_PER_VIOLATION * len(evaluation["violations"]))
    else:
        penalty = service_penalty(individual, space, skip_penalty_per_priority)
        base_fitness = evaluation["fitness"]
        fitness = base_fitness + penalty
        evaluation = {
            **evaluation,
            "base_fitness": base_fitness,      # cost/peak objective only
            "fitness": fitness,                # base_fitness + service penalty
            "service_penalty": penalty,
        }

    result = (fitness, evaluation)
    if key is not None:
        cache[key] = result
    return result


# --------------------------------------------------
# 6. Selection and Crossover
# --------------------------------------------------

def tournament_select(population, fitnesses, tournament_k, rng):
    contenders = rng.sample(range(len(population)), tournament_k)
    return population[min(contenders, key=lambda i: fitnesses[i])]


def crossover(parent1, parent2, rng):
    """Uniform crossover at appliance level: each whole appliance gene
    (all of its runs) comes from one parent, so runs stay valid."""

    child1, child2 = [], []
    for gene1, gene2 in zip(parent1, parent2):
        first, second = (gene1, gene2) if rng.random() < 0.5 else (gene2, gene1)
        child1.append(copy_gene(first))
        child2.append(copy_gene(second))
    return child1, child2


# --------------------------------------------------
# 7. Mutation (local moves that keep every rule valid)
# --------------------------------------------------

def _mutate_unint(gene, appliance, rng):
    starts = list(gene)
    d = appliance["duration"]
    options = appliance["options"]

    def free_starts(others):
        return [s for s in options
                if not any(runs_overlap(s, o, d) for o in others)]

    moves = ["shift"]
    if len(starts) < appliance["max_runs"]:
        moves.append("add")
    if len(starts) > appliance["min_runs"]:
        moves.append("remove")
    move = rng.choice(moves)

    if move == "add":
        free = free_starts(starts)
        if free:
            starts.append(rng.choice(free))

    elif move == "remove":
        starts.pop(rng.randrange(len(starts)))

    elif starts:                                   # shift one run
        i = rng.randrange(len(starts))
        others = starts[:i] + starts[i + 1:]
        free = free_starts(others)
        near = [starts[i] + s for s in (-2, -1, 1, 2)]
        near = [s for s in near if s in free]
        if near and rng.random() < 0.5:            # small step
            starts[i] = rng.choice(near)
        elif free:                                 # random restart of this run
            starts[i] = rng.choice(free)

    return sorted(starts)


def _mutate_int(gene, appliance, rng):
    runs = [list(run) for run in gene]
    d = appliance["duration"]
    free = [h for h in appliance["options"] if h not in used_hours(runs)]

    moves = ["move_hour"]
    if len(runs) < appliance["max_runs"] and len(free) >= d:
        moves.append("add")
    if len(runs) > appliance["min_runs"]:
        moves.append("remove")
    move = rng.choice(moves)

    if move == "add":
        runs.append(sorted(rng.sample(free, d)))

    elif move == "remove":
        runs.pop(rng.randrange(len(runs)))

    elif runs and free:                            # replace one hour
        run = runs[rng.randrange(len(runs))]
        run[rng.randrange(len(run))] = rng.choice(free)
        run.sort()

    return normalize_gene(runs)


def mutate(individual, space, mutation_rate, rng):
    """Each appliance gene mutates with probability mutation_rate.
    Moves: shift/replace an hour, add a run, remove a run (within limits)."""

    mutated = []
    for gene, appliance in zip(individual, space):
        if rng.random() >= mutation_rate:
            mutated.append(copy_gene(gene))
        elif is_unint(appliance["cycle_type"]):
            mutated.append(_mutate_unint(gene, appliance, rng))
        else:
            mutated.append(_mutate_int(gene, appliance, rng))
    return mutated


# --------------------------------------------------
# 8. Parameter Validation
# --------------------------------------------------

def validate_parameters(pop_size, generations, tournament_k,
                        crossover_rate, mutation_rate, elite):

    for name, value in {"pop_size": pop_size, "generations": generations,
                        "tournament_k": tournament_k, "elite": elite}.items():
        if not isinstance(value, numbers.Integral) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer.")

    if pop_size < 2:
        raise ValueError("Population size must be at least 2.")
    if generations < 1:
        raise ValueError("Generations must be at least 1.")
    if not 1 <= tournament_k <= pop_size:
        raise ValueError("Tournament size must be between 1 and population size.")
    if not 0 <= elite < pop_size:
        raise ValueError("Elite count must be at least 0 and less than population size.")

    for name, value in [("crossover_rate", crossover_rate),
                        ("mutation_rate", mutation_rate)]:
        if (not isinstance(value, numbers.Real) or not math.isfinite(value)
                or not 0 <= value <= 1):
            raise ValueError(f"{name} must be a finite number between 0 and 1.")


# --------------------------------------------------
# 9. Main Genetic Algorithm
# --------------------------------------------------

def run_ga(context, pop_size=80, generations=120, tournament_k=3,
           crossover_rate=0.85, mutation_rate=0.15, elite=2, seed=42,
           seed_baseline=True,
           skip_penalty_per_priority=DEFAULT_SKIP_PENALTY_PER_PRIORITY,
           verbose=True):
    """
    seed_baseline:             put the baseline schedule in the initial population
                               (it is checked for violations first).
    skip_penalty_per_priority: fitness cost of skipping an optional appliance,
                               per priority point (0 disables the penalty).
    For a fair GA vs MA comparison use the same settings in both.
    """

    validate_parameters(pop_size, generations, tournament_k,
                        crossover_rate, mutation_rate, elite)

    rng = random.Random(seed)
    if (not isinstance(skip_penalty_per_priority, numbers.Real)
            or isinstance(skip_penalty_per_priority, bool)
            or not math.isfinite(skip_penalty_per_priority)
            or skip_penalty_per_priority < 0):
        raise ValueError(
            "skip_penalty_per_priority must be a finite number >= 0."
        )

    space = build_gene_space(context)
    cache = {}

    # ---- initial population
    population = []
    if seed_baseline:
        baseline_check = evaluate_schedule(context["baseline_schedule"], context)
        if baseline_check["violations"]:
            raise ValueError(
                "The baseline schedule violates hard constraints, so it "
                f"cannot seed the GA: {baseline_check['violations']}"
            )
        population.append(
            encode_baseline_schedule(context["baseline_schedule"], space)
        )
    while len(population) < pop_size:
        population.append(random_individual(space, rng))

    history = {"best": [], "mean": []}
    best_individual, best_fitness, best_evaluation = None, float("inf"), None

    # ---- evolution loop
    for generation in range(generations):

        scored = [fitness_with_penalty(ind, space, context, cache,
                                       skip_penalty_per_priority)
                  for ind in population]
        fitnesses = [r[0] for r in scored]

        best_index = int(np.argmin(fitnesses))
        if fitnesses[best_index] < best_fitness:
            best_fitness = fitnesses[best_index]
            best_individual = copy_individual(population[best_index])
            best_evaluation = scored[best_index][1]

        history["best"].append(best_fitness)
        history["mean"].append(float(np.mean(fitnesses)))

        if verbose and (generation % 20 == 0 or generation == generations - 1):
            print(f"Generation {generation:3d} | Best: {best_fitness:.4f} "
                  f"| Mean: {np.mean(fitnesses):.4f}")

        if generation == generations - 1:
            break

        # elitism
        new_population = [copy_individual(population[i])
                          for i in np.argsort(fitnesses)[:elite]]

        while len(new_population) < pop_size:
            p1 = tournament_select(population, fitnesses, tournament_k, rng)
            p2 = tournament_select(population, fitnesses, tournament_k, rng)

            if rng.random() < crossover_rate:
                c1, c2 = crossover(p1, p2, rng)
            else:
                c1, c2 = copy_individual(p1), copy_individual(p2)

            new_population.append(mutate(c1, space, mutation_rate, rng))
            if len(new_population) < pop_size:
                new_population.append(mutate(c2, space, mutation_rate, rng))

        population = new_population

    if best_individual is None:
        raise RuntimeError("The GA did not produce a solution.")

    return {
        "best_individual": best_individual,
        "best_schedule": decode(best_individual, space),
        "best_fitness": best_fitness,
        "best_eval": best_evaluation,
        "history": history,
        "space": space,
        "evaluations_simulated": len(cache),
        "evaluations_requested": pop_size * generations,
    }


# --------------------------------------------------
# 10. Run GA Directly
# --------------------------------------------------

if __name__ == "__main__":

    from src.data_uploader import load_data
    from src.modeling.fitness import build_evaluation_context

    data = load_data()

    for scenario in ["sunny", "cloudy", "rainy"]:

        print(f"\n========== {scenario.upper()} SCENARIO ==========")

        context = build_evaluation_context(data, solar_scenario=scenario)
        result = run_ga(context, seed=42, verbose=False)
        evaluation = result["best_eval"]

        if evaluation["violations"]:
            print("No feasible solution was found.")
            print(evaluation["violations"])
            continue

        cost_saving = (1 - evaluation["total_cost"] / context["baseline_cost"]) * 100
        peak_reduction = (1 - evaluation["peak_grid_load"] / context["baseline_peak"]) * 100

        print(f"Baseline cost:  {context['baseline_cost']:.2f}")
        print(f"GA cost:        {evaluation['total_cost']:.2f}")
        print(f"Cost saving:    {cost_saving:.2f}%")
        print(f"\nBaseline peak:  {context['baseline_peak']:.2f}")
        print(f"GA peak:        {evaluation['peak_grid_load']:.2f}")
        print(f"Peak reduction: {peak_reduction:.2f}%")
        print(f"\nBest fitness:   {result['best_fitness']:.4f} "
              f"(base {evaluation['base_fitness']:.4f} + "
              f"service penalty {evaluation['service_penalty']:.2f})")
        print(f"Simulations:    {result['evaluations_simulated']} / "
              f"{result['evaluations_requested']}")

        print("\nBest Schedule:")
        print(result["best_schedule"].to_string(index=False))

        print("\nNumber of runs per appliance:")
        print(result["best_schedule"].groupby("appliance_name").size().to_string())
