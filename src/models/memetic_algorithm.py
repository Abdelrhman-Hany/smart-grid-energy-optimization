"""
Memetic Algorithm (MA) = Genetic Algorithm + Local Search.

The GA part is reused as-is from genetic_algorithm.py (selection, crossover,
mutation, evaluation).  The only new ingredient is `local_search`, which takes
a schedule and nudges appliances a few hours forward/backward in time, keeping
every move that makes the schedule better (hill climbing).

Lower fitness is better everywhere in this project.
"""

import random

import numpy as np

from src.evaluation.load_calculator import calculate_fixed_load
from src.modeling.fitness import create_adaptive_fitness
from src.models.genetic_algorithm import (
    DEFAULT_SKIP_PENALTY_PER_PRIORITY,
    build_gene_space,
    random_individual,
    encode_baseline_schedule,
    evaluate_individual,
    score_population,
    tournament_select,
    crossover,
    mutate,
    validate_parameters,
    copy_individual,
    decode,
    is_unint,
    runs_overlap,
    normalize_gene,
)


# ==========================================================
# 1. NEIGHBOURHOOD: which "small moves" are we allowed to try?
# ==========================================================

def neighbors_unint(gene, appliance, radius):
    """
    gene = list of start hours, e.g. [11].
    Neighbour = same gene but ONE start hour moved by -radius..+radius hours.
    A move is kept only if the new start is an allowed hour and the run does
    not overlap another run of the same appliance.
    """
    duration = appliance["duration"]
    options = set(appliance["options"])
    result = []

    for i, start in enumerate(gene):
        others = gene[:i] + gene[i + 1:]

        for step in range(-radius, radius + 1):
            if step == 0:
                continue

            new_start = start + step

            if new_start not in options:
                continue

            if any(runs_overlap(new_start, other, duration) for other in others):
                continue

            result.append(sorted(others + [new_start]))

    return result


def neighbors_int(gene, appliance, radius):
    """
    gene = list of runs, each run is a list of hours, e.g. [[9, 10, 11]].
    Two kinds of small moves:
      (a) move ONE hour of a run by -radius..+radius
      (b) shift the WHOLE run by -radius..+radius
    New hours must be allowed and must not be used by another run.
    """
    options = set(appliance["options"])
    result = []

    for r_i, run in enumerate(gene):
        other_runs = [list(r) for k, r in enumerate(gene) if k != r_i]
        other_hours = {h for r in other_runs for h in r}

        for step in range(-radius, radius + 1):
            if step == 0:
                continue

            # (a) move a single hour
            for h_i, hour in enumerate(run):
                new_hour = hour + step

                if (
                    new_hour not in options
                    or new_hour in other_hours
                    or new_hour in run
                ):
                    continue

                new_run = list(run)
                new_run[h_i] = new_hour
                new_run.sort()
                result.append(normalize_gene(other_runs + [new_run]))

            # (b) shift the whole run
            shifted = [h + step for h in run]

            if all(h in options and h not in other_hours for h in shifted):
                result.append(normalize_gene(other_runs + [sorted(shifted)]))

    return result


# ==========================================================
# 2. LOCAL SEARCH (hill climbing)
# ==========================================================

def local_search(
    individual,
    space,
    context,
    evaluation_cache,
    skip_penalty_per_priority=DEFAULT_SKIP_PENALTY_PER_PRIORITY,
    radius=2,
    max_passes=3,
):
    """
    Improve one individual by small time shifts.

    For every appliance, try all its neighbours; keep the best one if it
    beats the current schedule.  Repeat over all appliances until a full pass
    brings no improvement (or max_passes is reached).

    The score used here is evaluate_individual(...)["fitness"]: a FIXED
    objective (0.5*cost + 0.5*peak, + service penalty) so that comparisons
    inside the local search are consistent.
    """
    current = copy_individual(individual)

    current_fit = evaluate_individual(
        current, space, context, evaluation_cache, skip_penalty_per_priority
    )["fitness"]

    for _ in range(max_passes):

        improved = False

        for g_i, appliance in enumerate(space):

            gene = current[g_i]

            if not gene:  # appliance is skipped in this schedule
                continue

            if is_unint(appliance["cycle_type"]):
                candidates = neighbors_unint(gene, appliance, radius)
            else:
                candidates = neighbors_int(gene, appliance, radius)

            best_gene = None
            best_fit = current_fit

            for candidate in candidates:

                trial = current[:g_i] + [candidate] + current[g_i + 1:]

                fit = evaluate_individual(
                    trial, space, context, evaluation_cache,
                    skip_penalty_per_priority,
                )["fitness"]

                if fit < best_fit - 1e-12:
                    best_fit = fit
                    best_gene = candidate

            if best_gene is not None:
                current[g_i] = best_gene
                current_fit = best_fit
                improved = True

        if not improved:
            break

    return current, current_fit


# ==========================================================
# 2b. FAST LOCAL SEARCH (numpy, incremental evaluation)
# ==========================================================

class FastEvaluator:
    """
    Computes the SAME fixed objective as evaluate_individual() but with numpy
    only (no pandas), so a neighbour can be scored in microseconds.

    It assumes the schedule is feasible.  That is safe inside the local search
    because every neighbour is built to respect the allowed hours, the number
    of runs and the no-overlap rule.
    """

    def __init__(
        self,
        context,
        space,
        skip_penalty_per_priority=DEFAULT_SKIP_PENALTY_PER_PRIORITY,
    ):
        data = context["data"]

        base = data["base_load"]["total_base_load_kw"].to_numpy(dtype=float)
        fixed = calculate_fixed_load(context["fixed_appliances"])
        self.static = base + fixed          # load we cannot move

        solar_key = f"solar_{context['solar_scenario'].lower()}"
        self.solar = data[solar_key]["solar_generation_kw"].to_numpy(dtype=float)
        self.price = data["elect_prices"]["price_per_kwh"].to_numpy(dtype=float)

        self.base_cost = context["baseline_cost"]
        self.base_peak = context["baseline_peak"]

        power = (
            context["shiftable_appliances"]
            .set_index("appliance_id")["power_kw"]
            .to_dict()
        )

        self.space = space
        self.power = [float(power[a["appliance_id"]]) for a in space]
        self.skip_penalty = skip_penalty_per_priority

    def gene_profile(self, g_i, gene):
        """24-hour load (kW) produced by ONE appliance's gene."""
        profile = np.zeros(24)
        appliance = self.space[g_i]
        power = self.power[g_i]

        if is_unint(appliance["cycle_type"]):
            duration = appliance["duration"]
            for start in gene:
                profile[start:start + duration] += power
        else:
            for run in gene:
                for hour in run:
                    profile[hour] += power

        return profile

    def profile(self, individual):
        total = np.zeros(24)
        for g_i, gene in enumerate(individual):
            total += self.gene_profile(g_i, gene)
        return total

    def penalty(self, individual):
        return sum(
            self.skip_penalty * a["priority"]
            for gene, a in zip(individual, self.space)
            if not gene
        )

    def score_many(self, profiles):
        """profiles: array (K, 24) of scheduled load. Returns fit, cost, peak, sq."""
        grid = np.maximum(0.0, self.static + profiles - self.solar)
        cost = grid @ self.price
        peak = grid.max(axis=1)
        fit = 0.5 * cost / self.base_cost + 0.5 * peak / self.base_peak
        sq = (grid ** 2).sum(axis=1)     # tie-breaker: smaller = flatter grid load
        return fit, cost, peak, sq

    def fitness(self, individual):
        fit, _, _, _ = self.score_many(self.profile(individual)[None, :])
        return float(fit[0]) + self.penalty(individual)


def relocation_neighbors(gene, appliance, hours):
    """
    BIG moves, aimed at the peak: take a run that is active during one of the
    given hours and move it ANYWHERE it is allowed (not only +-radius).
    """
    options = appliance["options"]
    hours = set(int(h) for h in hours)
    result = []

    if is_unint(appliance["cycle_type"]):
        duration = appliance["duration"]

        for i, start in enumerate(gene):

            if not hours.intersection(range(start, start + duration)):
                continue

            others = gene[:i] + gene[i + 1:]

            for new_start in options:

                if new_start == start:
                    continue

                if any(runs_overlap(new_start, o, duration) for o in others):
                    continue

                result.append(sorted(others + [new_start]))

    else:
        used = {h for run in gene for h in run}

        for r_i, run in enumerate(gene):
            other_runs = [list(r) for k, r in enumerate(gene) if k != r_i]

            for hour in run:

                if hour not in hours:
                    continue

                for new_hour in options:

                    if new_hour in used:
                        continue

                    new_run = sorted([h for h in run if h != hour] + [new_hour])
                    result.append(normalize_gene(other_runs + [new_run]))

    return result


def fast_local_search(
    individual,
    evaluator,
    radius=2,
    use_relocation=True,
    use_tiebreak=True,
    max_iters=60,
):
    """
    Steepest-descent hill climbing.

    Every iteration: build ALL neighbours of ALL appliances, score them at once
    with numpy, and apply the single best improving move.  Stop when nothing
    improves.

      * small shifts (+-radius hours)                      -> fine tuning
      * relocation of appliances running at the peak hour  -> attacks the peak
      * tie-breaker: if the fitness does not change, prefer the flatter grid
        load (smaller sum of squares).  This lets the search walk across the
        flat "plateaus" that max() creates.
    """
    EPS = 1e-9
    space = evaluator.space

    current = copy_individual(individual)
    profile = evaluator.profile(current)

    fit, _, _, sq = evaluator.score_many(profile[None, :])
    fit, sq = float(fit[0]), float(sq[0])

    for _ in range(max_iters):

        grid = np.maximum(0.0, evaluator.static + profile - evaluator.solar)
        peak_hours = np.flatnonzero(grid >= grid.max() - EPS)

        moves = []
        profiles = []

        for g_i, appliance in enumerate(space):

            gene = current[g_i]

            if not gene:
                continue

            rest = profile - evaluator.gene_profile(g_i, gene)

            if is_unint(appliance["cycle_type"]):
                candidates = neighbors_unint(gene, appliance, radius)
            else:
                candidates = neighbors_int(gene, appliance, radius)

            if use_relocation:
                candidates = candidates + relocation_neighbors(
                    gene, appliance, peak_hours
                )

            for candidate in candidates:
                moves.append((g_i, candidate))
                profiles.append(rest + evaluator.gene_profile(g_i, candidate))

        if not moves:
            break

        f, _, _, s = evaluator.score_many(np.array(profiles))

        better = f < fit - EPS

        if use_tiebreak:
            better |= (np.abs(f - fit) <= EPS) & (s < sq - 1e-6)

        idx = np.flatnonzero(better)

        if idx.size == 0:
            break

        best_f = f[idx].min()
        near = idx[f[idx] <= best_f + EPS]
        pick = near[np.argmin(s[near])]

        g_i, candidate = moves[pick]
        current[g_i] = candidate
        profile = evaluator.profile(current)       # recompute: no float drift
        fit, sq = float(f[pick]), float(s[pick])

    return current, fit + evaluator.penalty(current)


# ==========================================================
# 3. MAIN MA
# ==========================================================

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
    """
    Same loop as run_ga, plus: after crossover+mutation, each new child is
    improved by local_search with probability ls_rate (Lamarckian MA: the
    improved child REPLACES the original and enters the next generation).
    """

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


# ==========================================================
# 4. RUN DIRECTLY
# ==========================================================

if __name__ == "__main__":

    from src.data_uploader import load_data
    from src.modeling.fitness import build_evaluation_context

    data = load_data()

    for scenario in ["sunny", "cloudy", "rainy"]:

        context = build_evaluation_context(data, solar_scenario=scenario)
        result = run_ma(context, seed=42, verbose=False)
        ev = result["best_eval"]

        print(
            f"{scenario:7s} | cost {context['baseline_cost']:.2f} -> "
            f"{ev['total_cost']:.2f} | peak {context['baseline_peak']:.2f} -> "
            f"{ev['peak_grid_load']:.2f} | simulations "
            f"{result['evaluations_simulated']}"
        )
