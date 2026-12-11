
from .a1_helpers import copy_individual


def select_pareto_candidates(candidates, evaluations, count):
    """
    Select feasible candidates using Pareto dominance.

    Objectives:
        1. Minimize electricity cost.
        2. Minimize peak grid load.
        3. Minimize service penalty.

    Crowding distance preserves diversity within Pareto fronts.
    """

    if len(candidates) != len(evaluations):
        raise ValueError(
            "Candidates and evaluations must have equal lengths."
        )

    if count <= 0:
        return []

    feasible_indices = [
        i
        for i, evaluation in enumerate(evaluations)
        if (
            not evaluation["violations"]
            and evaluation["total_cost"] is not None
            and evaluation["peak_grid_load"] is not None
        )
    ]

    if not feasible_indices:
        return []

    objectives = {
        i: (
            float(evaluations[i]["total_cost"]),
            float(evaluations[i]["peak_grid_load"]),
            float(evaluations[i].get("service_penalty", 0.0)),
        )
        for i in feasible_indices
    }

    def dominates(first, second):
        first_values = objectives[first]
        second_values = objectives[second]

        return (
            all(a <= b for a, b in zip(first_values, second_values))
            and any(a < b for a, b in zip(first_values, second_values))
        )

    domination_counts = {
        i: 0 for i in feasible_indices
    }

    dominated_candidates = {
        i: [] for i in feasible_indices
    }

    for i in feasible_indices:
        for j in feasible_indices:
            if i == j:
                continue

            if dominates(i, j):
                dominated_candidates[i].append(j)

            elif dominates(j, i):
                domination_counts[i] += 1

    fronts = [
        [
            i for i in feasible_indices
            if domination_counts[i] == 0
        ]
    ]

    while fronts[-1]:
        next_front = []

        for i in fronts[-1]:
            for j in dominated_candidates[i]:
                domination_counts[j] -= 1

                if domination_counts[j] == 0:
                    next_front.append(j)

        if next_front:
            fronts.append(next_front)
        else:
            break

    selected = []

    for front in fronts:
        remaining = count - len(selected)

        if remaining <= 0:
            break

        if len(front) <= remaining:
            selected.extend(front)
            continue

        distances = {
            i: 0.0 for i in front
        }

        for objective_index in range(3):
            ordered = sorted(
                front,
                key=lambda i: objectives[i][objective_index]
            )

            minimum = objectives[ordered[0]][objective_index]
            maximum = objectives[ordered[-1]][objective_index]

            if maximum == minimum:
                continue

            distances[ordered[0]] = float("inf")
            distances[ordered[-1]] = float("inf")

            for position in range(1, len(ordered) - 1):
                previous_value = objectives[
                    ordered[position - 1]
                ][objective_index]

                next_value = objectives[
                    ordered[position + 1]
                ][objective_index]

                distances[ordered[position]] += (
                    next_value - previous_value
                ) / (maximum - minimum)

        ordered_front = sorted(
            front,
            key=lambda i: (-distances[i], i)
        )

        selected.extend(ordered_front[:remaining])
        break

    return [
        copy_individual(candidates[i])
        for i in selected
    ]
