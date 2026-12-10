
from .a1_helpers import (
    is_unint,
    copy_gene,
    normalize_gene,
    runs_overlap,
    used_hours,
)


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
