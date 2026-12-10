
import random

from .a1_helpers import (
    is_unint,
    normalize_gene,
    runs_overlap,
)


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
