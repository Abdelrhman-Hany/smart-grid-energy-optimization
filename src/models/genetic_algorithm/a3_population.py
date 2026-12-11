
import random

from .a1_helpers import (
    is_unint,
    normalize_gene,
    runs_overlap,
    individual_key,
)
from .a8_mutation import mutate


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


def generate_baseline_variants(
    baseline_individual,
    space,
    count,
    mutation_rate,
    rng,
):
    """
    Generate unique baseline-derived individuals.

    These candidates are created by applying the existing
    constraint-aware mutation operator to the baseline.

    Hard constraints are evaluated later by the GA.
    """

    if count < 0:
        raise ValueError("count must be >= 0.")

    if not 0 <= mutation_rate <= 1:
        raise ValueError("mutation_rate must be between 0 and 1.")

    candidates = []
    seen = {
        individual_key(baseline_individual)
    }

    max_attempts = count * 20

    attempts = 0

    while (
        len(candidates) < count
        and attempts < max_attempts
    ):

        candidate = mutate(
            baseline_individual,
            space,
            mutation_rate,
            rng,
        )

        key = individual_key(candidate)

        if key not in seen:
            seen.add(key)
            candidates.append(candidate)

        attempts += 1

    return candidates
