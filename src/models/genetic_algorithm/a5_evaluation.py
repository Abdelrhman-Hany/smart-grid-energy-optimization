
from src.modeling.fitness import evaluate_schedule

from .a1_helpers import individual_key
from .a4_encoding import decode


PENALTY_BASE = 1000.0
PENALTY_PER_VIOLATION = 100.0
DEFAULT_SKIP_PENALTY_PER_PRIORITY = 0.05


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
