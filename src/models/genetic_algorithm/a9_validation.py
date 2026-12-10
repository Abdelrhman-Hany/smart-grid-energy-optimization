
import math
import numbers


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
