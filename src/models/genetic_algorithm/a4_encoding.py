
import pandas as pd

from .a1_helpers import (
    is_unint,
    normalize_gene,
    runs_overlap,
)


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
