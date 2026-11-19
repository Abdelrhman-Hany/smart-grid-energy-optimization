
import pandas as pd
import math

from src.modeling.feasibility import (
    get_feasible_start_times_uninterruptible,
    get_feasible_hours_interruptible
)


def check_hard_constraints(schedule, context):
    violations = []

    required_columns = [
        "appliance_id",
        "cycle_type",
        "start_hour",
        "duration_hours",
        "operating_hours"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in schedule.columns
    ]

    if missing_columns:
        violations.append({
            "appliance_id": None,
            "code": "MALFORMED",
            "message": f"Missing columns: {missing_columns}"
        })
        return violations

    shiftable_ids = set(
        context["shiftable_appliances"]["appliance_id"]
    )

    appliance_types = context["shiftable_appliances"].set_index(
        "appliance_id"
    )["cycle_type"].to_dict()

    appliance_durations = (
        context["shiftable_appliances"]
        .set_index("appliance_id")["duration_hours"]
        .apply(math.ceil)
        .to_dict()
    )

    appliance_data = (
        context["shiftable_appliances"]
        .set_index("appliance_id")
        .to_dict("index")
    )

    scheduled_ids = set(schedule["appliance_id"])

    for appliance_id, appliance in appliance_data.items():
        if appliance["must_run_daily"] and appliance_id not in scheduled_ids:
            violations.append({
                "appliance_id": appliance_id,
                "code": "MISSING_MUST_RUN",
                "message": "Appliance must run daily but is missing from schedule."
            })

        appliance_max_runs = (
        context["shiftable_appliances"]
        .set_index("appliance_id")["max_daily_runs"]
        .to_dict()
    )

    run_counts = schedule["appliance_id"].value_counts()

    for appliance_id, run_count in run_counts.items():
        max_runs = appliance_max_runs.get(appliance_id)

        if max_runs is not None and run_count > max_runs:
            violations.append({
                "appliance_id": appliance_id,
                "code": "TOO_MANY_RUNS",
                "message": f"Maximum allowed runs: {max_runs}, got {run_count}."
            })

    for _, row in schedule.iterrows():
        appliance_id = row["appliance_id"]

        if appliance_id not in shiftable_ids:
            violations.append({
                "appliance_id": appliance_id,
                "code": "UNKNOWN_APPLIANCE",
                "message": "Appliance is not a known shiftable appliance."
            })
            continue

        expected_cycle_type = appliance_types[appliance_id]

        if row["cycle_type"] != expected_cycle_type:
            violations.append({
                "appliance_id": appliance_id,
                "code": "BAD_CYCLE_TYPE",
                "message": f"Expected {expected_cycle_type}, got {row['cycle_type']}."
            })

        expected_duration = appliance_durations[appliance_id]
        actual_duration = row["duration_hours"]

        try:
            actual_duration = float(actual_duration)
        except (TypeError, ValueError):
            actual_duration = None

        if (
            actual_duration is None
            or not math.isfinite(actual_duration)
            or actual_duration != expected_duration
        ):
            violations.append({
                "appliance_id": appliance_id,
                "code": "BAD_DURATION",
                "message": f"Expected duration {expected_duration}, got {actual_duration}."
            })

        appliance = appliance_data[appliance_id]
        cycle_type = expected_cycle_type

        if cycle_type == "uninterruptible":
            start_hour = row["start_hour"]

            if pd.isna(start_hour):
                violations.append({
                    "appliance_id": appliance_id,
                    "code": "BAD_START",
                    "message": "Uninterruptible appliance must have a start_hour."
                })
                continue

            feasible_times = get_feasible_start_times_uninterruptible(
                appliance
            )

            if start_hour not in feasible_times:
                violations.append({
                    "appliance_id": appliance_id,
                    "code": "WINDOW",
                    "message": "Start time is outside the allowed window."
                })

        elif cycle_type == "interruptible":
            operating_hours = row["operating_hours"]

            if not isinstance(operating_hours, list):
                violations.append({
                    "appliance_id": appliance_id,
                    "code": "BAD_OPERATING_HOURS",
                    "message": "Interruptible appliance must have a list of operating hours."
                })
                continue

            if len(operating_hours) != expected_duration:
                violations.append({
                    "appliance_id": appliance_id,
                    "code": "BAD_DURATION",
                    "message": f"Expected {expected_duration} operating hours, got {len(operating_hours)}."
                })

            if len(operating_hours) != len(set(operating_hours)):
                violations.append({
                    "appliance_id": appliance_id,
                    "code": "DUPLICATE_HOURS",
                    "message": "Operating hours contain duplicates."
                })

            feasible_hours = get_feasible_hours_interruptible(
                appliance
            )

            invalid_hours = [
                hour for hour in operating_hours
                if hour not in feasible_hours
            ]

            if invalid_hours:
                violations.append({
                    "appliance_id": appliance_id,
                    "code": "WINDOW",
                    "message": f"Operating hours outside allowed window: {invalid_hours}."
                })

    return violations
