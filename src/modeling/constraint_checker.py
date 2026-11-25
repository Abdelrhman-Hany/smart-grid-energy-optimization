
import pandas as pd
import math
from numbers import Real

from src.modeling.feasibility import (
    get_feasible_start_times_uninterruptible,
    get_feasible_hours_interruptible
)


def check_required_columns(schedule):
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
        return [{
            "appliance_id": None,
            "code": "MALFORMED",
            "message": f"Missing columns: {missing_columns}"
        }]

    return []


def check_required_appliances(schedule, context):
    violations = []
    scheduled_ids = set(schedule["appliance_id"])

    appliance_data = (
        context["shiftable_appliances"]
        .set_index("appliance_id")
        .to_dict("index")
    )

    for appliance_id, appliance in appliance_data.items():
        if appliance["must_run_daily"] and appliance_id not in scheduled_ids:
            violations.append({
                "appliance_id": appliance_id,
                "code": "MISSING_MUST_RUN",
                "message": "Appliance must run daily but is missing from schedule."
            })

    return violations


def check_max_runs(schedule, context):
    violations = []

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

    return violations


def check_overlapping_runs(schedule, context):
    violations = []

    appliance_data = (
        context["shiftable_appliances"]
        .set_index("appliance_id")
        .to_dict("index")
    )

    for appliance_id, appliance_runs in schedule.groupby("appliance_id"):

        if len(appliance_runs) <= 1:
            continue

        if appliance_id not in appliance_data:
            continue

        cycle_type = appliance_data[appliance_id]["cycle_type"]
        occupied_hours = set()

        for _, row in appliance_runs.iterrows():

            if cycle_type == "uninterruptible":
                try:
                    start_hour = float(row["start_hour"])
                    duration = float(row["duration_hours"])
                except (TypeError, ValueError):
                    continue

                if (
                    not math.isfinite(start_hour)
                    or not math.isfinite(duration)
                    or not start_hour.is_integer()
                    or start_hour < 0
                    or start_hour > 23
                    or duration <= 0
                ):
                    continue

                current_hours = set(
                    range(
                        int(start_hour),
                        int(start_hour) + math.ceil(duration)
                    )
                )

            elif cycle_type == "interruptible":
                operating_hours = row["operating_hours"]

                if not isinstance(operating_hours, list):
                    continue

                try:
                    current_hours = set(operating_hours)
                except TypeError:
                    continue

            else:
                continue

            overlapping_hours = occupied_hours.intersection(
                current_hours
            )

            if overlapping_hours:
                violations.append({
                    "appliance_id": appliance_id,
                    "code": "OVERLAPPING_RUNS",
                    "message": (
                        f"Operating hours overlap: "
                        f"{sorted(overlapping_hours)}."
                    )
                })

            occupied_hours.update(current_hours)

    return violations


def check_hour_range(appliance_id, row, cycle_type):
    violations = []

    if cycle_type == "uninterruptible":
        hours = [row["start_hour"]]

    elif cycle_type == "interruptible":
        operating_hours = row["operating_hours"]

        if not isinstance(operating_hours, list):
            return violations

        hours = operating_hours

    else:
        return violations

    for hour in hours:
        if (
            isinstance(hour, bool)
            or not isinstance(hour, Real)
            or not math.isfinite(float(hour))
            or hour != int(hour)
            or hour < 0
            or hour > 23
        ):
            violations.append({
                "appliance_id": appliance_id,
                "code": "INVALID_HOUR",
                "message": (
                    f"Invalid hour value: {hour}. "
                    "Hours must be integers between 0 and 23."
                )
            })

    return violations


def check_appliance_type(appliance_id, row, appliance_types):
    expected_cycle_type = appliance_types[appliance_id]

    if row["cycle_type"] != expected_cycle_type:
        return [{
            "appliance_id": appliance_id,
            "code": "BAD_CYCLE_TYPE",
            "message": f"Expected {expected_cycle_type}, got {row['cycle_type']}."
        }]

    return []


def check_appliance_duration(appliance_id, row, appliance_durations):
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
        return [{
            "appliance_id": appliance_id,
            "code": "BAD_DURATION",
            "message": f"Expected duration {expected_duration}, got {actual_duration}."
        }]

    return []


def check_uninterruptible_schedule(appliance_id, row, appliance):
    start_hour = row["start_hour"]

    if pd.isna(start_hour):
        return [{
            "appliance_id": appliance_id,
            "code": "BAD_START",
            "message": "Uninterruptible appliance must have a start_hour."
        }]

    feasible_times = get_feasible_start_times_uninterruptible(
        appliance
    )

    if start_hour not in feasible_times:
        return [{
            "appliance_id": appliance_id,
            "code": "WINDOW",
            "message": "Start time is outside the allowed window."
        }]

    return []


def check_interruptible_schedule(
    appliance_id,
    row,
    appliance,
    expected_duration
):
    violations = []
    operating_hours = row["operating_hours"]

    if not isinstance(operating_hours, list):
        return [{
            "appliance_id": appliance_id,
            "code": "BAD_OPERATING_HOURS",
            "message": "Interruptible appliance must have a list of operating hours."
        }]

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


def check_cycle_type_consistency(appliance_id, row, cycle_type):
    violations = []

    start_hour = row["start_hour"]
    operating_hours = row["operating_hours"]

    start_is_missing = (
        start_hour is None
        or (
            isinstance(start_hour, Real)
            and math.isnan(float(start_hour))
        )
    )

    operating_hours_is_missing = (
        operating_hours is None
        or (
            isinstance(operating_hours, Real)
            and math.isnan(float(operating_hours))
        )
    )

    if cycle_type == "uninterruptible":

        if not operating_hours_is_missing:
            violations.append({
                "appliance_id": appliance_id,
                "code": "UNEXPECTED_OPERATING_HOURS",
                "message": (
                    "Uninterruptible appliance must not have operating_hours."
                )
            })

    elif cycle_type == "interruptible":

        if not start_is_missing:
            violations.append({
                "appliance_id": appliance_id,
                "code": "UNEXPECTED_START_HOUR",
                "message": (
                    "Interruptible appliance must not have a start_hour."
                )
            })

    return violations


def check_schedule_row(
    row,
    shiftable_ids,
    appliance_types,
    appliance_durations,
    appliance_data
):
    appliance_id = row["appliance_id"]
    violations = []

    if appliance_id not in shiftable_ids:
        return [{
            "appliance_id": appliance_id,
            "code": "UNKNOWN_APPLIANCE",
            "message": "Appliance is not a known shiftable appliance."
        }]

    violations.extend(
        check_appliance_type(
            appliance_id,
            row,
            appliance_types
        )
    )

    violations.extend(
        check_appliance_duration(
            appliance_id,
            row,
            appliance_durations
        )
    )

    appliance = appliance_data[appliance_id]
    cycle_type = appliance_types[appliance_id]
    expected_duration = appliance_durations[appliance_id]

    violations.extend(
        check_cycle_type_consistency(
            appliance_id,
            row,
            cycle_type
        )
    )

    hour_violations = check_hour_range(
        appliance_id,
        row,
        cycle_type
    )

    violations.extend(hour_violations)

    if hour_violations:
        return violations

    if cycle_type == "uninterruptible":

        violations.extend(
            check_uninterruptible_schedule(
                appliance_id,
                row,
                appliance
            )
        )

    elif cycle_type == "interruptible":

        violations.extend(
            check_interruptible_schedule(
                appliance_id,
                row,
                appliance,
                expected_duration
            )
        )

    return violations


def check_hard_constraints(schedule, context):
    violations = check_required_columns(schedule)

    if violations:
        return violations

    shiftable_appliances = context["shiftable_appliances"]

    shiftable_ids = set(
        shiftable_appliances["appliance_id"]
    )

    appliance_types = (
        shiftable_appliances
        .set_index("appliance_id")["cycle_type"]
        .to_dict()
    )

    appliance_durations = (
        shiftable_appliances
        .set_index("appliance_id")["duration_hours"]
        .apply(math.ceil)
        .to_dict()
    )

    appliance_data = (
        shiftable_appliances
        .set_index("appliance_id")
        .to_dict("index")
    )

    violations.extend(
        check_required_appliances(schedule, context)
    )

    violations.extend(
        check_max_runs(schedule, context)
    )

    violations.extend(
        check_overlapping_runs(schedule, context)
    )

    for _, row in schedule.iterrows():
        violations.extend(
            check_schedule_row(
                row,
                shiftable_ids,
                appliance_types,
                appliance_durations,
                appliance_data
            )
        )

    return violations
