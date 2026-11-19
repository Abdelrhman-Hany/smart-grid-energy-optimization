
import math
import pandas as pd

from src.modeling.appliance_model import build_appliance_model

from src.modeling.feasibility import (
    get_feasible_start_times_uninterruptible,
    get_feasible_hours_interruptible
)


def create_baseline_schedule(data):

    # 1. Build appliance model
    appliance_model, shiftable_appliances, fixed_appliances = (
        build_appliance_model(
            data["appliances"],
            data["constraints"]
        )
    )

    baseline_rows = []

    # 2. Schedule each shiftable appliance
    for _, appliance in shiftable_appliances.iterrows():

        appliance_id = appliance["appliance_id"]
        appliance_name = appliance["appliance_name"]

        cycle_type = appliance["cycle_type"]
        duration = math.ceil(appliance["duration_hours"])

        # 3. Handle uninterruptible appliances
        if cycle_type == "uninterruptible":

            feasible_times = get_feasible_start_times_uninterruptible(
                appliance
            )

            if not feasible_times:
                raise ValueError(
                    f"No feasible start time for {appliance_name}"
                )

            start_hour = feasible_times[0]
            operating_hours = None

        # 4. Handle interruptible appliances
        elif cycle_type == "interruptible":

            feasible_hours = get_feasible_hours_interruptible(
                appliance
            )

            if len(feasible_hours) < duration:
                raise ValueError(
                    f"Not enough feasible hours for {appliance_name}"
                )

            start_hour = None
            operating_hours = feasible_hours[:duration]

        else:
            raise ValueError(
                f"Unknown cycle type for {appliance_name}: {cycle_type}"
            )

        # 5. Store appliance schedule
        baseline_rows.append({
            "appliance_id": appliance_id,
            "appliance_name": appliance_name,
            "cycle_type": cycle_type,
            "start_hour": start_hour,
            "duration_hours": duration,
            "operating_hours": operating_hours
        })

    # 6. Convert schedule records to DataFrame
    baseline_schedule = pd.DataFrame(baseline_rows)

    return baseline_schedule
