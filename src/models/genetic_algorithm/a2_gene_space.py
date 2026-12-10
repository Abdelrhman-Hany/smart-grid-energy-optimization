
import math

from src.modeling.feasibility import (
    get_feasible_start_times_uninterruptible,
    get_feasible_hours_interruptible,
)

from .a1_helpers import is_unint


def build_gene_space(context):
    space = []

    for _, appliance in context["shiftable_appliances"].iterrows():
        name = appliance["appliance_name"]
        cycle_type = appliance["cycle_type"]
        unint = is_unint(cycle_type)

        if unint:
            options = get_feasible_start_times_uninterruptible(appliance)
        else:
            options = get_feasible_hours_interruptible(appliance)

        duration = math.ceil(
            float(appliance["duration_hours"])
        )

        if duration <= 0:
            raise ValueError(f"Invalid duration for {name}.")

        if not options:
            raise ValueError(f"No feasible scheduling options for {name}.")

        must_run = bool(appliance["must_run_daily"])
        min_runs = 1 if must_run else 0
        max_runs = int(appliance["max_daily_runs"])

        # Calculate physical run capacity.
        if unint:
            capacity = 0
            last_finish = -1

            for start in sorted(options):
                if start >= last_finish:
                    capacity += 1
                    last_finish = start + duration
        else:
            capacity = len(options) // duration

        max_runs = min(max_runs, capacity)

        if max_runs < min_runs:
            raise ValueError(f"Insufficient feasible time for {name}.")

        space.append({
            "appliance_id": appliance["appliance_id"],
            "appliance_name": name,
            "cycle_type": cycle_type,
            "duration": duration,
            "options": list(options),
            "min_runs": min_runs,
            "max_runs": max_runs,
            "must_run": must_run,
            "priority": int(appliance["priority"]),
        })

    if not space:
        raise ValueError("No shiftable appliances were found.")

    return space
