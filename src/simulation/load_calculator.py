import math
import numpy as np


def calculate_fixed_load(fixed_appliances):
    """
    Calculate the 24-hour load profile of fixed appliances.
    """

    fixed_profile = np.zeros(24)

    for _, appliance in fixed_appliances.iterrows():
        duration = math.ceil(appliance["duration_hours"])
        power = appliance["power_kw"]

        fixed_profile[:duration] += power
    return fixed_profile


def calculate_scheduled_load(schedule, appliances):
    """
    Calculate the 24-hour load profile of scheduled appliances.
    """

    scheduled_profile = np.zeros(24)

    appliance_power = appliances.set_index(
        "appliance_id"
    )["power_kw"].to_dict()

    for _, run in schedule.iterrows():

        appliance_id = run["appliance_id"]
        power = appliance_power[appliance_id]

        if run["cycle_type"] == "uninterruptible":

            start = int(run["start_hour"])
            duration = math.ceil(run["duration_hours"])

            scheduled_profile[start:start + duration] += power

        elif run["cycle_type"] == "interruptible":

            operating_hours = run["operating_hours"]

            for hour in operating_hours:
                scheduled_profile[int(hour)] += power

    return scheduled_profile


def calculate_grid_import(
    base_load,
    fixed_load,
    scheduled_load,
    solar_generation ):

    """
    Calculate the electricity imported from the grid.
    """

    total_load = (
        base_load["total_base_load_kw"].to_numpy()
        + fixed_load
        + scheduled_load
    )

    solar = solar_generation["solar_generation_kw"].to_numpy()

    grid_import = np.maximum(0, total_load - solar)

    return total_load, grid_import
