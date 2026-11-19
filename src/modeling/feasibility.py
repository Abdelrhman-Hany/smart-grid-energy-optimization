import math

def get_feasible_start_times_uninterruptible(appliance):
    """
    Return all valid starting hours for an uninterruptible appliance.
    """

    earliest = int(appliance["earliest_start_hour"])
    latest = int(appliance["latest_finish_hour"])
    duration = math.ceil(appliance["duration_hours"])

    feasible_times = []

    for start in range(earliest, latest):
        if start + duration <= latest:
            feasible_times.append(start)

    return feasible_times


def get_feasible_hours_interruptible(appliance):
    """
    Return all available operating hours for an interruptible appliance.
    """

    earliest = int(appliance["earliest_start_hour"])
    latest = int(appliance["latest_finish_hour"])

    return list(range(earliest, latest))
