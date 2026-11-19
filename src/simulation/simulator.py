
from src.modeling.appliance_model import build_appliance_model

from src.simulation.load_calculator import (
    calculate_fixed_load,
    calculate_scheduled_load,
    calculate_grid_import
)

from src.simulation.cost_calculator import (
    calculate_hourly_cost,
    calculate_total_cost
)


def simulate_day(schedule, data, solar_scenario="sunny"):
    
    # 1. Build appliance model
    appliance_model, shiftable_appliances, fixed_appliances = (
        build_appliance_model(
            data["appliances"],
            data["constraints"]
        )
    )

    # 2. Calculate fixed appliance load
    fixed_load = calculate_fixed_load(fixed_appliances)

    # 3. Calculate scheduled appliance load
    scheduled_load = calculate_scheduled_load(
        schedule,
        appliances=data["appliances"]
    )

    # 4. Select solar generation scenario
    solar_scenario = solar_scenario.lower()
    solar_key = f"solar_{solar_scenario}"

    if solar_key not in data:
        raise ValueError(
            f"Unknown solar scenario: {solar_scenario}"
        )

    solar_generation = data[solar_key]

    # 5. Calculate total load and grid import
    total_load, grid_import = calculate_grid_import(
        base_load=data["base_load"],
        fixed_load=fixed_load,
        scheduled_load=scheduled_load,
        solar_generation=solar_generation
    )

    # 6. Calculate hourly electricity cost
    hourly_cost = calculate_hourly_cost(
        grid_import,
        data["elect_prices"]
    )

    # 7. Calculate total electricity cost
    total_cost = calculate_total_cost(hourly_cost)

    # 8. Calculate peak grid load
    peak_grid_load = grid_import.max()

    # 9. Collect simulation results
    results = {
        "fixed_load": fixed_load,
        "scheduled_load": scheduled_load,
        "total_load": total_load,
        "grid_import": grid_import,
        "hourly_cost": hourly_cost,
        "total_cost": total_cost,
        "peak_grid_load": peak_grid_load
    }

    return results
