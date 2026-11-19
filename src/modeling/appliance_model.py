
import pandas as pd


def build_appliance_model(appliances, constraints):
    """
    Merge appliance profiles with their scheduling constraints,
    then separate shiftable and fixed appliances.

    Returns:
        appliance_model: All appliances with their constraints.
        shiftable_appliances: Appliances that can be scheduled.
        fixed_appliances: Appliances that run continuously.
    """

    # Merge appliance profiles with constraints
    appliance_model = appliances.merge(
        constraints,
        on="appliance_id",
        how="left"
    )

    # Separate shiftable and fixed appliances
    shiftable_appliances = appliance_model[
        appliance_model["load_type"] == "shiftable"
    ].copy()

    fixed_appliances = appliance_model[
        appliance_model["load_type"] == "fixed"
    ].copy()

    return appliance_model, shiftable_appliances, fixed_appliances
