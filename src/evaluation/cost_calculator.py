
import numpy as np


def calculate_hourly_cost(grid_import, electricity_prices):
    prices = electricity_prices["price_per_kwh"].to_numpy()
    hourly_cost = grid_import * prices
    return hourly_cost


def calculate_total_cost(hourly_cost):
    total_cost = np.sum(hourly_cost)
    return total_cost
