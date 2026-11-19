
from pathlib import Path
import pandas as pd


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[1] # .../smart-grid-energy-optimization/
DATA_DIR = PROJECT_ROOT / "data"


def load_data():
    """
    Load all project datasets.

    Returns:
        dict: Dictionary containing all loaded DataFrames.
    """

    data = {
        "appliances": pd.read_csv(DATA_DIR / "appliances.csv"),
        "constraints": pd.read_csv(DATA_DIR / "appliance_constraints.csv"),
        "elect_prices": pd.read_csv(DATA_DIR / "electricity_prices.csv"),
        "base_load": pd.read_csv(DATA_DIR / "base_load.csv"),
        "solar_sunny": pd.read_csv(DATA_DIR / "solar_generation" / "sunny.csv"),
        "solar_cloudy": pd.read_csv(DATA_DIR / "solar_generation" / "cloudy.csv" ),
        "solar_rainy": pd.read_csv(DATA_DIR / "solar_generation" / "rainy.csv" )
    }

    return data
