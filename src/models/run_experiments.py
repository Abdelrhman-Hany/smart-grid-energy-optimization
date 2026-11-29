"""
Compare GA vs MA on the three solar scenarios.

Usage (from the project root):
    python run_experiments.py sunny 42            # one scenario, one seed
    python run_experiments.py sunny,cloudy,rainy 1,2,3,4,5
    python run_experiments.py cloudy,rainy 42 MA      # only one algorithm

Fairness: both algorithms are scored with the SAME fixed objective
(0.5*cost/baseline_cost + 0.5*peak/baseline_peak + service penalty), and the
parameters below give them a similar number of simulated schedules
(simulation = the expensive step, so it is the fair "budget").
Results are appended to results/results.csv and the best schedules are
saved in results/schedules/.
"""

import csv
import os
import pickle
import sys
import time

from src.data_uploader import load_data
from src.modeling.fitness import build_evaluation_context
from src.models.genetic_algorithm import run_ga, evaluate_individual
from src.models.memetic_algorithm import run_ma

GA_PARAMS = dict(pop_size=50, generations=100)
# Same population size and generations as the GA, so both algorithms run the
# same number of expensive full simulations; the MA adds a CHEAP numpy local search.
MA_PARAMS = dict(
    pop_size=50, generations=100,
    ls_rate=0.3, ls_radius=2, ls_mode="fast",
    ls_relocate=True, ls_tiebreak=True,
)

RESULTS_DIR = "results"
CSV_PATH = os.path.join(RESULTS_DIR, "results.csv")
FIELDS = [
    "scenario", "seed", "algo", "fitness", "cost", "peak",
    "cost_saving_pct", "peak_reduction_pct", "simulations", "seconds",
]


def run_one(context, algo, seed):
    start = time.time()

    if algo == "GA":
        result = run_ga(context, seed=seed, verbose=False, **GA_PARAMS)
    else:
        result = run_ma(context, seed=seed, verbose=False, **MA_PARAMS)

    seconds = time.time() - start

    # Re-score the winner with the fixed objective (same for both algos)
    evaluation = evaluate_individual(
        result["best_individual"], result["space"], context, {}
    )

    row = {
        "scenario": context["solar_scenario"],
        "seed": seed,
        "algo": algo,
        "fitness": round(evaluation["fitness"], 4),
        "cost": round(evaluation["total_cost"], 4),
        "peak": round(evaluation["peak_grid_load"], 4),
        "cost_saving_pct": round(
            100 * (1 - evaluation["total_cost"] / context["baseline_cost"]), 2
        ),
        "peak_reduction_pct": round(
            100 * (1 - evaluation["peak_grid_load"] / context["baseline_peak"]), 2
        ),
        "simulations": result["evaluations_simulated"],
        "seconds": round(seconds, 1),
    }

    return row, result["best_schedule"]


def main(scenarios, seeds, algos=("GA", "MA")):
    os.makedirs(os.path.join(RESULTS_DIR, "schedules"), exist_ok=True)
    data = load_data()

    new_file = not os.path.exists(CSV_PATH)

    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)

        if new_file:
            writer.writeheader()

        for scenario in scenarios:
            context = build_evaluation_context(data, solar_scenario=scenario)

            for seed in seeds:
                for algo in algos:
                    row, schedule = run_one(context, algo, seed)
                    writer.writerow(row)
                    f.flush()

                    with open(
                        os.path.join(
                            RESULTS_DIR, "schedules",
                            f"{scenario}_{algo}_{seed}.pkl",
                        ),
                        "wb",
                    ) as sf:
                        pickle.dump(schedule, sf)

                    print(row, flush=True)


if __name__ == "__main__":
    scenarios = sys.argv[1].split(",") if len(sys.argv) > 1 else ["sunny"]
    seeds = (
        [int(s) for s in sys.argv[2].split(",")]
        if len(sys.argv) > 2 else [42]
    )
    algos = sys.argv[3].split(",") if len(sys.argv) > 3 else ("GA", "MA")
    main(scenarios, seeds, algos)
