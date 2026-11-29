# Memetic Algorithm (MA): Work Summary, Results and How to Run

Project: Smart Grid Energy Load Balancing (GA + MA). Part covered here: the Memetic Algorithm.

## 1) Quick summary

The repo already had a working GA, but `src/models/memetic_algorithm.py` was **empty**. The full MA (GA + local search) has now been written and compared against the GA on the three scenarios (sunny / cloudy / rainy), with 3 seeds per scenario.

**Result:** the MA beats the GA in sunny and rainy and ties with it in cloudy, with the same run time and the same number of full simulations.

**Files added:** `src/models/memetic_algorithm.py` and `run_experiments.py`. The GA, fitness and constraint files were **not changed**; the MA imports from them.

## 2) The idea in short

- **Schedule:** a sheet listing every appliance and when it runs. For an appliance that cannot be interrupted (uninterruptible) the gene is its start hour, e.g. `[11]`. For an appliance that can be interrupted (interruptible) the gene is a list of hours, e.g. `[[9, 10, 11]]`.
- **Fitness:** a number that scores a schedule; lower is better. The fixed objective used for the comparison is: `0.5 × (cost ÷ baseline cost) + 0.5 × (peak ÷ baseline peak) + a penalty for skipped appliances`.
- **GA:** a generation of schedules; the best ones reproduce (crossover) and a small random change is applied (mutation); repeat. It explores widely but does not fine-tune precisely.
- **MA = GA + local search:** after the GA creates the children, a share of them (set by `ls_rate`) is improved with small moves before entering the next generation. This is Lamarckian: the improved child is the one that carries on.

## 3) What was done, in order

1. Ran the existing GA and confirmed it produces the same numbers as the notebook.
2. **First version of the local search:** try moving each appliance ±1 or ±2 hours and keep any improvement, scoring each move with the full simulation. Result: the MA did not beat the GA, because the full simulation is slow (about 100 per second), so the local search used up the whole budget.
3. **Two problems were found:**
   - The `peak` is a `max()`, which creates flat plateaus: moving one appliance does not change the peak unless that appliance is the one at the peak.
   - The GA's best solution was stuck in a local optimum: the old local search improved it only from 0.6339 to 0.6319.
4. **Second version (the improved one):**
   - `FastEvaluator`: computes the same fitness with numpy and no pandas. It matches the official function to about 10⁻¹⁶ on 120 random schedules. The local search now takes 3–6 ms instead of about 1.5 s.
   - **Steepest descent:** each iteration scores every possible move and applies the best one.
   - **Peak-targeted relocation moves (`relocation_neighbors`):** appliances running at the peak hour can move to any allowed time, not just ±2 hours.
   - **Tie-breaker:** if the fitness does not change, prefer the flatter schedule (smaller sum of squares of the grid load).
5. Ran GA versus MA with the same population size and the same number of generations.

## 4) The code: what each function does (`memetic_algorithm.py`)

| Function | What it does |
| --- | --- |
| `neighbors_unint` | Generates small moves (±radius hours) for an uninterruptible appliance, respecting the allowed hours and avoiding overlapping runs |
| `neighbors_int` | Same idea for an interruptible appliance: move one hour, or move the whole run |
| `relocation_neighbors` | Big moves: take a run active at the peak hour and move it to any allowed time |
| `FastEvaluator` | Fast numpy computation of the same official fitness |
| `fast_local_search` | The main local search (steepest descent) |
| `local_search` | The slow first version (uses the full simulation); kept for comparison via `ls_mode="basic"` |
| `run_ma` | The main loop: the same loop as `run_ga`, plus the local search after mutation and a final polish of the best solution at the end |

**Important parameters of `run_ma`:**

| Parameter | Meaning |
| --- | --- |
| `ls_rate` | Share of children that get a local search (0.3 = 30%) |
| `ls_radius` | Largest small move, in hours (2) |
| `ls_relocate` | Turns on the peak-targeted relocation moves |
| `ls_tiebreak` | Turns on the tie-breaker |
| `ls_mode` | `"fast"` (default) or `"basic"` for the slow version |
| `final_polish` | A final improvement of the best solution after the last generation |

## 5) Results

Baseline values (before optimisation): sunny: cost 7.60, peak 9.67 kW. cloudy: cost 9.75, peak 11.91. rainy: cost 10.57, peak 12.22.

Settings: GA and MA both use `pop_size=50` and `generations=100`. MA: `ls_rate=0.3`, `ls_radius=2`. 3 seeds (42, 1 and 2). Lower fitness is better.

| Scenario | GA (mean fitness) | MA (mean fitness) | Mean peak, GA → MA |
| --- | --- | --- | --- |
| sunny | 0.628 ± 0.008 | **0.605 ± 0.002** | 4.17 → 3.75 |
| cloudy | 0.7355 ± 0.008 | 0.7353 ± 0.005 | 6.37 → 6.51 |
| rainy | 0.793 ± 0.026 | **0.753 ± 0.0003** | 7.54 → 7.07 |

- In **sunny** and **rainy** the MA won with every seed.
- In **cloudy** it is a tie: the MA won with seeds 1 and 2, and the GA won with seed 42.
- Run time: about 48 seconds per run for both.
- The MA is more stable: its standard deviation is much smaller.
- The before/after load profile is in the file `load_profile_sunny.png`.

## 6) Caveats to keep in mind for the report

- **Only 3 seeds** per scenario, so the results are an indication, not conclusive proof. Running 5 seeds is better.
- **Cloudy is a tie**, not a win, and it should be written that way.
- **Premature convergence:** the MA reached exactly the same solution from different seeds (rainy: 0.7528 with seeds 1 and 2; cloudy: 0.738 with seeds 42 and 2). This means diversity in the population drops. Also `ls_rate=1.0` makes the problem worse (fewer simulated schedules and no improvement).
- **Trading cost for peak:** in rainy and cloudy the MA lowers the peak but the mean cost rises slightly (rainy: 9.79 versus 9.53). This is a trade-off between the two objectives.
- **The GA sometimes skips optional appliances:** in rainy seed 1 the GA ran only 13 appliances, so its cost came out at 8.58 (an 18.8% saving) even though its fitness was worse (0.8195). Cost alone is therefore misleading: compare on fitness, or on the number of appliances run (the `appliances_run` column).
- The MA parameters were not fully tuned, and no ablation was run for each component on its own (relocation / tie-breaker / radius).

## 7) How to run the code

**Setup (once):** in `requirements.txt` remove the line `math ==` (it is a built-in module and breaks installation), then:

```
pip install numpy pandas matplotlib
```

**Run the GA (already exists):**

```
python -m src.models.genetic_algorithm
```

**Run the MA on the three scenarios:**

```
python -m src.models.memetic_algorithm
```

**Use it from code or from the notebook:**

```python
from src.data_uploader import load_data
from src.modeling.fitness import build_evaluation_context
from src.models.memetic_algorithm import run_ma

data = load_data()
context = build_evaluation_context(data, solar_scenario="sunny")
result = run_ma(context, pop_size=50, generations=100, seed=42, verbose=False)

print(result["best_eval"])       # cost and peak
print(result["best_schedule"])   # the final schedule
```

**Run the comparison (GA versus MA):**

```
python run_experiments.py sunny 42                      # one scenario, one seed
python run_experiments.py sunny,cloudy,rainy 1,2,3,4,5  # everything, 5 seeds
python run_experiments.py rainy 42 MA                   # MA only
```

Results are saved in `results/results.csv` and the schedules in `results/schedules/`. The script appends to the old file, so delete `results/results.csv` if you want to start from zero. Each run takes about 50 seconds.

## 8) The delivered files

- `memetic_algorithm.py`: goes in `src/models/`, in place of the empty file.
- `run_experiments.py`: goes in the project root.
- `summary_by_scenario.csv` and `results_summary_rows.csv`: the experiment results.
- `load_profile_sunny.png`: the load profile before and after optimisation.
