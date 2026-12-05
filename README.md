# RbW Tsetlin Machine: memristor coin variability, coin pools and rotation

Simulation code for Randomization-by-Write (RbW) coins in a ReRAM Tsetlin Machine.
It is built on [pyTsetlinMachine](https://github.com/cair/pyTsetlinMachine) by Ole-Christoffer Granmo (MIT license).

## Coin model

Each Type I feedback coin is a memristor cell that fires with probability `S_i`, not exactly `1/s`.
Following the paper's Eq. 5, without per-cell calibration:

```
S_i = Phi( sqrt(1+r^2) * Phi^-1(1/s) + r * z_i ),   r = sqrt(1-rho^2)/rho,   z_i ~ N(0,1)
```

- `rho = sigma_C / sigma_tot`, in (0, 1]. The measured device value is about 0.71.
- `rho = 1` gives every cell exactly `1/s`. This is the baseline.
- The array mean is `1/s` for every `rho`; only the spread changes.

## Coin pools and rotation

- **Pool (`P`):** each automaton has `P` coin cells. A chip-wide counter picks cell `example_index mod P` for each training example. With `pool_mode=random`, a random cell is picked for every draw instead; this is a diagnostic.
- **Rotation (`rot`):** every `rot` training examples, the pools shift by one clause, so clause `j` uses the pool of clause `j+1`. In hardware this is an address offset. `rot` can be `none`, `epoch` (60,000 examples), or a number of examples.

## Files

| File | Purpose |
|---|---|
| `pyTsetlinMachine/` | Modified C library and Python bindings. The coin model, pools and rotation are in `ConvolutionalTsetlinMachine.c` and `MultiClassConvolutionalTsetlinMachine.c`. |
| `rbw_grid.py` | Runs one configuration on MNIST: T=10, 200 clauses, 100 epochs, threshold 75. |
| `run_rbw_grid.sh` | Runs the full grid in parallel. |
| `plot_rbw.py` | Writes the summary table and figures to `results/plots/`. |
| `results/rbw_*.txt` | Per-epoch test accuracy for every run. |
| `results/plots/` | `rbw_summary.csv` and the figures. |

## Build and run

```
cd pyTsetlinMachine && make && cp libTM.so .. && cd ..
python3 rbw_grid.py --P 4 --rho 0.71 --s 4 --rot 5000 --seed 1
SEEDS="0 1 2 3 4" ./run_rbw_grid.sh graphs 8     # full grid: 1,090 runs
python3 plot_rbw.py
```

Requirements: numpy, keras (for the MNIST loader) and matplotlib.

## Results (MNIST, mean ± std over 5 seeds, last 10 epochs)

| | baseline (rho=1) | P=1, rot 5K | P=4, rot 5K | P=8, rot 5K |
|---|---|---|---|---|
| s=4, rho=0.71 | 96.31 ± 0.18 | 91.06 ± 0.27 | 95.20 ± 0.16 | 95.57 ± 0.10 |
| s=7.5, rho=0.71 | 96.91 ± 0.08 | 92.40 ± 0.36 | 95.23 ± 0.10 | 95.88 ± 0.11 |

Without rotation, accuracy collapses. For example, P=1 at rho=0.71 drops to 11–14%.
Once P ≥ 4, rotating more often than every 10K examples changes accuracy very little.
The full tables are in `results/plots/rbw_summary.csv`.
