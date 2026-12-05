"""RbW coin-pool / rotation grid on MNIST -- one configuration per run.

Coin model (paper Eq. 5, no per-cell calibration):
    S_i = Phi( sqrt(1+r^2) * Phi^-1(1/s) + r * z_i ),  r = sqrt(1-rho^2)/rho
so the array mean is exactly 1/s for every rho, and only the spread changes.
rho = 1 -> every cell exactly 1/s (baseline).

Each automaton has P coin cells; a chip-wide counter selects cell
(example_index mod P). Every rot_every examples the pools are rotated by one
clause (clause j takes the pool of clause j+1).

Example:
    python3 rbw_grid.py --P 1 --rho 0.71 --s 4 --rot 5000
    python3 rbw_grid.py --sigma_S 0.02 --s 4 --rot epoch     # legacy model
"""
import argparse
import os
from time import time

import numpy as np
from keras.datasets import mnist
from pyTsetlinMachine.tm import MultiClassTsetlinMachine, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--P", type=int, default=1, help="coin cells per automaton")
ap.add_argument("--rho", type=float, default=1.0, help="sigma_C / sigma_tot, in (0,1]")
ap.add_argument("--sigma_S", type=float, default=0.0, help="legacy gaussian model (use instead of rho)")
ap.add_argument("--s", type=float, default=4.0)
ap.add_argument("--T", type=int, default=10)
ap.add_argument("--clauses", type=int, default=200)
ap.add_argument("--rot", default="none", help="'none', 'epoch', or number of examples")
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--outdir", default="results")
ap.add_argument("--seed", type=int, default=0, help="0 = default RNG state (original runs)")
ap.add_argument("--pool_mode", default="counter", choices=["counter", "random"],
                help="counter = chip-wide counter selects the pool cell; random = independent random cell per draw")
args = ap.parse_args()

(X_train, Y_train), (X_test, Y_test) = mnist.load_data()
X_train = np.where(X_train.reshape((X_train.shape[0], 28*28)) > 75, 1, 0)
X_test = np.where(X_test.reshape((X_test.shape[0], 28*28)) > 75, 1, 0)

if args.rot == "none":
    rot_every = 0
elif args.rot == "epoch":
    rot_every = X_train.shape[0]
else:
    rot_every = int(args.rot)

model = "sigmaS%g" % args.sigma_S if args.sigma_S > 0 else "rho%g" % args.rho
tag = "s%g_P%d_%s_rot%s" % (args.s, args.P, model, args.rot)
if args.pool_mode == "random":
    tag += "_poolrand"
if args.seed:
    tag += "_seed%d" % args.seed
os.makedirs(args.outdir, exist_ok=True)
path = os.path.join(args.outdir, "rbw_%s.txt" % tag)

# Resume support: skip a configuration that already finished. A partial file
# (interrupted run) is overwritten from scratch.
if os.path.exists(path):
    with open(path) as f:
        done = sum(1 for l in f if l.strip() and not l.startswith("#"))
    if done >= args.epochs:
        print("skip, already done:", path)
        raise SystemExit(0)

set_seed(args.seed)
tm = MultiClassTsetlinMachine(args.clauses, args.T, args.s, indexed=False,
                              boost_true_positive_feedback=1,
                              weighted_clauses=False,
                              sigma_S=args.sigma_S, rho=args.rho,
                              pool_size=args.P, rot_every=rot_every,
                              pool_mode=args.pool_mode)

with open(path, "w") as f:
    def log(line):
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()

    log("# config: s=%g T=%d clauses=%d P=%d rho=%g sigma_S=%g rot=%s rot_every=%d epochs=%d seed=%d pool_mode=%s"
        % (args.s, args.T, args.clauses, args.P, args.rho, args.sigma_S,
           args.rot, rot_every, args.epochs, args.seed, args.pool_mode))

    for i in range(args.epochs):
        t0 = time()
        tm.fit(X_train, Y_train, epochs=1, incremental=True)
        t1 = time()

        if i == 0:
            mean, std, pool_std = tm.coin_stats()
            log("# coins: target=%.6f mean=%.6f std=%.6f pool_mean_std=%.6f std/sqrt(P)=%.6f"
                % (1.0/args.s, mean, std, pool_std, std/np.sqrt(args.P)))
            log("# epoch accuracy inc_lits train_s test_s")

        acc = 100*(tm.predict(X_test) == Y_test).mean()
        t2 = time()
        log("%d %.2f %.1f %.2f %.2f" % (i+1, acc, tm.included_literals(), t1-t0, t2-t1))
