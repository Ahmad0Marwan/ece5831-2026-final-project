#!/usr/bin/env python3
"""Run the whole project, or one step of it.

    python run_all.py all     --data <kaggle folder>          # prepare -> train -> analyze
    python run_all.py prepare --data <kaggle folder>          # step 1: one row per cycle + charging curves
    python run_all.py all     --data <kaggle folder> --cells B0005,B0006,B0007,B0018,B0036   # other cells
    python run_all.py train   [--seeds 5] [--quick]           # steps 2-3: baselines, neural networks, ablation
    python run_all.py analyze                                  # step 4: tables, figures, SUMMARY.md

--quick runs a reduced version (2 seeds, 2 configs, 60 epochs) in a few minutes to check that
everything works. Final numbers come from a run without --quick (about 30-60 minutes on a laptop).
Outputs go to --results (default: ./results).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from batterysoh import analysis, config as C, data, train  # noqa: E402


def step_prepare(args):
    t0 = time.time()
    dataset_dir = data.find_dataset_dir(args.data)
    print(f"Reading {len(C.CELLS)} cells ({', '.join(C.CELLS)}) from {dataset_dir} ...")
    tab, curves = data.build_cycle_table(dataset_dir)
    data.save_prepared(tab, curves, args.results)
    print(data.describe_cells(tab).to_string(index=False))
    n_bad = int((~tab.usable).sum())
    print(f"\n{len(tab)} cycles, {len(tab) - n_bad} usable ({n_bad} dropped: no valid charge record, the charge "
          f"started above {C.WIN_LO} V, or the capacity reading is outside {C.CAPACITY_OK_AH} Ah). "
          f"Wrote {C.CYCLES_CSV} and {C.CURVES_NPZ} to {args.results} in {time.time() - t0:.0f} s.")


def step_train(args):
    train.run_experiment(args.results, seeds=args.seeds, n_random_splits=args.splits, quick=args.quick)


def step_analyze(args):
    analysis.run_analysis(args.results)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["all", "prepare", "train", "analyze"])
    ap.add_argument("--data", help="unzipped Kaggle folder (holds metadata.csv and data/), needed for prepare/all")
    ap.add_argument("--results", default="results", help="output folder (default: ./results)")
    ap.add_argument("--seeds", type=int, default=5, help="random initializations averaged per model (default 5)")
    ap.add_argument("--splits", type=int, default=5, help="random 70/30 splits per model (default 5)")
    ap.add_argument("--quick", action="store_true", help="reduced run for a smoke test")
    ap.add_argument("--cells", help="comma-separated cell ids for prepare/all (default: B0005,B0006,B0007,B0018); "
                                    "train/analyze reuse the cells found in results/cycles.csv")
    args = ap.parse_args()
    os.makedirs(args.results, exist_ok=True)
    if args.step in ("all", "prepare"):
        if args.cells:
            C.set_cells(args.cells.split(","))
    else:
        C.set_cells(data.prepared_cells(args.results))
    if args.step in ("all", "prepare"):
        if not args.data:
            ap.error("--data is required for prepare/all")
        step_prepare(args)
    if args.step in ("all", "train"):
        step_train(args)
    if args.step in ("all", "analyze"):
        step_analyze(args)


if __name__ == "__main__":
    main()
