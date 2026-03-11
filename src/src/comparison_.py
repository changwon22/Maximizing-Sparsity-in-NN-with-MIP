"""
compare_formulations.py

Compares MILP1 (McCormick) and MILP2 (Symmetry Handling) on:
  - Solve time
  - Objective value (sparsity = nonzero weights + biases)

Bounds for w and b are derived from the reweighted-L1 baseline (baseline.py).
Results are written to benchmark_results.csv.
Gurobi logs are written to gurobi_logs/<dataset>_<formulation>.log

Usage:
  python compare_formulations.py
"""

import os
import re
import numpy as np
import pandas as pd
import time
import gurobipy as gp
from gurobipy import GRB

try:
    from formulation_ import MILP1, MILP2
    from baseline import compute_baseline_sparsity
except ModuleNotFoundError:
    from src.formulation_ import MILP1, MILP2
    from src.baseline import compute_baseline_sparsity

LOG_DIR = "gurobi_logs"
os.makedirs(LOG_DIR, exist_ok=True)


# ──────────────────────────────────────────────
#  Helper
# ──────────────────────────────────────────────
def _status_str(status):
    mapping = {
        GRB.OPTIMAL:     "Optimal",
        GRB.SUBOPTIMAL:  "Suboptimal",
        GRB.INFEASIBLE:  "Infeasible",
        GRB.TIME_LIMIT:  "TimeLimit",
        GRB.INF_OR_UNBD: "Inf/Unbd",
        None:            "NoSolution",
    }
    return mapping.get(status, f"Status({status})")


def _log_path(ds_name, formulation):
    """Build a safe log file path from dataset name and formulation."""
    safe = re.sub(r'[^\w]+', '_', ds_name).strip('_')
    return os.path.join(LOG_DIR, f"{safe}_{formulation}.log")


# ──────────────────────────────────────────────
#  Benchmark runner
# ──────────────────────────────────────────────
def run_benchmark(
    datasets,
    timeout_seconds=300,
    output_flag=1,          # 1 = Gurobi prints to console AND log file
    baseline_verbose=False,
):
    records = []

    for ds_name, X, y in datasets:
        N, d = X.shape

        print(f"\n{'='*65}")
        print(f"Dataset: {ds_name}  |  N={N}, d={d}")
        print(f"{'='*65}")

        # ── Step 1: Baseline → derive bounds ──────────────────────
        print("  [Baseline] Running reweighted-L1 ...", flush=True)
        t_base = time.perf_counter()
        base = compute_baseline_sparsity(X, y, N, d, K=N, verbose=baseline_verbose)
        base_time = time.perf_counter() - t_base

        # Apply a safety multiplier so the MIP feasible region is not
        # artificially tight. The baseline uses regularized (non-zero MSE)
        # training, so its raw bounds may not support exact data fitting.
        BOUND_SLACK = 2.0
        w_bound           = base['w_bound'] * BOUND_SLACK
        b_bound           = base['b_bound'] * BOUND_SLACK
        baseline_sparsity = base['best_sparsity']

        print(f"  [Baseline] {base_time:.2f}s  |  sparsity={baseline_sparsity}  |  "
              f"w_bound={w_bound:.4f}  b_bound={b_bound:.4f}  (x{BOUND_SLACK} slack applied)")

        # Baseline row
        records.append({
            "Dataset":           ds_name,
            "N":                 N,
            "d":                 d,
            "w_bound":           round(w_bound, 6),
            "b_bound":           round(b_bound, 6),
            "Formulation":       "Baseline (L1)",
            "Time (s)":          round(base_time, 4),
            "Objective":         baseline_sparsity,
            "Status":            "Done",
            "Log File":          "",
        })

        # ── Step 2: MILP1 and MILP2 ───────────────────────────────
        formulations = [
            ("MILP1", lambda lf: MILP1(X, y, w_bound, b_bound,
                                       output_flag=output_flag,
                                       timeout_seconds=timeout_seconds,
                                       log_file=lf)),
            ("MILP2", lambda lf: MILP2(X, y, w_bound, b_bound,
                                       output_flag=output_flag,
                                       timeout_seconds=timeout_seconds,
                                       log_file=lf)),
        ]

        for name, solver in formulations:
            log_file = _log_path(ds_name, name)
            print(f"\n  Running {name} ... (log -> {log_file})", flush=True)
            t0 = time.perf_counter()
            try:
                result     = solver(log_file)
                elapsed    = time.perf_counter() - t0
                obj_val    = result[-2]
                status     = result[-1]
                status_str = _status_str(status)
                obj_str    = f"{obj_val:.4f}" if obj_val != float('inf') else "inf"
                print(f"  Done: {elapsed:.2f}s  |  obj={obj_str}  |  {status_str}")
            except Exception as e:
                elapsed    = time.perf_counter() - t0
                obj_val    = float('inf')
                status_str = f"ERROR: {e}"
                print(f"  Done: {elapsed:.2f}s  |  {status_str}")

            records.append({
                "Dataset":           ds_name,
                "N":                 N,
                "d":                 d,
                "w_bound":           round(w_bound, 6),
                "b_bound":           round(b_bound, 6),
                "Formulation":       name,
                "Time (s)":          round(elapsed, 4),
                "Objective":         obj_val,
                "Status":            status_str,
                "Log File":          log_file,
            })

    return pd.DataFrame(records)


# ──────────────────────────────────────────────
#  CSV reader  (call this to inspect results)
# ──────────────────────────────────────────────
def read_results(csv_path="benchmark_results.csv"):
    """
    Load and pretty-print the saved benchmark CSV.

    Returns
    -------
    df_full  : full raw DataFrame
    df_time  : pivot — solve time by (Dataset x Formulation)
    df_obj   : pivot — objective by (Dataset x Formulation)
    """
    df = pd.read_csv(csv_path)

    print("\n" + "="*70)
    print(f"Results loaded from: {csv_path}")
    print("="*70)
    print(df.to_string(index=False))

    print("\n── Solve Time (s) ──")
    df_time = df.pivot_table(index="Dataset", columns="Formulation", values="Time (s)")
    print(df_time.to_string())

    print("\n── Objective (Sparsity) ──")
    df_obj = df.pivot_table(index="Dataset", columns="Formulation", values="Objective")
    print(df_obj.to_string())

    # Sparsity gap vs baseline
    print("\n── Sparsity Gap  (MIP − Baseline, lower is better) ──")
    baseline_map = (
        df[df["Formulation"] == "Baseline (L1)"]
        .set_index("Dataset")["Objective"]
    )
    for form in ["MILP1", "MILP2"]:
        subset = df[df["Formulation"] == form].set_index("Dataset")["Objective"]
        gap = subset - baseline_map
        print(f"  {form}:")
        for ds, g in gap.items():
            print(f"    {ds}: {g:+.0f}")

    # Print paths to log files
    print("\n── Gurobi Log Files ──")
    log_rows = df[df["Log File"] != ""]
    for _, row in log_rows.iterrows():
        print(f"  {row['Formulation']}  [{row['Dataset']}]  ->  {row['Log File']}")

    return df, df_time, df_obj


def print_log(log_path):
    """Convenience: print a Gurobi log file to stdout."""
    print(f"\n{'='*65}")
    print(f"LOG: {log_path}")
    print(f"{'='*65}")
    try:
        with open(log_path) as f:
            print(f.read())
    except FileNotFoundError:
        print(f"  (file not found: {log_path})")


# ──────────────────────────────────────────────
#  Synthetic dataset generator
# ──────────────────────────────────────────────
def make_dataset(N, d, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(N, d)).astype(np.float32)
    y = rng.choice([-1.0, 1.0], size=N).astype(np.float32)
    return X, y


# ──────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────
if __name__ == "__main__":

    TIMEOUT = 600   # seconds per MIP solve
    CSV_OUT = "benchmark_results.csv"

    datasets = [
        ("Tiny  (N=3, d=2)", *make_dataset(N=3, d=2, seed=0)),
        ("Small (N=5, d=3)", *make_dataset(N=5, d=3, seed=1)),
        ("Med   (N=7, d=4)", *make_dataset(N=7, d=4, seed=2)),
    ]

    # ── Run and save ──────────────────────────
    df = run_benchmark(
        datasets,
        timeout_seconds=TIMEOUT,
        output_flag=1,          # Gurobi logs to console + file
        baseline_verbose=False,
    )
    df.to_csv(CSV_OUT, index=False)
    print(f"\nResults saved to {CSV_OUT}")

    # ── Read back and display ─────────────────
    df, df_time, df_obj = read_results(CSV_OUT)

    # ── Optionally print a specific log ───────
    # Uncomment to print any log file inline:
    # print_log("gurobi_logs/Tiny__N_3__d_1__MILP1.log")
