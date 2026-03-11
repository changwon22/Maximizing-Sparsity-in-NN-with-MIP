"""
compare_formulations.py

Compares MILP1 (McCormick) and MILP2 (Symmetry Handling) on:
  - Solve time
  - Objective value (sparsity = nonzero weights + biases)

Bounds for w and b are derived from the reweighted-L1 baseline (baseline.py).
Results are written to benchmark_results.csv.

Usage:
  python compare_formulations.py
"""

import numpy as np
import pandas as pd
import time
import gurobipy as gp
from gurobipy import GRB

from formulation import MILP1, MILP2
from baseline import compute_baseline_sparsity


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


# ──────────────────────────────────────────────
#  Benchmark runner
# ──────────────────────────────────────────────
def run_benchmark(
    datasets,
    timeout_seconds=300,
    output_flag=0,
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

        w_bound           = base['w_bound']
        b_bound           = base['b_bound']
        baseline_sparsity = base['best_sparsity']

        print(f"  [Baseline] {base_time:.2f}s  |  sparsity={baseline_sparsity}  |  "
              f"w_bound={w_bound:.4f}  b_bound={b_bound:.4f}")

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
        })

        # ── Step 2: MILP1 and MILP2 ───────────────────────────────
        formulations = [
            ("MILP1", lambda: MILP1(X, y, w_bound, b_bound,
                                    output_flag=output_flag,
                                    timeout_seconds=timeout_seconds)),
            ("MILP2", lambda: MILP2(X, y, w_bound, b_bound,
                                    output_flag=output_flag,
                                    timeout_seconds=timeout_seconds)),
        ]

        for name, solver in formulations:
            print(f"  Running {name} ...", end=" ", flush=True)
            t0 = time.perf_counter()
            try:
                result     = solver()
                elapsed    = time.perf_counter() - t0
                obj_val    = result[-2]
                status     = result[-1]
                status_str = _status_str(status)
                obj_str    = f"{obj_val:.4f}" if obj_val != float('inf') else "inf"
                print(f"{elapsed:.2f}s  |  obj={obj_str}  |  {status_str}")
            except Exception as e:
                elapsed    = time.perf_counter() - t0
                obj_val    = float('inf')
                status_str = f"ERROR: {e}"
                print(f"{elapsed:.2f}s  |  {status_str}")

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
    df_full   : full raw DataFrame
    df_time   : pivot — solve time by (Dataset x Formulation)
    df_obj    : pivot — objective by (Dataset x Formulation)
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

    # Gap: how much better MIP is vs baseline (negative = MIP found sparser solution)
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

    return df, df_time, df_obj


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

    TIMEOUT = 120   # seconds per MIP solve
    SILENT  = 0     # 0 = silent Gurobi, 1 = verbose
    CSV_OUT = "benchmark_results.csv"

    datasets = [
        ("Tiny  (N=3, d=2)", *make_dataset(N=3, d=2, seed=0)),
        ("Small (N=5, d=3)", *make_dataset(N=5, d=3, seed=1)),
        ("Med   (N=10, d=4)", *make_dataset(N=10, d=4, seed=2)),
    ]

    # ── Run and save ──────────────────────────
    df = run_benchmark(
        datasets,
        timeout_seconds=TIMEOUT,
        output_flag=SILENT,
        baseline_verbose=False,
    )
    df.to_csv(CSV_OUT, index=False)
    print(f"\nResults saved to {CSV_OUT}")

    # ── Read back and display ─────────────────
    read_results(CSV_OUT)