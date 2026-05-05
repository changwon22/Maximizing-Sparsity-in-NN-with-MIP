import argparse
import os
import numpy as np

from data import data
from benchmark import compute_benchmark_sparsity
from formulation import MINLP1, MINLP2, MILP1, MILP2, MILP3

_MODELS = {
    1: ("MINLP1", MINLP1),
    2: ("MINLP2", MINLP2),
    3: ("MILP1",  MILP1),
    4: ("MILP2",  MILP2),
    5: ("MILP3",  MILP3),
}


def _extract_vars(W, v, N, d):
    out = {}
    if W is not None:
        if isinstance(W, np.ndarray):
            out["W"] = W
        else:
            try:
                K = N
                out["W"] = np.array([[W[i, k].X for k in range(K)] for i in range(d + 1)])
            except Exception as e:
                print(f"  Warning: could not extract W: {e}")
    if v is not None:
        if isinstance(v, np.ndarray):
            out["v"] = v
        else:
            try:
                K = N
                out["v"] = np.array([v[k].X for k in range(K)])
            except Exception as e:
                print(f"  Warning: could not extract v: {e}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--Model",   type=int, required=True, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--N",       type=int, required=True)
    parser.add_argument("--d",       type=int, required=True)
    parser.add_argument("--dgm",     type=int, required=True, choices=[1, 2, 3, 4, 5, 6])
    parser.add_argument("--hours",   type=float, required=True)
    parser.add_argument("--seed",    type=int, default=0)
    args = parser.parse_args()

    model_key, fn     = _MODELS[args.Model]
    job_name          = f"{model_key}_N{args.N}_d{args.d}_dgm{args.dgm}_seed{args.seed}"
    out_dir           = os.path.join("result", job_name)
    timeout_seconds   = args.hours * 3600
    os.makedirs(out_dir, exist_ok=True)

    # [1/3] Data
    X, y = data(args.N, args.d, args.dgm, seed=args.seed)
    x_headers = ",".join(f"x{i}" for i in range(args.d))
    np.savetxt(os.path.join(out_dir, "data.csv"),
               np.column_stack([X, y]), delimiter=",", header=f"{x_headers},y", comments="")

    # [2/3] Benchmark
    bm = compute_benchmark_sparsity(X, y, args.N, args.d, seed=args.seed, verbose=False)
    w_bound = max(bm['w_bound']*2, 1e-1)
    b_bound = max(bm['b_bound']*2, 1e-1)
    v_bound = max(bm['max_v_original']*2, 1e-1)
    np.savetxt(os.path.join(out_dir, "benchmark.csv"),
               [[w_bound, b_bound, v_bound, bm['best_sparsity']]],
               delimiter=",", header="w_bound,b_bound,v_bound,sparsity_bm", comments="")

    # [3/3] Solve (retry up to 4 times with 10x bounds if infeasible)
    log_file = os.path.join(out_dir, f"{job_name}.log")
    W = v = obj_val = status = nodes = runtime = LB = None

    for attempt in range(5):
        scale = 10 ** attempt
        kwargs = dict(w_Bound=w_bound * scale, b_Bound=b_bound * scale,
                      timeout_seconds=timeout_seconds, log_file=log_file,
                      lp_file=os.path.join(out_dir, "model.lp"))
        if args.Model == 1:
            kwargs["v_Bound"] = v_bound * scale

        W, v, obj_val, status, nodes, runtime, LB = fn(X, y, **kwargs)

        if obj_val != float('inf'):
            break
        print(f"  Infeasible (attempt {attempt + 1}), retrying with bounds x{scale * 10}...")

    # save stats
    gap = (abs(obj_val - LB) / abs(obj_val) * 100
           if LB is not None and obj_val < float('inf') and abs(obj_val) > 1e-12 else float('nan'))
    np.savetxt(os.path.join(out_dir, "stats.csv"),
               [[runtime, nodes, LB if LB is not None else float('nan'), obj_val, gap,
                 bm['best_sparsity']]],
               delimiter=",", header="time,nodes,LB,UB,gap,sparsity_bm", comments="")

    # save solution weights
    vars_dict = _extract_vars(W, v, args.N, args.d)
    if "W" in vars_dict:
        W_full = vars_dict["W"]          # shape (d+1, N): rows 0..d-1 = weights, row d = bias
        np.savetxt(os.path.join(out_dir, "W.csv"), W_full[:-1], delimiter=",")
        np.savetxt(os.path.join(out_dir, "b.csv"), W_full[-1:], delimiter=",")
    if "v" in vars_dict:
        np.savetxt(os.path.join(out_dir, "v.csv"), vars_dict["v"], delimiter=",")

    print(f"obj={obj_val}  LB={LB}  gap={gap:.2f}%  status={status}  nodes={nodes}  time={runtime:.1f}s")
    print(f"Saved to: {out_dir}/")


if __name__ == "__main__":
    main()
