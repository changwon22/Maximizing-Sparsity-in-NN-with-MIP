import os
import re
import csv
import numpy as np

RESULT_DIR = os.path.join(os.path.dirname(__file__), "..", "result")
OUT_CSV    = os.path.join(os.path.dirname(__file__), "..", "exp_result.csv")

MODEL_KEY = {"MINLP1": 1, "MINLP2": 2, "MILP1": 3, "MILP2": 4, "MILP3": 5}
FOLDER_RE = re.compile(
    r"^(MINLP1|MINLP2|MILP1|MILP2|MILP3)_N(\d+)_d(\d+)_dgm(\d+)_seed(\d+)$"
)
K_LOG_RE = re.compile(r"_gurobi_k\d+\.log$")


# ── fast path: stats.csv written directly by run.py ──────────────────────────

def read_stats_csv(folder_path):
    """Read stats.csv saved by run.py → (time, nodes, LB, UB, gap, status, sparsity_bm)."""
    stats_path = os.path.join(folder_path, "stats.csv")
    if not os.path.exists(stats_path):
        return None
    data = np.loadtxt(stats_path, delimiter=",", skiprows=1)
    time, nodes, LB, UB, gap, sparsity_bm = data
    LB = None if np.isnan(LB) else LB
    gap = None if np.isnan(gap) else gap

    status = _derive_status(folder_path, UB, LB)

    return float(time), int(nodes), LB, UB, gap, status, float(sparsity_bm)


def _derive_status(folder_path, UB, LB):
    """Derive status string from log files when not stored in stats.csv."""
    if UB == float('inf') or np.isnan(UB):
        return "NoSolution"
    if LB is not None and UB <= LB + 1e-4:
        return "Optimal"
    # check if any log mentions TimeLimit
    for fname in os.listdir(folder_path):
        if not fname.endswith(".log"):
            continue
        try:
            with open(os.path.join(folder_path, fname)) as f:
                if "Time limit" in f.read():
                    return "TimeLimit"
        except Exception:
            pass
    return "Unknown"


# ── fallback: parse Gurobi log files (for old results without stats.csv) ─────

def parse_gurobi_log(path):
    """Parse one Gurobi log → (nodes, time, UB, LB, gap, status), or None."""
    with open(path) as f:
        text = f.read()
    if "Gurobi" not in text:
        return None
    m_exp = re.search(r"Explored (\d+) nodes.*?in ([\d.]+) seconds", text)
    m_obj = re.search(
        r"Best objective\s+([\d.e+\-]+),\s+best bound\s+([\d.e+\-]+),\s+gap\s+([\d.]+)%",
        text,
    )
    if m_exp is None and m_obj is None:
        return None
    nodes = int(m_exp.group(1))   if m_exp else 0
    time  = float(m_exp.group(2)) if m_exp else 0.0
    UB    = float(m_obj.group(1)) if m_obj else None
    LB    = float(m_obj.group(2)) if m_obj else None
    gap   = float(m_obj.group(3)) if m_obj else None
    if "Optimal solution found" in text:
        status = "Optimal"
    elif "Time limit" in text:
        status = "TimeLimit"
    elif "Cutoff" in text and UB is None:
        status = "Cutoff"
    else:
        status = "Unknown"
    return nodes, time, UB, LB, gap, status


def parse_folder_from_logs(folder_path, job_name):
    k_logs = sorted(f for f in os.listdir(folder_path) if K_LOG_RE.search(f))
    if k_logs:
        total_nodes, total_time, best_UB, best_LB, any_timelimit = 0, 0.0, None, None, False
        for fname in k_logs:
            r = parse_gurobi_log(os.path.join(folder_path, fname))
            if r is None:
                continue
            nodes, time, UB, LB, _, status = r
            total_nodes += nodes
            total_time  += time
            if LB is not None:
                best_LB = LB if best_LB is None else min(best_LB, LB)
            if UB is not None and (best_UB is None or UB < best_UB):
                best_UB = UB
            if status == "TimeLimit":
                any_timelimit = True
        if best_UB is None:
            return None
        gap = (abs(best_UB - best_LB) / abs(best_UB) * 100
               if best_LB is not None and abs(best_UB) > 1e-12 else 0.0)
        if best_LB is not None and best_UB <= best_LB + 1e-4:
            agg_status = "Optimal"
        elif any_timelimit:
            agg_status = "TimeLimit"
        else:
            agg_status = "Unknown"
        return total_nodes, total_time, best_LB, best_UB, gap, agg_status, None
    else:
        main_log = os.path.join(folder_path, f"{job_name}.log")
        if not os.path.exists(main_log):
            return None
        r = parse_gurobi_log(main_log)
        if r is None:
            return None
        nodes, time, UB, LB, gap, status = r
        return nodes, time, LB, UB, gap, status, None


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    rows = []
    for folder in sorted(os.listdir(RESULT_DIR)):
        m = FOLDER_RE.match(folder)
        if not m:
            continue
        model, N, d, dgm, seed = (
            m.group(1), int(m.group(2)), int(m.group(3)),
            int(m.group(4)), int(m.group(5)),
        )
        folder_path = os.path.join(RESULT_DIR, folder)

        result = read_stats_csv(folder_path)                   # fast path
        if result is None:
            result = parse_folder_from_logs(folder_path, folder)  # fallback

        if result is None:
            time = nodes = LB = UB = gap = status = sparsity_bm = ""
        else:
            time, nodes, LB, UB, gap, status, sparsity_bm = result

        rows.append([model, MODEL_KEY[model], N, d, dgm, seed,
                     time, nodes, LB, UB, gap, status, sparsity_bm])

    rows.sort(key=lambda r: (r[2], r[0], r[5]))  # N, Model, seed

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Model_Key", "N", "d", "dgm", "seed",
                         "time", "nodes", "LB", "UB", "gap", "status", "sparsity_bm"])
        writer.writerows(rows)

    print(f"Written {len(rows)} rows → {OUT_CSV}")


if __name__ == "__main__":
    main()
