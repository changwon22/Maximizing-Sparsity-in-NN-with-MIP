import os
import numpy as np
import gurobipy as gp
from gurobipy import GRB


# ── shared helpers ────────────────────────────────────────────────────────────

def _big_M(X, w_Bound, b_Bound):
    return np.sum(w_Bound * np.abs(X), axis=1) + b_Bound


def _add_relu(m, W, p, q, z, X, d, K, N, M_n):
    for n in range(N):
        for k in range(K):
            m.addConstr(
                gp.quicksum(W[i, k] * X[n, i] for i in range(d)) + W[d, k]
                == p[n, k] - q[n, k]
            )
            m.addConstr(p[n, k] <= M_n[n] * z[n, k])
            m.addConstr(q[n, k] <= M_n[n] * (1 - z[n, k]))


def _add_sparsity(m, W, t, d, K, w_Bound, b_Bound):
    for i in range(d):
        for k in range(K):
            m.addConstr(-w_Bound * t[i, k] <= W[i, k])
            m.addConstr(W[i, k] <= w_Bound * t[i, k])
    for k in range(K):
        m.addConstr(-b_Bound * t[d, k] <= W[d, k])
        m.addConstr(W[d, k] <= b_Bound * t[d, k])


def _setup(m, log_file, timeout_seconds, lp_file, threads=4):
    m.setParam('Threads', threads)
    m.setParam('NodefileStart', 4)   # write B&B tree to disk beyond 4 GB
    if log_file is not None:
        m.setParam('LogFile', log_file)
    m.setParam('TimeLimit', timeout_seconds)
    if lp_file is not None:
        m.write(lp_file)


def _finalize(W, v, m):
    sol = m.SolCount > 0
    UB = float(m.ObjVal) if sol and np.isfinite(m.ObjVal) else float('inf')
    try:
        LB = float(m.ObjBound) if np.isfinite(m.ObjBound) else None
    except Exception:
        LB = None
    if m.status == GRB.OPTIMAL:
        status = "Optimal"
    elif m.status == GRB.TIME_LIMIT:
        status = "TimeLimit"
    elif m.status == GRB.INFEASIBLE:
        status = "Infeasible"
    else:
        status = "Unknown"
    return W, v, UB, status, int(m.NodeCount), float(m.Runtime), LB


# ── formulations ──────────────────────────────────────────────────────────────

# MINLP1 : Fischetti & Jo
def MINLP1(X, y, w_Bound, b_Bound, v_Bound, *, timeout_seconds, log_file=None, lp_file=None):
    N, d = X.shape
    K = N
    M_n = _big_M(X, w_Bound, b_Bound)

    m = gp.Model()
    m.setParam('NonConvex', 2)

    W = m.addVars(d+1, K, lb=-w_Bound, ub=w_Bound, name="W")
    for k in range(K):
        W[d, k].lb, W[d, k].ub = -b_Bound, b_Bound
    v = m.addVars(K, lb=-v_Bound, ub=v_Bound, name="v")
    p = m.addVars(N, K, lb=0.0, name="p")
    q = m.addVars(N, K, lb=0.0, name="q")
    z = m.addVars(N, K, vtype=GRB.BINARY, name="z")
    u = m.addVars(d+1, K, lb=-w_Bound*v_Bound, ub=w_Bound*v_Bound, name="u")
    for k in range(K):
        u[d, k].lb, u[d, k].ub = -b_Bound*v_Bound, b_Bound*v_Bound
    t = m.addVars(d+1, K, vtype=GRB.BINARY, name="t")

    m.setObjective(
        gp.quicksum(t[i, k] for i in range(d+1) for k in range(K)), GRB.MINIMIZE
    )

    _add_relu(m, W, p, q, z, X, d, K, N, M_n)
    for n in range(N):
        m.addQConstr(gp.quicksum(p[n, k] * v[k] for k in range(K)) == y[n])
    for i in range(d+1):
        for k in range(K):
            m.addQConstr(u[i, k] == W[i, k] * v[k])
    bnd = [(w_Bound*v_Bound, w_Bound*v_Bound)] * d + [(b_Bound*v_Bound, b_Bound*v_Bound)]
    for i in range(d+1):
        lo, hi = bnd[i]
        for k in range(K):
            m.addConstr(-lo * t[i, k] <= u[i, k])
            m.addConstr(u[i, k] <= hi * t[i, k])

    _setup(m, log_file, timeout_seconds, lp_file)
    m.optimize()
    return _finalize(W, v, m)


# MINLP2 : Normalized Output Weight
def MINLP2(X, y, w_Bound, b_Bound, *, timeout_seconds, log_file=None, lp_file=None):
    N, d = X.shape
    K = N
    M_n = _big_M(X, w_Bound, b_Bound)

    m = gp.Model()
    m.setParam('NonConvex', 2)

    W  = m.addVars(d+1, K, lb=-w_Bound, ub=w_Bound, name="W")
    for k in range(K):
        W[d, k].lb, W[d, k].ub = -b_Bound, b_Bound
    v_ = m.addVars(K, vtype=GRB.BINARY, name="v'")
    p  = m.addVars(N, K, lb=0.0, name="p")
    q  = m.addVars(N, K, lb=0.0, name="q")
    z  = m.addVars(N, K, vtype=GRB.BINARY, name="z")
    t  = m.addVars(d+1, K, vtype=GRB.BINARY, name="t")

    m.setObjective(
        gp.quicksum(t[i, k] for i in range(d+1) for k in range(K)), GRB.MINIMIZE
    )

    _add_relu(m, W, p, q, z, X, d, K, N, M_n)
    for n in range(N):
        m.addQConstr(gp.quicksum(p[n, k] * (2*v_[k] - 1) for k in range(K)) == y[n])
    _add_sparsity(m, W, t, d, K, w_Bound, b_Bound)

    _setup(m, log_file, timeout_seconds, lp_file)
    m.optimize()
    return _finalize(W, v_, m)


# MILP1 : McCormick
def MILP1(X, y, w_Bound, b_Bound, *, timeout_seconds, log_file=None, lp_file=None):
    N, d = X.shape
    K = N
    M_n = _big_M(X, w_Bound, b_Bound)

    m = gp.Model()

    W  = m.addVars(d+1, K, lb=-w_Bound, ub=w_Bound, name="W")
    for k in range(K):
        W[d, k].lb, W[d, k].ub = -b_Bound, b_Bound
    v_ = m.addVars(K, vtype=GRB.BINARY, name="v'")
    p  = m.addVars(N, K, lb=0.0, name="p")
    q  = m.addVars(N, K, lb=0.0, name="q")
    z  = m.addVars(N, K, vtype=GRB.BINARY, name="z")
    r  = m.addVars(N, K, lb=0.0, name="r")
    t  = m.addVars(d+1, K, vtype=GRB.BINARY, name="t")

    m.setObjective(
        gp.quicksum(t[i, k] for i in range(d+1) for k in range(K)), GRB.MINIMIZE
    )

    _add_relu(m, W, p, q, z, X, d, K, N, M_n)
    for n in range(N):
        m.addConstr(gp.quicksum(2*r[n, k] - p[n, k] for k in range(K)) == y[n])
    for n in range(N):
        for k in range(K):
            m.addConstr(r[n, k] <= M_n[n] * v_[k])
            m.addConstr(p[n, k] - M_n[n] * (1 - v_[k]) <= r[n, k])
            m.addConstr(r[n, k] <= p[n, k])
    _add_sparsity(m, W, t, d, K, w_Bound, b_Bound)

    _setup(m, log_file, timeout_seconds, lp_file)
    m.optimize()
    return _finalize(W, v_, m)


# MILP2 / MILP3 shared loop (lex=True adds lexicographic symmetry-breaking)
def _symmetry_loop(X, y, w_Bound, b_Bound, timeout_seconds, log_file, lp_file, lex):
    N, d = X.shape
    K = N
    M_n = _big_M(X, w_Bound, b_Bound)
    mid = K // 2
    k_order = sorted(range(1, K), key=lambda k_: (abs(k_ - mid), k_ < mid))

    best_obj = float('inf')
    best_W = best_v = None
    global_lb = None
    total_nodes = 0
    total_time = 0.0
    any_timelimit = False

    log_fh = open(log_file, 'w') if log_file is not None else None

    def _log(msg):
        if log_fh is not None:
            log_fh.write(msg + '\n')
            log_fh.flush()

    try:
        for k_ in k_order:
            v = np.array([-1]*k_ + [1]*(K - k_))
            m = gp.Model()

            W = m.addVars(d+1, K, lb=-w_Bound, ub=w_Bound, name="W")
            for k in range(K):
                W[d, k].lb, W[d, k].ub = -b_Bound, b_Bound
            p = m.addVars(N, K, lb=0.0, name="p")
            q = m.addVars(N, K, lb=0.0, name="q")
            z = m.addVars(N, K, vtype=GRB.BINARY, name="z")
            t = m.addVars(d+1, K, vtype=GRB.BINARY, name="t")

            m.setObjective(
                gp.quicksum(t[i, k] for i in range(d+1) for k in range(K)), GRB.MINIMIZE
            )
            _add_relu(m, W, p, q, z, X, d, K, N, M_n)
            for n in range(N):
                m.addConstr(gp.quicksum(v[k] * p[n, k] for k in range(K)) == y[n])
            _add_sparsity(m, W, t, d, K, w_Bound, b_Bound)

            if lex:
                L = m.addVars(K, lb=0, ub=2**d - 1, name="L")
                for k in range(K):
                    m.addConstr(L[k] == gp.quicksum(2**i * t[i, k] for i in range(d)))
                for k in range(k_ - 1):
                    m.addConstr(L[k] <= L[k+1])
                for k in range(k_, K - 1):
                    m.addConstr(L[k] <= L[k+1])

            m.setParam('TimeLimit', timeout_seconds)
            if best_obj < float('inf'):
                m.setParam('Cutoff', best_obj)
            if log_file is not None:
                stem, _ = os.path.splitext(log_file)
                m.setParam('LogFile', f"{stem}_gurobi_k{k_}.log")
            if lp_file is not None:
                stem, _ = os.path.splitext(lp_file)
                m.write(f"{stem}_k{k_}.lp")

            m.optimize()

            feasible = (m.status in (GRB.OPTIMAL, GRB.SUBOPTIMAL)
                        or (m.status == GRB.TIME_LIMIT and m.SolCount > 0))
            try:
                lb = float(m.ObjBound) if np.isfinite(m.ObjBound) else None
            except Exception:
                lb = None

            _log(f"[k'={k_}]  feasible={feasible}"
                 + (f"  obj={m.ObjVal:.4f}" if feasible else "")
                 + (f"  LB={lb:.4f}" if lb is not None else "")
                 + f"  nodes={int(m.NodeCount)}")

            total_nodes += int(m.NodeCount)
            total_time  += float(m.Runtime)
            if m.status == GRB.TIME_LIMIT:
                any_timelimit = True
            if lb is not None:
                global_lb = lb if global_lb is None else min(global_lb, lb)

            if feasible and m.ObjVal < best_obj:
                best_obj = m.ObjVal
                best_W = np.array([[W[i, k].X for k in range(K)] for i in range(d+1)])
                best_v = v

            m.dispose()  # free model memory before next iteration

        if best_W is not None:
            _log(f"Best: obj={best_obj:.4f}")
        else:
            _log("No feasible solution found.")

        UB = best_obj if best_W is not None else float('inf')
        if UB < float('inf') and global_lb is not None and UB <= global_lb + 1e-4:
            status = "Optimal"
        elif any_timelimit:
            status = "TimeLimit"
        elif UB < float('inf'):
            status = "Unknown"
        else:
            status = "NoSolution"

        return best_W, best_v, UB, status, total_nodes, total_time, global_lb
    finally:
        if log_fh is not None:
            log_fh.close()

# MILP2 : Symmetry Handling (Output Weight Enumeration)
def MILP2(X, y, w_Bound, b_Bound, *, timeout_seconds, log_file=None, lp_file=None):
    return _symmetry_loop(X, y, w_Bound, b_Bound, timeout_seconds, log_file, lp_file, lex=False)

# MILP3 : Lexicographic Symmetry Breaking
def MILP3(X, y, w_Bound, b_Bound, *, timeout_seconds, log_file=None, lp_file=None):
    return _symmetry_loop(X, y, w_Bound, b_Bound, timeout_seconds, log_file, lp_file, lex=True)