import numpy as np
import pandas as pd
import time
from datetime import datetime
import gurobipy as gp
from gurobipy import GRB

"""
    Inputs:
        X : numpy array of shape (N, d), input x^n
        y : numpy array of shape (N,), output y^n
        K : int, width of single-hidden-layer
        w_Bound: bound for |w_ik|
        b_Bound: bound for |b_k|

    Returns:
        W      : Gurobi Var dicts for input weight
        b      : Gurobi Var dicts for bias
        v_     : Gurobi Var dict for output weight
"""

# MINLP 1 : Fischetti & Jo
def MINLP_1(X, y, w_Bound, b_Bound, v_Bound, output_flag=1, timeout_seconds=None):

    N, d = X.shape
    K = N

    m = gp.Model()

    W = m.addVars(d, K, lb=-w_Bound, ub=w_Bound, vtype=GRB.CONTINUOUS, name="W")
    b = m.addVars(K, lb=-b_Bound, ub=b_Bound, vtype=GRB.CONTINUOUS, name="b")
    v = m.addVars(K, lb=-v_Bound, ub=v_Bound, vtype=GRB.CONTINUOUS, name="v")

    p = m.addVars(N, K, lb=0.0, vtype=GRB.CONTINUOUS, name="p")
    q = m.addVars(N, K, lb=0.0, vtype=GRB.CONTINUOUS, name="q")
    z = m.addVars(N, K, vtype=GRB.BINARY, name="z")

    t = m.addVars(d, K, vtype=GRB.BINARY, name="t")
    s = m.addVars(K, vtype=GRB.BINARY, name="s")

    m.setObjective(
        gp.quicksum(t[i, k] for i in range(d) for k in range(K))
        +gp.quicksum(s[k] for k in range(K)),
        GRB.MINIMIZE
    )

    for n in range(N):
        for k in range(K):
            m.addConstr(
                gp.quicksum(W[i, k] * X[n, i] for i in range(d)) + b[k]
                == p[n, k] - q[n, k]
            )

    X_absmax = np.max(np.abs(X)) if X.size > 0 else 0.0
    M = d * w_Bound * X_absmax + b_Bound
    for n in range(N):
        for k in range(K):
            m.addConstr(p[n, k] <= M * z[n, k])
            m.addConstr(q[n, k] <= M * (1 - z[n, k]))

    for n in range(N):
        m.addConstr(gp.quicksum(p[n,k]*v[k] for k in range(K))==y[n])

# MINLP 2 : output weight Normalized to {-1,+1}
def MINLP2(X, y, w_Bound, b_Bound, output_flag=1, timeout_seconds=None):
    return 0

# MILP 1 : McCormick
def MILP1(X, y, w_Bound, b_Bound, output_flag=1, timeout_seconds=None, log_file=None):
    
    # Input X has d dimension and N number of data
    N, d = X.shape
    # Width K = N
    K = N

    # GurobiPy
    m = gp.Model()

    # 1. Decision Variables
    # input weight
    W = m.addVars(d, K, lb=-w_Bound, ub=w_Bound, vtype=GRB.CONTINUOUS, name="W")
    # bias
    b = m.addVars(K, lb=-b_Bound, ub=b_Bound, vtype=GRB.CONTINUOUS, name="b")
    # output weight
    v_ = m.addVars(K, vtype=GRB.BINARY, name="v'")

    # ReLU: positive
    p = m.addVars(N, K, lb=0.0, vtype=GRB.CONTINUOUS, name="p")
    # ReLU: negative
    q = m.addVars(N, K, lb=0.0, vtype=GRB.CONTINUOUS, name="q")
    # Neuron Activation
    z = m.addVars(N, K, vtype=GRB.BINARY, name="z")
    # Number of Nonzero Weight
    t = m.addVars(d, K, vtype=GRB.BINARY, name="t")
    # Number of Nonzero Bias
    s = m.addVars(K, vtype=GRB.BINARY, name="s")
    # Auxiliary Variable (for McCormick)
    r = m.addVars(N, K, lb=0.0, vtype=GRB.CONTINUOUS, name="r")

    # 2. Objective Functions
    m.setObjective(
        gp.quicksum(t[i, k] for i in range(d) for k in range(K))
        +gp.quicksum(s[k] for k in range(K)),
        GRB.MINIMIZE
    )

    # 3. Constraints
    # Output of linear combination
    for n in range(N):
        for k in range(K):
            m.addConstr(
                gp.quicksum(W[i, k] * X[n, i] for i in range(d)) + b[k]
                == p[n, k] - q[n, k]
            )
    # Output of ReLU   
        # Big-M
    X_absmax = np.max(np.abs(X)) if X.size > 0 else 0.0
    M = d * w_Bound * X_absmax + b_Bound
    for n in range(N):
        for k in range(K):
            m.addConstr(p[n, k] <= M * z[n, k])
            m.addConstr(q[n, k] <= M * (1 - z[n, k]))
    # Data Fitting
    for n in range(N):
        m.addConstr(
            gp.quicksum(2 * r[n, k] - p[n, k] for k in range(K)) == y[n]
        )
    # McCormick
    for n in range(N):
        for k in range(K):
            m.addConstr(r[n, k] <= M * v_[k])
            m.addConstr(p[n, k] - M * (1 - v_[k]) <= r[n, k])
            m.addConstr(r[n, k] <= p[n, k])
    # Nonzero Weight/Bias Indicator
    for i in range(d):
        for k in range(K):
            m.addConstr(-w_Bound * t[i, k] <= W[i, k])
            m.addConstr(W[i, k] <= w_Bound * t[i, k])
    for k in range(K):
        m.addConstr(-b_Bound * s[k] <= b[k])
        m.addConstr(b[k] <= b_Bound * s[k])

    # Set output flag
    m.setParam('OutputFlag', output_flag)

    # Set log file
    if log_file is not None:
        m.setParam('LogFile', log_file)

    # Set timeout if specified
    if timeout_seconds is not None:
        m.setParam('TimeLimit', timeout_seconds)

    # Solve
    m.optimize()

    # Print
    if output_flag:
        print(f"\nModel status: {m.status}")
        if m.status in (GRB.OPTIMAL, GRB.SUBOPTIMAL):
            print(f"Objective value (sum t_ik): {m.ObjVal:.6f}")

    # Return results with status
    if m.status in (GRB.OPTIMAL, GRB.SUBOPTIMAL):
        return W, b, v_, m.ObjVal, m.status
    elif m.status == GRB.TIME_LIMIT:
        obj_val = m.ObjVal if m.SolCount > 0 else float('inf')
        return W, b, v_, obj_val, m.status
    else:
        return W, b, v_, float('inf'), m.status

# MILP 2 : Symmetry Handling (Fixed output weight)
def MILP2(X, y, w_Bound, b_Bound, output_flag=1, timeout_seconds=None, log_file=None):
    N, d = X.shape
    K = N

    best_obj = float('inf')
    best_result = None

    # Open log file once for all k' iterations
    log_fh = open(log_file, 'w') if log_file is not None else None

    def _log(msg):
        if log_fh is not None:
            log_fh.write(msg + '\n')
            log_fh.flush()

    for k_ in range(K+1):
        v = np.array([-1] * k_ + [1] * (K - k_))
        m = gp.Model()

        W = m.addVars(d, K, lb=-w_Bound, ub=w_Bound, vtype=GRB.CONTINUOUS, name="W")
        b = m.addVars(K, lb=-b_Bound, ub=b_Bound, vtype=GRB.CONTINUOUS, name="b")
        p = m.addVars(N, K, lb=0.0, vtype=GRB.CONTINUOUS, name="p")
        q = m.addVars(N, K, lb=0.0, vtype=GRB.CONTINUOUS, name="q")
        z = m.addVars(N, K, vtype=GRB.BINARY, name="z")
        t = m.addVars(d, K, vtype=GRB.BINARY, name="t")
        s = m.addVars(K, vtype=GRB.BINARY, name="s")

        m.setObjective(
            gp.quicksum(t[i, k] for i in range(d) for k in range(K))
            +gp.quicksum(s[k] for k in range(K)),
            GRB.MINIMIZE
        )

        for n in range(N):
            for k in range(K):
                m.addConstr(
                    gp.quicksum(W[i, k] * X[n, i] for i in range(d)) + b[k]
                    == p[n, k] - q[n, k]
                )

        X_absmax = np.max(np.abs(X)) if X.size > 0 else 0.0
        M = d * w_Bound * X_absmax + b_Bound
        for n in range(N):
            for k in range(K):
                m.addConstr(p[n, k] <= M * z[n, k])
                m.addConstr(q[n, k] <= M * (1 - z[n, k]))

        for n in range(N):
            m.addConstr(
                gp.quicksum(v[k]*p[n, k] for k in range(K)) == y[n]
            )
    
        for i in range(d):
            for k in range(K):
                m.addConstr(-w_Bound * t[i, k] <= W[i, k])
                m.addConstr(W[i, k] <= w_Bound * t[i, k])
        for k in range(K):
            m.addConstr(-b_Bound * s[k] <= b[k])
            m.addConstr(b[k] <= b_Bound * s[k])

        m.setParam('OutputFlag', output_flag)

        # Route Gurobi log to a temp file per iteration, then append to main log
        iter_log = None
        if log_file is not None:
            iter_log = log_file + f".iter{k_}.tmp"
            m.setParam('LogFile', iter_log)

        if timeout_seconds is not None:
            m.setParam('TimeLimit', timeout_seconds)

        _log(f"\n{'='*50}")
        _log(f"[k'={k_}] v = {v.tolist()}")
        _log(f"{'='*50}")

        m.optimize()

        # Append iteration log to main log file
        if iter_log is not None:
            import os
            try:
                with open(iter_log, 'r') as f:
                    _log(f.read())
                os.remove(iter_log)
            except FileNotFoundError:
                pass

        # Check feasibility and update best
        feasible = m.status in (GRB.OPTIMAL, GRB.SUBOPTIMAL) or \
                   (m.status == GRB.TIME_LIMIT and m.SolCount > 0)

        status_msg = f"  Status: {m.status}"
        if feasible:
            status_msg += f"  |  Objective: {m.ObjVal:.6f}"
        else:
            status_msg += "  |  Infeasible or no solution"
        _log(status_msg)

        if output_flag:
            print(f"\n[k'={k_}] v = {v}")
            print(f"  Model status: {m.status}")
            if feasible:
                print(f"  Feasible — Objective value: {m.ObjVal:.6f}")
            else:
                print(f"  Infeasible or no solution found.")

        if feasible and m.ObjVal < best_obj:
            best_obj = m.ObjVal
            best_result = (W, b, m.ObjVal, m.status, k_)

    if log_fh is not None:
        log_fh.close()

    # Final summary
    if best_result is not None:
        W_best, b_best, obj_best, status_best, k_best = best_result
        if output_flag:
            print(f"\n=== Best feasible solution found at k'={k_best} ===")
            print(f"    Minimum objective value: {obj_best:.6f}")
        return W_best, b_best, obj_best, status_best
    else:
        if output_flag:
            print("\n=== No feasible solution found across all v configurations. ===")
        return None, None, float('inf'), None