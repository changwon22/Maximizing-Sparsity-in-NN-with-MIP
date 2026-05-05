"""
Toy Gurobi test: verify the license and solver work on CHTC.

Solves a trivial LP:
    min  x + y
    s.t. x + y >= 2
         x, y >= 0
Optimal solution: x=1, y=1, obj=2
"""

import sys
import gurobipy as gp
from gurobipy import GRB

def main():
    print(f"gurobipy version: {gp.gurobi.version()}")

    m = gp.Model("toy")
    m.setParam("OutputFlag", 1)

    x = m.addVar(lb=0, name="x")
    y = m.addVar(lb=0, name="y")

    m.setObjective(x + y, GRB.MINIMIZE)
    m.addConstr(x + y >= 2, "c0")

    m.optimize()

    if m.Status == GRB.OPTIMAL:
        print(f"Optimal obj = {m.ObjVal:.4f}  (expected 2.0)")
        print(f"x = {x.X:.4f}, y = {y.X:.4f}")
        print("SUCCESS: Gurobi license and solver are working correctly.")
        sys.exit(0)
    else:
        print(f"Unexpected status: {m.Status}")
        sys.exit(1)

if __name__ == "__main__":
    main()
