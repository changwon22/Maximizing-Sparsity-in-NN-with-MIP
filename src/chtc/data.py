import numpy as np
import math


def relu(a):
    return np.maximum(a, 0.0)


def data(N, d, dgm, seed=0):
    # Use a dgm-specific seed so each dataset type is independently reproducible.
    np.random.seed(seed * 100 + dgm)

    if dgm == 1:
        X = np.random.uniform(-1, 1, size=(N, d))
        y = np.random.uniform(-1, 1, size=(N,))

    elif dgm == 2:
        X = np.random.randint(-5, 6, size=(N, d)).astype(float)
        y = np.random.uniform(-1, 1, size=(N,))

    elif dgm == 3:
        K = math.ceil(N / 2)
        X = np.random.uniform(-1, 1, size=(N, d))
        W = np.random.randn(d, K) * 0.5
        b = np.random.randn(K) * 0.1
        v = np.random.randn(K) * 0.5
        y = relu(X @ W + b) @ v

    elif dgm == 4:
        K = math.ceil(N / 2)
        X = np.random.randint(-5, 6, size=(N, d)).astype(float)
        W = np.random.randn(d, K) * 0.5
        b = np.random.randn(K) * 0.1
        v = np.random.randn(K) * 0.5
        y = relu(X @ W + b) @ v

    elif dgm == 5:
        r = math.ceil(d / 2)
        X = (np.random.randn(N, r) / np.sqrt(r)) @ (np.random.randn(d, r) / np.sqrt(r)).T
        w = np.zeros(d)
        w[:min(3, d)] = [1.0, -1.5, 0.7][:min(3, d)]
        y = X @ w

    elif dgm == 6:
        r = math.ceil(d / 2)
        X = np.random.randint(-3, 4, size=(N, r)).astype(float) @ \
            np.random.randint(-3, 4, size=(d, r)).astype(float).T
        w = np.zeros(d)
        w[:min(3, d)] = [1.0, -1.5, 0.7][:min(3, d)]
        y = X @ w

    else:
        raise ValueError(f"Unknown dgm={dgm}, expected 1-6")

    return X, y
