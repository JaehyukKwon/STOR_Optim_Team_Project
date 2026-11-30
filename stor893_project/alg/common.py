"""Shared helpers: evaluation counting, the gradient-evaluation budget, and bound reading."""
import numpy as np


class CountingProblem:
    """Wraps an S2MPJ problem and counts evaluations; everything else is passed through.

    counts['grad'] = objective-gradient evaluations (fgx calls); this is the number
    limited by max_grad_evals. The other counters are reported too."""

    def __init__(self, prob):
        self._p = prob
        self.counts = {"f": 0, "grad": 0, "c": 0, "jac": 0, "hess": 0, "hessvec": 0}

    def __getattr__(self, name):                      # n, m, x0, clower, xupper, ...
        return getattr(self._p, name)

    def fx(self, x):
        self.counts["f"] += 1
        return self._p.fx(x)

    def fgx(self, x):
        self.counts["f"] += 1; self.counts["grad"] += 1
        return self._p.fgx(x)

    def fgHx(self, x):
        self.counts["f"] += 1; self.counts["grad"] += 1; self.counts["hess"] += 1
        return self._p.fgHx(x)

    def cx(self, x):
        self.counts["c"] += 1
        return self._p.cx(x)

    def cJx(self, x):
        self.counts["c"] += 1; self.counts["jac"] += 1
        return self._p.cJx(x)

    def cJHx(self, x):
        self.counts["c"] += 1; self.counts["jac"] += 1; self.counts["hess"] += 1
        return self._p.cJHx(x)

    def LgHxy(self, x, y):
        self.counts["hess"] += 1
        return self._p.LgHxy(x, y)

    def fHxv(self, x, v):
        self.counts["hessvec"] += 1
        return self._p.fHxv(x, v)


def grad_evals(prob):
    """Gradient evaluations so far (0 if prob is not a CountingProblem)."""
    return getattr(prob, "counts", {}).get("grad", 0)


def budget_left(prob, max_grad_evals):
    return np.inf if max_grad_evals is None else max_grad_evals - grad_evals(prob)


def counts_snapshot(prob):
    """Cumulative evaluation counts as n_f, n_grad, ... (empty if prob is not counted)."""
    return {f"n_{key}": v for key, v in getattr(prob, "counts", {}).items()}


def read_bounds(prob):
    """xl, xu, cl, cu as 1-D float arrays, with S2MPJ's +-1e20 turned into +-inf."""
    n, m = prob.n, prob.m
    xl = np.array(prob.xlower, dtype=float).reshape(-1); xl[xl <= -1e19] = -np.inf
    xu = np.array(prob.xupper, dtype=float).reshape(-1); xu[xu >= 1e19] = np.inf
    cl = np.array(prob.clower, dtype=float).reshape(-1) if m > 0 else np.zeros(0); cl[cl <= -1e19] = -np.inf
    cu = np.array(prob.cupper, dtype=float).reshape(-1) if m > 0 else np.zeros(0); cu[cu >= 1e19] = np.inf
    return xl, xu, cl, cu


def violation(prob, x):
    """max violation of cl <= c(x) <= cu and xl <= x <= xu (infinity norm)."""
    xl, xu, cl, cu = read_bounds(prob)
    x = np.asarray(x, dtype=float).reshape(-1)
    v = [np.maximum(xl - x, 0.0), np.maximum(x - xu, 0.0)]
    if prob.m > 0:
        c = np.asarray(prob.cx(x.reshape(-1, 1)), dtype=float).reshape(-1)
        v += [np.maximum(cl - c, 0.0), np.maximum(c - cu, 0.0)]
    return float(np.max(np.concatenate(v), initial=0.0))
