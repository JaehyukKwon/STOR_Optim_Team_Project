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


def kkt_check(prob, x):
    """Independent first-order check at x, identical for every method (used by run_experiments.py).

    Every constraint is written as a_i(x) = 0 (equalities, c - cl) or a_i(x) >= 0 (c - cl, cu - c,
    x - xl, xu - x). Multipliers for ALL rows solve the bounded least-squares problem
        min || grad f(x) - A(x)^T lam ||^2 + || diag(max(a_I, 0)) lam_I ||^2   s.t. lam_I >= 0,
    i.e. stationarity and complementarity (lam_i a_i) are minimized together, so a constraint with a
    small slack may keep a small multiplier, exactly as the tolerance allows, and a multiplier with
    the wrong sign cannot hide a nonzero gradient.
    Returns dict(kkt_stat, kkt_feas, kkt_comp, kkt) in the max norm (kkt = the largest of the three)."""
    from scipy.optimize import lsq_linear
    from scipy.sparse import issparse
    xl, xu, cl, cu = read_bounds(prob)
    x = np.asarray(x, dtype=float).reshape(-1)
    n, m = prob.n, prob.m
    _, g = prob.fgx(x.reshape(-1, 1))
    g = np.asarray(g, dtype=float).reshape(-1)
    if m > 0:
        c, J = prob.cJx(x.reshape(-1, 1))
        c = np.asarray(c, dtype=float).reshape(-1)
        J = J.toarray() if issparse(J) else np.asarray(J, dtype=float).reshape(m, n)
    else:
        c, J = np.zeros(0), np.zeros((0, n))
    eq = np.abs(cu - cl) <= 1e-10
    I = np.eye(n)
    lo_c, up_c = ~eq & np.isfinite(cl), ~eq & np.isfinite(cu)
    a = np.concatenate([(c - cl)[eq], (c - cl)[lo_c], (cu - c)[up_c], (x - xl)[np.isfinite(xl)], (xu - x)[np.isfinite(xu)]])
    A = np.vstack([J[eq], J[lo_c], -J[up_c], I[np.isfinite(xl)], -I[np.isfinite(xu)]])
    k_eq = int(eq.sum())
    is_eq = np.arange(len(a)) < k_eq
    feas = float(max(np.max(np.abs(a[is_eq]), initial=0.0), np.max(-a[~is_eq], initial=0.0)))
    lam = np.zeros(len(a))
    if len(a):
        w = np.where(is_eq, 0.0, np.maximum(a, 0.0))          # complementarity weights (slacks)
        M = np.vstack([A.T, np.diag(w)])
        rhs = np.concatenate([g, np.zeros(len(a))])
        lb = np.where(is_eq, -np.inf, 0.0)
        lam = lsq_linear(M, rhs, bounds=(lb, np.full(len(a), np.inf)), method="bvls", tol=1e-14).x
    stat = float(np.linalg.norm(g - A.T @ lam, np.inf))
    comp = float(np.max(np.abs(lam[~is_eq] * np.maximum(a[~is_eq], 0.0)), initial=0.0))
    return dict(kkt_stat=stat, kkt_feas=feas, kkt_comp=comp, kkt=max(stat, feas, comp))


def environment():
    """Where a run happened (CPU times are only comparable on the same kind of node)."""
    import os
    import socket
    import platform
    info = {"host": socket.gethostname(), "platform": platform.platform(), "cpu": platform.processor()}
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    for k in ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK", "SLURM_ARRAY_TASK_ID"):
        if k in os.environ:
            info[k.lower()] = os.environ[k]
    return info
