"""Controlled test problems for the step-size study (S2MPJ-style interface).

    min  1/2 x^T Q x + b^T x
    s.t. A x = r                         (kind 'eq':   m linear equalities)
         A x <= r,  ||x||^2 <= rho^2     (kind 'ineq': m linear inequalities + one ball constraint)
         lo <= x <= hi                   (kind 'eqb':  m linear equalities + bounds on all x)

Q = U diag(logspace(0, log10(kappa), n)) U^T has condition number kappa and b ~ N(0, I), so the
gradient scale does not grow with kappa: conditioning and the constraint ratio m/n vary independently. A feasible point x_f is built in, so
every instance is feasible; about half of the inequalities are active at x_f.

Problems are named   TOY_<kind>_n<n>_m<m>_k<kappa>_s<seed>,   e.g. TOY_ineq_n20_m10_k1e4_s0,
so they can be listed in problem_lists/toyprobs.txt and run like any S2MPJ problem.
"""
import re
import numpy as np
import scipy.sparse as sp

BIG = 1e20


class ToyProblem:
    def __init__(self, kind="eq", n=20, m=5, kappa=1e2, seed=0):
        assert kind in ("eq", "ineq", "eqb")
        rng = np.random.default_rng(seed)
        self.kind, self.n = kind, n
        self.name = f"TOY_{kind}_n{n}_m{m}_k{kappa:g}_s{seed}"
        U, _ = np.linalg.qr(rng.standard_normal((n, n)))
        self.Q = (U * np.logspace(0, np.log10(kappa), n)) @ U.T
        self.Q = 0.5 * (self.Q + self.Q.T)
        self.bvec = rng.standard_normal(n)                           # O(1) gradients for every kappa
        self.A = rng.standard_normal((m, n)) / np.sqrt(n)
        x_f = rng.standard_normal(n) / np.sqrt(n)                    # feasible point, ||x_f|| ~ 1
        self.ball = kind == "ineq"
        self.m = m + (1 if self.ball else 0)
        r = self.A @ x_f
        if kind == "ineq":                                           # half active, half slack at x_f
            r = r + np.where(np.arange(m) % 2 == 0, 0.0, 0.5)
            self.clower = np.concatenate([np.full(m, -BIG), [-BIG]]).reshape(-1, 1)
            self.cupper = np.concatenate([r, [4.0]]).reshape(-1, 1)  # ||x||^2 <= 4
        else:
            self.clower = r.reshape(-1, 1)
            self.cupper = r.reshape(-1, 1)
        if kind == "eqb":
            self.xlower = (x_f - 0.5).reshape(-1, 1)
            self.xupper = (x_f + 0.5).reshape(-1, 1)
        else:
            self.xlower = np.full((n, 1), -BIG)
            self.xupper = np.full((n, 1), BIG)
        self.x0 = (x_f + rng.standard_normal(n)).reshape(-1, 1)    # infeasible start
        if kind == "eqb":
            self.x0 = np.clip(self.x0, self.xlower, self.xupper)

    # ---- S2MPJ-style evaluations (x is an (n,1) column) ----
    def _x(self, x):
        return np.asarray(x, dtype=float).reshape(-1)

    def _f(self, x): return 0.5 * x @ self.Q @ x + self.bvec @ x
    def _g(self, x): return self.Q @ x + self.bvec

    def _c(self, x):
        c = self.A @ x
        return np.concatenate([c, [x @ x]]) if self.ball else c

    def _J(self, x):
        return np.vstack([self.A, 2 * x]) if self.ball else self.A

    def _cH(self):
        H = [sp.csr_matrix((self.n, self.n)) for _ in range(self.A.shape[0])]
        return H + [sp.csr_matrix(2.0 * np.eye(self.n))] if self.ball else H

    def fx(self, x): return self._f(self._x(x))
    def fgx(self, x):
        x = self._x(x); return self._f(x), self._g(x).reshape(-1, 1)
    def fgHx(self, x):
        x = self._x(x); return self._f(x), self._g(x).reshape(-1, 1), sp.csr_matrix(self.Q)
    def fHxv(self, x, v): return (self.Q @ self._x(v)).reshape(-1, 1)
    def cx(self, x): return self._c(self._x(x)).reshape(-1, 1)
    def cJx(self, x):
        x = self._x(x); return self._c(x).reshape(-1, 1), sp.csr_matrix(self._J(x))
    def cJHx(self, x):
        x = self._x(x); return self._c(x).reshape(-1, 1), sp.csr_matrix(self._J(x)), self._cH()
    def LgHxy(self, x, y):
        x, y = self._x(x), self._x(y)
        H = self.Q + (2.0 * y[-1] * np.eye(self.n) if self.ball else 0.0)
        return self._f(x) + y @ self._c(x), (self._g(x) + self._J(x).T @ y).reshape(-1, 1), sp.csr_matrix(H)


_PATTERN = re.compile(r"^TOY_(eq|ineq|eqb)_n(\d+)_m(\d+)_k([0-9.eE+-]+)_s(\d+)$")


def is_toy(name):
    return name.startswith("TOY_")


def make_toy(name):
    """Build a ToyProblem from its name, e.g. TOY_ineq_n20_m10_k1e4_s0."""
    mt = _PATTERN.match(name)
    if mt is None:
        raise ValueError(f"bad toy problem name {name!r} (expected TOY_<eq|ineq|eqb>_n<n>_m<m>_k<kappa>_s<seed>)")
    kind, n, m, kappa, seed = mt.groups()
    return ToyProblem(kind, int(n), int(m), float(kappa), int(seed))


def toy_grid(kinds=("eq", "ineq", "eqb"), n=20, ratios=(0.1, 0.25, 0.5, 0.75), kappas=(1e0, 1e2, 1e4, 1e6),
             seeds=(0, 1, 2)):
    """Names for a grid over constraint ratio m/n and conditioning kappa."""
    return [f"TOY_{k}_n{n}_m{max(1, int(round(r * n)))}_k{kap:g}_s{s}"
            for k in kinds for r in ratios for kap in kappas for s in seeds]


if __name__ == "__main__":
    # write problem_lists/toyprobs.txt (python -m alg.toy_problems)
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "problem_lists", "toyprobs.txt")
    names = toy_grid()
    with open(path, "w") as fh:
        fh.write("\n".join(names) + "\n")
    print(f"wrote {len(names)} problems to {path}")
