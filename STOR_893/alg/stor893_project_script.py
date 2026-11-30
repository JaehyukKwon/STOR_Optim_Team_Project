import sys
import numpy as np
import argparse
import traceback
import importlib
import os
import csv
import time
from scipy.optimize import minimize, LinearConstraint, Bounds
from scipy.sparse import issparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, 'S2MPJ'))
sys.path.append(os.path.join(HERE, 'S2MPJ', 'python_problems'))


PROB_FILES = {
    "eq": os.path.join(HERE, "equalityprobs.txt"),     # solved with Byrd-Omojokun trust-region SQP
    "ineq": os.path.join(HERE, "inequalityprobs.txt"), # solved with IQP_SQP
}


def read_problem_list(path, nprobs):
    """Return the first nprobs non-empty problem names in a text file."""
    with open(path) as fh:
        names = [line.strip() for line in fh if line.strip()]
    return names[:nprobs]


class CountingProblem:
    """Wraps an S2MPJ problem and counts evaluations; everything else is passed through.

    counts['grad'] = objective-gradient evaluations (fgx calls); this is the
    number limited by --max_grad_evals.  The other counters are reported too.
    """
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


METHOD_NAMES = {"sqp": None, "qp": "QuadPenalty", "al": "AugLagrangian"}


def solve_one(problem_name, which, method, args):
    """Load one S2MPJ problem, solve it with the chosen method, return a result dict.

    method = "sqp": Byrd-Omojokun (eq) or IQP_SQP (ineq)
    method = "qp": quadratic penalty (Q_subproblem on eq, Q_subproblem_ineq on ineq)
    method = "al": augmented Lagrangian (AL_subproblem on eq, bound-constrained
                   AL_bound_subproblem / N&W Alg. 17.4 on ineq)
    """
    maxit, tol, verbose = args.maxit, args.tol, not args.quiet
    t0 = time.time()
    module = importlib.import_module(problem_name)
    prob = CountingProblem(getattr(module, problem_name)())
    print(f"\n=== [{which}] {problem_name}: n={prob.n}, m={prob.m}, "
          f"neq={getattr(prob, 'neq', 'NA')} ===", flush=True)

    if method in ("qp", "al"):
        x0 = prob.x0.copy()
        inner = "Cauchy" if args.inner == "cauchy" else "CG"
        common = dict(epsilong=tol, epsilonc=tol, rho_cg=0.1, delta_hat=1000.0,
                      delta0=1.0, eta=0.1, maxit=args.maxit,
                      subprob_solver=inner, maxinnergradevals=args.inner_maxevals,
                      verbose=verbose, max_grad_evals=args.max_grad_evals)
        if method == "qp":
            x, y, iters, work, history = quadratic_penalty_method(prob, x0, **common,
                                                         ineq=(which == "ineq"))
        else:
            x, y, iters, work, history = augmented_lagrangian_method(prob, x0, **common,
                                                            bound=(which == "ineq"))
        x = vec(x)
        f, g = get_fg(prob, x)
        c, J = prob.cJx(x)
        if which == "ineq":
            c = Q_subproblem_ineq(prob, 1.0).residual(c)  # violation only
        else:
            c = vec(c) - vec(prob.clower)
        c = vec(c)
        gradL = g - vec(J.T @ np.asarray(y).reshape(-1, 1))  # same test the methods use
        if method == "al" and which == "ineq":
            # bound-constrained KKT: projected gradient of L in z = [x; s], s = P(c_I(x))
            Lb = AL_bound_subproblem(prob, np.asarray(y).reshape(-1, 1), 1.0)
            z = Lb.initial_z(x)
            gz = np.concatenate([gradL, vec(y)[Lb.ineq_idx]])
            gradL = vec(z) - vec(Lb.P(z - gz.reshape(-1, 1)))
            xbviol = np.concatenate([vec(Lb.lz[:prob.n]) - x, x - vec(Lb.uz[:prob.n]), [0.0]])
            c = np.concatenate([c, np.maximum(xbviol, 0.0)])   # include variable-bound violation
        cviol = float(np.linalg.norm(c, np.inf))
        success = np.linalg.norm(gradL) <= tol and np.linalg.norm(c) <= tol
        res = {"iterations": iters, "success": success, "history": history}
    elif which == "eq":
        res = byrdomojokun_sqp(prob, epsilon=tol, max_iter=maxit,
                                     verbose=verbose, max_grad_evals=args.max_grad_evals)
        x = res["x"]
        f = float(np.asarray(prob.fx(x)).reshape(-1)[0])
        c = vec(prob.cx(x)) - vec(prob.clower)
        cviol = float(np.linalg.norm(c, np.inf))
    else:
        res = IQP_SQP(prob, tol=tol, maxit=maxit, verbose=verbose,
                      max_grad_evals=args.max_grad_evals)
        x = res["x"]
        f = res["f"]
        cviol = float(res["constraint_violation"])

    return {
        "problem": problem_name,
        "set": which,
        "method": METHOD_NAMES[method] or ("ByrdOmojokun" if which == "eq" else "IQP_SQP"),
        "n": prob.n,
        "m": prob.m,
        "f": f,
        "constraint_violation": cviol,
        "iterations": res["iterations"],
        "success": bool(res["success"]),
        "grad_evals": prob.counts["grad"],
        "f_evals": prob.counts["f"],
        "c_evals": prob.counts["c"],
        "jac_evals": prob.counts["jac"],
        "hess_evals": prob.counts["hess"],
        "hessvec_evals": prob.counts["hessvec"],
        "time_sec": time.time() - t0,
        "error": "",
        "_history": res.get("history", []),   # popped off and saved separately by main()
    }


def save_history(history, path_outer, path_inner):
    """Write a method's iteration history to CSV.

    path_outer: one row per (outer) iteration.  For qp/al each outer row's
    'inner_history' list is written to path_inner, one row per inner step,
    tagged with its outer iteration."""
    if not history:
        return
    inner_rows = []
    outer_rows = []
    for row in history:
        row = dict(row)
        for h in row.pop("inner_history", []) or []:
            inner_rows.append({"outer_iteration": row.get("iteration"), **h})
        outer_rows.append(row)
    for rows, path in ((outer_rows, path_outer), (inner_rows, path_inner)):
        if not rows:
            continue
        fields = []
        for r in rows:
            fields += [k for k in r if k not in fields]
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Run SQP solvers on S2MPJ test problems. "
                    "Equality problems -> Byrd-Omojokun TR-SQP, "
                    "inequality problems -> IQP_SQP.")
    parser.add_argument("--set", choices=["eq", "ineq", "both"], default="both",
                        help="which problem list to run")
    parser.add_argument("--nprobs", type=int, default=10,
                        help="use the first N problems from each list")
    parser.add_argument("--index", type=int, default=None,
                        help="run only problem #INDEX (0-based) of the selected "
                             "list(s); intended for SLURM array jobs. With "
                             "--set both, 0..N-1 = eq and N..2N-1 = ineq.")
    parser.add_argument("--maxit", type=int, default=10000,
                        help="iteration limit (SQP iterations; outer iterations for qp/al)")
    parser.add_argument("--max_grad_evals", type=int, default=100000,
                        help="limit on objective-gradient evaluations per run (all methods)")
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--outdir", default="sqp_results",
                        help="one CSV per problem is written here")
    parser.add_argument("--methods", default="sqp,qp,al",
                        help="comma-separated subset of sqp,qp,al. qp (quadratic penalty) "
                             "and al (augmented Lagrangian; bound-constrained version on ineq) run on both sets")
    parser.add_argument("--inner", choices=["cauchy", "cg"], default="cg",
                        help="trust-region inner solver for qp/al")
    parser.add_argument("--inner_maxevals", type=int, default=1000,
                        help="inner gradient/Hessian-vector budget per qp/al subproblem")
    parser.add_argument("--quiet", action="store_true",
                        help="suppress per-iteration output")
    args = parser.parse_args()

    # Build the (set, problem) job list
    sets = ["eq", "ineq"] if args.set == "both" else [args.set]
    jobs = []
    for which in sets:
        for name in read_problem_list(PROB_FILES[which], args.nprobs):
            jobs.append((which, name))

    if args.index is not None:
        if not 0 <= args.index < len(jobs):
            print(f"--index {args.index} out of range (0..{len(jobs)-1}); nothing to do.")
            return
        jobs = [jobs[args.index]]

    os.makedirs(args.outdir, exist_ok=True)
    np.set_printoptions(precision=8, linewidth=200)
    fields = ["problem", "set", "method", "n", "m", "f", "constraint_violation",
              "iterations", "success", "grad_evals", "f_evals", "c_evals", "jac_evals",
              "hess_evals", "hessvec_evals", "time_sec", "error"]

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in METHOD_NAMES:
            parser.error(f"unknown method '{m}' (choose from sqp,qp,al)")

    for (which, name), method in [(j, m) for j in jobs for m in methods]:
        label = METHOD_NAMES[method] or ("ByrdOmojokun" if which == "eq" else "IQP_SQP")
        try:
            row = solve_one(name, which, method, args)
        except Exception as e:
            traceback.print_exc()
            print(f"{name} FAILED: {type(e).__name__}: {e}", flush=True)
            row = {k: "" for k in fields}
            row.update(problem=name, set=which, success=False, method=label,
                       error=f"{type(e).__name__}: {e}")

        print(f"[{which}/{label}] {name}: success={row['success']} f={row['f']} "
              f"viol={row['constraint_violation']} iters={row['iterations']}",
              flush=True)

        # Iteration histories: <set>_<method>_<problem>_history.csv (+ _inner_history.csv for qp/al)
        base = os.path.join(args.outdir, f"{which}_{method}_{name}")
        save_history(row.pop("_history", []), base + "_history.csv", base + "_inner_history.csv")

        # One file per (problem, method) so parallel array tasks never collide
        with open(os.path.join(args.outdir, f"{which}_{method}_{name}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerow(row)

# Quadratic Penalty / Augmented Lagrangian 
def TR_Cauchy(prob, x0, epsilon, delta_hat, delta0, eta, maxit, history=None):
    cnt = 0
    x = x0
    delta = delta0

    f, g = prob.fgx(x)
    ng = np.linalg.norm(g)
    cnt += 1

    for its in range(maxit):
        if cnt >= maxit:
            break

        if ng <= epsilon:
            return x, its, cnt

        gTHg = g.T @ prob.fHxv(x, g)
        cnt += 1

        # compute p
        p_s = -delta * g / ng
        if gTHg <= 0: 
            tau = 1
        else:
            tau = min(1, ng**3 / (delta * gTHg))
        p = tau * p_s

        # compute rho
        numer = f - prob.fx(x + p)
        denom = -g.T @ p - .5 * gTHg * (tau*delta / ng)**2 # for efficiency, we reuse gTHg 
        rho = numer / denom if (denom > 0 and np.isfinite(numer)) else -np.inf  # guard against 0/NaN model decrease

        delta_old = delta
        if rho < .25:
            delta = .25 * delta
        elif rho > .75 and np.abs(np.linalg.norm(p) - delta) < 1e-8: 
            # Just for numerical issue
            delta = min(2*delta, delta_hat)
        # else: 
        #     delta = delta # unnecessary for coding
        if history is not None:
            history.append({'inner_it': its, 'step_norm': float(np.linalg.norm(p)),
                            'delta_old': delta_old, 'delta_new': delta,
                            'rho': float(rho), 'grad_norm': float(ng),
                            'accepted': bool(rho > eta)})

        if rho > eta:
            x = x + p

            # Only update f(x), g(x), H(x) if we take an actual step
            f, g = prob.fgx(x)
            ng = np.linalg.norm(g)

            cnt += 1

    return x, its, cnt


def TR_CG(prob, x0, epsilon, rho_cg, delta_hat, delta0, eta, maxit, history=None):
    cnt = 0
    x = x0
    delta = delta0
    f, g = prob.fgx(x)
    ng = np.linalg.norm(g)
    cnt += 1
    for its in range(maxit):
        if cnt >= maxit:
            break
        if ng <= epsilon:
            return x, its, cnt
        # CG-Steihaug method
        eps = rho_cg * ng
        z = np.zeros_like(x)
        r = g.copy()
        d = -r
        nr = np.linalg.norm(r)
        if nr <= eps:
            p = z
        else: 
            for j in range(len(x)):
                Hd = prob.fHxv(x, d)
                cnt += 1
                dTHd = d.T @ Hd

                if dTHd <= 0:
                    dTd = d.T @ d
                    zTd = z.T @ d
                    tau = (-zTd + np.sqrt((zTd)**2 + dTd  * (delta**2 - np.linalg.norm(z)**2))) / dTd
                    p = z + tau * d
                    break
                alpha = nr**2 / dTHd
                z_new = z + alpha * d
                if np.linalg.norm(z_new) >= delta:
                    dTd = d.T @ d
                    zTd = z.T @ d
                    tau = (-zTd + np.sqrt((zTd)**2 + dTd  * (delta**2 - np.linalg.norm(z)**2))) / dTd
                    p = z + tau * d
                    break
                r_new = r + alpha * Hd
                nr_new = np.linalg.norm(r_new)
                if nr_new <= eps:
                    p = z_new
                    break
                beta = nr_new**2 / nr**2
                d = -r_new + beta * d
                r = r_new
                nr = nr_new
                z = z_new
            else:  # CG ran len(x) iterations without breaking
                p = z
        # compute rho
        numer = f - prob.fx(x + p)
        Hp = prob.fHxv(x, p)
        cnt += 1
        denom = -g.T @ p - 0.5 * p.T @ Hp        
        rho = numer / denom if (denom > 0 and np.isfinite(numer)) else -np.inf  # guard against 0/NaN model decrease
        delta_old = delta
        if rho < .25:
            delta = .25 * delta
        elif rho > .75 and np.abs(np.linalg.norm(p) - delta) < 1e-8: 
            # Just for numerical issue
            delta = min(2*delta, delta_hat)
        # else: 
        #     delta = delta # unnecessary for coding
        if history is not None:
            history.append({'inner_it': its, 'step_norm': float(np.linalg.norm(p)),
                            'delta_old': delta_old, 'delta_new': delta,
                            'rho': float(rho), 'grad_norm': float(ng),
                            'accepted': bool(rho > eta)})
        if rho > eta:
            x = x + p
            # Only update f(x), g(x), H(x) if we take an actual step
            f, g = prob.fgx(x)
            ng = np.linalg.norm(g)

            cnt += 1
    return x, its, cnt


class Q_subproblem:
    def __init__(self, prob, mu):
        self.prob = prob
        self.mu = mu
        self._xH = None                                   # cache for constraint Hessians

    def fx(self, x):
        c = self.prob.cx(x)
        return self.prob.fx(x) + .5 * self.mu * np.linalg.norm(c)**2

    def fgx(self, x):
        f, g = self.prob.fgx(x)
        c, J = self.prob.cJx(x)
        Q = f + .5 * self.mu * np.linalg.norm(c)**2
        gQ = g + self.mu * (J.T @ c)                      # grad f + mu J^T c
        return Q, gQ

    def fHxv(self, x, v):
        # (grad^2 f + mu sum_i c_i grad^2 c_i + mu J^T J) v
        if self._xH is None or not np.array_equal(self._xH, x):
            self._xH = x.copy()
            self._c, self._J, self._cH = self.prob.cJHx(x)
        c, J, cH = self._c, self._J, self._cH
        HQv = self.prob.fHxv(x, v) + self.mu * (J.T @ (J @ v))
        for i in range(len(c)):
            HQv += self.mu * c[i].item() * (cH[i] @ v)
        return HQv


class Q_subproblem_ineq:
    def __init__(self, prob, mu):
        self.prob = prob
        self.mu = mu
        self._xH = None                                   # cache for constraint Hessians
        cl = np.asarray(prob.clower, dtype=float).reshape(-1, 1).copy()
        cu = np.asarray(prob.cupper, dtype=float).reshape(-1, 1).copy()
        cl[cl <= -1e19] = -np.inf                         # S2MPJ uses +-1e20 for "no bound"
        cu[cu >= 1e19] = np.inf
        self.cl, self.cu = cl, cu
        self.eq = np.isfinite(cl) & np.isfinite(cu) & (np.abs(cu - cl) <= 1e-10)

    def residual(self, c):
        """Signed violation r: c - cl on equality rows,
        -max(-(c - cl), 0) below a lower bound, +max(-(cu - c), 0) above an upper bound."""
        c = np.asarray(c, dtype=float).reshape(-1, 1)
        lower = np.minimum(c - self.cl, 0.0)              # = -max(-(c - cl), 0)
        upper = np.maximum(c - self.cu, 0.0)              # =  max(-(cu - c), 0)
        r = np.where(self.eq, c - self.cl, lower + upper)
        return np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)  # infinite bounds -> 0

    def fx(self, x):
        r = self.residual(self.prob.cx(x))
        return self.prob.fx(x) + .5 * self.mu * np.linalg.norm(r)**2

    def fgx(self, x):
        f, g = self.prob.fgx(x)
        c, J = self.prob.cJx(x)
        r = self.residual(c)
        Q = f + .5 * self.mu * np.linalg.norm(r)**2
        gQ = g + self.mu * (J.T @ r)                      # grad f + mu J^T r
        return Q, gQ

    def fHxv(self, x, v):
        # (grad^2 f + mu sum_{active} r_i grad^2 c_i + mu J_A^T J_A) v
        # active = equality rows plus violated inequality rows (generalized Hessian)
        if self._xH is None or not np.array_equal(self._xH, x):
            self._xH = x.copy()
            self._c, self._J, self._cH = self.prob.cJHx(x)
            self._r = self.residual(self._c)
            self._active = (self.eq | (self._r != 0)).ravel().astype(float)
        J, cH, r, a = self._J, self._cH, self._r, self._active
        Jv = (J @ v) * a.reshape(-1, 1)                   # zero out inactive rows
        HQv = self.prob.fHxv(x, v) + self.mu * (J.T @ Jv)
        for i in range(len(r)):
            if r[i] != 0.0:
                HQv += self.mu * r[i].item() * (cH[i] @ v)
        return HQv


class AL_subproblem:
    def __init__(self, prob, lamb, mu):
        self.prob = prob
        self.lamb = lamb.reshape(-1, 1)                   # keep lambda as an (m,1) column
        self.mu = mu
        self._xH = None

    def fx(self, x):
        c = self.prob.cx(x)
        return self.prob.fx(x) - (self.lamb.T @ c).item() + .5 * self.mu * np.linalg.norm(c)**2

    def fgx(self, x):
        f, g = self.prob.fgx(x)
        c, J = self.prob.cJx(x)
        L = f - (self.lamb.T @ c).item() + .5 * self.mu * np.linalg.norm(c)**2
        gL = g - J.T @ (self.lamb - self.mu * c)          # grad f - J^T (lam - mu c)
        return L, gL

    def fHxv(self, x, v):
        # (grad^2 f + sum_i (mu c_i - lam_i) grad^2 c_i + mu J^T J) v
        if self._xH is None or not np.array_equal(self._xH, x):
            self._xH = x.copy()
            self._c, self._J, self._cH = self.prob.cJHx(x)
        c, J, cH = self._c, self._J, self._cH
        Hv = self.prob.fHxv(x, v) + self.mu * (J.T @ (J @ v))
        for i in range(len(c)):
            w = self.mu * c[i].item() - self.lamb[i].item()
            if w != 0.0:
                Hv += w * (cH[i] @ v)
        return Hv

class AL_bound_subproblem:
    def __init__(self, prob, lamb, mu):
        self.prob = prob
        self.lamb = lamb.reshape(-1, 1)                   # keep lambda as an (m,1) column
        self.mu = mu
        self.n = prob.n
        cl = np.asarray(prob.clower, dtype=float).reshape(-1, 1).copy()
        cu = np.asarray(prob.cupper, dtype=float).reshape(-1, 1).copy()
        xl = np.asarray(prob.xlower, dtype=float).reshape(-1, 1).copy()
        xu = np.asarray(prob.xupper, dtype=float).reshape(-1, 1).copy()
        for b in (cl, xl):
            b[b <= -1e19] = -np.inf                       # S2MPJ uses +-1e20 for "no bound"
        for b in (cu, xu):
            b[b >= 1e19] = np.inf
        eq = (np.isfinite(cl) & np.isfinite(cu) & (np.abs(cu - cl) <= 1e-10)).ravel()
        self.cl = cl
        self.ineq_idx = np.where(~eq)[0]                  # rows that get a slack
        self.lz = np.vstack([xl, cl[self.ineq_idx]])
        self.uz = np.vstack([xu, cu[self.ineq_idx]])

    def P(self, z):
        """Projection onto the box lz <= z <= uz."""
        return np.minimum(np.maximum(z, self.lz), self.uz)

    def initial_z(self, x0):
        """z0 = [P(x0); P(c_I(x0))]: start feasible w.r.t. the bounds."""
        nI = len(self.ineq_idx)
        x = np.minimum(np.maximum(np.asarray(x0, dtype=float).reshape(-1, 1),
                                  self.lz[:self.n]), self.uz[:self.n])
        c = np.asarray(self.prob.cx(x), dtype=float).reshape(-1, 1)
        return self.P(np.vstack([x, c[self.ineq_idx].reshape(nI, 1)]))

    def h(self, z, c=None):
        x, s = z[:self.n], z[self.n:]
        if c is None:
            c = self.prob.cx(x)
        d = self.cl.copy()
        d[self.ineq_idx] = s                              # subtract slack on inequality rows
        return np.asarray(c, dtype=float).reshape(-1, 1) - d

    def fx(self, z):
        h = self.h(z)
        return self.prob.fx(z[:self.n]) - (self.lamb.T @ h).item() + .5 * self.mu * np.linalg.norm(h)**2

    def fgx(self, z):
        x = z[:self.n]
        f, g = self.prob.fgx(x)
        c, J = self.prob.cJx(x)
        h = self.h(z, c)
        w = self.lamb - self.mu * h
        L = f - (self.lamb.T @ h).item() + .5 * self.mu * np.linalg.norm(h)**2
        gx = g - J.T @ w                                  # grad_x: grad f - J^T (lam - mu h)
        gs = w[self.ineq_idx]                             # grad_s: (lam - mu h)_I  (dh_I/ds = -I)
        return L, np.vstack([np.asarray(gx).reshape(-1, 1), gs.reshape(-1, 1)])



def lbfgsb_bound(prob, z0, epsilon, lz=None, uz=None, maxit=1000, history=None):
    shape = z0.shape
    prev = [z0.ravel().copy()]
    def callback(zk):
        if history is not None:
            history.append({'inner_it': len(history),
                            'step_norm': float(np.linalg.norm(zk - prev[0]))})
        prev[0] = zk.copy()
    def fun(v):
        F, G = prob.fgx(v.reshape(shape))
        return float(np.asarray(F).item()), np.asarray(G, dtype=float).ravel()
    bounds = None if lz is None else Bounds(lz.ravel(), uz.ravel())  # +-inf is fine
    res = minimize(fun, z0.ravel(), jac=True, method="L-BFGS-B", bounds=bounds, callback=callback,
                   options={"gtol": epsilon, "maxfun": maxit, "maxcor": 10,
                            "ftol": 1e-15})
    return res.x.reshape(shape), res.nit, res.nfev



def quadratic_penalty_method(prob, x0, epsilong, epsilonc, rho_cg, delta_hat, delta0, eta,
                             mu0=1.0, mu_ratio=10.0, maxit=25, subprob_solver='Cauchy',
                             maxinnergradevals=1000, mu_max=1e8, verbose=True, ineq=False,
                             max_grad_evals=None):
    x_k, mu_k, total = x0.copy(), mu0, 0
    history, x_prev = [], x0.copy()
    y_k = np.zeros((prob.m, 1))
    for its in range(maxit):
        left = budget_left(prob, max_grad_evals)
        if left <= 0:                                  # gradient-evaluation budget used up
            break
        inner_budget = int(min(maxinnergradevals, left))
        tau_k = max(epsilong, 1.0 / mu_k)
        Q_k = Q_subproblem_ineq(prob, mu_k) if ineq else Q_subproblem(prob, mu_k)
        inner_hist = []
        if subprob_solver == 'Cauchy':
            x_k, _, cnt = TR_Cauchy(Q_k, x_k, tau_k, delta_hat, delta0, eta, inner_budget, inner_hist)
        else:
            x_k, _, cnt = TR_CG(Q_k, x_k, tau_k, rho_cg, delta_hat, delta0, eta, inner_budget, inner_hist)

        c = prob.cx(x_k)
        if ineq:
            c = Q_k.residual(c)                        # violation (0 for satisfied inequalities)
        y_k = -mu_k * c
        _, gQ = Q_k.fgx(x_k)                           # = grad_x L(x_k, y_k)
        total += cnt + 1                               # +1: gradient for the outer stopping test
        ngL, nc = np.linalg.norm(gQ), np.linalg.norm(c)
        if verbose:
            print(f"Outer {its:2d}: mu={mu_k:.0e}  inner work={cnt:4d}  ||gradL||={ngL:.3e}  ||c||={nc:.3e}")
        steps = [h['step_norm'] for h in inner_hist]
        x_now = x_k
        history.append({
            'iteration': its,
            'mu': mu_k,
            'inner_its': len(inner_hist),
            'inner_work': cnt,
            'step_norm': float(np.linalg.norm(x_now - x_prev)),   # outer step ||x_k - x_(k-1)||
            'inner_step_mean': float(np.mean(steps)) if steps else 0.0,
            'inner_step_max': float(np.max(steps)) if steps else 0.0,
            'inner_step_min': float(np.min(steps)) if steps else 0.0,
            'inner_accepted': sum(h.get('accepted', True) for h in inner_hist),
            'grad_L_norm': float(ngL),
            'constraint_norm': float(nc),
            'grad_evals': grad_evals(prob),            # cumulative
            'inner_history': inner_hist,
        })
        x_prev = x_now.copy()
        if ngL <= epsilong and nc <= epsilonc:
            return x_k, y_k, its + 1, total, history
        mu_k = min(mu_k * mu_ratio, mu_max)
    return x_k, y_k, len(history), total, history

def augmented_lagrangian_method(prob, x0, epsilong, epsilonc, rho_cg, delta_hat, delta0, eta,
                                lambda0=None, mu0=10.0, maxit=25, subprob_solver='Cauchy',
                                maxinnergradevals=1000, mu_factor=10.0, mu_max=1e4, verbose=True,
                                bound=False, max_grad_evals=None):
    x_k = x0.copy()
    if bound:
        x_k = AL_bound_subproblem(prob, np.zeros((prob.m, 1)), mu0).initial_z(x0)  # x_k holds z
    lambda_k = np.zeros((prob.m, 1)) if lambda0 is None else lambda0.reshape(-1, 1).copy()
    mu_k = mu0
    omega_k = 1.0 / mu_k
    eta_k = mu_k ** (-.1)
    total = 0
    history, x_prev = [], np.asarray(x0, dtype=float).reshape(-1, 1)[:prob.n].copy()
    y_k = np.zeros((prob.m, 1))

    for its in range(maxit):
        left = budget_left(prob, max_grad_evals)
        if left <= 0:                                  # gradient-evaluation budget used up
            break
        inner_budget = int(min(maxinnergradevals, left))
        L_k = AL_bound_subproblem(prob, lambda_k, mu_k) if bound else AL_subproblem(prob, lambda_k, mu_k)
        tol = max(omega_k, epsilong)                  
        inner_hist = []
        if bound:
            x_k, _, cnt = lbfgsb_bound(L_k, x_k, tol, L_k.lz, L_k.uz, inner_budget, inner_hist)
        elif subprob_solver == 'Cauchy':
            x_k, _, cnt = TR_Cauchy(L_k, x_k, tol, delta_hat, delta0, eta, inner_budget, inner_hist)
        else:
            x_k, _, cnt = TR_CG(L_k, x_k, tol, rho_cg, delta_hat, delta0, eta, inner_budget, inner_hist)

        c = L_k.h(x_k) if bound else prob.cx(x_k)
        y_k = lambda_k - mu_k * c
        _, gL = L_k.fgx(x_k)                           # = grad_x L(x_k, y_k)
        if bound:
            gL = x_k - L_k.P(x_k - gL)                 # projected gradient (N&W 17.51)
        total += cnt + 1                               # +1: gradient for the outer stopping test
        ngL, nc = np.linalg.norm(gL), np.linalg.norm(c)
        if verbose:
            print(f"Outer {its:2d}: mu={mu_k:.0e}  omega={omega_k:.1e}  eta={eta_k:.1e}  "
                  f"inner work={cnt:4d}  ||gradL||={ngL:.3e}  ||c||={nc:.3e}")
        steps = [h['step_norm'] for h in inner_hist]
        x_now = x_k[:prob.n] if bound else x_k
        history.append({
            'iteration': its,
            'mu': mu_k,
            'omega': omega_k,
            'eta': eta_k,
            'inner_its': len(inner_hist),
            'inner_work': cnt,
            'step_norm': float(np.linalg.norm(x_now - x_prev)),   # outer step ||x_k - x_(k-1)||
            'inner_step_mean': float(np.mean(steps)) if steps else 0.0,
            'inner_step_max': float(np.max(steps)) if steps else 0.0,
            'inner_step_min': float(np.min(steps)) if steps else 0.0,
            'inner_accepted': sum(h.get('accepted', True) for h in inner_hist),
            'grad_L_norm': float(ngL),
            'constraint_norm': float(nc),
            'grad_evals': grad_evals(prob),            # cumulative
            'inner_history': inner_hist,
        })
        x_prev = x_now.copy()

        if ngL <= epsilong and nc <= epsilonc:          # final convergence test
            return (x_k[:prob.n] if bound else x_k), y_k, its + 1, total, history

        if nc <= eta_k or mu_k >= mu_max:
            lambda_k = y_k                              # lam_{k+1} = lam_k - mu_k c(x_k)
            eta_k = eta_k / mu_k**0.9
            omega_k = omega_k / mu_k
        else:
            mu_k = min(mu_factor * mu_k, mu_max)
            eta_k = 1.0 / mu_k**0.1
            omega_k = 1.0 / mu_k

    return (x_k[:prob.n] if bound else x_k), y_k, len(history), total, history




def projected_cg(g, B, A, v, Delta,
                 tol=1e-8, max_iter=None):
    n = len(v)
    if max_iter is None:
        max_iter = 2 * n
    # Normal and tangential spaces are orthogonal
    radius = np.sqrt(max(Delta**2 - v @ v, 0.0))
    if radius < 1e-12:
        return v.copy()
    def P(y):
        return project_null(y, A)
    # Projected gradient at the normal step
    grad = P(g + B @ v)
    s = np.zeros(n)
    r = -grad.copy()
    d = r.copy()
    rr = r @ r
    for _ in range(max_iter):
        if np.sqrt(rr) < tol:
            break
        Bd = P(B @ d)
        curvature = d @ Bd
        # Negative curvature: move to trust-region boundary
        if curvature <= 1e-12:
            a = d @ d
            b = 2.0 * (s @ d)
            c_quad = s @ s - radius**2
            tau = (-b + np.sqrt(
                max(b*b - 4*a*c_quad, 0.0)
            )) / (2*a)
            s += tau * d
            break
        alpha = rr / curvature
        s_new = s + alpha * d
        # Check trust-region boundary
        if np.linalg.norm(s_new) >= radius:
            a = d @ d
            b = 2.0 * (s @ d)
            c_quad = s @ s - radius**2
            tau = (-b + np.sqrt(
                max(b*b - 4*a*c_quad, 0.0)
            )) / (2*a)
            s += tau * d
            break
        s = s_new
        r_new = r - alpha * Bd
        rr_new = r_new @ r_new
        if np.sqrt(rr_new) < tol:
            r = r_new
            break
        beta = rr_new / rr
        d = r_new + beta * d
        r = r_new
        rr = rr_new
    return v + s

# ============================================================
# Utility functions
# ============================================================

def vec(x):
    """Convert S2MPJ column vectors into 1D NumPy arrays."""
    return np.asarray(x, dtype=float).reshape(-1)


def dense(A):
    """Convert sparse or dense matrices to NumPy arrays."""
    if issparse(A):
        return A.toarray()
    return np.asarray(A, dtype=float)


def get_bound(pb, name, n):
    """Retrieve a bound vector, if available."""
    value = getattr(pb, name, None)

    if value is None:
        return np.full(n, np.nan)

    return vec(value)


def finite_bound(b):
    """Ignore large S2MPJ sentinel values."""
    return np.isfinite(b) & (np.abs(b) < 1e19)


# ============================================================
# Load and validate an S2MPJ problem
# ============================================================

def load_s2mpj_problem(problem_name, args=None, bound_tol=1e-10):

    module = importlib.import_module(problem_name)
    problem_class = getattr(module, problem_name)

    if args is None:
        args = []

    prob = problem_class(*args)

    x0 = vec(prob.x0)
    n = len(x0)

    # Check variable bounds
    xl = get_bound(prob, 'xlower', n)
    xu = get_bound(prob, 'xupper', n)

    if np.any(finite_bound(xl)) or np.any(finite_bound(xu)):
        raise ValueError(
            "This SQP implementation does not handle "
            "finite variable bounds."
        )

    # Check constraint bounds
    cl = get_bound(prob, 'clower', len(vec(prob.cx(x0))))
    cu = get_bound(prob, 'cupper', len(vec(prob.cx(x0))))

    finite_l = finite_bound(cl)
    finite_u = finite_bound(cu)

    equality = (
        finite_l & finite_u &
        (np.abs(cl - cu) <= bound_tol)
    )

    if not np.all(equality):
        raise ValueError(
            "This implementation requires all constraints "
            "to be equality constraints."
        )

    return prob, x0, cl


# ============================================================
# Normal step
# ============================================================

def normal_step(A, c, Delta, xi=0.8):
    n = A.shape[1]
    radius = xi * Delta
    v = -np.linalg.lstsq(A, c, rcond=None)[0]
    if np.linalg.norm(v) <= radius:
        return v
    ATA = A.T @ A
    rhs = -A.T @ c
    def solve(lam):
        return np.linalg.solve(
            ATA + lam * np.eye(n), rhs
        )
    low, high = 0.0, 1.0
    while np.linalg.norm(solve(high)) > radius:
        high *= 2.0
    for _ in range(100):
        mid = (low + high) / 2
        v = solve(mid)
        if np.linalg.norm(v) > radius:
            low = mid
        else:
            high = mid
    return solve(high)


# ============================================================
# Projection onto null space of constraint Jacobian
# ============================================================

def project_null(y, A):
    if A.shape[0] == 0:
        return y.copy()
    return y - A.T @ np.linalg.lstsq(A @ A.T, A @ y, rcond=None)[0]


# ============================================================
# Projected conjugate gradient
# ============================================================

def projected_cg(g, B, A, v, Delta,
                 tol=1e-8, max_iter=None):
    n = len(v)
    if max_iter is None:
        max_iter = 2 * n
    radius = np.sqrt(
        max(Delta**2 - v @ v, 0.0)
    )
    if radius < 1e-12:
        return v.copy()
    def P(y):
        return project_null(y, A)
    grad = P(g + B @ v)
    s = np.zeros(n)
    r = -grad.copy()
    d = r.copy()
    rr = r @ r
    for _ in range(max_iter):
        if np.sqrt(rr) < tol:
            break
        Bd = P(B @ d)
        curvature = d @ Bd
        if curvature <= 1e-12:
            a = d @ d
            b = 2 * (s @ d)
            c = s @ s - radius**2
            tau = (
                -b + np.sqrt(max(b*b - 4*a*c, 0))
            ) / (2*a)
            s += tau * d
            break
        alpha = rr / curvature
        s_new = s + alpha * d
        if np.linalg.norm(s_new) >= radius:
            a = d @ d
            b = 2 * (s @ d)
            c = s @ s - radius**2
            tau = (
                -b + np.sqrt(max(b*b - 4*a*c, 0))
            ) / (2*a)
            s += tau * d
            break
        s = s_new
        r_new = r - alpha * Bd
        rr_new = r_new @ r_new
        if np.sqrt(rr_new) < tol:
            break
        beta = rr_new / rr
        d = r_new + beta * d
        r = r_new
        rr = rr_new
    return v + s


# ============================================================
# Byrd-Omojokun Trust-Region SQP
# ============================================================

def byrdomojokun_sqp(prob,x0=None,epsilon=1e-6,eta=0.1,gamma=0.5,Delta0=1.0,mu0=1.0,max_iter=500,verbose=True,
                           max_grad_evals=None):
    if x0 is None:
        x = vec(prob.x0)
    else:
        x = vec(x0)
    Delta = Delta0
    mu = mu0
    cl = vec(prob.clower)
    history = []
    lam = None
    for k in range(max_iter):
        if budget_left(prob, max_grad_evals) <= 0:   # gradient-evaluation budget used up
            break
        # 1. Evaluate objective, gradient, constraints
        fk, gk = prob.fgx(x)
        fk = float(np.asarray(fk).reshape(-1)[0])
        gk = vec(gk)
        c_raw, A_raw = prob.cJx(x)
        ck = vec(c_raw) - cl
        Ak = dense(A_raw)
        # 2. Multiplier estimates (18.21)
        # L(x,lambda) = f(x) - lambda.T c(x)
        lam = np.linalg.lstsq(Ak.T, gk, rcond=None)[0]
        stationarity = np.linalg.norm(gk - Ak.T @ lam, np.inf)
        feasibility = np.linalg.norm(ck, np.inf)
        if verbose:
            print(
                f"Iter {k:3d} | "
                f"f = {fk:.8e} | "
                f"||grad L||inf = {stationarity:.3e} | "
                f"||c||inf = {feasibility:.3e} | "
                f"Delta = {Delta:.3e}"
            )
        # 3. Convergence test
        if stationarity < epsilon and feasibility < epsilon:
            return {
                'x': x,
                'success': True,
                'iterations': k,
                'multipliers': lam,
                'history': history
            }
        # 4. Normal step (18.45)
        v = normal_step(Ak, ck, Delta)

        # 5. Lagrangian Hessian
        # S2MPJ uses L(x,y) = f(x) + y.T c(x).
        # Therefore use y = -lambda.

        y_s2mpj = -lam

        _, _, H_raw = prob.LgHxy(x, y_s2mpj)

        Bk = dense(H_raw)
        Bk = 0.5 * (Bk + Bk.T)

        # 6. Tangential step (18.44)
        pk = projected_cg(
            gk, Bk, Ak, v, Delta
        )
        # 7. Penalty parameter (18.35)
        model_constraint = np.linalg.norm(
            ck + Ak @ pk
        )
        initial_constraint = np.linalg.norm(ck)
        constraint_reduction = (
            initial_constraint - model_constraint
        )
        quadratic_change = (gk @ pk + 0.5 * pk @ Bk @ pk)
        if constraint_reduction > 1e-12:
            mu_required = max(0.0,quadratic_change /(0.9 * constraint_reduction))
            mu = max(mu, 1.1 * mu_required)
        # 8. Actual and predicted reduction
        def merit(z):
            fz = float(np.asarray(prob.fx(z)).reshape(-1)[0])
            cz = vec(prob.cx(z)) - cl
            return fz + mu * np.linalg.norm(cz)
        actual_reduction = (merit(x) - merit(x + pk))
        predicted_reduction = (-quadratic_change + mu * (initial_constraint - model_constraint))
        if predicted_reduction > 1e-14:
            rho = actual_reduction / predicted_reduction
        else:
            rho = -np.inf
        # 9. Trust-region update
        accepted = rho > eta
        Delta_old = Delta
        if accepted:
            x = x + pk
            if rho > 0.75 and np.linalg.norm(pk) > 0.8 * Delta:
                Delta = max(Delta, 2.0 * Delta)
        else:
            Delta = min(Delta,gamma * np.linalg.norm(pk))
            Delta = max(Delta, 1e-12)

        history.append({
            'iteration': k,
            'objective': fk,
            'stationarity': stationarity,
            'feasibility': feasibility,
            'normal_step': np.linalg.norm(v),
            'tangential_step': np.linalg.norm(pk - v),
            'total_step': np.linalg.norm(pk),
            'trust_radius_old': Delta_old,
            'trust_radius_new': Delta,
            'penalty': mu,
            'rho': rho,
            'accepted': accepted,
            'grad_evals': grad_evals(prob)         # cumulative
        })

    return {
        'x': x,
        'success': False,
        'iterations': len(history),
        'multipliers': lam,
        'history': history
    }


def vec(x):
    """Convert output to a one-dimensional NumPy array."""
    return np.asarray(x, dtype=float).reshape(-1)


def get_bound(prob, names, n, default):
    """Read bounds from an S2MPJ problem, if available."""
    for name in names:
        if hasattr(prob, name):
            value = getattr(prob, name)
            if value is not None:
                return np.broadcast_to(
                    vec(value), (n,)
                ).copy()
    return np.full(n, default, dtype=float)


def get_fg(prob, x):
    """Evaluate objective and gradient using S2MPJ fgx."""
    result = prob.fgx(x)

    f = float(np.asarray(result[0]).reshape(-1)[0])
    g = vec(result[1])

    return f, g


def constraint_violation(c, cl, cu):
    """
    Calculate violation of general constraints:
        cl <= c(x) <= cu
    """
    violation = np.maximum(cl - c, 0.0)
    violation += np.maximum(c - cu, 0.0)

    return np.linalg.norm(violation)


def bfgs_update(B, s, y):
    Bs = B @ s
    sBs = s @ Bs
    sy = s @ y
    if sBs <= 1e-14:
        return B
    # Powell damping
    if sy < 0.2 * sBs:
        theta = 0.8 * sBs / (sBs - sy)
        y = theta * y + (1.0 - theta) * Bs
        sy = s @ y
    if sy <= 1e-14:
        return B
    B_new = B - np.outer(Bs, Bs) / sBs
    B_new += np.outer(y, y) / sy
    return 0.5 * (B_new + B_new.T)


def IQP_SQP(prob,Delta0=1.0,Delta_max=100.0,mu0=10.0,eta=0.1,gamma=0.5,tol=1e-6,maxit=500,qp_maxit=200,verbose=True,
    max_grad_evals=None):
    # 1. Initialize
    x = vec(prob.x0)
    n = len(x)
    # Variable bounds
    # (S2MPJ stores these as xlower/xupper/clower/cupper)
    xL = get_bound(prob, ["xlower", "xL", "xl"], n, -np.inf)
    xU = get_bound(prob, ["xupper", "xU", "xu"], n, np.inf)
    # Constraint bounds
    c = vec(prob.cx(x))
    m = len(c)
    cL = get_bound(prob, ["clower", "cL", "cl"], m, -np.inf)
    cU = get_bound(prob, ["cupper", "cU", "cu"], m, np.inf)
    # Treat S2MPJ's large sentinel values (|b| >= 1e19) as infinite
    xL[xL <= -1e19] = -np.inf
    xU[xU >= 1e19] = np.inf
    cL[cL <= -1e19] = -np.inf
    cU[cU >= 1e19] = np.inf
    # Initial parameters
    Delta = Delta0
    mu = mu0
    # Initial Hessian approximation
    Bk = np.eye(n)
    history = []
    # 2. Main SQP iteration
    for k in range(maxit):
        if budget_left(prob, max_grad_evals) <= 0:   # gradient-evaluation budget used up
            break
        # Current objective and gradient
        fk, gk = get_fg(prob, x)
        # Current constraints and Jacobian
        ck = vec(prob.cx(x))
        if m > 0:
            _, Ak = prob.cJx(x)  # S2MPJ cJx returns (c, J)
            if hasattr(Ak, "toarray"):
                Ak = Ak.toarray()
            Ak = np.asarray(Ak, dtype=float).reshape(m, n)
        # 3. Construct and solve IQP subproblem
        # Quadratic objective:
        # min gk.T @ p + 0.5 * p.T @ Bk @ p
        def qp_objective(p):
            return gk @ p + 0.5 * p @ Bk @ p
        def qp_gradient(p):
            return gk + Bk @ p
        # Linearized constraints:
        # cL - ck <= Ak @ p <= cU - ck
        qp_constraints = []
        if m > 0:
            linear_constraint = LinearConstraint(Ak,cL - ck,cU - ck)
            qp_constraints.append(linear_constraint)
        # Trust region and variable bounds:
        # -Delta <= p <= Delta
        # xL - x <= p <= xU - x
        pL = np.maximum(-Delta, xL - x)
        pU = np.minimum(Delta, xU - x)
        qp_bounds = Bounds(pL, pU)
        # Solve the quadratic programming problem
        qp_result = minimize(
            qp_objective,
            np.zeros(n),
            jac=qp_gradient,
            method="SLSQP",
            bounds=qp_bounds,
            constraints=qp_constraints,
            options={
                "maxiter": qp_maxit,
                "ftol": 1e-10,
                "disp": False
            }
        )
        pk = vec(qp_result.x)
        # 4. Calculate predicted constraint reduction
        initial_constraint = constraint_violation(ck, cL, cU)
        if m > 0:
            model_c = ck + Ak @ pk
        else:
            model_c = ck
        model_constraint = constraint_violation(model_c, cL, cU)
        constraint_reduction = (initial_constraint - model_constraint)
        # 5. Calculate quadratic objective change
        quadratic_change = (gk @ pk + 0.5 * pk @ Bk @ pk)
        # 6. Update penalty parameter
        if constraint_reduction > 1e-12:
            mu_required = max(0.0,quadratic_change /(0.9 * constraint_reduction))
            mu = max(mu, 1.1 * mu_required)
        # 7. Define merit function
        def merit(z):
            fz = float(np.asarray(prob.fx(z)).reshape(-1)[0])
            cz = vec(prob.cx(z))
            violation = constraint_violation(cz, cL, cU)
            return fz + mu * violation
        # 8. Actual and predicted reduction
        actual_reduction = (merit(x) - merit(x + pk))
        predicted_reduction = (-quadratic_change + mu * constraint_reduction)
        if predicted_reduction > 1e-14:
            rho = actual_reduction / predicted_reduction
        else:
            rho = -np.inf
        # 9. Accept or reject the step
        accepted = (qp_result.success and rho > eta)
        x_old = x.copy()
        g_old = gk.copy()
        if accepted:
            x = x + pk
            # Update trust-region radius
            if rho > 0.75 and np.linalg.norm(pk) > 0.8 * Delta:
                Delta = min(2.0 * Delta,Delta_max)
            # Update objective-gradient BFGS approximation
            _, g_new = get_fg(prob, x)
            s = x - x_old
            y = g_new - g_old
            Bk = bfgs_update(Bk, s, y)
        else:
            # Reject step and shrink trust region
            Delta = min(Delta,gamma * np.linalg.norm(pk))
            Delta = max(Delta, 1e-12)
        # 10. Record iteration information
        current_f = float(np.asarray(prob.fx(x)).reshape(-1)[0])  # f only; no gradient needed
        current_c = vec(prob.cx(x))
        current_violation = constraint_violation(current_c, cL, cU)
        history.append({
            "iteration": k,
            "f": current_f,
            "constraint_violation": current_violation,
            "step_norm": np.linalg.norm(pk),
            "rho": rho,
            "Delta": Delta,
            "mu": mu,
            "accepted": accepted,
            "qp_success": qp_result.success,
            "grad_evals": grad_evals(prob)         # cumulative
        })
        if verbose:
            print(
                f"Iter {k:4d} | "
                f"f = {current_f:.8e} | "
                f"||c_violation|| = {current_violation:.3e} | "
                f"||p|| = {np.linalg.norm(pk):.3e} | "
                f"rho = {rho:.3e} | "
                f"Delta = {Delta:.3e} | "
                f"Accepted = {accepted}"
            )
        # 11. Convergence check
        if (current_violation <= tol and np.linalg.norm(pk) <= tol * (1.0 + np.linalg.norm(x))):
            if verbose:
                print("Convergence achieved.")
            break
        if Delta <= 1e-12:
            if verbose:
                print("Trust-region radius became too small.")
            break
    # 12. Return results
    return {
        "x": x,
        "f": float(np.asarray(prob.fx(x)).reshape(-1)[0]),
        "constraint_violation": constraint_violation(
            vec(prob.cx(x)), cL, cU
        ),
        "iterations": len(history),
        "history": history,
        "success": (
            constraint_violation(vec(prob.cx(x)), cL, cU) <= tol
            and np.linalg.norm(pk) <= tol * (1.0 + np.linalg.norm(x))
        )
    }


if __name__ == "__main__":
    main()