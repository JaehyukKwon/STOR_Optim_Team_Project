"""Run the constrained optimization solvers in alg/ on S2MPJ test problems.

Examples
  python run_experiments.py --methods ipm_merit,ipm_filter --sets ineq --nprobs 5
  python run_experiments.py --methods all --sets all --nprobs 10 --quiet
  python run_experiments.py --methods al --inner cauchy --sets eq --nprobs 3
  python run_experiments.py --list-jobs --sets all --nprobs 10         # show the job indices
  python run_experiments.py --sets all --nprobs 10 --index $SLURM_ARRAY_TASK_ID --quiet

Outputs (in --outdir), one set of files per (set, method, problem), so parallel jobs never collide:
  <set>_<method>_<problem>.csv                 summary row (iterations, evaluations, time, ...)
  <set>_<method>_<problem>_history.csv         one row per (outer) iteration
  <set>_<method>_<problem>_inner_history.csv   one row per inner step (qp / al / al_lbfgsb)
"""
import os
import sys
import csv
import time
import argparse
import importlib
import traceback
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from alg.common import CountingProblem, violation, kkt_check, environment
from alg.quadratic_penalty import quadratic_penalty_method
from alg.augmented_lagrangian import augmented_lagrangian_method, augmented_lagrangian_bound_method
from alg.sqp import byrdomojokun_sqp, IQP_SQP
from alg.interior_point import interior_point_merit, interior_point_filter
from alg.toy_problems import is_toy, make_toy

PROB_FILES = {"eq": "equalityprobs.txt",           # equality constraints only
              "eqbound": "equalityboundsprobs.txt", # equalities + bounds
              "ineq": "inequalityprobs.txt",        # general inequalities (+ maybe equalities/bounds)
              "toy": "toyprobs.txt"}                # generated problems (alg/toy_problems.py), not in 'all'
CUTEST_SETS = ["eq", "eqbound", "ineq"]

METHODS = {   # name -> description (the solver call itself is in run_method)
    "qp":         "quadratic penalty, TR inner solver (--inner)",
    "al":         "augmented Lagrangian (17.65), TR inner solver (--inner)",
    "al_lbfgsb":  "bound-constrained augmented Lagrangian (Alg. 17.4 with slacks), L-BFGS-B inner solver",
    "sqp_bo":     "Byrd-Omojokun trust-region SQP (equality constraints only)",
    "sqp_iqp":    "trust-region IQP SQP with damped BFGS",
    "ipm_merit":  "primal-dual interior point, merit function line search",
    "ipm_filter": "primal-dual interior point, filter line search",
}
ALIASES = {"all": list(METHODS),
           "sqp": ["sqp"],                          # resolved per problem set in run_method
           "ipm": ["ipm_merit", "ipm_filter"]}


def equality_only(which, name):
    """Problems with only equality constraints and no bounds (where sqp_bo applies)."""
    return which == "eq" or name.startswith("TOY_eq_")


def read_problem_list(path, nprobs):
    """First nprobs distinct, non-empty problem names in a text file."""
    with open(path) as fh:
        names = list(dict.fromkeys(line.strip() for line in fh if line.strip()))   # drop duplicates
    return names[:nprobs]


def run_method(method, prob, which, args):
    """Call one solver; every solver returns a dict with x, f, success, status, iterations, history."""
    x0, tol, verbose = prob.x0, args.tol, not args.quiet
    budget = args.max_grad_evals
    inner = "Cauchy" if args.inner == "cauchy" else "CG"
    tr = dict(rho_cg=args.rho_cg, delta_hat=args.delta_hat, delta0=args.delta0, eta=args.eta_tr)
    if method == "sqp":                                # pick the SQP variant from the problem set
        method = "sqp_bo" if equality_only(which, prob.name if hasattr(prob, "name") else "") else "sqp_iqp"

    if method == "qp":
        return quadratic_penalty_method(prob, x0, tol, tol, **tr, maxit=args.maxit_outer,
                                        subprob_solver=inner, maxinnergradevals=args.inner_maxevals,
                                        max_grad_evals=budget, store_x=args.store_x, verbose=verbose)
    if method == "al":
        return augmented_lagrangian_method(prob, x0, tol, tol, **tr, maxit=args.maxit_outer,
                                           subprob_solver=inner, maxinnergradevals=args.inner_maxevals,
                                           max_grad_evals=budget, store_x=args.store_x, verbose=verbose)
    if method == "al_lbfgsb":
        return augmented_lagrangian_bound_method(prob, x0, tol, tol, maxit=args.maxit_outer,
                                                 maxinnergradevals=args.inner_maxevals,
                                                 max_grad_evals=budget, store_x=args.store_x, verbose=verbose)
    if method == "sqp_bo":
        return byrdomojokun_sqp(prob, epsilon=tol, max_iter=args.maxit, verbose=verbose,
                                max_grad_evals=budget, store_x=args.store_x)
    if method == "sqp_iqp":
        return IQP_SQP(prob, tol=tol, maxit=args.maxit, verbose=verbose, max_grad_evals=budget,
                       store_x=args.store_x)
    if method == "ipm_merit":
        return interior_point_merit(prob, x0, eps_tol=tol, maxit=args.maxit,
                                    max_grad_evals=budget, store_x=args.store_x, verbose=verbose)
    if method == "ipm_filter":
        return interior_point_filter(prob, x0, eps_tol=tol, maxit=args.maxit,
                                     max_grad_evals=budget, store_x=args.store_x, verbose=verbose)
    raise ValueError(f"unknown method {method}")


def solve_one(problem_name, which, method, args):
    """Load one S2MPJ problem, solve it, and return (summary row, history, inner history)."""
    if is_toy(problem_name):
        prob = CountingProblem(make_toy(problem_name))
    else:
        module = importlib.import_module(problem_name)
        prob = CountingProblem(getattr(module, problem_name)())
    if args.x0:                                        # custom starting point (all solvers read prob.x0)
        x0 = np.array([float(v) for v in args.x0.split(",")]).reshape(-1, 1)
        if x0.size != prob.n:
            raise ValueError(f"--x0 has {x0.size} entries but {problem_name} has n = {prob.n}")
        prob.x0 = x0
    if not args.quiet:
        print(f"\n=== [{which}/{method}] {problem_name}: n={prob.n}, m={prob.m} ===", flush=True)

    t0 = time.process_time()
    res = run_method(method, prob, which, args)
    cpu = time.process_time() - t0
    counts = dict(prob.counts)                         # before the extra evaluations below
    try:                                               # same first-order check for every method
        check = kkt_check(prob, res["x"])
    except Exception as e:
        check = dict(kkt_stat=np.nan, kkt_feas=np.nan, kkt_comp=np.nan, kkt=np.nan)
    row = {"problem": problem_name, "set": which, "method": method, "n": prob.n, "m": prob.m,
           "f": res["f"], "constraint_violation": violation(prob, res["x"]),
           "kkt_error": res.get("E", ""), "iterations": res["iterations"],
           "success": bool(res["success"]), "status": res["status"],
           **check, "verified": bool(check["kkt"] <= args.verify_factor * args.tol),
           **{f"{k}_evals": v for k, v in counts.items()}, "cpu_sec": cpu,
           "host": environment()["host"], "error": ""}
    row["x0_dist"] = float(np.linalg.norm(np.asarray(res["x"], dtype=float).reshape(-1)
                                          - np.asarray(prob.x0, dtype=float).reshape(-1)))
    iterates = {"x0": np.asarray(prob.x0, dtype=float).reshape(-1), "x_final": np.asarray(res["x"], dtype=float).reshape(-1)}
    return row, res.get("history", []), res.get("inner_history", []), iterates


def save_iterates(path, hist, inner, iterates):
    """Iterates for distance-to-solution plots: X[k] is the iterate after history row k,
    X_inner[j] the iterate at inner step j (qp/al), plus x0 and x_final."""
    out = dict(iterates)
    X = [h["x"] for h in hist if "x" in h]
    if X:
        out["X"] = np.vstack(X)
    Xi = [h["x"] for h in inner if "x" in h]
    if Xi:
        out["X_inner"] = np.vstack(Xi)
    np.savez_compressed(path, **out)


def save_config(args, path, extra=None):
    """Record every option of a run (for the default-options table and reproducibility)."""
    cfg = {k: v for k, v in vars(args).items()}
    cfg["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    cfg.update(environment())
    cfg["python"] = sys.version.split()[0]
    cfg["numpy"] = np.__version__
    try:
        import scipy
        cfg["scipy"] = scipy.__version__
    except ImportError:
        pass
    cfg.update(extra or {})
    with open(path, "w") as fh:
        json.dump(cfg, fh, indent=2, default=str)


def write_csv(rows, path):
    """Write a list of dicts; list/array values (e.g. IPM rejections) are stored as strings."""
    if not rows:
        return
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields and k != "x"]   # iterates are not written
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (str(v) if isinstance(v, (list, tuple, np.ndarray)) else v) for k, v in r.items()})


def build_parser():
    p = argparse.ArgumentParser(description="Run constrained optimization solvers on S2MPJ problems.",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="methods:\n" + "\n".join(f"  {k:11s} {v}" for k, v in METHODS.items())
                                       + "\n  sqp         sqp_bo on 'eq', sqp_iqp otherwise"
                                       + "\n  ipm         ipm_merit,ipm_filter\n  all         every method above")
    p.add_argument("--methods", default="all", help="comma-separated methods (see list below)")
    p.add_argument("--sets", default="all",
                   help="comma-separated subset of eq,eqbound,ineq,toy; 'all' = eq,eqbound,ineq")
    p.add_argument("--nprobs", type=int, default=10, help="first N problems of each list")
    p.add_argument("--problems", default=None,
                   help="comma-separated problem names (overrides the lists; use with a single --sets), or "
                        "@FILE with one name per line; {set} in FILE is replaced by each set name, e.g. "
                        "@problem_lists/selected_{set}.txt (see tools/select_problems.py)")
    p.add_argument("--index", type=int, default=None,
                   help="run only job #INDEX (0-based) of the (set, problem, method) job list, for SLURM arrays")
    p.add_argument("--list-jobs", action="store_true", help="print the job list and exit")
    # limits and tolerances
    p.add_argument("--tol", type=float, default=1e-6, help="optimality tolerance")
    p.add_argument("--maxit", type=int, default=10000, help="iteration limit for SQP and IPM")
    p.add_argument("--maxit_outer", type=int, default=50, help="outer iteration limit for qp/al")
    p.add_argument("--max_grad_evals", type=int, default=100000, help="gradient-evaluation limit per run")
    # trust-region inner solver (qp/al)
    p.add_argument("--inner", choices=["cauchy", "cg"], default="cg", help="TR inner solver for qp/al")
    p.add_argument("--inner_maxevals", type=int, default=1000, help="inner work budget per qp/al subproblem")
    p.add_argument("--rho_cg", type=float, default=0.1)
    p.add_argument("--delta_hat", type=float, default=1000.0)
    p.add_argument("--delta0", type=float, default=1.0)
    p.add_argument("--eta_tr", type=float, default=0.1)
    # paths and output
    p.add_argument("--s2mpj", default=os.path.join(HERE, "S2MPJ"), help="S2MPJ folder")
    p.add_argument("--listdir", default=os.path.join(HERE, "problem_lists"), help="folder with the *probs.txt files")
    p.add_argument("--outdir", default=os.path.join(HERE, "results"))
    p.add_argument("--quiet", action="store_true", help="suppress per-iteration output")
    p.add_argument("--verify_factor", type=float, default=10.0,
                   help="'verified' = independent KKT check <= verify_factor * tol at the final point "
                        "(the check estimates its own multipliers, so it is slightly looser than each solver's test)")
    p.add_argument("--x0", default=None,
                   help="custom starting point, comma-separated (use with a single problem), e.g. "
                        "--problems MARATOS --x0 0.9553,0.2955 (a point on the constraint circle)")
    p.add_argument("--store_x", action="store_true",
                   help="also save the iterates (<set>_<method>_<problem>_iterates.npz) for distance-to-solution plots")
    return p


def build_jobs(args, p):
    """The ordered (set, problem, method) job list; --index refers to positions in this list.
    Jobs are ordered set -> problem -> method, so all methods of one problem are adjacent."""
    # methods
    methods = []
    for m in [m.strip() for m in args.methods.split(",") if m.strip()]:
        if m not in METHODS and m not in ALIASES:
            p.error(f"unknown method '{m}' (choose from {', '.join(list(METHODS) + list(ALIASES))})")
        methods += [x for x in ALIASES.get(m, [m]) if x not in methods]

    # problem sets
    sets = CUTEST_SETS if args.sets == "all" else [s.strip() for s in args.sets.split(",")]
    for s in sets:
        if s not in PROB_FILES:
            p.error(f"unknown set '{s}' (choose from {', '.join(PROB_FILES)}, all)")

    # job list: (set, problem, method)
    jobs = []
    for which in sets:
        if args.problems and args.problems.startswith("@"):     # names from a file; {set} -> the set name
            names = read_problem_list(args.problems[1:].format(set=which), 10**9)
        elif args.problems:
            names = [n.strip() for n in args.problems.split(",") if n.strip()]
        else:
            names = read_problem_list(os.path.join(args.listdir, PROB_FILES[which]), args.nprobs)
        for name in names:
            for method in methods:
                if method == "sqp_bo" and not equality_only(which, name):
                    continue                           # Byrd-Omojokun cannot handle bounds/inequalities
                jobs.append((which, name, method))
    return jobs


def run_job(which, name, method, args):
    """Run one job and write its summary / history CSV files."""
    try:
        row, hist, inner, iterates = solve_one(name, which, method, args)
    except Exception as e:
        traceback.print_exc()
        row = {"problem": name, "set": which, "method": method, "success": False,
               "status": "error", "error": f"{type(e).__name__}: {e}"}
        hist, inner, iterates = [], [], None
    print(f"[{which}/{method}] {name}: {row['status']}  f={row.get('f', '')}  "
          f"viol={row.get('constraint_violation', '')}  its={row.get('iterations', '')}  "
          f"grads={row.get('grad_evals', '')}  cpu={row.get('cpu_sec', 0):.1f}s", flush=True)
    base = os.path.join(args.outdir, f"{which}_{method}_{name}")
    write_csv([row], base + ".csv")
    write_csv(hist, base + "_history.csv")
    write_csv(inner, base + "_inner_history.csv")
    if args.store_x and iterates is not None:
        save_iterates(base + "_iterates.npz", hist, inner, iterates)
    return row


def main():
    p = build_parser()
    args = p.parse_args()
    sys.path.append(args.s2mpj)
    sys.path.append(os.path.join(args.s2mpj, "python_problems"))
    jobs = build_jobs(args, p)

    if args.list_jobs:
        for i, job in enumerate(jobs):
            print(i, *job)
        print(f"{len(jobs)} jobs  (SLURM: --array=0-{len(jobs) - 1})")
        return
    if args.index is not None:
        if not 0 <= args.index < len(jobs):
            print(f"--index {args.index} out of range (0..{len(jobs) - 1}); nothing to do.")
            return
        jobs = [jobs[args.index]]

    os.makedirs(args.outdir, exist_ok=True)
    if args.index is None:                             # parallel_run.py writes its own config
        save_config(args, os.path.join(args.outdir, "run_config.json"), {"n_jobs": len(jobs)})
    np.set_printoptions(precision=8, linewidth=200)
    for which, name, method in jobs:
        run_job(which, name, method, args)


if __name__ == "__main__":
    main()
