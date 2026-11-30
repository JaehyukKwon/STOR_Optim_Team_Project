"""Sanity check without S2MPJ: run every solver on five small Hock-Schittkowski problems
(tests/mockprobs.py, S2MPJ-style interface) and compare with the known optimal values.

    python tests/test_solvers.py            # all solvers
    python tests/test_solvers.py ipm_merit  # one solver
"""
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from mockprobs import ALL
from alg.common import CountingProblem, violation
from alg.quadratic_penalty import quadratic_penalty_method
from alg.augmented_lagrangian import augmented_lagrangian_method, augmented_lagrangian_bound_method
from alg.sqp import byrdomojokun_sqp, IQP_SQP
from alg.interior_point import interior_point_merit, interior_point_filter

TR = dict(rho_cg=0.1, delta_hat=1000.0, delta0=1.0, eta=0.1)
SOLVERS = {
    "qp":         lambda P: quadratic_penalty_method(P, P.x0, 1e-6, 1e-6, **TR, maxit=50, subprob_solver="CG", verbose=False),
    "al":         lambda P: augmented_lagrangian_method(P, P.x0, 1e-6, 1e-6, **TR, maxit=50, subprob_solver="CG", verbose=False),
    "al_lbfgsb":  lambda P: augmented_lagrangian_bound_method(P, P.x0, 1e-6, 1e-6, maxit=50, verbose=False),
    "sqp_bo":     lambda P: byrdomojokun_sqp(P, epsilon=1e-6, max_iter=1000, verbose=False),
    "sqp_iqp":    lambda P: IQP_SQP(P, tol=1e-6, maxit=1000, verbose=False),
    "ipm_merit":  lambda P: interior_point_merit(P, P.x0, verbose=False),
    "ipm_filter": lambda P: interior_point_filter(P, P.x0, verbose=False),
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(SOLVERS)
    print(f"{'solver':11s} {'problem':6s} {'status':16s} {'its':>5s} {'grads':>6s} {'f':>14s} {'f*':>14s} {'viol':>8s}  ok")
    n_ok = n_run = 0
    for name in names:
        for cls in ALL:
            P = CountingProblem(cls())
            if name == "sqp_bo" and cls.name not in ("HS6", "HS7"):
                continue                                   # equality-only method
            t = time.process_time()
            r = SOLVERS[name](P)
            ok = r["success"] and abs(r["f"] - cls.fstar) <= 1e-4 * max(1.0, abs(cls.fstar))
            n_ok += ok; n_run += 1
            print(f"{name:11s} {cls.name:6s} {r['status']:16s} {r['iterations']:5d} {P.counts['grad']:6d} "
                  f"{r['f']:14.8f} {cls.fstar:14.8f} {violation(P, r['x']):8.1e}  {'yes' if ok else 'NO'}"
                  f"  ({time.process_time() - t:.1f}s)")
    print(f"\n{n_ok}/{n_run} runs reached the known optimum")
