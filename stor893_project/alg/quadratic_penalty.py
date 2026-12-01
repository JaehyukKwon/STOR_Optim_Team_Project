import numpy as np
from alg.trust_region import TR_Cauchy, TR_CG
from alg.augmented_lagrangian import GeneralConstraints, AL_subproblem
from alg.common import budget_left, counts_snapshot


class Q_subproblem(AL_subproblem):
    """Quadratic penalty (17.1) for  c_E = 0, c_I >= 0  (bounds are rows of c_I):
        Q(x; mu) = f(x) + mu/2 ||c_E(x)||^2 + mu/2 ||min(c_I(x), 0)||^2.
    This is exactly the augmented Lagrangian with lam = 0, so the gradient and
    Hessian-vector product are inherited from AL_subproblem."""

    def __init__(self, G, mu):
        super().__init__(G, np.zeros(G.size), mu)


def quadratic_penalty_method(prob, x0, epsilong, epsilonc, rho_cg, delta_hat, delta0, eta,
                             mu0=1.0, mu_ratio=10.0, maxit=50, subprob_solver='CG',
                             maxinnergradevals=1000, mu_max=1e8, max_grad_evals=100000, store_x=False, verbose=True):
    """Framework 17.1 for  cl <= c(x) <= cu, xl <= x <= xu.

    Returns a dict with x, y (multipliers on the rows of r, see GeneralConstraints), f, success,
    status, iterations (outer), work (gradients + Hessian-vector products),
    history (one dict per outer iteration) and inner_history (one dict per TR iteration)."""
    G = GeneralConstraints(prob)
    x_k, mu_k, total = np.array(x0, dtype=float).reshape(-1, 1), mu0, 0
    history, inner_history = [], []
    status, y_k, f_k = "max_outer_iter", np.zeros(G.size), np.nan

    for its in range(maxit):
        left = budget_left(prob, max_grad_evals)
        if left <= 1:                                  # gradient-evaluation budget used up
            status = "max_grad_evals"
            break
        inner_budget = int(min(maxinnergradevals, left - 1))   # -1: outer stopping test
        tau_k = max(epsilong, 1.0 / mu_k)
        Q_k = Q_subproblem(G, mu_k)
        x_prev, inner = x_k, []
        if subprob_solver == 'Cauchy':
            x_k, _, cnt = TR_Cauchy(Q_k, x_k, tau_k, delta_hat, delta0, eta, inner_budget,
                                    log=inner, store_x=store_x)
        else:
            x_k, _, cnt = TR_CG(Q_k, x_k, tau_k, rho_cg, delta_hat, delta0, eta, inner_budget,
                                log=inner, store_x=store_x)
        for e in inner:
            e['outer'] = its
        inner_history += inner

        # multiplier estimate (17.9), with max(., 0) for inequalities: grad Q = grad_x L(x, y)
        r = G.r(x_k)
        y_k = np.where(G.ineq, np.maximum(-mu_k * r, 0.0), -mu_k * r)
        _, gQ = Q_k.fgx(x_k)
        f_k = Q_k.last_f
        total += cnt + 1                               # +1: gradient for the outer stopping test
        # optimality measures in the max norm (same as SQP / IPM); 2-norms kept for reference
        ngL = np.linalg.norm(gQ, np.inf)
        feas = G.violation(r, np.inf)                  # ||(c_E, min(c_I, 0))||_inf
        compl = np.max(np.abs(y_k * r)[G.ineq], initial=0.0)

        history.append(dict(outer=its, mu=mu_k, tau=tau_k, f=f_k,
                            gradL=ngL, feas=feas, compl=compl, kkt=max(ngL, feas, compl), viol_inf=feas,
                            gradL_2=float(np.linalg.norm(gQ)), feas_2=G.violation(r), work=total,
                            step_norm=float(np.linalg.norm(x_k - x_prev)),   # outer step ||x_k - x_{k-1}||
                            inner_its=len(inner), inner_rejected=sum(not e['accepted'] for e in inner),
                            **counts_snapshot(prob)))
        if store_x:
            history[-1]['x'] = x_k.reshape(-1).copy()
        if verbose:
            print(f"Outer {its:2d}: mu={mu_k:.0e}  inner work={cnt:4d}  ||gradL||={ngL:.3e}  "
                  f"feas={feas:.3e}  compl={compl:.3e}")

        if ngL <= epsilong and feas <= epsilonc and compl <= epsilonc:
            status = "optimal"
            break
        mu_k = min(mu_k * mu_ratio, mu_max)

    return dict(x=x_k.reshape(-1), y=y_k, f=f_k, success=status == "optimal", status=status,
                iterations=len(history), work=total, history=history, inner_history=inner_history)
