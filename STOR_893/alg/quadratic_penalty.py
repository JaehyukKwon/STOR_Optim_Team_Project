

import numpy as np
import alg.trust_region as tr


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

def quadratic_penalty_method(prob, x0, epsilong, epsilonc, rho_cg, delta_hat, delta0, eta,
                             mu0=1.0, mu_ratio=10.0, maxit=25, subprob_solver='Cauchy',
                             maxinnergradevals=1000, mu_max=1e8, verbose=True):
    """Returns (x, y, outer_its, total_work)."""
    x_k, mu_k, total = x0.copy(), mu0, 0
    for its in range(maxit):
        tau_k = max(epsilong, 1.0 / mu_k)
        Q_k = Q_subproblem(prob, mu_k)
        if subprob_solver == 'Cauchy':
            x_k, _, cnt = tr.TR_Cauchy(Q_k, x_k, tau_k, delta_hat, delta0, eta, maxinnergradevals)
        else:
            x_k, _, cnt = tr.TR_CG(Q_k, x_k, tau_k, rho_cg, delta_hat, delta0, eta, maxinnergradevals)

        c = prob.cx(x_k)
        y_k = -mu_k * c
        _, gQ = Q_k.fgx(x_k)                           # = grad_x L(x_k, y_k)
        total += cnt + 1                               # +1: gradient for the outer stopping test
        ngL, nc = np.linalg.norm(gQ), np.linalg.norm(c)
        if verbose:
            print(f"Outer {its:2d}: mu={mu_k:.0e}  inner work={cnt:4d}  ||gradL||={ngL:.3e}  ||c||={nc:.3e}")
        if ngL <= epsilong and nc <= epsilonc:
            return x_k, y_k, its + 1, total
        mu_k = min(mu_k * mu_ratio, mu_max)
    return x_k, y_k, maxit, total