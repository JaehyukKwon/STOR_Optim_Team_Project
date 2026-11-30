
import numpy as np
import alg.trust_region as tr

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


def augmented_lagrangian_method(prob, x0, epsilong, epsilonc, rho_cg, delta_hat, delta0, eta,
                                lambda0=None, mu0=10.0, maxit=25, subprob_solver='Cauchy',
                                maxinnergradevals=1000, mu_factor=10.0, mu_max=1e4, verbose=True):
    """Returns (x, y, outer_its, total_work)."""
    x_k = x0.copy()
    lambda_k = np.zeros((prob.m, 1)) if lambda0 is None else lambda0.reshape(-1, 1).copy()
    mu_k = mu0
    omega_k = 1.0 / mu_k
    eta_k = mu_k ** (-.1)
    total = 0

    for its in range(maxit):
        L_k = AL_subproblem(prob, lambda_k, mu_k)
        tol = max(omega_k, epsilong)                   # no point solving tighter than omega_*
        if subprob_solver == 'Cauchy':
            x_k, _, cnt = tr.TR_Cauchy(L_k, x_k, tol, delta_hat, delta0, eta, maxinnergradevals)
        else:
            x_k, _, cnt = tr.TR_CG(L_k, x_k, tol, rho_cg, delta_hat, delta0, eta, maxinnergradevals)

        c = prob.cx(x_k)
        y_k = lambda_k - mu_k * c
        _, gL = L_k.fgx(x_k)                           # = grad_x L(x_k, y_k)
        total += cnt + 1                               # +1: gradient for the outer stopping test
        ngL, nc = np.linalg.norm(gL), np.linalg.norm(c)
        if verbose:
            print(f"Outer {its:2d}: mu={mu_k:.0e}  omega={omega_k:.1e}  eta={eta_k:.1e}  "
                  f"inner work={cnt:4d}  ||gradL||={ngL:.3e}  ||c||={nc:.3e}")

        if ngL <= epsilong and nc <= epsilonc:          # final convergence test
            return x_k, y_k, its + 1, total

        if nc <= eta_k or mu_k >= mu_max:
            lambda_k = y_k                              # lam_{k+1} = lam_k - mu_k c(x_k)
            eta_k = eta_k / mu_k**0.9
            omega_k = omega_k / mu_k
        else:
            mu_k = min(mu_factor * mu_k, mu_max)
            eta_k = 1.0 / mu_k**0.1
            omega_k = 1.0 / mu_k

    return x_k, y_k, maxit, total