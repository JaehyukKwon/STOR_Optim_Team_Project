import numpy as np
from scipy.sparse import issparse
from scipy.optimize import minimize, Bounds
from alg.trust_region import TR_Cauchy, TR_CG
from alg.common import budget_left, counts_snapshot, read_bounds


class GeneralConstraints:
    """Writes the S2MPJ constraints   cl <= c(x) <= cu,   xl <= x <= xu   as one vector
           r(x) = [ c_E(x) ; c_I(x) ]   with   c_E(x) = 0,   c_I(x) >= 0,
    where c_E = c - cl on rows with cl = cu, and c_I stacks  c - cl,  cu - c,  x - xl,  xu - x
    for every finite bound. `ineq[i]` is True if row i of r is an inequality."""

    def __init__(self, prob):
        self.prob = prob
        n, m = prob.n, prob.m
        self.n, self.m = n, m
        xl = np.array(prob.xlower, dtype=float).reshape(-1); xl[xl <= -1e19] = -np.inf
        xu = np.array(prob.xupper, dtype=float).reshape(-1); xu[xu >= 1e19] = np.inf
        cl = np.array(prob.clower, dtype=float).reshape(-1) if m > 0 else np.zeros(0); cl[cl <= -1e19] = -np.inf
        cu = np.array(prob.cupper, dtype=float).reshape(-1) if m > 0 else np.zeros(0); cu[cu >= 1e19] = np.inf

        eq = np.abs(cu - cl) <= 1e-10
        iE = np.where(eq)[0]                          # c_i - cl_i = 0
        iL = np.where(~eq & (cl > -np.inf))[0]        # c_i - cl_i >= 0
        iU = np.where(~eq & (cu < np.inf))[0]         # cu_i - c_i >= 0
        jL = np.where(xl > -np.inf)[0]                # x_j - xl_j >= 0
        jU = np.where(xu < np.inf)[0]                 # xu_j - x_j >= 0

        # rows of r coming from c(x):  sign * c[idx] + shift
        self.c_idx = np.concatenate([iE, iL, iU]).astype(int)
        self.c_sign = np.concatenate([np.ones(len(iE) + len(iL)), -np.ones(len(iU))])
        self.c_shift = np.concatenate([-cl[iE], -cl[iL], cu[iU]])
        # rows of r coming from the bounds:  sign * x[idx] + shift   (linear, constant Jacobian)
        self.x_idx = np.concatenate([jL, jU]).astype(int)
        self.x_sign = np.concatenate([np.ones(len(jL)), -np.ones(len(jU))])
        self.x_shift = np.concatenate([-xl[jL], xu[jU]])
        self.A_bounds = self.x_sign[:, None] * np.eye(n)[self.x_idx]

        self.ineq = np.concatenate([np.zeros(len(iE), bool), np.ones(len(iL) + len(iU) + len(jL) + len(jU), bool)])
        self.size = len(self.ineq)

    def _rows(self, x, c):
        x = np.asarray(x, dtype=float).reshape(-1)
        c = np.asarray(c, dtype=float).reshape(-1)
        return np.concatenate([self.c_sign * c[self.c_idx] + self.c_shift,
                               self.x_sign * x[self.x_idx] + self.x_shift])

    def r(self, x):
        c = self.prob.cx(np.reshape(x, (-1, 1))) if self.m > 0 else np.zeros(0)
        return self._rows(x, c)

    def rJ(self, x):
        if self.m > 0:
            c, J = self.prob.cJx(np.reshape(x, (-1, 1)))
            J = J.toarray() if issparse(J) else np.asarray(J, dtype=float).reshape(self.m, self.n)
        else:
            c, J = np.zeros(0), np.zeros((0, self.n))
        return self._rows(x, c), np.vstack([self.c_sign[:, None] * J[self.c_idx], self.A_bounds])

    def rJH(self, x):
        """r, its Jacobian, and the list of Hessians of the ORIGINAL constraints c_i."""
        if self.m == 0:
            r, Jr = self.rJ(x)
            return r, Jr, []
        c, J, cH = self.prob.cJHx(np.reshape(x, (-1, 1)))
        J = J.toarray() if issparse(J) else np.asarray(J, dtype=float).reshape(self.m, self.n)
        return self._rows(x, c), np.vstack([self.c_sign[:, None] * J[self.c_idx], self.A_bounds]), cH

    def c_weights(self, w):
        """Turn weights on the rows of r into weights on the original c_i
        (sum_rows w_row * Hess r_row = sum_i wc_i * Hess c_i; bound rows are linear)."""
        wc = np.zeros(self.m)
        np.add.at(wc, self.c_idx, self.c_sign * w[:len(self.c_idx)])
        return wc

    def violation(self, r, ord=2):
        """||(c_E, min(c_I, 0))||  -- infeasibility of the original problem (ord=np.inf for the max norm)."""
        return np.linalg.norm(np.where(self.ineq, np.minimum(r, 0.0), r), ord)


class AL_subproblem:
    """Augmented Lagrangian for  c_E = 0, c_I >= 0  (N&W (17.36) and (17.65)):
        L_A(x) = f(x) + sum_{i in E} ( -lam_i r_i + mu/2 r_i^2 ) + sum_{i in I} psi(r_i, lam_i, mu),
        psi(t, lam, mu) = -lam t + mu/2 t^2   if  t - lam/mu <= 0   ('active'),
                          -lam^2 / (2 mu)     otherwise.
    With weights w_i = mu r_i - lam_i on active rows (all equalities are active) and 0 otherwise:
        grad L_A = grad f + J_r^T w,
        Hess L_A = Hess f + sum_i w_i Hess r_i + mu J_act^T J_act."""

    def __init__(self, G, lamb, mu):
        self.G = G
        self.prob = G.prob
        self.lamb = np.asarray(lamb, dtype=float).reshape(-1)
        self.mu = mu
        self._xH = None
        self.last_f = None                               # f(x) at the last fgx call (for logging)

    def _weights(self, r):
        active = ~self.G.ineq | (self.mu * r - self.lamb <= 0)
        return active, np.where(active, self.mu * r - self.lamb, 0.0)

    def _value(self, f, r, active):
        lam, mu = self.lamb, self.mu
        return f + np.sum(np.where(active, -lam * r + .5 * mu * r**2, -lam**2 / (2 * mu)))

    def fx(self, x):
        r = self.G.r(x)
        active, _ = self._weights(r)
        return self._value(float(np.squeeze(self.prob.fx(x))), r, active)

    def fgx(self, x):
        f, g = self.prob.fgx(x)
        f = float(np.squeeze(f))
        r, Jr = self.G.rJ(x)
        active, w = self._weights(r)
        self.last_f = f
        gL = np.asarray(g, dtype=float).reshape(-1) + Jr.T @ w
        return self._value(f, r, active), gL.reshape(np.shape(x))

    def fHxv(self, x, v):
        if self._xH is None or not np.array_equal(self._xH, x):
            self._xH = np.array(x, copy=True)
            self._r, self._Jr, self._cH = self.G.rJH(x)
            active, w = self._weights(self._r)
            self._Jact = self._Jr[active]
            self._wc = self.G.c_weights(w)
        v1 = np.asarray(v, dtype=float).reshape(-1)
        Hv = np.asarray(self.prob.fHxv(x, np.reshape(v, (-1, 1))), dtype=float).reshape(-1)
        Hv = Hv + self.mu * (self._Jact.T @ (self._Jact @ v1))
        for i, wi in enumerate(self._wc):
            if wi != 0.0:
                Hv = Hv + wi * np.asarray(self._cH[i] @ v1).reshape(-1)
        return Hv.reshape(np.shape(v))


def augmented_lagrangian_method(prob, x0, epsilong, epsilonc, rho_cg, delta_hat, delta0, eta,
                                lambda0=None, mu0=10.0, maxit=50, subprob_solver='CG',
                                maxinnergradevals=1000, mu_factor=10.0, mu_max=1e4,
                                max_grad_evals=100000, store_x=False, verbose=True):
    """Algorithm 17.4 (unconstrained subproblems via (17.65)) for  cl <= c(x) <= cu, xl <= x <= xu.

    Returns a dict with x, y (multipliers on the rows of r, see GeneralConstraints), f, success,
    status, iterations (outer), work (gradients + Hessian-vector products),
    history (one dict per outer iteration) and inner_history (one dict per TR iteration,
    tagged with its outer iteration)."""
    G = GeneralConstraints(prob)
    x_k = np.array(x0, dtype=float).reshape(-1, 1)
    lambda_k = np.zeros(G.size) if lambda0 is None else np.asarray(lambda0, dtype=float).reshape(-1).copy()
    mu_k = mu0
    omega_k = 1.0 / mu_k
    eta_k = mu_k ** (-.1)
    total = 0
    history, inner_history = [], []
    status, y_k, f_k = "max_outer_iter", lambda_k, np.nan

    for its in range(maxit):
        left = budget_left(prob, max_grad_evals)
        if left <= 1:                                  # gradient-evaluation budget used up
            status = "max_grad_evals"
            break
        inner_budget = int(min(maxinnergradevals, left - 1))   # -1: outer stopping test
        L_k = AL_subproblem(G, lambda_k, mu_k)
        tol = max(omega_k, epsilong)                   # no point solving tighter than omega_*
        x_prev, inner = x_k, []
        if subprob_solver == 'Cauchy':
            x_k, _, cnt = TR_Cauchy(L_k, x_k, tol, delta_hat, delta0, eta, inner_budget,
                                    log=inner, store_x=store_x)
        else:
            x_k, _, cnt = TR_CG(L_k, x_k, tol, rho_cg, delta_hat, delta0, eta, inner_budget,
                                log=inner, store_x=store_x)
        for e in inner:
            e['outer'] = its
        inner_history += inner

        # multiplier estimate (17.39), with max(., 0) for inequalities: grad L_A = grad_x L(x, y)
        r = G.r(x_k)
        y_k = np.where(G.ineq, np.maximum(lambda_k - mu_k * r, 0.0), lambda_k - mu_k * r)
        _, gL = L_k.fgx(x_k)
        f_k = L_k.last_f
        total += cnt + 1                               # +1: gradient for the outer stopping test
        # optimality measures in the max norm (same as SQP / IPM); 2-norms kept for reference
        ngL = np.linalg.norm(gL, np.inf)
        feas = G.violation(r, np.inf)                  # ||(c_E, min(c_I, 0))||_inf
        compl = np.max(np.abs(y_k * r)[G.ineq], initial=0.0)  # max_i |y_i c_i| over inequalities

        history.append(dict(outer=its, mu=mu_k, omega=omega_k, eta=eta_k, f=f_k,
                            gradL=ngL, feas=feas, compl=compl, kkt=max(ngL, feas, compl), viol_inf=feas,
                            gradL_2=float(np.linalg.norm(gL)), feas_2=G.violation(r), work=total,
                            step_norm=float(np.linalg.norm(x_k - x_prev)),   # outer step ||x_k - x_{k-1}||
                            inner_its=len(inner), inner_rejected=sum(not e['accepted'] for e in inner),
                            **counts_snapshot(prob)))
        if store_x:
            history[-1]['x'] = x_k.reshape(-1).copy()
        if verbose:
            print(f"Outer {its:2d}: mu={mu_k:.0e}  omega={omega_k:.1e}  eta={eta_k:.1e}  "
                  f"inner work={cnt:4d}  ||gradL||={ngL:.3e}  feas={feas:.3e}  compl={compl:.3e}")

        if ngL <= epsilong and feas <= epsilonc and compl <= epsilonc:   # final convergence test
            status = "optimal"
            break

        # constraint measure for the eta-test: (c_E, min(c_I, lam_I/mu))
        nc = np.linalg.norm(np.where(G.ineq, np.minimum(r, lambda_k / mu_k), r))   # 2-norm, as in Alg. 17.4
        if nc <= eta_k or mu_k >= mu_max:
            lambda_k = y_k                              # lam_{k+1} = lam_k - mu_k c(x_k)   (max(.,0) for c_I)
            eta_k = eta_k / mu_k**0.9
            omega_k = omega_k / mu_k
        else:
            mu_k = min(mu_factor * mu_k, mu_max)
            eta_k = 1.0 / mu_k**0.1
            omega_k = 1.0 / mu_k

    return dict(x=x_k.reshape(-1), y=y_k, f=f_k, success=status == "optimal", status=status,
                iterations=len(history), work=total, history=history, inner_history=inner_history)


# ============================================================================================
# Bound-constrained variant (N&W Alg. 17.4 with slacks, (17.50)), subproblems solved by L-BFGS-B.
# Variables z = [x; s]:   min f(x)  s.t.  h(z) = c(x) - d(s) = 0,   lz <= z <= uz,
# where d_i = cl_i on equality rows and d_i = s_i (with cl_i <= s_i <= cu_i) on inequality rows,
# and lz, uz hold the variable bounds xl, xu.  Bounds are kept exactly by projection.
# ============================================================================================
class AL_bound_subproblem:
    def __init__(self, prob, lamb, mu):
        self.prob = prob
        self.lamb = np.asarray(lamb, dtype=float).reshape(-1, 1)   # one multiplier per c_i
        self.mu = mu
        self.n = prob.n
        xl, xu, cl, cu = read_bounds(prob)
        eq = np.abs(cu - cl) <= 1e-10
        self.cl = cl.reshape(-1, 1)
        self.ineq_idx = np.where(~eq)[0]                  # rows that get a slack
        self.lz = np.concatenate([xl, cl[self.ineq_idx]]).reshape(-1, 1)
        self.uz = np.concatenate([xu, cu[self.ineq_idx]]).reshape(-1, 1)
        self.last_f = None

    def P(self, z):
        """Projection onto the box lz <= z <= uz."""
        return np.minimum(np.maximum(z, self.lz), self.uz)

    def initial_z(self, x0):
        """z0 = [P(x0); P(c_I(x0))]: start feasible w.r.t. the bounds."""
        x = np.minimum(np.maximum(np.asarray(x0, dtype=float).reshape(-1, 1),
                                  self.lz[:self.n]), self.uz[:self.n])
        c = np.asarray(self.prob.cx(x), dtype=float).reshape(-1, 1) if self.prob.m > 0 else np.zeros((0, 1))
        return self.P(np.vstack([x, c[self.ineq_idx]]))

    def h(self, z, c=None):
        x, s = z[:self.n], z[self.n:]
        if c is None:
            c = self.prob.cx(x) if self.prob.m > 0 else np.zeros((0, 1))
        d = self.cl.copy()
        d[self.ineq_idx] = s                              # subtract the slack on inequality rows
        return np.asarray(c, dtype=float).reshape(-1, 1) - d

    def fx(self, z):
        h = self.h(z)
        f = float(np.squeeze(self.prob.fx(z[:self.n])))
        return f - (self.lamb.T @ h).item() + .5 * self.mu * np.linalg.norm(h)**2

    def fgx(self, z):
        x = z[:self.n]
        f, g = self.prob.fgx(x)
        f = float(np.squeeze(f))
        if self.prob.m > 0:
            c, J = self.prob.cJx(x)
            J = J.toarray() if issparse(J) else np.asarray(J, dtype=float)
        else:
            c, J = np.zeros((0, 1)), np.zeros((0, self.n))
        h = self.h(z, c)
        w = self.lamb - self.mu * h
        self.last_f = f
        L = f - (self.lamb.T @ h).item() + .5 * self.mu * np.linalg.norm(h)**2
        gx = np.asarray(g, dtype=float).reshape(-1, 1) - J.T @ w   # grad f - J^T (lam - mu h)
        gs = w[self.ineq_idx]                                       # dh_I/ds = -I
        return L, np.vstack([gx, gs.reshape(-1, 1)])


def lbfgsb_bound(sub, z0, epsilon, maxfun=1000, log=None, store_x=False):
    """Solve the bound-constrained subproblem with scipy's L-BFGS-B.
    Logs one entry per L-BFGS-B iteration: step_norm = ||x_{j+1} - x_j|| (x part of z), step_norm_z
    = ||z_{j+1} - z_j||. L-BFGS-B's own line search is internal, so no rejected trials are visible."""
    shape = z0.shape
    prev = [z0.ravel().copy()]

    def callback(zk):
        if log is not None:
            # step in x only (z = [x; s] also holds the slacks), so it compares with the other methods
            entry = dict(iter=len(log), step_norm=float(np.linalg.norm(zk[:sub.n] - prev[0][:sub.n])),
                         step_norm_z=float(np.linalg.norm(zk - prev[0])), accepted=True)
            if store_x:
                entry['x'] = zk[:sub.n].copy()
            log.append(entry)
        prev[0] = zk.copy()

    def fun(v):
        F, G = sub.fgx(v.reshape(shape))
        return float(np.asarray(F).item()), np.asarray(G, dtype=float).ravel()

    res = minimize(fun, z0.ravel(), jac=True, method="L-BFGS-B",
                   bounds=Bounds(sub.lz.ravel(), sub.uz.ravel()), callback=callback,
                   options={"gtol": epsilon, "maxfun": maxfun, "maxcor": 10, "ftol": 1e-15})
    return res.x.reshape(shape), res.nit, res.nfev


def augmented_lagrangian_bound_method(prob, x0, epsilong, epsilonc, lambda0=None, mu0=10.0, maxit=50,
                                      maxinnergradevals=1000, mu_factor=10.0, mu_max=1e4,
                                      max_grad_evals=100000, store_x=False, verbose=True):
    """N&W Algorithm 17.4: bound-constrained AL with slacks, subproblems by L-BFGS-B.
    Stops when ||z - P(z - grad L_A)||_inf <= epsilong (projected gradient, (17.51)) and ||h||_inf <= epsilonc.
    Same return dict as augmented_lagrangian_method; work = L-BFGS-B function/gradient evaluations."""
    sub0 = AL_bound_subproblem(prob, np.zeros(prob.m), mu0)
    z_k = sub0.initial_z(x0)
    lambda_k = np.zeros((prob.m, 1)) if lambda0 is None else np.asarray(lambda0, dtype=float).reshape(-1, 1).copy()
    mu_k, omega_k, eta_k = mu0, 1.0 / mu0, mu0 ** (-.1)
    total = 0
    history, inner_history = [], []
    status, y_k, f_k = "max_outer_iter", lambda_k, np.nan

    for its in range(maxit):
        left = budget_left(prob, max_grad_evals)
        if left <= 1:
            status = "max_grad_evals"
            break
        inner_budget = int(min(maxinnergradevals, left - 1))
        L_k = AL_bound_subproblem(prob, lambda_k, mu_k)
        tol = max(omega_k, epsilong)
        z_prev, inner = z_k, []
        z_k, _, cnt = lbfgsb_bound(L_k, z_k, tol, inner_budget, log=inner, store_x=store_x)
        for e in inner:
            e['outer'] = its
        inner_history += inner

        h = L_k.h(z_k)
        y_k = lambda_k - mu_k * h                      # multiplier estimate (17.39)
        _, gL = L_k.fgx(z_k)
        f_k = L_k.last_f
        pg = z_k - L_k.P(z_k - gL)                     # projected gradient (17.51)
        total += cnt + 1
        ngL, nc = np.linalg.norm(pg, np.inf), np.linalg.norm(h, np.inf)   # max norm, as SQP / IPM

        history.append(dict(outer=its, mu=mu_k, omega=omega_k, eta=eta_k, f=f_k,
                            gradL=ngL, feas=nc, kkt=max(ngL, nc), viol_inf=nc,
                            gradL_2=float(np.linalg.norm(pg)), feas_2=float(np.linalg.norm(h)), work=total,
                            step_norm=float(np.linalg.norm(z_k[:prob.n] - z_prev[:prob.n])),
                            inner_its=len(inner), inner_rejected=0, **counts_snapshot(prob)))
        if store_x:
            history[-1]['x'] = z_k[:prob.n].reshape(-1).copy()
        if verbose:
            print(f"Outer {its:2d}: mu={mu_k:.0e}  omega={omega_k:.1e}  eta={eta_k:.1e}  "
                  f"inner work={cnt:4d}  ||P grad L||={ngL:.3e}  ||h||={nc:.3e}")

        if ngL <= epsilong and nc <= epsilonc:
            status = "optimal"
            break
        if nc <= eta_k or mu_k >= mu_max:
            lambda_k = y_k
            eta_k = eta_k / mu_k**0.9
            omega_k = omega_k / mu_k
        else:
            mu_k = min(mu_factor * mu_k, mu_max)
            eta_k = 1.0 / mu_k**0.1
            omega_k = 1.0 / mu_k

    return dict(x=z_k[:prob.n].reshape(-1), y=y_k.reshape(-1), f=f_k, success=status == "optimal",
                status=status, iterations=len(history), work=total,
                history=history, inner_history=inner_history)
