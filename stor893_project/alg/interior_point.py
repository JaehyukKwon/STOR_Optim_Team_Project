

import numpy as np
from scipy.sparse import issparse
from scipy.linalg import ldl, solve_triangular
from alg.common import budget_left, counts_snapshot

def newton_step(W, g, cE, AE, cI, AI, s, y, z, mu, gamma=1e-8):
    """Primal-dual step of (19.12) with the modification (19.25), solved in reduced form.

    Eliminating p_s = A_I p_x + (c_I - s) and p_z = -(z - mu/s) - Sigma p_s from (19.12) leaves
        [ W + delta I + A_I^T Sigma A_I    A_E^T    ] [  p_x ]   [ -r_d - A_I^T (z - mu/s + Sigma (c_I - s)) ]
        [ A_E                              -gamma I ] [ -p_y ] = [ -c_E                                     ]
    with Sigma = S^{-1} Z (19.13) positive definite. By Sylvester's law of inertia the full matrix
    has inertia (n + m_I, m_E + m_I, 0)  (19.24)  exactly when this one has inertia (n, m_E, 0), so
    the same delta loop applies, on a system of size n + m_E instead of n + m_E + 2 m_I.
    The inertia is read from an LDL^T factorization (N&W Sec. 3.4), which is also used for the solve.
    Returns px, ps, py, pz, delta, sigma (= diag of Sigma)."""
    n, mE = W.shape[0], AE.shape[0]
    sigma = z / s
    r_d = g - AE.T @ y - AI.T @ z
    H = W + AI.T @ (sigma[:, None] * AI)
    rhs = np.concatenate([-(r_d + AI.T @ (z - mu / s + sigma * (cI - s))), -cE])
    delta = 0.0
    while True:
        K = np.block([[H + delta * np.eye(n), AE.T], [AE, -gamma * np.eye(mE)]])
        lu, d, perm = ldl(K, lower=True)
        ev = _block_diag_eigs(d)
        if np.sum(ev > 0) == n and np.sum(ev < 0) == mE:
            break
        delta = 1e-4 if delta == 0.0 else 10 * delta
        if delta > 1e40:
            raise np.linalg.LinAlgError("inertia correction failed")
    # solve K u = rhs with K = L D L^T (L[perm] is unit lower triangular)
    L = lu[perm]
    w = solve_triangular(L, rhs[perm], lower=True, unit_diagonal=True)
    w = _block_diag_solve(d, w)
    u = np.empty_like(rhs)
    u[perm] = solve_triangular(L.T, w, lower=False, unit_diagonal=True)
    px, py = u[:n], -u[n:]
    ps = AI @ px + cI - s
    pz = -(z - mu / s) - sigma * ps
    return px, ps, py, pz, delta, sigma


def _block_diag_eigs(d):
    """Eigenvalues of the block-diagonal D from scipy.linalg.ldl (1x1 and 2x2 blocks)."""
    ev, i, N = [], 0, d.shape[0]
    while i < N:
        if i + 1 < N and d[i + 1, i] != 0.0:
            ev += list(np.linalg.eigvalsh(d[i:i + 2, i:i + 2])); i += 2
        else:
            ev.append(d[i, i]); i += 1
    return np.array(ev)


def _block_diag_solve(d, b):
    """Solve D x = b for the block-diagonal D (1x1 and 2x2 blocks) from scipy.linalg.ldl.
    D is in the same (column) order as lu[perm], so it is used unpermuted."""
    Dp = d
    x, i, N = np.empty_like(b), 0, len(b)
    while i < N:
        if i + 1 < N and Dp[i + 1, i] != 0.0:
            x[i:i + 2] = np.linalg.solve(Dp[i:i + 2, i:i + 2], b[i:i + 2]); i += 2
        else:
            x[i] = b[i] / Dp[i, i]; i += 1
    return x


# Primal-dual line search interior point method (Algorithm 19.2 of Numerical Optimization)
#     min f(x)  s.t.  cl <= c(x) <= cu,  xl <= x <= xu
# Exact Hessian (no quasi-Newton), merit function (19.26).
#
# history: one dict per iteration. f, E, theta describe the NEW point; the step fields describe
# the step that led to it:
#   alpha_s_max   largest step allowed by the fraction to the boundary rule (19.9)
#   alpha_s       accepted primal step length;  alpha_z: dual step length
#   n_backtrack   number of rejected trial steps; rejections: list of (alpha, reason, theta, value) with
#                 reason 'nonfinite' (log s undefined / overflow), 'armijo' (merit or f-type test),
#                 'filter' (dominated by the filter), 'insufficient' (h-type test, filter only);
#                 theta = constraint violation at the trial point, value = merit (merit version) or
#                 barrier objective phi (filter version) there
#   E_before, theta_before, merit_before / phi_before: the same quantities at x_k, before the step
#   kkt           E(x,s,y,z;0) at the new point (= E);  viol_inf: max violation of the original constraints
#   p_norm        ||p_x||;  step_norm: ||x_{k+1} - x_k|| = alpha_s ||p_x||
#   delta         inertia correction (19.25);  n_f, n_grad, ...: cumulative evaluations (CountingProblem)
#   x             new iterate (only if store_x=True)
def interior_point_merit(prob, x0, s0=None,
                         mu0=1.0, sigma=0.2, eta=1e-4, tau=0.995, nu0=1.0, rho=0.1,
                         eps_tol=1e-6, maxit=10000, max_grad_evals=100000, store_x=False, verbose=True):
    n, m = prob.n, prob.m

    xl = np.array(prob.xlower, dtype=float).reshape(-1); xl[xl <= -1e19] = -np.inf
    xu = np.array(prob.xupper, dtype=float).reshape(-1); xu[xu >= 1e19] = np.inf
    cl = np.array(prob.clower, dtype=float).reshape(-1) if m > 0 else np.zeros(0); cl[cl <= -1e19] = -np.inf
    cu = np.array(prob.cupper, dtype=float).reshape(-1) if m > 0 else np.zeros(0); cu[cu >= 1e19] = np.inf

    # Reformulation (19.1): c_E(x) = 0,  c_I(x) - s = 0,  s >= 0
    eq = np.abs(cu - cl) <= 1e-10
    i_E = np.where(eq)[0]                          # c_i - cl_i = 0
    i_L = np.where(~eq & (cl > -np.inf))[0]        # c_i - cl_i >= 0
    i_U = np.where(~eq & (cu < np.inf))[0]         # cu_i - c_i >= 0

    jL = np.where(xl > -np.inf)[0]                 # x_j - xl_j >= 0
    jU = np.where(xu < np.inf)[0]                  # xu_j - x_j >= 0

    m_E = len(i_E)
    m_I = len(i_L) + len(i_U) + len(jL) + len(jU)
    iden = np.eye(n)

    # f, c_E, c_I (and gradient, Jacobians) of the reformulated problem.
    # Internally x is 1-D; S2MPJ wants (n,1) columns.
    def evaluate(x, derivatives=True):
        if derivatives:
            f, g = prob.fgx(x.reshape(-1, 1))
            c, J = prob.cJx(x.reshape(-1, 1)) if m > 0 else (np.zeros(0), np.zeros((0, n)))
        else:
            f = prob.fx(x.reshape(-1, 1))
            c = prob.cx(x.reshape(-1, 1)) if m > 0 else np.zeros(0)
        f, c = float(np.squeeze(f)), np.asarray(c, dtype=float).reshape(-1)
        cE = c[i_E] - cl[i_E]
        cI = np.concatenate([c[i_L] - cl[i_L], cu[i_U] - c[i_U], x[jL] - xl[jL], xu[jU] - x[jU]])
        if not derivatives:
            return f, cE, cI
        J = J.toarray() if issparse(J) else np.asarray(J, dtype=float).reshape(m, n)
        AE = J[i_E]
        AI = np.vstack([J[i_L], -J[i_U], iden[jL], -iden[jU]])
        return f, np.asarray(g, dtype=float).reshape(-1), cE, AE, cI, AI

    # Initialize: x strictly inside its bounds, s > 0, z = 1, least-squares y
    push = np.minimum(1e-2, 0.25 * (xu - xl)) # for strictly feasible x0
    x = np.clip(np.asarray(x0, dtype=float).reshape(-1), xl + push, xu - push)
    f, g, cE, AE, cI, AI = evaluate(x)
    s = np.maximum(cI, 1e-2) if s0 is None else np.asarray(s0, dtype=float).reshape(-1)
    z = np.ones(m_I)
    y = np.linalg.lstsq(AE.T, g - AI.T @ z, rcond=None)[0]
    mu, nu = mu0, nu0
    k, status, history = 0, "max_iter", []

    # Error function E(x,s,y,z; mu) of (19.10), infinity norm
    E = lambda mu: np.max(np.abs(np.concatenate([g - AE.T @ y - AI.T @ z, s * z - mu, cE, cI - s])))
    # Largest step in (0,1] with v + alpha*dv >= (1-tau) v   (19.9)
    max_step = lambda v, dv: min([1.0] + list(-tau * v[dv < 0] / dv[dv < 0]))

    # Outer loop: repeat until E(x,s,y,z;0) <= eps_tol
    while E(0) > eps_tol and k < maxit and status == "max_iter":
        eps_mu = mu                                    # barrier tolerance eps_mu = mu (as in Alg 19.1)

        # Inner loop: repeat until E(x,s,y,z;mu) <= eps_mu
        while E(mu) > eps_mu and E(0) > eps_tol and k < maxit:
            if budget_left(prob, max_grad_evals) <= 0:   # gradient-evaluation budget used up
                status = "max_grad_evals"
                break
            if verbose:
                print(f"Iter {k:4d} | f = {f:.8e} | E = {E(0):.3e} | mu = {mu:.1e} | nu = {nu:.1e}")

            # Hessian of L = f - y^T c_E - z^T c_I  (S2MPJ: L = f + w^T c)
            if m > 0:
                w = np.zeros(m)
                w[i_E] -= y
                w[i_L] -= z[:len(i_L)]
                w[i_U] += z[len(i_L):len(i_L) + len(i_U)]
                W = prob.LgHxy(x.reshape(-1, 1), w.reshape(-1, 1))[2]
            else:
                W = prob.fgHx(x.reshape(-1, 1))[2]
            W = W.toarray() if issparse(W) else np.asarray(W, dtype=float)

            # Primal-dual step (19.12) with inertia correction (19.25), see newton_step
            px, ps, py, pz, delta, Sdiag = newton_step(W, g, cE, AE, cI, AI, s, y, z, mu)

            # Maximum step lengths (19.9)
            alpha_s, alpha_z = max_step(s, ps), max_step(z, pz)

            # Merit function (19.26) and its directional derivative along p = (p_x, p_s)
            phi = lambda f_, cE_, cI_, s_: (f_ - mu * np.sum(np.log(s_))
                                            + nu * np.linalg.norm(cE_) + nu * np.linalg.norm(cI_ - s_))
            viol = np.linalg.norm(cE) + np.linalg.norm(cI - s)
            Dbarrier = g @ px - mu * np.sum(ps / s)
            # Penalty update (18.36): choose nu so that p is a descent direction of phi
            curv = px @ (W + delta * iden) @ px + ps @ (Sdiag * ps)
            if viol > 0:
                nu = max(nu, 1.5 * (Dbarrier + 0.5 * max(curv, 0.0)) / ((1 - rho) * viol))
            phi0 = phi(f, cE, cI, s)
            Dphi = Dbarrier - nu * viol

            # Backtracking: phi(x + a p_x, s + a p_s) <= phi(x,s) + eta * a * Dphi   (19.27)
            before = {"E_before": float(E(0)), "theta_before": float(viol), "merit_before": float(phi0)}
            accepted, alpha_max, rejections = False, alpha_s, []   # rejections: (alpha, reason, theta, merit)
            for _ in range(60):
                ft, cEt, cIt = evaluate(x + alpha_s * px, derivatives=False)
                st = s + alpha_s * ps
                phit = phi(ft, cEt, cIt, st)
                if np.isfinite(phit) and phit <= phi0 + eta * alpha_s * Dphi:
                    accepted = True
                    break
                theta_t = float(np.linalg.norm(cEt) + np.linalg.norm(cIt - st))
                rejections.append((float(alpha_s), 'nonfinite' if not np.isfinite(phit) else 'armijo',
                                   theta_t, float(phit)))
                alpha_s *= 0.5
            if not accepted:
                status = "line_search_failure"
                break

            # Update (19.28)
            # (if y blows up when alpha_s is tiny, try y + alpha_s * py instead, as IPOPT does)
            x, s = x + alpha_s * px, s + alpha_s * ps
            y, z = y + alpha_z * py, z + alpha_z * pz
            f, g, cE, AE, cI, AI = evaluate(x)
            history.append({"iteration": k, "f": f, "E": E(0), "mu": mu, "nu": nu,
                            "alpha_s_max": alpha_max, "alpha_s": alpha_s, "alpha_z": alpha_z,
                            "n_backtrack": len(rejections), "rejections": rejections,
                            "p_norm": float(np.linalg.norm(px)), "step_norm": float(alpha_s * np.linalg.norm(px)),
                            "theta": float(np.linalg.norm(cE) + np.linalg.norm(cI - s)), "delta": delta,
                            "kkt": float(E(0)),
                            "viol_inf": float(max(np.max(np.abs(cE), initial=0.0), np.max(-cI, initial=0.0))),
                            **before,
                            **counts_snapshot(prob)})
            if store_x:
                history[-1]["x"] = x.copy()
            k += 1

        mu = max(sigma * mu, eps_tol / 10)             # decrease barrier parameter

    if E(0) <= eps_tol:
        status = "optimal"
    return {"x": x, "f": f, "y": y, "z": z, "s": s, "success": status == "optimal",
            "status": status, "iterations": k, "E": E(0), "history": history}


# filter method
def interior_point_filter(prob, x0, s0=None,
                          mu0=1.0, sigma=0.2, eta=1e-4, tau=0.995,
                          gamma_theta=1e-5, gamma_phi=1e-5, s_theta=1.1, s_phi=2.3,
                          eps_tol=1e-6, maxit=10000, max_grad_evals=100000, store_x=False, verbose=True):
    n, m = prob.n, prob.m

    xl = np.array(prob.xlower, dtype=float).reshape(-1); xl[xl <= -1e19] = -np.inf
    xu = np.array(prob.xupper, dtype=float).reshape(-1); xu[xu >= 1e19] = np.inf
    cl = np.array(prob.clower, dtype=float).reshape(-1) if m > 0 else np.zeros(0); cl[cl <= -1e19] = -np.inf
    cu = np.array(prob.cupper, dtype=float).reshape(-1) if m > 0 else np.zeros(0); cu[cu >= 1e19] = np.inf

    # Reformulation (19.1): c_E(x) = 0,  c_I(x) - s = 0,  s >= 0
    eq = np.abs(cu - cl) <= 1e-10
    i_E = np.where(eq)[0]                          # c_i - cl_i = 0
    i_L = np.where(~eq & (cl > -np.inf))[0]        # c_i - cl_i >= 0
    i_U = np.where(~eq & (cu < np.inf))[0]         # cu_i - c_i >= 0

    jL = np.where(xl > -np.inf)[0]                 # x_j - xl_j >= 0
    jU = np.where(xu < np.inf)[0]                  # xu_j - x_j >= 0

    m_E = len(i_E)
    m_I = len(i_L) + len(i_U) + len(jL) + len(jU)
    iden = np.eye(n)

    # f, c_E, c_I (and gradient, Jacobians) of the reformulated problem.
    # Internally x is 1-D; S2MPJ wants (n,1) columns.
    def evaluate(x, derivatives=True):
        if derivatives:
            f, g = prob.fgx(x.reshape(-1, 1))
            c, J = prob.cJx(x.reshape(-1, 1)) if m > 0 else (np.zeros(0), np.zeros((0, n)))
        else:
            f = prob.fx(x.reshape(-1, 1))
            c = prob.cx(x.reshape(-1, 1)) if m > 0 else np.zeros(0)
        f, c = float(np.squeeze(f)), np.asarray(c, dtype=float).reshape(-1)
        cE = c[i_E] - cl[i_E]
        cI = np.concatenate([c[i_L] - cl[i_L], cu[i_U] - c[i_U], x[jL] - xl[jL], xu[jU] - x[jU]])
        if not derivatives:
            return f, cE, cI
        J = J.toarray() if issparse(J) else np.asarray(J, dtype=float).reshape(m, n)
        AE = J[i_E]
        AI = np.vstack([J[i_L], -J[i_U], iden[jL], -iden[jU]])
        return f, np.asarray(g, dtype=float).reshape(-1), cE, AE, cI, AI

    # Initialize: x strictly inside its bounds, s > 0, z = 1, least-squares y
    push = np.minimum(1e-2, 0.25 * (xu - xl)) # for strictly feasible x0
    x = np.clip(np.asarray(x0, dtype=float).reshape(-1), xl + push, xu - push)
    f, g, cE, AE, cI, AI = evaluate(x)
    s = np.maximum(cI, 1e-2) if s0 is None else np.asarray(s0, dtype=float).reshape(-1)
    z = np.ones(m_I)
    y = np.linalg.lstsq(AE.T, g - AI.T @ z, rcond=None)[0]
    mu = mu0
    k, status, history = 0, "max_iter", []

    # Error function E(x,s,y,z; mu) of (19.10), infinity norm
    E = lambda mu: np.max(np.abs(np.concatenate([g - AE.T @ y - AI.T @ z, s * z - mu, cE, cI - s])))
    # Largest step in (0,1] with v + alpha*dv >= (1-tau) v   (19.9)
    max_step = lambda v, dv: min([1.0] + list(-tau * v[dv < 0] / dv[dv < 0]))
    # Constraint violation and barrier objective (the two filter entries)
    theta = lambda cE_, cI_, s_: np.linalg.norm(cE_) + np.linalg.norm(cI_ - s_)
    phi = lambda f_, s_: f_ - mu * np.sum(np.log(s_))
    theta_max = 1e4 * max(1.0, theta(cE, cI, s))       # never accept theta >= theta_max

    # Outer loop: repeat until E(x,s,y,z;0) <= eps_tol
    while E(0) > eps_tol and k < maxit and status == "max_iter":
        eps_mu = mu                                    # barrier tolerance eps_mu = mu (as in Alg 19.1)
        filt = [(theta_max, -np.inf)]                  # phi depends on mu: new filter for each mu

        # Inner loop: repeat until E(x,s,y,z;mu) <= eps_mu
        while E(mu) > eps_mu and E(0) > eps_tol and k < maxit:
            if budget_left(prob, max_grad_evals) <= 0:   # gradient-evaluation budget used up
                status = "max_grad_evals"
                break
            if verbose:
                print(f"Iter {k:4d} | f = {f:.8e} | E = {E(0):.3e} | mu = {mu:.1e} | filter size = {len(filt)}")

            # Hessian of L = f - y^T c_E - z^T c_I  (S2MPJ: L = f + w^T c)
            if m > 0:
                w = np.zeros(m)
                w[i_E] -= y
                w[i_L] -= z[:len(i_L)]
                w[i_U] += z[len(i_L):len(i_L) + len(i_U)]
                W = prob.LgHxy(x.reshape(-1, 1), w.reshape(-1, 1))[2]
            else:
                W = prob.fgHx(x.reshape(-1, 1))[2]
            W = W.toarray() if issparse(W) else np.asarray(W, dtype=float)

            # Primal-dual step (19.12) with inertia correction (19.25), see newton_step
            px, ps, py, pz, delta, Sdiag = newton_step(W, g, cE, AE, cI, AI, s, y, z, mu)

            # Maximum step lengths (19.9)
            alpha_s, alpha_z = max_step(s, ps), max_step(z, pz)

            # Filter line search: backtrack alpha_s until the trial point is acceptable
            theta0, phi0 = theta(cE, cI, s), phi(f, s)
            Dphi = g @ px - mu * np.sum(ps / s)        # directional derivative of phi
            accepted, add_to_filter = False, False
            alpha_max, rejections = alpha_s, []        # rejections: (alpha, reason, theta, phi)
            before = {"E_before": float(E(0)), "theta_before": float(theta0), "phi_before": float(phi0)}
            for _ in range(60):
                ft, cEt, cIt = evaluate(x + alpha_s * px, derivatives=False)
                st = s + alpha_s * ps
                theta_t, phi_t = theta(cEt, cIt, st), phi(ft, st)
                reason = 'nonfinite'
                if np.isfinite(phi_t):
                    # (a) not dominated by any filter pair (Sec. 15.4)
                    in_filter = all(theta_t < tj or phi_t < pj for tj, pj in filt)
                    if Dphi < 0 and alpha_s * (-Dphi) ** s_phi > theta0 ** s_theta:
                        # (b1) switching condition: the step mainly reduces phi,
                        #      so require Armijo decrease of phi (filter is not augmented)
                        accepted = in_filter and phi_t <= phi0 + eta * alpha_s * Dphi
                        reason = 'filter' if not in_filter else 'armijo'
                    else:
                        # (b2) otherwise: enough decrease of theta or of phi vs. current point,
                        #      and the current point is added to the filter
                        accepted = in_filter and (theta_t <= (1 - gamma_theta) * theta0
                                                  or phi_t <= phi0 - gamma_phi * theta0)
                        add_to_filter = accepted
                        reason = 'filter' if not in_filter else 'insufficient'
                if accepted:
                    break
                rejections.append((float(alpha_s), reason, float(theta_t), float(phi_t)))
                alpha_s *= 0.5
            if not accepted:
                status = "line_search_failure"         # a full filter method calls feasibility restoration here
                break
            if add_to_filter:
                filt.append(((1 - gamma_theta) * theta0, phi0 - gamma_phi * theta0))

            # Update (19.28)
            # (if y blows up when alpha_s is tiny, try y + alpha_s * py instead, as IPOPT does)
            x, s = x + alpha_s * px, s + alpha_s * ps
            y, z = y + alpha_z * py, z + alpha_z * pz
            f, g, cE, AE, cI, AI = evaluate(x)
            history.append({"iteration": k, "f": f, "E": E(0), "mu": mu, "filter_size": len(filt),
                            "step_type": "h" if add_to_filter else "f",
                            "alpha_s_max": alpha_max, "alpha_s": alpha_s, "alpha_z": alpha_z,
                            "n_backtrack": len(rejections), "rejections": rejections,
                            "p_norm": float(np.linalg.norm(px)), "step_norm": float(alpha_s * np.linalg.norm(px)),
                            "theta": float(np.linalg.norm(cE) + np.linalg.norm(cI - s)), "delta": delta,
                            "kkt": float(E(0)),
                            "viol_inf": float(max(np.max(np.abs(cE), initial=0.0), np.max(-cI, initial=0.0))),
                            **before,
                            **counts_snapshot(prob)})
            if store_x:
                history[-1]["x"] = x.copy()
            k += 1

        mu = max(sigma * mu, eps_tol / 10)             # decrease barrier parameter

    if E(0) <= eps_tol:
        status = "optimal"
    return {"x": x, "f": f, "y": y, "z": z, "s": s, "success": status == "optimal",
            "status": status, "iterations": k, "E": E(0), "history": history}
