"""SQP methods.
  byrdomojokun_sqp : Byrd-Omojokun trust-region SQP (N&W Alg. 18.4), equality constraints only
  IQP_SQP          : trust-region IQP SQP with damped BFGS, general constraints and bounds
Both return a dict with x, f, success, status, iterations, history."""
import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds
from scipy.sparse import issparse
from alg.common import grad_evals, budget_left, read_bounds, counts_snapshot


def vec(x):
    """S2MPJ column vectors -> 1-D arrays."""
    return np.asarray(x, dtype=float).reshape(-1)


def dense(A):
    return A.toarray() if issparse(A) else np.asarray(A, dtype=float)


def get_fg(prob, x):
    f, g = prob.fgx(x)
    return float(np.asarray(f).reshape(-1)[0]), vec(g)


def constraint_violation(c, cl, cu):
    """||violation of cl <= c <= cu||_2."""
    return np.linalg.norm(np.maximum(cl - c, 0.0) + np.maximum(c - cu, 0.0))


# Normal step (18.45): min ||A v + c|| s.t. ||v|| <= xi * Delta
def normal_step(A, c, Delta, xi=0.8):
    n = A.shape[1]
    radius = xi * Delta
    v = -np.linalg.lstsq(A, c, rcond=None)[0]
    if np.linalg.norm(v) <= radius:
        return v
    ATA, rhs = A.T @ A, -A.T @ c
    solve = lambda lam: np.linalg.solve(ATA + lam * np.eye(n), rhs)
    low, high = 0.0, 1.0
    while np.linalg.norm(solve(high)) > radius:
        high *= 2.0
    for _ in range(100):                               # bisection on the LM parameter
        mid = (low + high) / 2
        if np.linalg.norm(solve(mid)) > radius:
            low = mid
        else:
            high = mid
    return solve(high)


# Projection onto the null space of A
def project_null(y, A):
    if A.shape[0] == 0:
        return y.copy()
    return y - A.T @ np.linalg.lstsq(A @ A.T, A @ y, rcond=None)[0]


# Projected CG for the tangential step (18.46); v is orthogonal to null(A),
# so ||v + s||^2 = ||v||^2 + ||s||^2 and s lives in a ball of radius sqrt(Delta^2 - ||v||^2)
def projected_cg(g, B, A, v, Delta, tol=1e-8, max_iter=None):
    n = len(v)
    if max_iter is None:
        max_iter = 2 * n
    radius = np.sqrt(max(Delta**2 - v @ v, 0.0))
    if radius < 1e-12:
        return v.copy()
    P = lambda y: project_null(y, A)

    def to_boundary(s, d):                            # tau >= 0 with ||s + tau d|| = radius
        a, b, c = d @ d, 2 * (s @ d), s @ s - radius**2
        return (-b + np.sqrt(max(b*b - 4*a*c, 0))) / (2*a)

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
        if curvature <= 1e-12:                        # negative curvature: go to the boundary
            s += to_boundary(s, d) * d
            break
        alpha = rr / curvature
        s_new = s + alpha * d
        if np.linalg.norm(s_new) >= radius:           # leaves the trust region
            s += to_boundary(s, d) * d
            break
        s = s_new
        r_new = r - alpha * Bd
        rr_new = r_new @ r_new
        if np.sqrt(rr_new) < tol:
            break
        d = r_new + (rr_new / rr) * d
        r, rr = r_new, rr_new
    return v + s


# Byrd-Omojokun Trust-Region SQP (equality constraints, no finite bounds)
def byrdomojokun_sqp(prob, x0=None, epsilon=1e-6, eta=0.1, gamma=0.5, Delta0=1.0, mu0=1.0,
                     max_iter=10000, verbose=True, max_grad_evals=100000, store_x=False):
    xl, xu, cl, cu = read_bounds(prob)
    if np.any(np.isfinite(xl)) or np.any(np.isfinite(xu)) or np.any(np.abs(cu - cl) > 1e-10):
        raise ValueError("byrdomojokun_sqp handles equality constraints only (no inequalities, no bounds)")
    x = vec(prob.x0 if x0 is None else x0)
    Delta, mu = Delta0, mu0
    history, lam, fk = [], None, np.nan
    status = "max_iter"
    for k in range(max_iter):
        if budget_left(prob, max_grad_evals) <= 0:
            status = "max_grad_evals"
            break
        # 1. Evaluate objective, gradient, constraints
        fk, gk = get_fg(prob, x)
        c_raw, A_raw = prob.cJx(x)
        ck = vec(c_raw) - cl
        Ak = dense(A_raw)
        # 2. Least-squares multipliers (18.21), L = f - lam^T c
        lam = np.linalg.lstsq(Ak.T, gk, rcond=None)[0]
        stationarity = np.linalg.norm(gk - Ak.T @ lam, np.inf)
        feasibility = np.linalg.norm(ck, np.inf)
        if verbose:
            print(f"Iter {k:3d} | f = {fk:.8e} | ||grad L||inf = {stationarity:.3e} | "
                  f"||c||inf = {feasibility:.3e} | Delta = {Delta:.3e}")
        # 3. Convergence test
        if stationarity < epsilon and feasibility < epsilon:
            status = "optimal"
            break
        # 4. Normal step (18.45)
        v = normal_step(Ak, ck, Delta)
        # 5. Lagrangian Hessian; S2MPJ uses L = f + y^T c, so y = -lam
        Bk = dense(prob.LgHxy(x, -lam)[2])
        Bk = 0.5 * (Bk + Bk.T)
        # 6. Tangential step (18.44)
        pk = projected_cg(gk, Bk, Ak, v, Delta)
        # 7. Penalty parameter (18.35)
        model_constraint = np.linalg.norm(ck + Ak @ pk)
        initial_constraint = np.linalg.norm(ck)
        constraint_reduction = initial_constraint - model_constraint
        quadratic_change = gk @ pk + 0.5 * pk @ Bk @ pk
        if constraint_reduction > 1e-12:
            mu = max(mu, 1.1 * max(0.0, quadratic_change / (0.9 * constraint_reduction)))
        # 8. Actual and predicted reduction of the l2 merit function
        merit = lambda z: get_fg_val(prob, z) + mu * np.linalg.norm(vec(prob.cx(z)) - cl)
        actual_reduction = (fk + mu * initial_constraint) - merit(x + pk)
        predicted_reduction = -quadratic_change + mu * constraint_reduction
        rho = actual_reduction / predicted_reduction if predicted_reduction > 1e-14 else -np.inf
        # 9. Trust-region update
        accepted = rho > eta
        Delta_old = Delta
        if accepted:
            x = x + pk
            if rho > 0.75 and np.linalg.norm(pk) > 0.8 * Delta:
                Delta = 2.0 * Delta
        else:
            Delta = max(min(Delta, gamma * np.linalg.norm(pk)), 1e-12)

        history.append({'iteration': k, 'f': fk, 'stationarity': stationarity, 'feasibility': feasibility,
                        'normal_step': np.linalg.norm(v), 'tangential_step': np.linalg.norm(pk - v),
                        'p_norm': np.linalg.norm(pk), 'step_norm': np.linalg.norm(pk) if accepted else 0.0,
                        'delta': Delta_old, 'delta_new': Delta, 'penalty': mu, 'rho': rho,
                        'ared': actual_reduction, 'pred': predicted_reduction,
                        'kkt': max(stationarity, feasibility), 'viol_inf': feasibility,   # at x_k, before the step
                        'accepted': accepted, 'grad_evals': grad_evals(prob), **counts_snapshot(prob)})
        if store_x:
            history[-1]['x'] = x.copy()
        if Delta <= 1e-12:                             # trust region collapsed: no further progress possible
            status = "small_trust_region"
            break

    if status != "optimal":
        fk = get_fg_val(prob, x)
    return {'x': x, 'f': fk, 'success': status == "optimal", 'status': status,
            'iterations': len(history), 'multipliers': lam, 'history': history}


def get_fg_val(prob, x):
    return float(np.asarray(prob.fx(x)).reshape(-1)[0])


def bfgs_update(B, s, y):
    """Damped BFGS (Powell damping, N&W Procedure 18.2)."""
    Bs = B @ s
    sBs = s @ Bs
    sy = s @ y
    if sBs <= 1e-14:
        return B
    if sy < 0.2 * sBs:
        theta = 0.8 * sBs / (sBs - sy)
        y = theta * y + (1.0 - theta) * Bs
        sy = s @ y
    if sy <= 1e-14:
        return B
    B_new = B - np.outer(Bs, Bs) / sBs + np.outer(y, y) / sy
    return 0.5 * (B_new + B_new.T)


def qp_multipliers(r, Ak, lin_c, cL, cU, x_new, xL, xU, act_tol=1e-8):
    """Least-squares multipliers at the QP solution: solve  r = A_act^T lam + (bound terms)
    where r = g + B p, A_act are the rows of the linearized constraints that are at a bound,
    and the bound terms are unit columns for variables at a bound. Convention L = f - lam^T c,
    so lam_i >= 0 at a lower bound and lam_i <= 0 at an upper bound. Returns lam (length m)."""
    m, n = Ak.shape
    scale = lambda b: act_tol * (1.0 + np.abs(np.where(np.isfinite(b), b, 0.0)))
    act_c = (np.abs(lin_c - cL) <= scale(cL)) | (np.abs(cU - lin_c) <= scale(cU))
    act_x = (np.abs(x_new - xL) <= scale(xL)) | (np.abs(xU - x_new) <= scale(xU))
    cols = np.hstack([Ak[act_c].T, np.eye(n)[:, act_x]])
    lam = np.zeros(m)
    if cols.shape[1] > 0:
        sol = np.linalg.lstsq(cols, r, rcond=None)[0]
        lam[act_c] = sol[:act_c.sum()]
    return lam


def kkt_error(gk, Ak, ck, x, lam, xL, xU, cL, cU, act_tol=1e-8):
    """max of stationarity, feasibility and complementarity/sign errors at (x, lam),
    with the bound multipliers eliminated (projected stationarity)."""
    r = gk - Ak.T @ lam                                     # = z_lower - z_upper at a KKT point
    at_lo = x - xL <= act_tol * (1 + np.abs(np.where(np.isfinite(xL), xL, 0)))
    at_up = xU - x <= act_tol * (1 + np.abs(np.where(np.isfinite(xU), xU, 0)))
    r = np.where(at_lo & at_up, 0.0, np.where(at_lo, np.minimum(r, 0.0), np.where(at_up, np.maximum(r, 0.0), r)))
    stat = np.linalg.norm(r, np.inf)
    feas = max(np.max(np.maximum(cL - ck, 0) + np.maximum(ck - cU, 0), initial=0.0),
               np.max(np.maximum(xL - x, 0) + np.maximum(x - xU, 0), initial=0.0))
    eq = np.abs(cU - cL) <= 1e-10
    with np.errstate(invalid="ignore"):                    # inf * 0 -> nan -> treated as 0 below
        comp = np.where(lam > 0, lam * (ck - cL), np.where(lam < 0, -lam * (cU - ck), 0.0))
    comp = np.nan_to_num(np.where(eq, 0.0, comp), nan=0.0, posinf=np.inf)
    return max(stat, feas, np.max(np.abs(comp), initial=0.0))


def solve_iqp(gk, Bk, Ak, ck, cL, cU, lo, hi, eqr, qp_maxit):
    """min g^T p + 1/2 p^T B p  s.t.  cL - c <= A p <= cU - c,  lo <= p <= hi   (SLSQP).
    The objective is divided by ||g||_inf * ||hi - lo||_inf so it is O(1): SLSQP's ftol is absolute,
    and near a solution the unscaled objective is ~1e-12, which makes SLSQP stop at p = 0."""
    cons = [LinearConstraint(Ak[rows], (cL - ck)[rows], (cU - ck)[rows]) for rows in (eqr, ~eqr) if np.any(rows)]
    w = 1.0 / max(np.linalg.norm(gk, np.inf) * max(np.max(hi - lo), 1e-16), 1e-300)
    return minimize(lambda p: w * (gk @ p + 0.5 * p @ Bk @ p), np.zeros(len(gk)), jac=lambda p: w * (gk + Bk @ p),
                    method="SLSQP", bounds=Bounds(lo, hi), constraints=cons,
                    options={"maxiter": qp_maxit, "ftol": 1e-12, "disp": False})


def relax_constraints(Ak, ck, cL, cU, lo, hi, qp_maxit, xi=0.8):
    """Constraint relaxation (N&W Sec. 18.5): when the linearized constraints cannot be met inside
    the trust region, find v minimizing 1/2 ||violation(c + A v)||^2 over xi * (trust region box),
    and shift the constraint bounds so that v becomes feasible. Returns the relaxed (cL, cU)."""
    def viol(v):
        lin = ck + Ak @ v
        return np.maximum(cL - lin, 0.0) - np.maximum(lin - cU, 0.0)     # >0 below cL, <0 above cU
    res = minimize(lambda v: 0.5 * np.sum(viol(v)**2), np.zeros(Ak.shape[1]),
                   jac=lambda v: -Ak.T @ viol(v), method="L-BFGS-B",
                   bounds=Bounds(xi * lo, xi * hi), options={"maxiter": qp_maxit})
    lin = ck + Ak @ res.x
    return np.minimum(cL, lin), np.maximum(cU, lin)


def eqp_refine(gk, Bk, Ak, ck, cL, cU, lo, hi, p, x_lo, x_hi, act_tol=1e-6, feas_tol=1e-10):
    """Polish the SLSQP step: take the active set at p (constraint rows and variable bounds at a
    bound), solve the equality-constrained QP on it exactly (one KKT solve), and keep the result
    if it is feasible and the multipliers have the right signs. Returns (p, lam) or None.
    lam follows L = f - lam^T c (lam >= 0 at cL, lam <= 0 at cU)."""
    n, m = len(gk), len(ck)
    near = lambda a, b: np.abs(a - b) <= act_tol * (1.0 + np.abs(np.where(np.isfinite(b), b, 0.0)))
    lin = ck + Ak @ p
    eq = np.abs(cU - cL) <= 1e-10
    at_cl, at_cu = eq | near(lin, cL), ~eq & near(lin, cU) & ~near(lin, cL)
    at_lo, at_hi = near(p, x_lo), near(p, x_hi) & ~near(p, x_lo)
    # a trust-region bound (not a variable bound) is active: the step is TR-limited, do not polish
    if np.any((near(p, lo) & ~at_lo) | (near(p, hi) & ~at_hi)):
        return None
    rows = np.where(at_cl | at_cu)[0]
    sign_c = np.where(at_cl[rows], 1.0, -1.0)
    E = np.vstack([np.eye(n)[at_lo], -np.eye(n)[at_hi]])           # E p = e  (lower: p = x_lo, upper: -p = -x_hi)
    e = np.concatenate([x_lo[at_lo], -x_hi[at_hi]])
    A_act = np.vstack([sign_c[:, None] * Ak[rows], E])                # sign so that all multipliers must be >= 0
    b_act = np.concatenate([sign_c * (np.where(at_cl[rows], cL[rows], cU[rows]) - ck[rows]), e])
    k = A_act.shape[0]
    K = np.block([[Bk, -A_act.T], [A_act, np.zeros((k, k))]])
    sol = np.linalg.lstsq(K, np.concatenate([-gk, b_act]), rcond=None)[0]
    p_new, mult = sol[:n], sol[n:]
    lin_new = ck + Ak @ p_new
    scale = feas_tol * (1.0 + np.abs(lin_new))
    feasible = (np.all(lin_new >= cL - scale) and np.all(lin_new <= cU + scale)
                and np.all(p_new >= lo - feas_tol) and np.all(p_new <= hi + feas_tol))
    signs_ok = np.all(mult[:len(rows)][~eq[rows]] >= -act_tol) and np.all(mult[len(rows):] >= -act_tol)
    if not (feasible and signs_ok):
        return None
    lam = np.zeros(m)
    lam[rows] = sign_c * mult[:len(rows)]
    return np.clip(p_new, lo, hi), lam


# Trust-region IQP SQP (general constraints cl <= c(x) <= cu and bounds xl <= x <= xu)
# - QP subproblem with an infinity-norm trust region, solved by SLSQP; if the linearized
#   constraints are inconsistent, they are relaxed first (N&W Sec. 18.5)
# - the SLSQP step is polished by an exact equality-constrained QP solve on its active set
# - second-order correction when a step is rejected (Maratos effect, N&W Alg. 15.2)
# - damped BFGS on the Lagrangian gradient (18.13), multipliers from the QP active set
# - l2 merit function phi = f + mu ||violation||, penalty update as (18.35)
# - stops when the KKT error (stationarity, feasibility, complementarity) <= tol
def IQP_SQP(prob, Delta0=1.0, Delta_max=100.0, mu0=10.0, eta=0.1, gamma=0.5, tol=1e-6, maxit=10000,
            qp_maxit=200, use_soc=True, verbose=True, max_grad_evals=100000, store_x=False):
    x = vec(prob.x0)
    n, m = len(x), prob.m
    xL, xU, cL, cU = read_bounds(prob)
    x = np.clip(x, xL, xU)                            # the QP bounds below assume xL <= x <= xU
    eqr = np.abs(cU - cL) <= 1e-10                    # SLSQP wants equalities and inequalities separate
    Delta, mu = Delta0, mu0
    Bk = np.eye(n)                                    # initial Hessian approximation
    lam = None                                        # multipliers from the last QP
    pending = None                                    # (s, g_old, A_old) for the BFGS update
    history = []
    status, kkt, zero_steps = "max_iter", np.inf, 0
    for k in range(maxit):
        if budget_left(prob, max_grad_evals) <= 0:
            status = "max_grad_evals"
            break
        # 1. Evaluate f, g, c, A at x
        fk, gk = get_fg(prob, x)
        if m > 0:
            c_raw, A_raw = prob.cJx(x)
            ck, Ak = vec(c_raw), dense(A_raw).reshape(m, n)
        else:
            ck, Ak = np.zeros(0), np.zeros((0, n))
        # 2. BFGS update with the Lagrangian gradient (18.13): y = grad L(x+, lam) - grad L(x, lam)
        if pending is not None:
            s_step, g_old, A_old = pending
            Bk = bfgs_update(Bk, s_step, (gk - g_old) - (Ak - A_old).T @ lam)
            pending = None
        # 3. Convergence test with the latest QP multipliers
        if lam is not None:
            kkt = kkt_error(gk, Ak, ck, x, lam, xL, xU, cL, cU)
            if kkt <= tol:
                status = "optimal"
                break
        # 4. IQP subproblem: min g^T p + 1/2 p^T B p  s.t.  cL - c <= A p <= cU - c,
        #    max(-Delta, xL - x) <= p <= min(Delta, xU - x)
        lo, hi = np.maximum(-Delta, xL - x), np.minimum(Delta, xU - x)
        qp_result = solve_iqp(gk, Bk, Ak, ck, cL, cU, lo, hi, eqr, qp_maxit)
        relaxed = False
        if not qp_result.success and m > 0:            # inconsistent linearization: relax and retry
            cL_r, cU_r = relax_constraints(Ak, ck, cL, cU, lo, hi, qp_maxit)
            qp_result = solve_iqp(gk, Bk, Ak, ck, cL_r, cU_r, lo, hi, eqr, qp_maxit)
            relaxed = True
        pk = vec(qp_result.x)
        refined = eqp_refine(gk, Bk, Ak, ck, cL, cU, lo, hi, pk, xL - x, xU - x) if not relaxed else None
        if refined is not None:                        # exact EQP step on the SLSQP active set
            pk, lam_qp = refined
        else:                                          # least-squares multipliers at the QP solution
            lam_qp = qp_multipliers(gk + Bk @ pk, Ak, ck + Ak @ pk, cL, cU, x + pk, xL, xU)
        # 5. Penalty parameter (18.35) and l2 merit function
        initial_constraint = constraint_violation(ck, cL, cU)
        constraint_reduction = initial_constraint - constraint_violation(ck + Ak @ pk, cL, cU)
        quadratic_change = gk @ pk + 0.5 * pk @ Bk @ pk
        if constraint_reduction > 1e-12:
            mu = max(mu, 1.1 * max(0.0, quadratic_change / (0.9 * constraint_reduction)))
        cv = lambda z: constraint_violation(vec(prob.cx(z)), cL, cU) if m > 0 else 0.0
        f_trial, viol_trial = get_fg_val(prob, x + pk), cv(x + pk)
        actual_reduction = (fk + mu * initial_constraint) - (f_trial + mu * viol_trial)
        predicted_reduction = -quadratic_change + mu * constraint_reduction
        scale = 1e-12 * max(1.0, abs(fk) + mu * initial_constraint)
        if predicted_reduction > scale:
            rho = actual_reduction / predicted_reduction
        else:                                          # model predicts ~no change (near a solution)
            rho = 1.0 if actual_reduction >= -scale else -np.inf
        # 5b. Second-order correction (N&W Alg. 15.2, Maratos effect): if the step is rejected,
        #     add d = -A_W^T (A_W A_W^T)^{-1} (c_W(x+p) - target_W) on the active rows W and retest
        qp_ok = bool(qp_result.success or refined is not None)
        soc = False
        if qp_ok and rho <= eta and m > 0 and use_soc:
            lin = ck + Ak @ pk
            near = lambda a, b: np.abs(a - b) <= 1e-6 * (1.0 + np.abs(np.where(np.isfinite(b), b, 0.0)))
            W = eqr | near(lin, cL) | near(lin, cU)
            if np.any(W):
                c_trial = vec(prob.cx(x + pk))
                target = np.where(near(lin, cU) & ~eqr, cU, cL)
                AW = Ak[W]
                d = -AW.T @ np.linalg.lstsq(AW @ AW.T, (c_trial - target)[W], rcond=None)[0]
                p_soc = np.clip(pk + d, xL - x, xU - x)
                f_soc, viol_soc = get_fg_val(prob, x + p_soc), cv(x + p_soc)
                ared_soc = (fk + mu * initial_constraint) - (f_soc + mu * viol_soc)
                if predicted_reduction > scale and ared_soc / predicted_reduction > eta:
                    pk, f_trial, viol_trial, rho, soc = p_soc, f_soc, viol_soc, ared_soc / predicted_reduction, True
        # 6. Accept or reject
        accepted = bool(qp_ok and rho > eta)
        Delta_old = Delta
        if accepted:
            lam = lam_qp                               # from the QP step, also after a SOC
            pending = (pk, gk, Ak)
            x = x + pk
            if rho > 0.75 and np.linalg.norm(pk, np.inf) > 0.8 * Delta and not soc:
                Delta = min(2.0 * Delta, Delta_max)
        else:
            Delta = max(min(Delta, gamma * np.linalg.norm(pk, np.inf)), 1e-12)
        # 7. Record
        history.append({"iteration": k, "f": f_trial if accepted else fk,
                        "constraint_violation": viol_trial if accepted else initial_constraint,
                        "kkt": kkt, "p_norm": np.linalg.norm(pk), "step_norm": np.linalg.norm(pk) if accepted else 0.0,
                        "rho": rho, "delta": Delta_old, "delta_new": Delta, "mu": mu,
                        "accepted": accepted, "qp_success": bool(qp_result.success),
                        "relaxed": relaxed, "soc": soc, "ared": actual_reduction, "pred": predicted_reduction,
                        "viol_inf": float(np.max(np.maximum(cL - ck, 0) + np.maximum(ck - cU, 0), initial=0.0)),
                        "grad_evals": grad_evals(prob), **counts_snapshot(prob)})
        if store_x:
            history[-1]["x"] = x.copy()
        if verbose:
            print(f"Iter {k:4d} | f = {fk:.8e} | KKT = {kkt:.3e} | ||c_viol|| = {initial_constraint:.3e} | "
                  f"||p|| = {np.linalg.norm(pk):.3e} | rho = {rho:.3e} | Delta = {Delta:.3e} | Accepted = {accepted}")
        if Delta <= 1e-12:
            status = "small_trust_region"
            break
        zero_steps = zero_steps + 1 if np.linalg.norm(pk) == 0.0 else 0
        if zero_steps >= 5:                            # the QP keeps returning p = 0 without reaching the tolerance
            status = "stalled"
            break
    return {"x": x, "f": get_fg_val(prob, x), "success": status == "optimal", "status": status,
            "iterations": len(history), "E": kkt, "multipliers": lam, "history": history}
