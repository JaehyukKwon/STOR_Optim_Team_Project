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


class CountingProblem:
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
    return getattr(prob, "counts", {}).get("grad", 0)


def budget_left(prob, max_grad_evals):
    return np.inf if max_grad_evals is None else max_grad_evals - grad_evals(prob)

# Utility functions
def vec(x):
    return np.asarray(x, dtype=float).reshape(-1)


def dense(A):
    if issparse(A):
        return A.toarray()
    return np.asarray(A, dtype=float)


def get_bound(pb, name, n):
    value = getattr(pb, name, None)

    if value is None:
        return np.full(n, np.nan)

    return vec(value)


def finite_bound(b):
    return np.isfinite(b) & (np.abs(b) < 1e19)

def constraint_violation(c, cl, cu):
    """
    Calculate violation of general constraints:
        cl <= c(x) <= cu
    """
    violation = np.maximum(cl - c, 0.0)
    violation += np.maximum(c - cu, 0.0)

    return np.linalg.norm(violation)

# Load and validate an S2MPJ problem
def load_s2mpj_problem(problem_name, args=None, bound_tol=1e-10):
    module = importlib.import_module(problem_name)
    problem_class = CountingProblem(getattr(module, problem_name)()) 
    if args is None:
        args = []
    prob = problem_class(*args)
    x0 = vec(prob.x0)
    n = len(x0)
    # Check variable bounds
    xl = get_bound(prob, 'xlower', n)
    xu = get_bound(prob, 'xupper', n)
    if np.any(finite_bound(xl)) or np.any(finite_bound(xu)):
        raise ValueError("This SQP implementation does not handle ""finite variable bounds.")
    # Check constraint bounds
    cl = get_bound(prob, 'clower', len(vec(prob.cx(x0))))
    cu = get_bound(prob, 'cupper', len(vec(prob.cx(x0))))
    finite_l = finite_bound(cl)
    finite_u = finite_bound(cu)
    equality = (finite_l & finite_u & (np.abs(cl - cu) <= bound_tol))
    if not np.all(equality):
        raise ValueError(
            "This implementation requires all constraints "
            "to be equality constraints.")
    return prob, x0, cl

# Normal step
def normal_step(A, c, Delta, xi=0.8):
    n = A.shape[1]
    radius = xi * Delta
    v = -np.linalg.lstsq(A, c, rcond=None)[0]
    if np.linalg.norm(v) <= radius:
        return v
    ATA = A.T @ A
    rhs = -A.T @ c
    def solve(lam):
        return np.linalg.solve(ATA + lam * np.eye(n), rhs)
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


# Projection onto null space of constraint Jacobian
def project_null(y, A):
    if A.shape[0] == 0:
        return y.copy()
    return y - A.T @ np.linalg.lstsq(A @ A.T, A @ y, rcond=None)[0]


# Projected conjugate gradient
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


# Byrd-Omojokun Trust-Region SQP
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
        #Evaluate objective, gradient, constraints
        fk, gk = prob.fgx(x)
        fk = float(np.asarray(fk).reshape(-1)[0])
        gk = vec(gk)
        c_raw, A_raw = prob.cJx(x)
        ck = vec(c_raw) - cl
        Ak = dense(A_raw)
        # Multiplier estimates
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
        # Convergence test
        if stationarity < epsilon and feasibility < epsilon:
            return {
                'x': x,
                'success': True,
                'iterations': k,
                'multipliers': lam,
                'history': history
            }
        # Normal step 
        v = normal_step(Ak, ck, Delta)
        y_s2mpj = -lam
        _, _, H_raw = prob.LgHxy(x, y_s2mpj)
        Bk = dense(H_raw)
        Bk = 0.5 * (Bk + Bk.T)
        # Tangential step 
        pk = projected_cg(
            gk, Bk, Ak, v, Delta
        )
        # Penalty parameter
        model_constraint = np.linalg.norm(ck + Ak @ pk)
        initial_constraint = np.linalg.norm(ck)
        constraint_reduction = (initial_constraint - model_constraint)
        quadratic_change = (gk @ pk + 0.5 * pk @ Bk @ pk)
        if constraint_reduction > 1e-12:
            mu_required = max(0.0,quadratic_change /(0.9 * constraint_reduction))
            mu = max(mu, 1.1 * mu_required)
        # Actual and predicted reduction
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
        # Trust-region update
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
    # Initialize
    x = vec(prob.x0)
    n = len(x)
    # Variable bounds
    xL = get_bound(prob, ["xlower", "xL", "xl"], n, -np.inf)
    xU = get_bound(prob, ["xupper", "xU", "xu"], n, np.inf)
    # Constraint bounds
    c = vec(prob.cx(x))
    m = len(c)
    cL = get_bound(prob, ["clower", "cL", "cl"], m, -np.inf)
    cU = get_bound(prob, ["cupper", "cU", "cu"], m, np.inf)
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
    # Main SQP iteration
    for k in range(maxit):
        if budget_left(prob, max_grad_evals) <= 0:   
            break
        # Current objective and gradient
        fk, gk = get_fg(prob, x)
        # Current constraints and Jacobian
        ck = vec(prob.cx(x))
        if m > 0:
            _, Ak = prob.cJx(x)  
            if hasattr(Ak, "toarray"):
                Ak = Ak.toarray()
            Ak = np.asarray(Ak, dtype=float).reshape(m, n)
        # Construct and solve IQP subproblem
        def qp_objective(p):
            return gk @ p + 0.5 * p @ Bk @ p
        def qp_gradient(p):
            return gk + Bk @ p
        qp_constraints = []
        if m > 0:
            linear_constraint = LinearConstraint(Ak,cL - ck,cU - ck)
            qp_constraints.append(linear_constraint)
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
        # Calculate predicted constraint reduction
        initial_constraint = constraint_violation(ck, cL, cU)
        if m > 0:
            model_c = ck + Ak @ pk
        else:
            model_c = ck
        model_constraint = constraint_violation(model_c, cL, cU)
        constraint_reduction = (initial_constraint - model_constraint)
        # Calculate quadratic objective change
        quadratic_change = (gk @ pk + 0.5 * pk @ Bk @ pk)
        # Update penalty parameter
        if constraint_reduction > 1e-12:
            mu_required = max(0.0,quadratic_change /(0.9 * constraint_reduction))
            mu = max(mu, 1.1 * mu_required)
        # Merit function
        def merit(z):
            fz = float(np.asarray(prob.fx(z)).reshape(-1)[0])
            cz = vec(prob.cx(z))
            violation = constraint_violation(cz, cL, cU)
            return fz + mu * violation
        # Actual and predicted reduction
        actual_reduction = (merit(x) - merit(x + pk))
        predicted_reduction = (-quadratic_change + mu * constraint_reduction)
        if predicted_reduction > 1e-14:
            rho = actual_reduction / predicted_reduction
        else:
            rho = -np.inf
        # Accept or reject the step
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
        # Record iteration information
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
        # Convergence check
        if (current_violation <= tol and np.linalg.norm(pk) <= tol * (1.0 + np.linalg.norm(x))):
            if verbose:
                print("Convergence achieved.")
            break
        if Delta <= 1e-12:
            if verbose:
                print("Trust-region radius became too small.")
            break
    # Return results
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