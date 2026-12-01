import numpy as np

# Both solvers accept an optional `log` list. If given, one dict per TR iteration is appended:
#   delta      trust-region radius used for this step
#   p_norm     ||p|| of the proposed step;  boundary: True if p hits the TR boundary
#   rho        actual / predicted reduction (ared / pred);  accepted: rho > eta
#   step_norm  ||x_{k+1} - x_k||  (= p_norm if accepted, 0 otherwise)
#   ng         ||g|| at the current x;  cnt: cumulative work (gradients + Hessian-vector products)
#   x          current x (only if store_x=True)
# Both stop early when delta <= 1e-15 max(1, ||x||): steps that small are lost to round-off
# (this happens with large penalty parameters, where rho becomes pure noise).
# TR_CG also logs cg_iters and cg_exit ('converged', 'boundary', 'neg_curvature', 'max_iter', 'zero').


# Basic Trust-Region method (based on Algorithm 4.1 of Numerical Optimization)
def TR_Cauchy(prob, x0, epsilon, delta_hat, delta0, eta, maxit, log=None, store_x=False):
    cnt = 0
    x = x0
    delta = delta0

    f, g = prob.fgx(x)
    ng = np.linalg.norm(g)
    cnt += 1
    gTHg = None                                        # recomputed only after x changes

    for its in range(maxit):
        if cnt >= maxit:
            break

        if ng <= epsilon:
            return x, its, cnt
        if delta <= 1e-15 * max(1.0, np.linalg.norm(x)):   # no representable progress left
            break

        if gTHg is None:
            gTHg = (g.T @ prob.fHxv(x, g)).item()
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
        denom = (-g.T @ p).item() - .5 * gTHg * (tau*delta / ng)**2   # for efficiency, we reuse gTHg
        rho = numer / denom if (denom > 0 and np.isfinite(numer)) else -np.inf  # guard against 0/NaN model decrease

        delta_used = delta
        if rho < .25:
            delta = .25 * delta
        elif rho > .75 and np.abs(np.linalg.norm(p) - delta) < 1e-8:
            # Just for numerical issue
            delta = min(2*delta, delta_hat)

        accepted = rho > eta
        if log is not None:
            entry = dict(iter=its, delta=delta_used, p_norm=tau * delta_used, boundary=(tau == 1),
                         rho=float(rho), ared=float(numer), pred=float(denom), accepted=bool(accepted),
                         step_norm=tau * delta_used if accepted else 0.0, ng=float(ng), cnt=cnt)
            if store_x:
                entry['x'] = np.array(x).reshape(-1).copy()
            log.append(entry)

        if accepted:
            x = x + p

            # Only update f(x), g(x), H(x) if we take an actual step
            f, g = prob.fgx(x)
            ng = np.linalg.norm(g)
            gTHg = None

            cnt += 1

    return x, its, cnt

# CG-Steihaug TR method (based on Algorithm 7.2 of Numerical Optimization)
def TR_CG(prob, x0, epsilon, rho_cg, delta_hat, delta0, eta, maxit, log=None, store_x=False):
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
        if delta <= 1e-15 * max(1.0, np.linalg.norm(x)):   # no representable progress left
            break

        # CG-Steihaug method
        eps = rho_cg * ng
        z = np.zeros_like(x)
        r = g.copy()
        d = -r
        nr = np.linalg.norm(r)
        cg_iters, cg_exit = 0, 'zero'
        if nr <= eps:
            p = z
        else:
            for j in range(len(x)):
                cg_iters = j + 1
                Hd = prob.fHxv(x, d)
                cnt += 1
                dTHd = (d.T @ Hd).item()

                if dTHd <= 0:
                    dTd = (d.T @ d).item()
                    zTd = (z.T @ d).item()
                    tau = (-zTd + np.sqrt((zTd)**2 + dTd * (delta**2 - np.linalg.norm(z)**2))) / dTd
                    p = z + tau * d
                    cg_exit = 'neg_curvature'
                    break

                alpha = nr**2 / dTHd
                z_new = z + alpha * d
                if np.linalg.norm(z_new) >= delta:
                    dTd = (d.T @ d).item()
                    zTd = (z.T @ d).item()
                    tau = (-zTd + np.sqrt((zTd)**2 + dTd * (delta**2 - np.linalg.norm(z)**2))) / dTd
                    p = z + tau * d
                    cg_exit = 'boundary'
                    break
                r_new = r + alpha * Hd
                nr_new = np.linalg.norm(r_new)

                if nr_new <= eps:
                    p = z_new
                    cg_exit = 'converged'
                    break
                beta = nr_new**2 / nr**2
                d = -r_new + beta * d

                r = r_new
                nr = nr_new
                z = z_new
            else:  # CG ran len(x) iterations without breaking
                p = z
                cg_exit = 'max_iter'

        # compute rho
        numer = f - prob.fx(x + p)

        Hp = prob.fHxv(x, p)
        cnt += 1
        denom = (-g.T @ p - 0.5 * p.T @ Hp).item()
        rho = numer / denom if (denom > 0 and np.isfinite(numer)) else -np.inf  # guard against 0/NaN model decrease

        delta_used, p_norm = delta, np.linalg.norm(p)
        if rho < .25:
            delta = .25 * delta
        elif rho > .75 and np.abs(p_norm - delta) < 1e-8:
            # Just for numerical issue
            delta = min(2*delta, delta_hat)

        accepted = rho > eta
        if log is not None:
            entry = dict(iter=its, delta=delta_used, p_norm=float(p_norm),
                         boundary=cg_exit in ('boundary', 'neg_curvature'),
                         rho=float(rho), ared=float(numer), pred=float(denom), accepted=bool(accepted),
                         step_norm=float(p_norm) if accepted else 0.0, ng=float(ng), cnt=cnt,
                         cg_iters=cg_iters, cg_exit=cg_exit)
            if store_x:
                entry['x'] = np.array(x).reshape(-1).copy()
            log.append(entry)

        if accepted:
            x = x + p

            # Only update f(x), g(x), H(x) if we take an actual step
            f, g = prob.fgx(x)
            ng = np.linalg.norm(g)

            cnt += 1

    return x, its, cnt
