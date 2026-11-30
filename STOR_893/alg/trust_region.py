

import numpy as np

# Basic Trust-Region method (based on Algorithm 4.1 of Numerical Optimization)
def TR_Cauchy(prob, x0, epsilon, delta_hat, delta0, eta, maxit):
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

        gTHg = g.T @ prob.fHxv(x, g)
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
        denom = -g.T @ p - .5 * gTHg * (tau*delta / ng)**2 # for efficiency, we reuse gTHg 
        rho = numer / denom if (denom > 0 and np.isfinite(numer)) else -np.inf  # guard against 0/NaN model decrease

        if rho < .25:
            delta = .25 * delta
        elif rho > .75 and np.abs(np.linalg.norm(p) - delta) < 1e-8: 
            # Just for numerical issue
            delta = min(2*delta, delta_hat)
        # else: 
        #     delta = delta # unnecessary for coding

        if rho > eta:
            x = x + p

            # Only update f(x), g(x), H(x) if we take an actual step
            f, g = prob.fgx(x)
            ng = np.linalg.norm(g)

            cnt += 1

    return x, its, cnt

# CG-Steihaug TR method (based on Algorithm 7.2 of Numerical Optimization)
def TR_CG(prob, x0, epsilon, rho_cg, delta_hat, delta0, eta, maxit):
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


        # CG-Steihaug method
        eps = rho_cg * ng
        z = np.zeros_like(x)
        r = g.copy()
        d = -r
        nr = np.linalg.norm(r)
        if nr <= eps:
            p = z
        else: 
            for j in range(len(x)):
                Hd = prob.fHxv(x, d)
                cnt += 1
                dTHd = d.T @ Hd

                if dTHd <= 0:
                    dTd = d.T @ d
                    zTd = z.T @ d
                    tau = (-zTd + np.sqrt((zTd)**2 + dTd  * (delta**2 - np.linalg.norm(z)**2))) / dTd
                    p = z + tau * d
                    break

                alpha = nr**2 / dTHd
                z_new = z + alpha * d
                if np.linalg.norm(z_new) >= delta:
                    dTd = d.T @ d
                    zTd = z.T @ d
                    tau = (-zTd + np.sqrt((zTd)**2 + dTd  * (delta**2 - np.linalg.norm(z)**2))) / dTd
                    p = z + tau * d
                    break
                r_new = r + alpha * Hd
                nr_new = np.linalg.norm(r_new)

                if nr_new <= eps:
                    p = z_new
                    break
                beta = nr_new**2 / nr**2
                d = -r_new + beta * d

                r = r_new
                nr = nr_new
                z = z_new
            else:  # CG ran len(x) iterations without breaking
                p = z

        # compute rho
        numer = f - prob.fx(x + p)

        Hp = prob.fHxv(x, p)
        cnt += 1
        denom = -g.T @ p - 0.5 * p.T @ Hp        
        rho = numer / denom if (denom > 0 and np.isfinite(numer)) else -np.inf  # guard against 0/NaN model decrease

        if rho < .25:
            delta = .25 * delta
        elif rho > .75 and np.abs(np.linalg.norm(p) - delta) < 1e-8: 
            # Just for numerical issue
            delta = min(2*delta, delta_hat)
        # else: 
        #     delta = delta # unnecessary for coding

        if rho > eta:
            x = x + p

            # Only update f(x), g(x), H(x) if we take an actual step
            f, g = prob.fgx(x)
            ng = np.linalg.norm(g)

            cnt += 1

    return x, its, cnt
    