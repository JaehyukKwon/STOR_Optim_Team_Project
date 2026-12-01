# Default options

Values used by `run_experiments.py` (also the defaults of the solver functions in `alg/`).

## Common to all algorithms
| Option | Value | Notes |
|---|---|---|
| Optimality tolerance | 1e-6 | stationarity, feasibility and complementarity each <= tol, max norm |
| Iteration limit | 1e4 | SQP and IPM iterations; QP/AL: 50 outer iterations (see below) |
| Evaluation limit | 1e5 | objective-gradient evaluations per run (function values are not limited) |
| Starting point | S2MPJ `x0` | IPM: moved 1e-2 inside finite bounds; slacks s0 = max(c_I(x0), 1e-2) |
| Result check | independent KKT check at the returned point | `verified` if <= 10 x tol (bounded least-squares multipliers) |

## Quadratic penalty (Framework 17.1) and augmented Lagrangian (Alg. 17.4)
| Option | QP | AL (TR) | AL (L-BFGS-B) |
|---|---|---|---|
| Outer iteration limit | 50 | 50 | 50 |
| Initial penalty mu0 | 1 | 10 | 10 |
| Penalty increase factor | 10 | 10 | 10 |
| Penalty cap mu_max | 1e8 | 1e4 | 1e4 |
| Subproblem tolerance | max(tol, 1/mu_k) | omega0 = 1/mu0, omega_{k+1} = omega_k / mu_k | same as AL (TR) |
| Feasibility schedule | - | eta0 = mu0^-0.1, eta_{k+1} = eta_k / mu_k^0.9 | same as AL (TR) |
| Inequalities / bounds | penalty on min(c_I, 0) | closed form (17.65) | slacks + bounds kept exactly (17.50) |
| Inner solver | CG-Steihaug TR | CG-Steihaug TR | L-BFGS-B, 10 memory pairs |
| Inner work limit per subproblem | 1000 | 1000 | 1000 function evaluations |

## Trust-region inner solver (QP and AL)
| Option | Value |
|---|---|
| Initial radius Delta0 | 1 |
| Maximum radius | 1000 |
| Step acceptance eta | 0.1 |
| Radius update | x0.25 if rho < 0.25; x2 (up to the maximum) if rho > 0.75 and the step reaches the boundary |
| CG stopping | relative residual 0.1, negative curvature, or boundary |
| Stop | gradient <= subproblem tolerance, work limit, or Delta <= 1e-15 max(1, norm(x)) |

## SQP
| Option | Byrd-Omojokun (equality) | IQP (general) |
|---|---|---|
| Hessian | exact Hessian of the Lagrangian | damped BFGS on the Lagrangian gradient, B0 = I |
| Initial radius Delta0 | 1 (2-norm) | 1 (max norm), maximum 100 |
| Step acceptance eta / shrink factor | 0.1 / 0.5 | 0.1 / 0.5 |
| Initial merit penalty | 1 | 10 |
| Penalty update | (18.35), rho = 0.1 | (18.35), rho = 0.1 |
| Normal step fraction xi | 0.8 | - |
| QP solver | projected CG (tangential step) | SLSQP (<= 200 its) + exact EQP solve on its active set |
| Safeguards | stop if Delta <= 1e-12 | constraint relaxation, second-order correction, stop after 5 zero steps or Delta <= 1e-12 |

## Interior point (Alg. 19.2)
| Option | Merit | Filter |
|---|---|---|
| Initial barrier mu0 | 1 | 1 |
| Barrier decrease | mu <- 0.2 mu once E(x,s,y,z; mu) <= mu | same |
| Fraction to the boundary tau | 0.995 | 0.995 |
| Armijo constant | 1e-4 | 1e-4 |
| Merit penalty | nu0 = 1, updated by (18.36) with rho = 0.1 | - |
| Filter constants | - | gamma_theta = gamma_phi = 1e-5, s_theta = 1.1, s_phi = 2.3, theta_max = 1e4 max(1, theta0) |
| Inertia correction | delta = 1e-4, then x10; gamma = 1e-8 | same |
| Linear algebra | reduced KKT system (p_s, p_z eliminated), LDL^T | same |
| Backtracking | halve alpha, at most 60 trials | same (no feasibility restoration) |

Origin of the values: the IPM constants (tau, Armijo, filter) and the AL schedule are textbook /
IPOPT defaults kept after testing; the penalty caps, the factor 10 and the IQP initial penalty were
chosen from our test runs.
