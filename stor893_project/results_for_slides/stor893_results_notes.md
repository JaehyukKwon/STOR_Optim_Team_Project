# STOR 893 Final Project — Implementation, Experiments and Findings (working notes)

*Draft for the report and slides. Numbers come from `results_digest/digest.md` and the `analysis/` folders of `results_v2_E1` (CUTEst), `results_v2_E2_circle` (MARATOS) and `results_v2_E3` (toy QPs). Every count uses the KKT re-check (`tools/reverify.py`). Items marked **[TODO]** need a decision or a check by the team.*

---

## 0. One-paragraph summary

We implemented seven solvers that cover the eight required algorithms and ran them on 90 CUTEst problems (via S2MPJ) and 144 controlled convex QPs.

- **Equality constraints:** Byrd–Omojokun SQP is the method of choice. It verified 27 of 30 problems at a median of 5.5 gradient evaluations and solved every toy problem up to κ = 10⁶.
- **Inequality constraints:** the merit-function interior-point method is the method of choice. It verified 81 of 90 problems overall and 28 of 30 inequality problems, at about 15 gradients, and solved all 144 toy problems.
- **Step sizes:** step length is set by the *type* of method: Newton-type steps (SQP, IPM) are 10³–10⁴ times longer than the inner steps of penalty and AL methods. How much the steps shrink is set by *conditioning*, not by the number of constraints. Penalty methods fail when their steps become too short for the evaluation budget.

---

## 1. Implementation details beyond the textbook algorithms

### Common interface
- **One reformulation for every solver.** Every S2MPJ problem is rewritten as c_E(x) = 0, c_I(x) ≥ 0, where each finite bound on c or x becomes a row of c_I. Equality rows are those with `clower == cupper`.
- **Same stopping rule everywhere.** Stationarity, feasibility and complementarity must each be ≤ 10⁻⁶ in the max-norm. Inner tolerances (the trust-region gradient test, the AL η-test) stay in the 2-norm, as in the book.
- **Counting wrapper.** A wrapper counts f, ∇f, c, J and Hessian evaluations. It enforces the limits: 10⁴ iterations, 10⁵ gradient evaluations, and a 1800 s wall-clock limit per run.
- **Independent KKT check.** After every run, the multipliers are recomputed at the returned point by a bounded least-squares problem over *all* constraints. Each inequality multiplier is penalized by its slack, so stationarity and complementarity are fitted together. A run is "verified" if this KKT error is ≤ 10⁻⁵.
  - This matters because each solver's own stopping test uses its own multiplier estimate. For the quadratic penalty method, that estimate (λ ≈ −μc) is often too rough to certify a point that *is* optimal.
  - **Lesson learned:** our first checker forced the multipliers of slightly inactive constraints to zero. That marked 25 of 144 correct IPM solutions as failures. The current checker fixes this.

### Quadratic penalty and augmented Lagrangian (Ch. 17)
- **One code path for both.** The quadratic penalty method is the AL method with λ ≡ 0.
- **Inequalities in the AL** use the closed-form ψ of (17.65), so no slack variables are added.
- **Inner solver:** trust region with CG-Steihaug (Alg. 7.2); a Cauchy-point version is also available.
- **Penalty schedules:**
  - Quadratic penalty: μ₀ = 1, μ × 10 per outer iteration, capped at 10⁸.
  - AL: μ₀ = 10, capped at 10⁴, with the ω/η schedule of Alg. 17.4.
  - Both stop after at most 50 outer iterations.
- **Extra variant: AL + L-BFGS-B.** This uses the bound-constrained AL with slacks (17.50) and SciPy's L-BFGS-B. Its line search is internal, so it never reports a rejected step.

### SQP (Ch. 18)
- **Byrd–Omojokun (Alg. 18.4)**, for equality constraints only:
  - exact Hessian of the Lagrangian;
  - normal step plus a tangential step by projected CG;
  - penalty update (18.35);
  - stops when the trust radius falls below 10⁻¹².
- **IQP SQP**, for general constraints. Several safeguards were needed in practice:
  - **QP subproblem:** solved with SLSQP, with the objective rescaled by 1/(‖g‖∞·range). Without the rescaling, SLSQP's absolute tolerance returned p = 0.
  - **Exact EQP solve** on the active set that SLSQP identifies, to remove SLSQP's inexactness.
  - **Constraint relaxation** (N&W §18.5) when the linearized constraints are inconsistent.
  - **Second-order correction** (Alg. 15.2) against the Maratos effect. The multipliers are taken from the QP *before* the correction.
  - **Damped BFGS** (18.13) on the gradient of the Lagrangian.
  - **Stall detection:** stop after 5 consecutive zero steps.

### Interior point (Ch. 19, Alg. 19.2)
- **Linear algebra:** the primal-dual system (19.12) is solved in reduced form (p_s and p_z eliminated) with an LDLᵀ factorization (`scipy.linalg.ldl`).
  - The inertia is checked through Sylvester's law, which is equivalent to (19.24). If the inertia is wrong, a δI shift is added.
  - The block-diagonal D returned by `ldl` is *not* permuted. Permuting it was a bug, caught by a residual test.
- **Step:** fraction to the boundary (19.9) with τ = 0.995. Separate step lengths α_s (primal) and α_z (dual); y is updated with α_z, as in the book.
- **Merit variant:** merit function (19.26), penalty parameter ν updated by (18.36).
- **Filter variant:** filter with the Wächter–Biegler switching condition. There is no feasibility restoration, so a fully dominated trial ends the run as `line_search_failure`.
- **Barrier update:** μ ← 0.2μ once E(·; μ) ≤ μ.

### Logging for the step-size study
- **Every step attempt is logged, accepted or rejected.** The log holds:
  - the step norm and the trust radius or α;
  - ared, pred and ρ;
  - the KKT error before the step;
  - for IPM: the fraction-to-boundary α_max, the number of backtracks, and the state at each rejection;
  - for IQP SQP: whether a second-order correction was used.
- **Inner and outer iterations are logged separately** for the quadratic penalty and AL methods.

---

## 2. Experimental setup

| | Purpose | Problems | Runs |
|---|---|---|---|
| **E1** | Main comparison on CUTEst | 30 equality + 30 equality-with-bounds + 30 inequality | 570 |
| **E2** | Rejections near a solution (Maratos effect) | MARATOS, started on the constraint circle | 7 |
| **E3** | Controlled study of conditioning and constraint ratio | 144 toy QPs | 912 |

Runs were on UNC Longleaf (Intel Xeon E5-2680 v3), with 8 single-threaded workers (BLAS threads = 1) and Python 3.12.4, NumPy 2.5.5, SciPy 1.18.1. CPU time is process time, not wall time.

### How the CUTEst problems were selected (`tools/select_problems.py`)
- **Pool:** the course's problem lists (74 equality, 122 equality-with-bounds, 247 inequality), each profiled once for n and m.
- **Size filter:** n ≤ 200 and n + m ≤ 500, so that dense linear algebra runs in reasonable time.
- **Diversity:** at most 3 problems per family (the alphabetic name prefix, e.g. HS, ORTH…). Picks go round-robin over three m/n bins (≤ 0.25, ≤ 0.75, > 0.75), preferring families not yet used and then smaller n.
- **Always included** for continuity with the homework and tests: HS6, HS7, HS35, HS43, HS71, and MARATOS.
- **Result:** 30 problems per set, with n from 1 to 103 and m from 1 to 101.
- **Caveat:** these are small, dense problems, so our conclusions are about robustness and step behaviour, not large-scale efficiency.

### Why MARATOS
- MARATOS is the textbook problem behind the **Maratos effect** (N&W Example 15.4). Near a solution, a full SQP step can *increase* a nonsmooth merit function, so a merit-based method rejects good steps and loses fast local convergence.
- This tests directly our question of *where* steps are rejected. It also separates the two SQP variants: Byrd–Omojokun has no second-order correction, while IQP SQP does.
- The CUTEst start (1.1, 0.1) lies off the constraint circle, so every method converged without the effect. We therefore restarted from a point on the circle, (cos 0.3, sin 0.3), using the new `--x0` option.
- **Outcome:** the effect is mild with the real S2MPJ formulation.
  - Byrd–Omojokun: 5 iterations, 1 rejected step.
  - IQP SQP: 3 iterations, using 1 second-order correction.
  - IPM merit: 4 iterations, 1 rejection. IPM filter: 4 iterations, no rejections.
- An earlier estimate of "36 iterations / 19 rejections" came from a mock model that differs from the real problem. Do not quote it.
- **[TODO]** Either present MARATOS as "a second-order correction saves an iteration", or try a start closer to the solution (e.g. angle 0.02).

### How the toy problems are generated (`alg/toy_problems.py`)
- **Problem:** min ½xᵀQx + bᵀx, with Q = U diag(logspace(0, log₁₀κ, n)) Uᵀ (U a random orthogonal matrix) and b ~ N(0, I).
  - b is not scaled with κ, so the gradient scale stays O(1). This keeps conditioning separate from scale.
- **Feasible point:** a point x_f is built in, so every instance is feasible. The start is x_f + N(0, I), which is infeasible.
- **Three kinds:**
  - `eq`: m linear equalities Ax = Ax_f.
  - `eqb`: the same equalities plus the bounds x_f ± 0.5.
  - `ineq`: m linear inequalities, half of them active at x_f, plus a ball constraint ‖x‖² ≤ 4.
- **Grid:** n = 20; m/n ∈ {0.1, 0.25, 0.5, 0.75}; κ ∈ {1, 10², 10⁴, 10⁶}; 3 seeds. That gives 3 × 4 × 4 × 3 = 144 problems.
- **Why:** on CUTEst, conditioning, constraint count and nonconvexity all change together. The toy set changes one factor at a time. Because every toy problem is convex, its KKT point is the global minimum.

---

## 3. Performance comparison

### Robustness (E1, verified of 30)
| Solver | eq | eq + bounds | ineq | Total |
|---|---|---|---|---|
| Quadratic penalty | 25 | 25 | 25 | 75 / 90 |
| Augmented Lagrangian | **28** | 26 | 26 | 80 / 90 |
| AL + L-BFGS-B | 25 | 26 | 27 | 78 / 90 |
| Byrd–Omojokun SQP | 27 | – | – | 27 / 30 |
| IQP SQP | 18 | 22 | 24 | 64 / 90 |
| IPM, merit | 26 | **27** | **28** | **81 / 90** |
| IPM, filter | 26 | 26 | 25 | 77 / 90 |

### Cost (median over problems that *every* method verified on that set)
| Set | SQP | IPM | AL | Quadratic penalty | AL + L-BFGS-B |
|---|---|---|---|---|---|
| eq (12 common) | 5.5–7 grads | 7 | 27 | 40.5 | 79.5 |
| eq + bounds (19 common) | 9 (IQP) | 15 | 24 | 36 | 68 |
| ineq (19 common) | 8 (IQP) | 15 | 25 | 43 | 71 |

- **SQP and IPM need 2–10× fewer gradients** than penalty and AL methods.
- **The CPU gap is smaller:** each IPM step factors a KKT matrix, while L-BFGS-B iterations are cheap. Medians are 0.06–0.27 s for SQP/IPM and 0.23–0.44 s for penalty/AL.
- The per-set performance profiles (`perf_profile_grad.png`) show the same picture:
  - IPM leads at small τ;
  - AL catches up by τ ≈ 10 on equality problems;
  - IQP SQP is best at τ = 1 on inequality problems (0.73), but flattens out early.

### Other results worth reporting
- **The solver's own test and the independent check disagree in 34 runs.** All of these are runs the solver called failures but that were in fact at a KKT point.
  - Most are quadratic penalty or L-BFGS-B AL runs that hit the 50-outer-iteration cap at a point the check verified.
  - So **the 50-outer-iteration cap, not convergence, is often what stops the penalty methods**, together with their crude multiplier estimates.
- **How runs end differs by method:**

  | Solver | Main way it stops without success |
  |---|---|
  | Quadratic penalty, AL, AL + L-BFGS-B | outer-iteration cap |
  | IQP SQP | stalls (20) or trust region shrinks below 10⁻¹² (8) |
  | IPM merit | timeout (8) |
  | IPM filter | line-search failure (12) |

- **Local minima.** Verified runs sometimes end at a worse KKT point than the best one found.
  - EIGENB2: five methods stop at f = 2, while the best is ≈ 0.
  - TRYmB: four methods stop at f = 1, while the best is ≈ 0.
  - DIXCHLNG: three methods stop at f ≈ 2472, while the best is ≈ 0.
  - These are legitimate KKT points (local minima or saddle points). We count them as solved but should mention them.
- **Conditioning (E3, share verified by κ = 1 / 10² / 10⁴ / 10⁶):**
  - IPM merit and filter, and Byrd–Omojokun SQP: 1.0 at every κ.
  - AL: 1 / 1 / 0.94 / 0.64.
  - Quadratic penalty: 1 / 1 / 0.94 / 0.25.
  - AL + L-BFGS-B: 1 / 1 / 0.94 / 0.
  - IQP SQP: 1 / 0.53 / 0.33 / 0.14. This collapse comes from SLSQP's absolute tolerances on badly scaled QPs, not from SQP itself.
- **Constraint ratio m/n (E3):** a weak effect. Only the quadratic penalty method shows a trend (0.92 → 0.69 as m/n goes from 0.1 to 0.75).

### Algorithms of choice
- **Equality: Byrd–Omojokun SQP.** It is the cheapest (5.5 gradients) and unaffected by conditioning. AL solves one more CUTEst problem (28 vs 27) at about five times the cost, so AL is the robust fallback.
- **Inequality: IPM with a merit function.** It is the most robust overall and on inequality problems, solved all toy problems, and needs about 15 gradients. The filter variant takes longer steps but gives up more often.
- **[TODO]** The team should agree on the wording, e.g. whether "robust fallback = AL" goes into the recommendation.

---

## 4. Step-size analysis

**Metrics** (see `analysis/analyze.py`):
- **Normalized step** = ‖x_{k+1} − x_k‖ / ‖x_final − x_0‖, the share of the total distance covered by one step.
- **Path length per gradient** = Σ‖accepted steps‖ / number of gradient evaluations (the proposal's "average step per gradient evaluation").
- **Rejection rate:** reported as the median over solved runs, so that a few runaway runs do not dominate the pooled numbers.

### 4.1 Two regimes of step length
| | SQP / IPM | Quadratic penalty / AL |
|---|---|---|
| Path per gradient, CUTEst | 0.28–0.33 | 0.04–0.12 |
| Path per gradient, toy | 0.49–1.31 | 0.03–0.11 |
| Median normalized step, toy | 1.5 % (IPM, IQP SQP), 41 % (Byrd–Omojokun) | 0.0006–0.007 % |

- Newton steps on the KKT system reach the solution in a few long moves.
- The penalty and AL methods instead re-solve a changing subproblem with many short trust-region or line-search steps. Their Hessian ∇²f + μJᵀJ becomes worse conditioned as μ grows, so the inner steps shrink.
- AL steps are about 3× longer than quadratic penalty steps, because the multiplier estimate keeps μ bounded (μ ≤ 10⁴ vs 10⁸).

### 4.2 Conditioning shrinks steps, and short steps explain the failures
- **What the data shows** (`toy_kappa.png`, bottom row):
  - For quadratic penalty and AL, the median step falls from about 10⁻⁴ to 10⁻⁶ as κ grows, and the share verified collapses at the same κ.
  - For IPM and Byrd–Omojokun SQP, the steps stay flat or shrink gently, and every problem is still solved.
- **Budget argument:** if a typical step covers 10⁻⁵ of the distance, the method needs at least 10⁵ steps, which is already the whole gradient budget.
- So the failures of penalty methods are a **mismatch between step length and budget**, not a failure of the algorithm's logic.

### 4.3 The number of constraints barely matters
- In `step_vs_ratio.png` (E3), the cloud of points for each method sits at the same height for every m/n from 0.1 to 0.75.
- The gap between method families (about three orders of magnitude) dominates any trend in m/n.
- In this range (n = 20, m/n ≤ 0.75), **conditioning, not constraint count, drives step size.**
- **[TODO]** State the limits: n is small, and m/n does not go above 1 for the equality kinds.

### 4.4 Where steps are rejected (`rejections_vs_kkt.png`)
Median rejection rate per solved run on CUTEst: quadratic penalty 25 %, Byrd–Omojokun 15 %, AL 10 %, IPM merit 7 %, IQP SQP 3 %, IPM filter 0.8 %.

- **Newton-type methods** reject early, while the KKT error is large, and accept nearly every step near the solution. IQP SQP and IPM filter show this on CUTEst, and both IPM variants on the toy QPs. This matches the theory: full steps are accepted locally.
- **Quadratic penalty and AL** do the opposite: rejections *increase* near the solution (toy: AL up to about 80 %, quadratic penalty about 50 %), as μ grows and the subproblem becomes ill-conditioned.
- **IPM merit on CUTEst** rejects most in the middle phase (KKT error 10¹ to 10⁻², up to 84 %), but almost never on the convex toy QPs. Merit-function rejections therefore appear to come from nonconvexity and nonlinear constraints, not from the barrier itself.
- **Pooled vs. per-run.** Pooled over all attempts, IPM merit rejects 75 %, but the per-run median is only 7 %. A few runs backtrack hundreds of times, and these end as the 8 timeouts.

### 4.5 Rejections near the solution may be roundoff
- On toy QPs, Byrd–Omojokun SQP rejects about 97 % of its attempts near KKT error 10⁻⁴·⁵, yet solves all 48 problems.
- For a QP with linear constraints and an exact Hessian, the SQP step is exact. Near the solution, ared and pred are both tiny, so ρ = ared/pred is dominated by roundoff.
- These are **numerical rejections, not Maratos-type rejections**. A ρ test with a safeguard for tiny pred would avoid them.
- **[TODO]** Confirm by checking `pred` at those rejections (expected ≈ 10⁻¹²) in the `_history.csv` files.

### 4.6 Merit vs. filter: same direction, different step lengths
- **Same:** both IPM variants use the same Newton direction, and the fraction-to-the-boundary rule cuts the step equally often (11 % of accepted steps on toy problems). The boundary rarely limits the step.
- **Different:** acceptance. On CUTEst, the filter accepts the full step α = 1 in 90 % of iterations, the merit function in 48 %. The filter therefore travels farther per gradient (0.33 vs 0.28).
- **Trade-off:** the filter solves fewer problems (77 vs 81) and fails by line-search failure (no restoration phase), while merit fails by timeout. Problems solved only by merit: ELEC, S316m322, SPINOP, ROBOT, MATRIX2, READING4, SPIRAL. Only by filter: LUKVLI4, ORTHRDS2, ORTHRGDM.
- About 40 % of the filter's accepted CUTEst steps are tiny (normalized ≈ 10⁻⁸), probably late barrier-reduction steps.
- **[TODO]** Check whether a few long runs cause this before claiming it.

### 4.7 Second-order correction
- IQP SQP used a correction in 0.1 % of its toy iterations but 84 % of its CUTEst iterations (pooled). The CUTEst figure is likely driven by its 20 stalled runs.
- **[TODO]** Report it per run, or leave it out.

---

## 5. Caveats and limitations
- The problems are small and dense (n ≤ 103). CPU-time comparisons favour methods with cheap iterations, and the results do not show large-scale behaviour.
- The normalized step divides by ‖x_final − x_0‖, which inflates steps when x_0 is already close to the solution. One example is the vertical jump in the quadratic penalty curve in E1's `step_ecdf.png`. Prefer path length per gradient for CUTEst, and use the E3 distributions for step-size figures.
- IQP SQP results partly reflect SLSQP as the QP solver: its absolute tolerances and limited accuracy.
- IPM filter has no feasibility restoration phase. Some of its line-search failures would likely be recovered with one.
- Some solver parameters were tuned on our test runs (penalty caps, the factor 10, the IQP initial penalty), as documented in `docs/default_options.md`.

## 6. Figures to use
| Slide / section | Figure |
|---|---|
| Efficiency | `results_v2_E1/analysis/perf_profile_grad.png` (per-set panels, verified runs) |
| Step regimes and conditioning | `results_v2_E3/analysis/toy_kappa.png` |
| Where rejections happen | `results_v2_E1/analysis/rejections_vs_kkt.png` (and the E3 version for the convex case) |
| Constraint ratio | `results_v2_E3/analysis/step_vs_ratio.png` |
| Example traces | `results_v2_E1/analysis/trace_HS71.png`, `trace_MARATOS.png` |
