# STOR 893 Final Project: constrained optimization solvers

Python implementations of penalty, augmented Lagrangian, SQP and interior point methods for

    min f(x)   s.t.   cl <= c(x) <= cu,   xl <= x <= xu        (S2MPJ problem format)

with per-iteration logging for the step size analysis.

## Folder layout

```
run_experiments.py          command-line runner (problem sets x methods -> CSV files)
parallel_run.py             runs the same jobs on N cores at once (one process per job, per-job timeout)
alg/
  common.py                 CountingProblem (evaluation counts), budget helpers, bounds, violation
  trust_region.py           TR_Cauchy (Alg. 4.1), TR_CG (CG-Steihaug, Alg. 7.2)
  quadratic_penalty.py      quadratic penalty (Framework 17.1), TR subproblems
  augmented_lagrangian.py   augmented Lagrangian (Alg. 17.4 with (17.65)), TR subproblems;
                            bound-constrained AL with slacks (17.50), L-BFGS-B subproblems
  sqp.py                    Byrd-Omojokun TR-SQP (Alg. 18.4); trust-region IQP SQP
  interior_point.py         primal-dual IPM (Alg. 19.2): merit (19.26) and filter line search
  toy_problems.py           generated QPs with controlled conditioning kappa and constraint ratio m/n
analysis/analyze.py         tables, performance profiles and step-size figures from a results folder
tools/select_problems.py    picks a balanced subset of the problem lists (size, families, m/n) -> selected_<set>.txt
problem_lists/              equalityprobs.txt, equalityboundsprobs.txt, inequalityprobs.txt,
                            toyprobs.txt (144 generated problems: 3 kinds x 4 ratios x 4 kappas x 3 seeds)
tests/
  mockprobs.py              5 Hock-Schittkowski problems in S2MPJ format (no S2MPJ needed)
  test_solvers.py           runs every solver on them and checks the optimal values
slurm/longleaf_parallel.sh  Longleaf: one job, 8 cores, all methods side by side (parallel_run.py)
slurm/run_array.sh          alternative: SLURM array, one array task per (problem, method) job
```

Put (or symlink) the S2MPJ repository at `./S2MPJ`, or pass `--s2mpj /path/to/S2MPJ`.

## Running

```bash
python tests/test_solvers.py                                   # quick sanity check (no S2MPJ)

python run_experiments.py --methods ipm_merit,ipm_filter --sets ineq --nprobs 5
python run_experiments.py --methods all --sets all --nprobs 10 --quiet
python run_experiments.py --methods qp,al --inner cauchy --sets eq --nprobs 3
python run_experiments.py --methods sqp_iqp --sets ineq --problems HS71,HS43
python run_experiments.py --list-jobs --sets all --nprobs 10   # job indices for SLURM
python run_experiments.py --help                               # all options
```

### In parallel (e.g. UNC Longleaf, 8 cores)

```bash
python parallel_run.py --workers 8 --job_timeout 3600 -- --sets all --nprobs 10 --methods all
mkdir -p logs && sbatch slurm/longleaf_parallel.sh            # the same, as a Longleaf job
```

Each (set, problem, method) job runs in its own single-threaded process. Jobs are queued problem by
problem, so the methods for one problem run at the same time and a free core immediately takes
the next job. A job that exceeds `--job_timeout` is killed and recorded with status `timeout`.
Per-job logs go to `logs/jobs/`, and all summary rows are merged into `results/summary_all.csv`.
CPU seconds are measured inside each process, so they are not distorted by the parallel run.

| `--methods` | solver | problems |
|---|---|---|
| `qp` | quadratic penalty, TR inner solver (`--inner cg/cauchy`) | all |
| `al` | augmented Lagrangian (17.65), TR inner solver | all |
| `al_lbfgsb` | bound-constrained AL with slacks, L-BFGS-B inner solver | all |
| `sqp_bo` | Byrd-Omojokun trust-region SQP | equality only (skipped on other sets) |
| `sqp_iqp` | trust-region IQP SQP, damped BFGS | all |
| `ipm_merit` | primal-dual IPM, merit function line search | all |
| `ipm_filter` | primal-dual IPM, filter line search | all |
| `sqp`, `ipm`, `all` | shortcuts: `sqp_bo` on `eq` and `sqp_iqp` otherwise; both IPMs; everything | |

`--sets` is any of `eq` (equalities), `eqbound` (equalities + bounds), `ineq` (general inequalities),
`all` (= the three CUTEst lists), or `toy` (generated problems, see `alg/toy_problems.py`).
`--store_x` also saves every iterate (`*_iterates.npz`), needed for distance-to-solution plots.
Every run writes its full option set to `results/run_config.json`.
Defaults follow the project: tolerance 1e-6, 1e4 iterations, 1e5 gradient evaluations.

## Output (in `results/`)

One set of files per (set, method, problem), so parallel array tasks never collide:

* `<set>_<method>_<problem>.csv`: summary (f, constraint violation, iterations, status,
  `f/grad/c/jac/hess/hessvec_evals`, CPU seconds, error message if it crashed)
* `<set>_<method>_<problem>_history.csv`: one row per (outer) iteration
* `<set>_<method>_<problem>_inner_history.csv`: one row per inner TR / L-BFGS-B step (qp, al, al_lbfgsb)

Main step-size fields (all solvers): `p_norm` (proposed step), `step_norm` (||x_{k+1} - x_k||),
`accepted`, cumulative evaluation counts `n_*` / `grad_evals`. In addition:

* TR (inner history): `delta`, `rho`, `boundary`, `cg_iters`, `cg_exit`
* IPM: `alpha_s_max` (fraction to the boundary), `alpha_s`, `alpha_z`, `n_backtrack`,
  `rejections` (list of (alpha, reason) with reason `nonfinite` / `armijo` / `filter` / `insufficient`),
  `delta` (inertia correction), `mu`, `theta`; merit: `nu`; filter: `step_type` (f / h), `filter_size`
* SQP: `delta`, `rho`, `penalty`/`mu`; IQP: `relaxed` (constraint relaxation used), `soc` (second-order correction)

Every solver returns a dict with `x, f, success, status, iterations, history` (plus
`inner_history` for qp/al, `E` = final KKT error for IPM and IQP SQP). With `store_x=True` the
qp/al/IPM histories also keep the iterates, for distance-to-solution plots.

## Choosing the problems

The lists are alphabetical, so `--nprobs N` (the first N) is not a representative sample.
`tools/select_problems.py` (needs S2MPJ) loads every listed problem once, records n, m and the
constraint types in `problem_lists/problem_info.csv`, and writes `problem_lists/selected_<set>.txt`:
small enough for the dense IPM (`--max_n`, `--max_nm`), at most `--per_family` problems per name
family (HS, BT, LUKVLE, ...), spread over few / some / many constraints (m/n), plus `--include`.

```bash
python tools/select_problems.py --per_set 20                     # once; prints the chosen problems
python parallel_run.py -- --sets all --problems "@problem_lists/selected_{set}.txt" --methods all --store_x --outdir results_E1
```

## Analysis

```bash
pip install pandas matplotlib tabulate
python analysis/analyze.py results --trace MARATOS,HS71
```

Writes to `results/analysis/`: `results_table.md` (Table: Summary of Results: iterations /
function evals / gradient evals / CPU s per problem and method), `method_summary.csv`,
`steps.csv` (every step attempt of every run), performance profiles (gradient evals, CPU),
`step_ecdf.png`, `rejections.png`, `rejections_vs_kkt.png` (early vs. near-solution rejections),
`step_vs_ratio.png`, `local_rate.png` (needs `--store_x`), `toy_kappa.png` (toy set), and for each
`--trace` problem `trace_<problem>.png` and `convergence_<problem>.png` (KKT error vs. gradient evals).

After `analyze.py` has run on each experiment, `python analysis/digest.py --e1 results_v2_E1 --e2 results_v2_E2
--e3 results_v2_E3` writes `results_digest/digest.md`: setup and environment, solved / verified per set,
cost on the commonly solved problems, step and rejection numbers, merit vs. filter, runs that ended at a
worse local minimum, MARATOS and toy-problem tables (plus `problem_sizes.png`), ordered like the slides.

**Solved vs. verified.** `success` is each method's own stopping test. After every run the runner
also checks the first-order conditions at the returned point in the same way for all methods
(`alg/common.py: kkt_check`: max-norm stationarity with bounded least-squares multipliers,
feasibility, complementarity) and reports `kkt_stat`, `kkt_feas`, `kkt_comp`, `kkt` and
`verified` (= `kkt` <= 10 x tol). A run can be verified without passing its own test, e.g. the
quadratic penalty, whose multiplier estimate -mu c is too inaccurate to certify a point that is optimal.

## Experiment plan

| # | purpose | command (options after `--` for `parallel_run.py`) |
|---|---|---|
| E1 | main comparison: results table, performance profiles, step distributions | `--sets all --nprobs 1000 --methods all --store_x` |
| E2 | rejections near a solution (Maratos effect) | `--sets eq --problems MARATOS --methods all --store_x`, then `--trace MARATOS` |
| E3 | conditioning and constraint ratio (controlled) | `--sets toy --nprobs 1000 --methods all --store_x` |
| E4 | sensitivity of the step to one parameter, e.g. TR radius | E1 subset with `--delta0 0.1` / `1` / `10`, each into its own `--outdir` |
| E5 | inner solver effect on qp/al steps | `--methods qp,al --inner cauchy` vs `--inner cg` |

Use a separate `--outdir` per experiment: `analyze.py` treats one folder as one experiment.

## Design notes

* **Constraint handling.** QP and AL write every constraint as `c_E(x) = 0`, `c_I(x) >= 0`, with
  each finite bound on c or x as one row of `c_I`. Inequalities use the closed form (17.65), so the
  subproblems stay unconstrained and use the same TR solvers. The quadratic penalty is the AL with
  lambda = 0. Bounds are only enforced through the penalty here; `al_lbfgsb` keeps them exactly.
* **Stopping.** All methods stop when stationarity, feasibility and complementarity are each <= tol,
  all measured in the max norm (inner tolerances, e.g. the TR gradient test and AL's eta-test, are
  algorithm parameters and stay in the 2-norm). Defaults: `docs/default_options.md`.
* **IQP SQP.** SLSQP solves the QP; its active set is then polished with one exact equality-constrained
  QP solve. Inconsistent linearizations are relaxed (N&W 18.5), rejected steps get a second-order
  correction (Maratos effect), and BFGS uses the Lagrangian gradient (18.13).
* **IPM.** The primal-dual system (19.12) is solved in reduced form (p_s, p_z eliminated; same
  inertia condition by Sylvester's law), with an LDL^T factorization giving both the inertia
  (19.24)-(19.25) and the solve. Dense, size n + m_E; identical iterates to the full system. The filter version stops with
  `line_search_failure` where a full filter method would start feasibility restoration.

## Known limitations

* The quadratic penalty cannot reach 1e-6 stationarity on some problems: at mu = 1e8 the
  subproblem is too ill-conditioned (e.g. HS71). This is the method, not a bug.
* `TR_Cauchy` is steepest descent, so qp/al with `--inner cauchy` are slow on ill-conditioned problems.
* The "work" of `al_lbfgsb` counts L-BFGS-B function/gradient evaluations, while TR-based methods
  count gradients + Hessian-vector products; compare them with care.
