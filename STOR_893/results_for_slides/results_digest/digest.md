# Results digest

## Setup (slide 3)

| item                | value                                                    |
|:--------------------|:---------------------------------------------------------|
| host                | c1122.ll.unc.edu                                         |
| cpu                 | Intel(R) Xeon(R) CPU E5-2680 v3 @ 2.50GHz                |
| platform            | Linux-5.14.0-741.22.1.el9_9.x86_64-x86_64-with-glibc2.34 |
| python              | 3.12.4                                                   |
| numpy               | 2.5.5                                                    |
| scipy               | 1.18.1                                                   |
| slurm_job_id        | 11329596                                                 |
| slurm_cpus_per_task | 8                                                        |
| workers             | 8                                                        |
| job_timeout         | 1800.0                                                   |
| tol                 | 1e-06                                                    |
| maxit               | 10000                                                    |
| maxit_outer         | 50                                                       |
| max_grad_evals      | 100000                                                   |
| time                | 2026-11-30 17:46:54                                      |

Problems in E1:

| set     |   problems |   n_min |   n_median |   n_max |   m_min |   m_median |   m_max |
|:--------|-----------:|--------:|-----------:|--------:|--------:|-----------:|--------:|
| eq      |         30 |       2 |         10 |     103 |       1 |        4.5 |      73 |
| eqbound |         30 |       2 |          6 |      90 |       1 |        2   |      78 |
| ineq    |         30 |       1 |          3 |     100 |       1 |        2   |     101 |

Figure: `problem_sizes.png`

## Solved (slide 4)

Cells: own success / verified (independent KKT check) / runs.

|            | eq           | eqbound      | ineq         |
|:-----------|:-------------|:-------------|:-------------|
| qp         | 19 / 25 / 30 | 20 / 25 / 30 | 21 / 25 / 30 |
| al         | 27 / 28 / 30 | 26 / 26 / 30 | 26 / 26 / 30 |
| al_lbfgsb  | 20 / 25 / 30 | 21 / 26 / 30 | 25 / 27 / 30 |
| sqp_bo     | 26 / 27 / 30 | -            | -            |
| sqp_iqp    | 17 / 18 / 30 | 20 / 22 / 30 | 24 / 24 / 30 |
| ipm_merit  | 25 / 26 / 30 | 26 / 27 / 30 | 28 / 28 / 30 |
| ipm_filter | 26 / 26 / 30 | 26 / 26 / 30 | 25 / 25 / 30 |

Why runs ended (status):

| method     |   error |   line_search_failure |   max_iter |   max_outer_iter |   optimal |   small_trust_region |   stalled |   timeout |
|:-----------|--------:|----------------------:|-----------:|-----------------:|----------:|---------------------:|----------:|----------:|
| qp         |       0 |                     0 |          0 |               30 |        60 |                    0 |         0 |         0 |
| al         |       0 |                     0 |          0 |               11 |        79 |                    0 |         0 |         0 |
| al_lbfgsb  |       0 |                     0 |          0 |               22 |        66 |                    0 |         0 |         2 |
| sqp_bo     |       0 |                     0 |          0 |                0 |        26 |                    3 |         0 |         1 |
| sqp_iqp    |       0 |                     0 |          1 |                0 |        61 |                    8 |        20 |         0 |
| ipm_merit  |       1 |                     0 |          2 |                0 |        79 |                    0 |         0 |         8 |
| ipm_filter |       0 |                    12 |          0 |                0 |        77 |                    0 |         0 |         1 |

Runs where the own test and the independent check disagree (34):

| set     | problem   | method    | status             | success   | verified   |         kkt |
|:--------|:----------|:----------|:-------------------|:----------|:-----------|------------:|
| eq      | BT1       | sqp_bo    | small_trust_region | False     | True       | 4.33621e-06 |
| eq      | S316m322  | qp        | max_outer_iter     | False     | True       | 1.82842e-06 |
| eq      | MWRIGHT   | al_lbfgsb | max_outer_iter     | False     | True       | 1.71017e-06 |
| eq      | EIGENB2   | qp        | max_outer_iter     | False     | True       | 9.99999e-09 |
| eq      | SPINOP    | al        | max_outer_iter     | False     | True       | 1.53312e-06 |
| eq      | SPINOP    | al_lbfgsb | max_outer_iter     | False     | True       | 1.12936e-09 |
| eq      | SPINOP    | sqp_iqp   | max_iter           | False     | True       | 4.43542e-07 |
| eq      | SPINOP    | ipm_merit | max_iter           | False     | True       | 2.22703e-06 |
| eq      | ORTHREGD  | qp        | max_outer_iter     | False     | True       | 6.12938e-07 |
| eq      | ORTHRGDM  | qp        | max_outer_iter     | False     | True       | 5.52501e-07 |
| eq      | ORTHRGDM  | al_lbfgsb | max_outer_iter     | False     | True       | 7.81679e-06 |
| eq      | ELEC      | qp        | max_outer_iter     | False     | True       | 4.89863e-08 |
| eq      | ELEC      | al_lbfgsb | max_outer_iter     | False     | True       | 1.84325e-06 |
| eq      | ORTHRDM2  | qp        | max_outer_iter     | False     | True       | 2.0271e-06  |
| eq      | ORTHRDM2  | al_lbfgsb | max_outer_iter     | False     | True       | 6.6336e-06  |
| eqbound | TRYmB     | qp        | max_outer_iter     | False     | True       | 9.99999e-09 |
| eqbound | EIGMINA   | sqp_iqp   | stalled            | False     | True       | 0           |
| eqbound | HONG      | al_lbfgsb | max_outer_iter     | False     | True       | 5.10169e-07 |
| eqbound | HUESTIS   | al_lbfgsb | max_outer_iter     | False     | True       | 1.69261e-06 |
| eqbound | LSNNODOC  | qp        | max_outer_iter     | False     | True       | 2.76573e-07 |
| eqbound | ALJAZZAF  | qp        | max_outer_iter     | False     | True       | 1.77385e-06 |
| eqbound | HUESmMOD  | al_lbfgsb | max_outer_iter     | False     | True       | 1.33917e-06 |
| eqbound | ODFITS    | qp        | max_outer_iter     | False     | True       | 3.85065e-07 |
| eqbound | ODFITS    | al_lbfgsb | max_outer_iter     | False     | True       | 4.2053e-07  |
| eqbound | HS55      | sqp_iqp   | stalled            | False     | True       | 6.22258e-07 |
| eqbound | CVXQP1    | qp        | max_outer_iter     | False     | True       | 7.30954e-07 |
| eqbound | CVXQP1    | al_lbfgsb | max_outer_iter     | False     | True       | 6.27497e-06 |
| eqbound | ROBOT     | ipm_merit | max_iter           | False     | True       | 8.88178e-16 |
| ineq    | HS71      | qp        | max_outer_iter     | False     | True       | 9.28906e-08 |
| ineq    | HS43      | qp        | max_outer_iter     | False     | True       | 5.63363e-07 |
| ineq    | HIMMELBI  | al_lbfgsb | max_outer_iter     | False     | True       | 2.46262e-06 |
| ineq    | JANNSON4  | qp        | max_outer_iter     | False     | True       | 2.82062e-08 |
| ineq    | CONGIGMZ  | qp        | max_outer_iter     | False     | True       | 8.00001e-08 |
| ineq    | CONGIGMZ  | al_lbfgsb | max_outer_iter     | False     | True       | 3.67939e-09 |

## Cost (slide 5)

Median over the problems that **every** method run on that set verified (a fair common subset).

| set     | method     |   common_problems |   median_grad_evals |   median_f_evals |   median_iterations |   median_cpu_s |
|:--------|:-----------|------------------:|--------------------:|-----------------:|--------------------:|---------------:|
| eq      | qp         |                12 |                40.5 |             72.5 |                 7.5 |      0.384556  |
| eq      | al         |                12 |                27   |             46   |                 5   |      0.245871  |
| eq      | al_lbfgsb  |                12 |                79.5 |             79.5 |                 6   |      0.235628  |
| eq      | sqp_bo     |                12 |                 5.5 |             10   |                 4.5 |      0.0719006 |
| eq      | sqp_iqp    |                12 |                 7   |             14   |                 6   |      0.0587902 |
| eq      | ipm_merit  |                12 |                 7   |             19.5 |                 6   |      0.0934602 |
| eq      | ipm_filter |                12 |                 7   |             13   |                 6   |      0.0791574 |
| eqbound | qp         |                19 |                36   |             80   |                 8   |      0.39976   |
| eqbound | al         |                19 |                24   |             38   |                 6   |      0.27214   |
| eqbound | al_lbfgsb  |                19 |                68   |             68   |                 6   |      0.28504   |
| eqbound | sqp_iqp    |                19 |                 9   |             18   |                 8   |      0.214042  |
| eqbound | ipm_merit  |                19 |                15   |             29   |                14   |      0.270704  |
| eqbound | ipm_filter |                19 |                15   |             29   |                14   |      0.260375  |
| ineq    | qp         |                19 |                43   |             75   |                 8   |      0.440883  |
| ineq    | al         |                19 |                25   |             40   |                 5   |      0.299913  |
| ineq    | al_lbfgsb  |                19 |                71   |             71   |                 6   |      0.23498   |
| ineq    | sqp_iqp    |                19 |                 8   |             16   |                 7   |      0.0745802 |
| ineq    | ipm_merit  |                19 |                15   |             29   |                14   |      0.19858   |
| ineq    | ipm_filter |                19 |                15   |             29   |                14   |      0.196729  |

Figures: `analysis/perf_profile_grad.png`, `analysis/perf_profile_cpu.png`

## Steps and rejections (slides 6-7)

| method     |   solved |   verified |   rejection_rate_solved |   rejection_rate_median_run |   median_norm_step_solved |   path_length_per_grad |   full_step_fraction |   boundary_cut_fraction |   soc_fraction |
|:-----------|---------:|-----------:|------------------------:|----------------------------:|--------------------------:|-----------------------:|---------------------:|------------------------:|---------------:|
| qp         |       60 |         75 |                  0.2363 |                      0.25   |                    0.0108 |                 0.0801 |             nan      |                nan      |       nan      |
| al         |       79 |         80 |                  0.1804 |                      0.0957 |                    0.0042 |                 0.1223 |             nan      |                nan      |       nan      |
| al_lbfgsb  |       66 |         78 |                  0      |                      0      |                    0.001  |                 0.0442 |             nan      |                nan      |       nan      |
| sqp_bo     |       26 |         27 |                  0.0602 |                      0.1527 |                    0.0003 |                 0.3231 |             nan      |                nan      |         0      |
| sqp_iqp    |       61 |         64 |                  0.0672 |                      0.0331 |                    0.0102 |                 0.3202 |             nan      |                nan      |         0.8359 |
| ipm_merit  |       79 |         81 |                  0.7479 |                      0.0667 |                    0.0021 |                 0.2832 |               0.4768 |                  0.113  |       nan      |
| ipm_filter |       77 |         77 |                  0.2026 |                      0.0076 |                    0      |                 0.3333 |               0.8974 |                  0.0511 |       nan      |

Figures: `analysis/step_ecdf.png`, `analysis/rejections.png`, `analysis/rejections_vs_kkt.png`
Note: L-BFGS-B's line search is internal, so al_lbfgsb shows no rejections.

## Merit vs. filter IPM (slide 8)

| method     |   runs |   verified |   timeout |   line_search_failure |   max_iter |   median_iterations_verified |   rejection_rate |   full_steps |
|:-----------|-------:|-----------:|----------:|----------------------:|-----------:|-----------------------------:|-----------------:|-------------:|
| ipm_merit  |     90 |         81 |         8 |                     0 |          2 |                           13 |           0.7479 |       0.4768 |
| ipm_filter |     90 |         77 |         1 |                    12 |          0 |                           13 |           0.2026 |       0.8974 |

Solved only by merit: ELEC, S316m322, SPINOP, ROBOT, MATRIX2, READING4, SPIRAL  
Solved only by filter: LUKVLI4, ORTHRDS2, ORTHRGDM

## Different local minima

Verified runs that stopped at a worse KKT point than the best one found (count them as 'solved', but mention it):

| set     | problem   | method     |              f |        best_f |
|:--------|:----------|:-----------|---------------:|--------------:|
| eq      | MSS1      | al_lbfgsb  |   -9.00037     | -16           |
| eq      | LUKVLE10  | al         |    4.93127     |   3.11516     |
| eq      | EIGENB2   | qp         |    2           |   7.84974e-14 |
| eq      | EIGENB2   | al         |    2           |   7.84974e-14 |
| eq      | EIGENB2   | al_lbfgsb  |    2           |   7.84974e-14 |
| eq      | EIGENB2   | sqp_bo     |    2           |   7.84974e-14 |
| eq      | EIGENB2   | sqp_iqp    |    2           |   7.84974e-14 |
| eq      | SPINOP    | sqp_bo     |    0.00135361  |   3.67865e-14 |
| eq      | SPINOP    | sqp_iqp    |    0.000941852 |   3.67865e-14 |
| eq      | SPINOP    | ipm_merit  |    0.00211046  |   3.67865e-14 |
| eq      | DIXCHLNG  | sqp_bo     | 2471.9         |   1.64801e-16 |
| eq      | DIXCHLNG  | ipm_merit  | 2471.9         |   1.64801e-16 |
| eq      | DIXCHLNG  | ipm_filter | 2471.9         |   1.64801e-16 |
| eq      | ORTHRGDM  | ipm_filter |   38.9843      |   3.28858     |
| eq      | ORTHREGA  | ipm_merit  |   95.944       |  79.6331      |
| eq      | ORTHREGA  | ipm_filter |   95.944       |  79.6331      |
| eqbound | TRYmB     | qp         |    1           |   6.55365e-14 |
| eqbound | TRYmB     | al         |    1           |   6.55365e-14 |
| eqbound | TRYmB     | al_lbfgsb  |    1           |   6.55365e-14 |
| eqbound | TRYmB     | sqp_iqp    |    1           |   6.55365e-14 |
| ineq    | HIMMELP2  | al_lbfgsb  |   -8.19803     | -62.0539      |
| ineq    | ZY2       | al         |    5.6151      |   2           |

## MARATOS (E2, slide 7)

| method     | status   | verified   |   iterations |   grad_evals |   rejected_attempts |   second_order_corrections |
|:-----------|:---------|:-----------|-------------:|-------------:|--------------------:|---------------------------:|
| qp         | optimal  | True       |            7 |           33 |                   1 |                          0 |
| al         | optimal  | True       |            5 |           19 |                   1 |                          0 |
| al_lbfgsb  | optimal  | True       |            6 |           42 |                   0 |                          0 |
| sqp_bo     | optimal  | True       |            5 |            6 |                   1 |                          0 |
| sqp_iqp    | optimal  | True       |            3 |            4 |                   0 |                          1 |
| ipm_merit  | optimal  | True       |            4 |            5 |                   1 |                          0 |
| ipm_filter | optimal  | True       |            4 |            5 |                   0 |                          0 |

Figures: `analysis/trace_MARATOS.png`, `analysis/convergence_MARATOS.png`

## Toy problems (E3, slide 9)

Fraction verified, by conditioning kappa (all kinds):

| method     |   1.0 |   100.0 |   10000.0 |   1000000.0 |
|:-----------|------:|--------:|----------:|------------:|
| qp         |     1 |    1    |      0.94 |        0.25 |
| al         |     1 |    1    |      0.94 |        0.64 |
| al_lbfgsb  |     1 |    1    |      0.94 |        0    |
| sqp_bo     |     1 |    1    |      1    |        1    |
| sqp_iqp    |     1 |    0.53 |      0.33 |        0.14 |
| ipm_merit  |     1 |    1    |      1    |        1    |
| ipm_filter |     1 |    1    |      1    |        1    |

Fraction verified, by constraint ratio m/n:

| method     |   0.1 |   0.25 |   0.5 |   0.75 |
|:-----------|------:|-------:|------:|-------:|
| qp         |  0.92 |   0.83 |  0.75 |   0.69 |
| al         |  0.92 |   0.92 |  1    |   0.75 |
| al_lbfgsb  |  0.75 |   0.75 |  0.75 |   0.69 |
| sqp_bo     |  1    |   1    |  1    |   1    |
| sqp_iqp    |  0.42 |   0.36 |  0.58 |   0.64 |
| ipm_merit  |  1    |   1    |  1    |   1    |
| ipm_filter |  1    |   1    |  1    |   1    |

Figures: `analysis/toy_kappa.png`, `analysis/step_vs_ratio.png`
