"""One-page digest of the experiments for the slides and the report (run after analyze.py).

    python analysis/digest.py --e1 results_v2_E1 --e2 results_v2_E2 --e3 results_v2_E3

Writes <out>/digest.md (default out = results_digest/) with, slide by slide:
  setup        environment (node, CPU, versions, limits) and the problem sets (+ problem_sizes.png)
  solved       per set and method: own success / verified / runs, and why runs failed
  cost         median gradient evaluations and CPU s, on the problems that every method in the set solved
  steps        per method: rejection rate, median normalized step, full-step fraction (from analyze.py)
  merit/filter the two IPMs side by side
  local minima runs that stopped at a KKT point worse than the best one found for that problem
  MARATOS      E2 per method: iterations, rejections, second-order corrections
  toy          E3 fraction solved per method and conditioning kappa
Any experiment folder can be left out.
"""
import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

METHODS = ["qp", "al", "al_lbfgsb", "sqp_bo", "sqp_iqp", "ipm_merit", "ipm_filter"]
SETS = ["eq", "eqbound", "ineq"]
SET_COLORS = {"eq": "#257de0", "eqbound": "#f47230", "ineq": "#00b894"}       # palette slots 1-3
SET_MARKERS = {"eq": "o", "eqbound": "s", "ineq": "^"}


def load(resdir):
    if not resdir or not os.path.exists(os.path.join(resdir, "summary_all.csv")):
        return None
    s = pd.read_csv(os.path.join(resdir, "summary_all.csv"))
    for c in ["success", "verified"]:
        if c in s:
            s[c] = s[c].astype(str) == "True"
    if "verified" not in s:
        s["verified"] = s["success"]
    return s


def md_table(df, index=True):
    return df.to_markdown(index=index) + "\n"


def ordered(cols):
    return [m for m in METHODS if m in cols]


def section_setup(e1, resdir, out, lines):
    lines.append("## Setup (slide 3)\n")
    cfg_path = os.path.join(resdir, "run_config.json")
    if os.path.exists(cfg_path):
        cfg = json.load(open(cfg_path))
        keys = ["host", "cpu", "platform", "python", "numpy", "scipy", "slurm_job_id", "slurm_cpus_per_task",
                "workers", "job_timeout", "tol", "maxit", "maxit_outer", "max_grad_evals", "time"]
        lines.append(md_table(pd.DataFrame([(k, cfg[k]) for k in keys if k in cfg], columns=["item", "value"]),
                              index=False))
    p = e1.drop_duplicates(["set", "problem"])
    g = p.groupby("set").agg(problems=("problem", "size"), n_min=("n", "min"), n_median=("n", "median"),
                             n_max=("n", "max"), m_min=("m", "min"), m_median=("m", "median"), m_max=("m", "max"))
    lines.append("Problems in E1:\n\n" + md_table(g.reindex([s for s in SETS if s in g.index])))
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for s in [s for s in SETS if s in set(p.set)]:
        d = p[p.set == s]
        ax.scatter(d.n, d.m.clip(lower=0.8), s=36, color=SET_COLORS[s], marker=SET_MARKERS[s],
                   edgecolor="white", linewidth=0.6, label=f"{s} ({len(d)})")
    ax.set_xscale("log"); ax.set_yscale("log")
    plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        axis.set_major_formatter(plain); axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("variables n"); ax.set_ylabel("constraints m (0 shown as 0.8)")
    ax.set_title("Test problems (E1)", fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#e6e6e3"); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "problem_sizes.png"), dpi=200); plt.close(fig)
    lines.append("Figure: `problem_sizes.png`\n")


def section_solved(e1, lines):
    lines.append("## Solved (slide 4)\n")
    lines.append("Cells: own success / verified (independent KKT check) / runs.\n")
    t = {}
    for s in [s for s in SETS if s in set(e1.set)]:
        d = e1[e1.set == s]
        t[s] = {m: f"{int(d[d.method == m].success.sum())} / {int(d[d.method == m].verified.sum())} / "
                   f"{int((d.method == m).sum())}" for m in ordered(set(d.method))}
    lines.append(md_table(pd.DataFrame(t).reindex(ordered(e1.method.unique())).fillna("-")))
    lines.append("Why runs ended (status):\n\n" + md_table(pd.crosstab(e1.method, e1.status).reindex(ordered(e1.method.unique()))))
    mism = e1[e1.success != e1.verified]
    if len(mism):
        lines.append(f"Runs where the own test and the independent check disagree ({len(mism)}):\n\n" +
                     md_table(mism[["set", "problem", "method", "status", "success", "verified", "kkt"]], index=False))


def section_cost(e1, lines):
    lines.append("## Cost (slide 5)\n")
    lines.append("Median over the problems that **every** method run on that set verified (a fair common subset).\n")
    rows = []
    for s in [s for s in SETS if s in set(e1.set)]:
        d = e1[e1.set == s]
        ms = ordered(set(d.method))
        ok = d.pivot_table(index="problem", columns="method", values="verified", aggfunc="first")[ms].fillna(False)
        common = ok.index[ok.all(axis=1)]
        for m in ms:
            r = d[(d.method == m) & d.problem.isin(common)]
            rows.append(dict(set=s, method=m, common_problems=len(common),
                             median_grad_evals=r.grad_evals.median(), median_f_evals=r.f_evals.median(),
                             median_iterations=r.iterations.median(), median_cpu_s=r.cpu_sec.median()))
    lines.append(md_table(pd.DataFrame(rows), index=False))
    lines.append("Figures: `analysis/perf_profile_grad.png`, `analysis/perf_profile_cpu.png`\n")


def section_steps(resdir, lines):
    p = os.path.join(resdir, "analysis", "method_summary.csv")
    lines.append("## Steps and rejections (slides 6-7)\n")
    if not os.path.exists(p):
        lines.append("(run `python analysis/analyze.py` on E1 first)\n"); return
    ms = pd.read_csv(p)
    cols = [c for c in ["method", "solved", "verified", "rejection_rate_solved", "rejection_rate_median_run",
                        "median_norm_step_solved", "path_length_per_grad", "full_step_fraction",
                        "boundary_cut_fraction", "soc_fraction"] if c in ms]
    lines.append(md_table(ms[cols].round(4), index=False))
    lines.append("Figures: `analysis/step_ecdf.png`, `analysis/rejections.png`, `analysis/rejections_vs_kkt.png`\n"
                 "Note: L-BFGS-B's line search is internal, so al_lbfgsb shows no rejections.\n")


def section_ipm(e1, resdir, lines):
    lines.append("## Merit vs. filter IPM (slide 8)\n")
    d = e1[e1.method.isin(["ipm_merit", "ipm_filter"])]
    if d.empty:
        lines.append("(no IPM runs)\n"); return
    rows = []
    steps_p = os.path.join(resdir, "analysis", "steps.csv")
    st = pd.read_csv(steps_p, low_memory=False) if os.path.exists(steps_p) else None
    for m in ["ipm_merit", "ipm_filter"]:
        r = d[d.method == m]
        row = dict(method=m, runs=len(r), verified=int(r.verified.sum()),
                   timeout=int((r.status == "timeout").sum()),
                   line_search_failure=int((r.status == "line_search_failure").sum()),
                   max_iter=int((r.status == "max_iter").sum()),
                   median_iterations_verified=r[r.verified].iterations.median())
        if st is not None:
            s = st[(st.method == m) & (st.success.astype(str) == "True")]
            if len(s):
                acc = s[s.accepted.astype(str) == "True"]
                row.update(rejection_rate=(s.accepted.astype(str) != "True").mean(),
                           full_steps=(acc.alpha >= 1 - 1e-12).mean())
        rows.append(row)
    lines.append(md_table(pd.DataFrame(rows).round(4), index=False))
    both = d.pivot_table(index=["set", "problem"], columns="method", values="verified", aggfunc="first")
    if {"ipm_merit", "ipm_filter"} <= set(both.columns):
        only_m = both[(both.ipm_merit == True) & (both.ipm_filter != True)].index.tolist()
        only_f = both[(both.ipm_filter == True) & (both.ipm_merit != True)].index.tolist()
        lines.append(f"Solved only by merit: {', '.join(p for _, p in only_m) or '-'}  \n"
                     f"Solved only by filter: {', '.join(p for _, p in only_f) or '-'}\n")


def section_local_minima(e1, lines):
    lines.append("## Different local minima\n")
    v = e1[e1.verified & np.isfinite(e1.f)]
    best = v.groupby(["set", "problem"]).f.min().rename("best_f")
    v = v.join(best, on=["set", "problem"])
    worse = v[v.f > v.best_f + 1e-4 * (1 + v.best_f.abs())]
    if worse.empty:
        lines.append("All verified runs of a problem reached the same objective value (within 1e-4 relative).\n")
    else:
        lines.append("Verified runs that stopped at a worse KKT point than the best one found "
                     "(count them as 'solved', but mention it):\n\n" +
                     md_table(worse[["set", "problem", "method", "f", "best_f"]], index=False))


def section_maratos(e2_dir, e2, lines):
    lines.append("## MARATOS (E2, slide 7)\n")
    if e2 is None:
        lines.append("(no E2 results)\n"); return
    rows = []
    st_p = os.path.join(e2_dir, "analysis", "steps.csv")
    st = pd.read_csv(st_p, low_memory=False) if os.path.exists(st_p) else None
    for r in e2.itertuples():
        row = dict(method=r.method, status=r.status, verified=r.verified, iterations=r.iterations,
                   grad_evals=r.grad_evals)
        if st is not None:
            s = st[st.method == r.method]
            row["rejected_attempts"] = int((s.accepted.astype(str) != "True").sum())
            if "soc" in s:
                row["second_order_corrections"] = int(s.soc.astype(str).eq("True").sum())
        rows.append(row)
    df = pd.DataFrame(rows).set_index("method").reindex(ordered(e2.method.unique())).reset_index()
    lines.append(md_table(df, index=False) + "\nFigures: `analysis/trace_MARATOS.png`, `analysis/convergence_MARATOS.png`\n")


def section_toy(e3, lines):
    lines.append("## Toy problems (E3, slide 9)\n")
    if e3 is None:
        lines.append("(no E3 results)\n"); return
    t = e3[e3.problem.str.startswith("TOY_")].copy()
    t["kind"] = t.problem.str.split("_").str[1]
    t["kappa"] = t.problem.str.extract(r"_k([^_]+)_")[0].astype(float)
    tab = t.pivot_table(index="method", columns="kappa", values="verified", aggfunc="mean")
    lines.append("Fraction verified, by conditioning kappa (all kinds):\n\n" +
                 md_table(tab.reindex(ordered(tab.index)).round(2)))
    t["ratio"] = t.problem.str.extract(r"_n(\d+)_m(\d+)_").astype(float).pipe(lambda x: x[1] / x[0])
    tab2 = t.pivot_table(index="method", columns="ratio", values="verified", aggfunc="mean")
    lines.append("Fraction verified, by constraint ratio m/n:\n\n" + md_table(tab2.reindex(ordered(tab2.index)).round(2)))
    lines.append("Figures: `analysis/toy_kappa.png`, `analysis/step_vs_ratio.png`\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e1", default="results_v2_E1", help="main comparison (CUTEst)")
    ap.add_argument("--e2", default="results_v2_E2", help="MARATOS")
    ap.add_argument("--e3", default="results_v2_E3", help="toy problems")
    ap.add_argument("--out", default="results_digest")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    e1, e2, e3 = load(args.e1), load(args.e2), load(args.e3)
    lines = ["# Results digest\n"]
    if e1 is not None:
        section_setup(e1, args.e1, args.out, lines)
        section_solved(e1, lines)
        section_cost(e1, lines)
        section_steps(args.e1, lines)
        section_ipm(e1, args.e1, lines)
        section_local_minima(e1, lines)
    else:
        lines.append(f"(no E1 results in {args.e1})\n")
    section_maratos(args.e2, e2, lines)
    section_toy(e3, lines)
    path = os.path.join(args.out, "digest.md")
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
