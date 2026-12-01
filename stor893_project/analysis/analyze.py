"""Analysis of a results folder written by run_experiments.py / parallel_run.py.

    python analysis/analyze.py results                       # everything -> results/analysis/
    python analysis/analyze.py results --trace MARATOS       # also iteration traces for one problem
    python analysis/analyze.py results --sets eq,ineq        # restrict to some problem sets

Writes (in <results>/analysis/):
  results_table.csv / .md     Table: Summary of Results (its, f evals, grad evals, CPU s; failures marked)
  method_summary.csv          per method: solved, rejection rate, full-step fraction, step metrics
  steps.csv                   one row per (accepted or rejected) step of every run: the raw data for the plots
  perf_profile_grad.png       performance profile, gradient evaluations
  perf_profile_cpu.png        performance profile, CPU seconds
  step_ecdf.png               ECDF of normalized accepted step sizes, per method
  rejections.png              rejection rate per method, split by reason
  step_vs_ratio.png           median normalized step vs constraint ratio m/n (one point per run)
  local_rate.png              d_{k+1} vs d_k (distance to the final iterate), needs --store_x runs
  toy_kappa.png               toy set: success rate and median step vs conditioning kappa
  rejections_vs_kkt.png       rejected fraction vs. optimality error at the attempt (early vs. near the solution)
  trace_<problem>.png         --trace: step size and acceptance per iteration, all methods
  convergence_<problem>.png   --trace: KKT error vs. cumulative gradient evaluations, all methods
"""
import os
import re
import ast
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

METHODS = ["qp", "al", "al_lbfgsb", "sqp_bo", "sqp_iqp", "ipm_merit", "ipm_filter"]
# validated categorical palette (slots 1-7, light mode); color follows the method, never its rank.
# Several slots are below 3:1 contrast on white, so every plot also varies line style / marker.
COLORS = dict(zip(METHODS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]))
STYLES = dict(zip(METHODS, ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), "-", "--"]))
MARKERS = dict(zip(METHODS, ["o", "s", "^", "D", "v", "P", "X"]))
TEXT, GRID = "#1f1f1f", "#e6e6e3"

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.edgecolor": "#9c9c9c", "text.color": TEXT, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT, "ytick.color": TEXT, "lines.linewidth": 2,
                     "legend.frameon": False, "font.size": 10, "savefig.dpi": 600})


# ---------------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------------
def load_summary(resdir):
    path = os.path.join(resdir, "summary_all.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
    else:                                              # sequential runs: gather the per-job files
        files = [f for f in glob.glob(os.path.join(resdir, "*.csv"))
                 if not re.search(r"_(inner_)?history\.csv$", f)]
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["success"] = df["success"].astype(str) == "True"
    for c in ["n", "m", "iterations", "f_evals", "grad_evals", "cpu_sec", "x0_dist"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["ratio"] = df["m"] / df["n"]
    return df


def _read(path):
    return pd.read_csv(path) if os.path.exists(path) and os.path.getsize(path) > 0 else None


def parse_rejections(text):
    """The IPM 'rejections' column: a list of tuples that can contain nan / inf (written by str())."""
    if not isinstance(text, str):
        return []
    text = re.sub(r"\bnan\b", "None", text)
    text = re.sub(r"\binf\b", "1e999", text)           # literal_eval reads 1e999 as float('inf')
    return [tuple(np.nan if v is None else v for v in t) for t in ast.literal_eval(text)]


def collect_steps(resdir, summary):
    """One row per step attempt. accepted=False rows are rejected trial steps, with a reason.
    level = 'outer' (SQP / IPM iterations) or 'inner' (TR / L-BFGS-B steps inside qp/al).
    kkt_before = optimality error of the original problem when the step was attempted
    (qp/al inner steps: the error at the start of their outer iteration)."""
    rows = []
    for r in summary.itertuples():
        base = os.path.join(resdir, f"{r.set}_{r.method}_{r.problem}")
        key = dict(set=r.set, problem=r.problem, method=r.method, success=r.success,
                   verified=getattr(r, "verified", np.nan), n=r.n, m=r.m, x0_dist=getattr(r, "x0_dist", np.nan))
        if r.method in ("qp", "al", "al_lbfgsb"):
            h = _read(base + "_inner_history.csv")
            if h is None:
                continue
            outer = _read(base + "_history.csv")
            # error at the start of outer iteration j = error after outer iteration j-1
            start_kkt = {} if outer is None or "kkt" not in outer else \
                {int(j) + 1: v for j, v in zip(outer.outer, outer.kkt)}
            for k, e in enumerate(h.itertuples()):
                acc = bool(getattr(e, "accepted", True))
                j = getattr(e, "outer", np.nan)
                rows.append(dict(key, level="inner", k=k, outer=j,
                                 p_norm=getattr(e, "p_norm", e.step_norm), step_norm=e.step_norm,
                                 accepted=acc, reason="" if acc else "rho<eta",
                                 delta=getattr(e, "delta", np.nan), rho=getattr(e, "rho", np.nan),
                                 ared=getattr(e, "ared", np.nan), pred=getattr(e, "pred", np.nan),
                                 alpha=np.nan, boundary=getattr(e, "boundary", np.nan),
                                 kkt_before=start_kkt.get(int(j), np.nan) if j == j else np.nan))
        elif r.method.startswith("sqp"):
            h = _read(base + "_history.csv")
            if h is None:
                continue
            for k, e in enumerate(h.itertuples()):
                acc = bool(e.accepted)
                rows.append(dict(key, level="outer", k=k, p_norm=e.p_norm, step_norm=e.step_norm,
                                 accepted=acc, reason="" if acc else "rho<eta",
                                 delta=getattr(e, "delta", np.nan), rho=e.rho, alpha=np.nan,
                                 ared=getattr(e, "ared", np.nan), pred=getattr(e, "pred", np.nan),
                                 soc=getattr(e, "soc", np.nan), relaxed=getattr(e, "relaxed", np.nan),
                                 kkt_before=getattr(e, "kkt", np.nan)))
        else:                                          # IPM: one accepted step per row + its rejected trials
            h = _read(base + "_history.csv")
            if h is None:
                continue
            for k, e in enumerate(h.itertuples()):
                kb = getattr(e, "E_before", np.nan)
                rej = parse_rejections(e.rejections)
                for t in rej:                          # (alpha, reason) or (alpha, reason, theta, value)
                    a, why = t[0], t[1]
                    rows.append(dict(key, level="outer", k=k, p_norm=e.p_norm, step_norm=a * e.p_norm,
                                     accepted=False, reason=why, alpha=a, mu=e.mu, kkt_before=kb,
                                     theta_before=getattr(e, "theta_before", np.nan),
                                     theta_trial=t[2] if len(t) > 2 else np.nan,
                                     value_trial=t[3] if len(t) > 3 else np.nan))
                rows.append(dict(key, level="outer", k=k, p_norm=e.p_norm, step_norm=e.step_norm,
                                 accepted=True, reason="", alpha=e.alpha_s, alpha_max=e.alpha_s_max,
                                 delta=e.delta, mu=e.mu, step_type=getattr(e, "step_type", ""), kkt_before=kb,
                                 theta_before=getattr(e, "theta_before", np.nan)))
    steps = pd.DataFrame(rows)
    if len(steps):
        steps["norm_step"] = steps["step_norm"] / steps["x0_dist"].replace(0, np.nan)
    return steps


def load_histories(resdir, summary):
    """Outer histories with the common columns kkt and n_grad (for convergence plots)."""
    out = []
    for r in summary.itertuples():
        h = _read(os.path.join(resdir, f"{r.set}_{r.method}_{r.problem}_history.csv"))
        if h is None or "kkt" not in h:
            continue
        g = h["n_grad"] if "n_grad" in h else h.get("grad_evals")
        if g is None:
            continue
        d = pd.DataFrame(dict(set=r.set, problem=r.problem, method=r.method, success=r.success,
                              kkt=pd.to_numeric(h.kkt, errors="coerce"), n_grad=g, f=h.get("f", np.nan),
                              final=False))
        # final point (SQP tests convergence before logging an iteration, so its last point is not in
        # the history): the runner's independent KKT check at the returned x and the total gradient count
        if "kkt" in summary and np.isfinite(getattr(r, "kkt", np.nan)):
            d = pd.concat([d, pd.DataFrame([dict(set=r.set, problem=r.problem, method=r.method, success=r.success,
                                                 kkt=r.kkt, n_grad=r.grad_evals, f=r.f, final=True)])],
                          ignore_index=True)
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ---------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------
def results_table(summary, outdir):
    """Table: Summary of Results  (one row per problem, its / f evals / grad evals / CPU s per method)."""
    methods = [m for m in METHODS if m in set(summary.method)]
    out = summary[["set", "problem", "n", "m"]].drop_duplicates().set_index(["set", "problem"])
    for m in methods:
        s = summary[summary.method == m].set_index(["set", "problem"])
        cell = s.apply(lambda r: (f"{int(r.iterations)} / {int(r.f_evals)} / {int(r.grad_evals)} / {r.cpu_sec:.2f}"
                                  if r.success else f"FAIL ({r.status})"), axis=1)
        out[m] = cell
    out = out.sort_index().fillna("-")
    out.to_csv(os.path.join(outdir, "results_table.csv"))
    with open(os.path.join(outdir, "results_table.md"), "w") as fh:
        fh.write("Cells: iterations / function evals / gradient evals / CPU seconds; FAIL (status) if not solved.\n\n")
        fh.write(out.reset_index().to_markdown(index=False))
    return out


def method_summary(summary, steps, outdir):
    rows = []
    for m in [m for m in METHODS if m in set(summary.method)]:
        s, st = summary[summary.method == m], steps[steps.method == m] if len(steps) else steps
        ok = st[st.success] if len(st) else st                           # solved runs
        acc = ok[ok.accepted & ok.norm_step.gt(0)] if len(ok) else ok    # their non-zero accepted steps
        per_run = st.groupby("problem").accepted.apply(lambda a: (~a).mean()) if len(st) else pd.Series(dtype=float)
        row = dict(method=m, runs=len(s), solved=int(s.success.sum()),
                   verified=int(s.verified.astype(str).eq("True").sum()) if "verified" in s else np.nan,
                   attempts=len(st),
                   # per-run rates, so one runaway run cannot dominate; and pooled over solved runs only
                   rejection_rate_median_run=per_run.median() if len(per_run) else np.nan,
                   rejection_rate_solved=(~ok.accepted).mean() if len(ok) else np.nan,
                   median_norm_step_solved=acc.norm_step.median() if len(acc) else np.nan,
                   # proposal metric: total distance moved per gradient evaluation (solved runs)
                   path_length_per_grad=(ok[ok.accepted].groupby("problem").step_norm.sum()
                                         / s[s.success].set_index("problem").grad_evals).median()
                   if len(ok) else np.nan)
        if m.startswith("ipm") and len(acc):
            row["full_step_fraction"] = (acc.alpha >= 1 - 1e-12).mean()
            row["boundary_cut_fraction"] = (acc.alpha_max < 1).mean()
        if m.startswith("sqp") and "soc" in st and len(st):
            row["soc_fraction"] = st.soc.astype(str).eq("True").mean()
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "method_summary.csv"), index=False)
    return df


# ---------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------
def _legend(ax, **kw):
    ax.legend(loc=kw.pop("loc", "best"), fontsize=9, **kw)


def perf_profile(summary, metric, label, path):
    """Dolan-More performance profile, one panel per problem set; a run counts as solved only if the
    independent KKT check verified it (unverified runs = infinite cost)."""
    sets = [x for x in ["eq", "eqbound", "ineq", "toy"] if x in set(summary.set)]
    fig, axes = plt.subplots(1, len(sets), figsize=(3.6 * len(sets) + 1.6, 3.6), squeeze=False, sharey=True)
    taus = np.logspace(0, 3, 400)
    for ax, st in zip(axes[0], sets):
        d = summary[summary.set == st].assign(ok=lambda x: x.verified.astype(str).eq("True"))
        methods = [m for m in METHODS if m in set(d.method)]
        T = d.pivot_table(index="problem", columns="method", values=metric, aggfunc="first")[methods]
        S = d.pivot_table(index="problem", columns="method", values="ok", aggfunc="first")[methods]
        T = T.where(S.fillna(False).astype(bool))
        if metric == "cpu_sec":
            T = T.clip(lower=1e-3)                     # very fast runs report ~0 s
        R = T.div(T.min(axis=1), axis=0).fillna(np.inf)
        for m in methods:
            ax.step(taus, [(R[m] <= t).mean() for t in taus], where="post",
                    color=COLORS[m], linestyle=STYLES[m], label=m)
        ax.set_xscale("log"); ax.set_xlim(1, 1e3); ax.set_ylim(0, 1.02)
        ax.set_title(f"{st} ({len(R)} problems)", fontsize=10, loc="left")
        ax.set_xlabel(r"$\tau$ (within a factor $\tau$ of the best)")
    axes[0, 0].set_ylabel(r"fraction of problems $\rho_s(\tau)$")
    handles, labels = {}, {}
    for ax in axes[0]:                                 # one legend entry per method over all panels
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(list(handles.values()), list(handles.keys()), loc="upper left", bbox_to_anchor=(0.995, 0.93), fontsize=9)
    fig.suptitle(f"Performance profile: {label} (verified runs)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 0.995, 1)); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def step_ecdf(steps, path):
    acc = steps[steps.accepted & steps.success & steps.norm_step.gt(0)]     # solved runs
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for m in [m for m in METHODS if m in set(acc.method)]:
        v = np.sort(np.log10(acc[acc.method == m].norm_step.dropna()))
        if len(v):
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=COLORS[m],
                    linestyle=STYLES[m], label=f"{m} ({len(v)} steps)")
    ax.set_xlabel(r"$\log_{10}\, \|x_{k+1}-x_k\| \,/\, \|x_{final}-x_0\|$"); ax.set_ylabel("fraction of accepted steps")
    ax.set_title("Accepted step sizes (solved runs), normalized by the total distance", fontsize=10, loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def rejections_plot(steps, path):
    methods = [m for m in METHODS if m in set(steps.method)]
    reasons = ["rho<eta", "armijo", "filter", "insufficient", "nonfinite"]
    hatch = {"rho<eta": "", "armijo": "", "filter": "//", "insufficient": "\\\\", "nonfinite": ".."}
    shade = {"rho<eta": "#6aabf1", "armijo": "#2370cd", "filter": "#84b9f3", "insufficient": "#9dc8f7", "nonfinite": "#cce3fd"}
    steps = steps[steps.success]                       # solved runs only: failed runs can loop on rejections
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bottom = np.zeros(len(methods))
    for why in reasons:
        frac = np.array([((steps.method == m) & (steps.reason == why)).sum() / max((steps.method == m).sum(), 1)
                         for m in methods])
        if frac.sum() == 0:
            continue
        ax.bar(methods, frac, bottom=bottom, color=shade[why], hatch=hatch[why], edgecolor="white",
               linewidth=2, label=why)
        bottom += frac
    for i, b in enumerate(bottom):
        ax.text(i, b + 0.01, f"{b:.0%}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_ylim(0, max(0.1, bottom.max() * 1.18))
    ax.set_ylabel("rejected / all step attempts")
    ax.set_title("Step rejections by reason, solved runs (TR: rho < eta; IPM: line search)", fontsize=10, loc="left")
    ax.tick_params(axis="x", labelrotation=20)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9, title="reason", title_fontsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def step_vs_ratio(steps, path):
    acc = steps[steps.accepted & steps.success & steps.norm_step.gt(0)]     # solved runs
    g = acc.groupby(["method", "set", "problem"]).agg(med=("norm_step", "median"), m=("m", "first"),
                                                       n=("n", "first")).reset_index()
    g["ratio"] = g.m / g.n
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    rng = np.random.default_rng(0)
    for m in [m for m in METHODS if m in set(g.method)]:
        d = g[g.method == m]
        jitter = np.exp(rng.uniform(-0.06, 0.06, len(d)))          # small horizontal jitter against overplotting
        ax.scatter(d.ratio.clip(lower=1e-2) * jitter, d.med, s=30, color=COLORS[m], marker=MARKERS[m],
                   edgecolor="white", linewidth=0.6, label=m, alpha=0.85)
    ax.set_xscale("log"); ax.set_yscale("log")
    vals = np.unique(np.round(g.ratio.clip(lower=1e-2), 2))
    if len(vals) <= 10:                                # few distinct ratios (toy grid): label them,
        keep = [vals[0]]                               # skipping ticks too close to the previous one
        for v in vals[1:]:
            if np.log10(v / keep[-1]) > 0.12:
                keep.append(v)
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(keep))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("constraint ratio m / n"); ax.set_ylabel("median normalized step")
    ax.set_title("Median step vs. number of constraints (one point per solved run)", fontsize=10, loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def local_rate(resdir, summary, path, max_runs=200):
    """d_k = ||x_k - x_final|| for solved runs with stored iterates; plots d_{k+1} against d_k."""
    methods = [m for m in METHODS if m in set(summary.method)]
    pts = {m: ([], []) for m in methods}
    for r in summary[summary.success].itertuples():
        f = os.path.join(resdir, f"{r.set}_{r.method}_{r.problem}_iterates.npz")
        if not os.path.exists(f) or len(pts[r.method][0]) > 50 * max_runs:
            continue
        z = np.load(f)
        X = z["X_inner"] if "X_inner" in z else z["X"] if "X" in z else None
        if X is None:
            continue
        d = np.linalg.norm(np.vstack([z["x0"], X]) - z["x_final"], axis=1)
        keep = (d[:-1] > 1e-12) & (d[1:] > 1e-12) & (d[1:] != d[:-1])   # drop rejected (no move) steps
        pts[r.method][0].extend(d[:-1][keep]); pts[r.method][1].extend(d[1:][keep])
    used = [m for m in methods if pts[m][0]]
    if not used:
        return False
    cols = min(4, len(used)); rows = int(np.ceil(len(used) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.9 * rows), squeeze=False, sharex=True, sharey=True)
    for ax, m in zip(axes.flat, used):
        x, y = np.array(pts[m][0]), np.array(pts[m][1])
        lim = [min(x.min(), y.min()), max(x.max(), y.max())]
        ax.plot(lim, lim, color="#9c9c9c", linewidth=1, linestyle=":")          # d_{k+1} = d_k
        ax.scatter(x, y, s=10, color=COLORS[m], marker=MARKERS[m], alpha=0.6, linewidth=0)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(m, fontsize=10, loc="left")
    for ax in axes.flat[len(used):]:
        ax.set_visible(False)
    fig.supxlabel(r"$d_k = \|x_k - x_{final}\|$", fontsize=10); fig.supylabel(r"$d_{k+1}$", fontsize=10)
    fig.suptitle("Progress per step (below the dotted line = closer; steep = fast local rate)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return True


def toy_kappa(summary, steps, path):
    toy = summary[summary.problem.str.startswith("TOY_")].copy()
    if toy.empty:
        return False
    toy["kind"] = toy.problem.str.split("_").str[1]
    toy["kappa"] = toy.problem.str.extract(r"_k([^_]+)_")[0].astype(float)
    kinds = [k for k in ["eq", "eqb", "ineq"] if k in set(toy.kind)]
    fig, axes = plt.subplots(2, len(kinds), figsize=(max(6.4, 3.4 * len(kinds)), 5.8), squeeze=False, sharex=True)
    acc = steps[steps.accepted & steps.success & steps.norm_step.gt(0)
                & steps.problem.str.startswith("TOY_")] if len(steps) else steps      # solved runs
    for j, kind in enumerate(kinds):
        t = toy[toy.kind == kind]
        for m in [m for m in METHODS if m in set(t.method)]:
            s = t[t.method == m].assign(ok=lambda x: x.verified.astype(str).eq("True")).groupby("kappa").ok.mean()
            axes[0, j].plot(s.index, s.values, color=COLORS[m], linestyle=STYLES[m], marker=MARKERS[m],
                            markersize=6, label=m)
            if len(acc):
                a = acc[(acc.method == m) & acc.problem.isin(t.problem)].copy()
                a["kappa"] = a.problem.str.extract(r"_k([^_]+)_")[0].astype(float)
                med = a.groupby("kappa").norm_step.median()
                axes[1, j].plot(med.index, med.values, color=COLORS[m], linestyle=STYLES[m],
                                marker=MARKERS[m], markersize=6)
        axes[0, j].set_title(f"toy '{kind}'", fontsize=10, loc="left")
        axes[0, j].set_ylim(-0.02, 1.05); axes[1, j].set_yscale("log")
        axes[1, j].set_xscale("log"); axes[1, j].set_xlabel(r"condition number $\kappa$")
    axes[0, 0].set_ylabel("fraction verified"); axes[1, 0].set_ylabel("median normalized step\n(solved runs)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    ncol = min(len(labels), 4 if len(kinds) == 1 else 7)
    fig.legend(handles, labels, loc="lower center", ncol=ncol, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.11 if ncol < len(labels) else 0.06, 1, 1)); fig.savefig(path); plt.close(fig)
    return True


def trace(resdir, summary, problem, path):
    """Per-iteration step size of every method on one problem; rejected attempts as hollow markers."""
    rows = summary[summary.problem == problem]
    if rows.empty:
        print(f"--trace: {problem} not in the results"); return
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for r in rows.itertuples():
        st = collect_steps(resdir, summary[(summary.problem == problem) & (summary.method == r.method)])
        if st.empty:
            continue
        st = st.reset_index(drop=True)
        st["x"] = np.arange(1, len(st) + 1)
        st["size"] = np.where(st.accepted, st.step_norm, st.p_norm)    # rejected: the proposed step
        st = st[st["size"] > 0]
        a, rj = st[st.accepted], st[~st.accepted]
        ax.plot(a.x, a["size"], color=COLORS[r.method], linestyle=STYLES[r.method],
                marker=MARKERS[r.method], markersize=4, linewidth=1.5, label=r.method)
        if len(rj):
            ax.scatter(rj.x, rj["size"], s=30, facecolor="white", edgecolor=COLORS[r.method],
                       marker=MARKERS[r.method], linewidth=1.2, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("step attempt (log scale)")
    ax.set_ylabel(r"$\|\Delta x\|$  (hollow = rejected, at proposed size)")
    ax.set_title(f"{problem}: step size per attempt", fontsize=10, loc="left")
    _legend(ax, loc="best")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def convergence(hist, problem, path):
    """KKT error vs cumulative gradient evaluations on one problem, every method."""
    h = hist[(hist.problem == problem) & np.isfinite(hist.kkt) & (hist.kkt > 0)]
    if h.empty:
        print(f"convergence: no history with kkt for {problem}"); return
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for m in [m for m in METHODS if m in set(h.method)]:
        d = h[h.method == m].sort_values("n_grad")
        ok = bool(d.success.iloc[0])
        ax.plot(d.n_grad, d.kkt, color=COLORS[m], linestyle=STYLES[m], marker=MARKERS[m], markersize=4,
                linewidth=1.5, label=m + ("" if ok else " (failed)"))
        fin = d[d.final.astype(bool)]
        if len(fin):                                   # the runner's independent check at the returned point
            ax.scatter(fin.n_grad, fin.kkt, s=55, facecolor="white", edgecolor=COLORS[m],
                       marker=MARKERS[m], linewidth=1.6, zorder=4)
    ax.axhline(1e-6, color="#9c9c9c", linewidth=1, linestyle=":")
    ax.text(ax.get_xlim()[1], 1e-6, " tol", va="center", ha="left", fontsize=9, color="#6b6b6b")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("gradient evaluations (cumulative)"); ax.set_ylabel("KKT error (max norm)")
    ax.set_title(f"{problem}: optimality error vs. cost\nhollow marker = independent KKT check at the returned point",
                 fontsize=10, loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.04, 1.0), fontsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def rejections_vs_kkt(steps, path):
    """Where do rejections happen? Rejection rate by the optimality error at the time of the attempt
    (solved runs): high error = early phase, low error = near the solution (e.g. Maratos effect)."""
    st = steps[steps.success & np.isfinite(steps.kkt_before) & (steps.kkt_before > 0)]
    if st.empty:
        return False
    edges = np.arange(-8, 5)                           # log10 error bins: 1e-8 ... 1e4
    st = st.assign(bin=pd.cut(np.log10(st.kkt_before), edges, labels=edges[:-1] + 0.5))
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for m in [m for m in METHODS if m in set(st.method) and m != "al_lbfgsb"]:   # L-BFGS-B: no visible rejections
        g = st[st.method == m].groupby("bin", observed=True).accepted.agg(["size", lambda a: (~a).mean()])
        g = g[g["size"] >= 5]                         # skip bins with too few attempts
        if len(g):
            ax.plot(g.index.astype(float), g.iloc[:, 1], color=COLORS[m], linestyle=STYLES[m],
                    marker=MARKERS[m], markersize=5, label=m)
    ax.invert_xaxis()                                  # left = far from solution, right = close
    ax.set_xlabel(r"$\log_{10}$ KKT error when the step was attempted  (left: early, right: near solution)")
    ax.set_ylabel("rejected fraction")
    ax.set_title("When are steps rejected? (solved runs, bins with >= 5 attempts)", fontsize=10, loc="left")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return True


# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("resdir", help="results folder (with summary_all.csv or per-job CSV files)")
    ap.add_argument("--out", default=None, help="output folder (default <resdir>/analysis)")
    ap.add_argument("--sets", default=None, help="only these problem sets, e.g. eq,ineq")
    ap.add_argument("--trace", default=None, help="comma-separated problems for per-iteration trace plots")
    args = ap.parse_args()
    out = args.out or os.path.join(args.resdir, "analysis")
    os.makedirs(out, exist_ok=True)

    summary = load_summary(args.resdir)
    if args.sets:
        summary = summary[summary.set.isin(args.sets.split(","))]
    summary = summary[summary.method.isin(METHODS)]
    steps = collect_steps(args.resdir, summary)
    steps.to_csv(os.path.join(out, "steps.csv"), index=False)

    results_table(summary, out)
    ms = method_summary(summary, steps, out)
    perf_profile(summary, "grad_evals", "gradient evaluations", os.path.join(out, "perf_profile_grad.png"))
    perf_profile(summary, "cpu_sec", "CPU seconds", os.path.join(out, "perf_profile_cpu.png"))
    if len(steps):
        step_ecdf(steps, os.path.join(out, "step_ecdf.png"))
        rejections_plot(steps, os.path.join(out, "rejections.png"))
        step_vs_ratio(steps, os.path.join(out, "step_vs_ratio.png"))
        toy_kappa(summary, steps, os.path.join(out, "toy_kappa.png"))
    if not local_rate(args.resdir, summary, os.path.join(out, "local_rate.png")):
        print("local_rate.png skipped: no *_iterates.npz (run with --store_x)")
    if len(steps) and rejections_vs_kkt(steps, os.path.join(out, "rejections_vs_kkt.png")) is False:
        print("rejections_vs_kkt.png skipped: no kkt_before (results from an older code version)")
    hist = load_histories(args.resdir, summary)
    for p in (args.trace or "").split(","):
        if p:
            trace(args.resdir, summary, p, os.path.join(out, f"trace_{p}.png"))
            if len(hist):
                convergence(hist, p, os.path.join(out, f"convergence_{p}.png"))

    pd.set_option("display.width", 200)
    print(ms.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"\n{len(summary)} runs, {len(steps)} step attempts -> {out}")


if __name__ == "__main__":
    main()
