"""Run run_experiments.py jobs in parallel on one node (e.g. one Longleaf job with 8 CPUs).

Every (set, problem, method) job runs in its own single-threaded Python process. Jobs are queued
set -> problem -> method, so with 8 workers the methods for one problem run side by side and the
next problem starts as soon as a worker is free. Each job has a time limit, so one slow solver
cannot hold up the rest.

    python parallel_run.py --workers 8 --job_timeout 3600 -- --sets all --nprobs 10 --methods all

Everything after "--" is passed to run_experiments.py unchanged (same options as there).
At the end all summary rows of this run are merged into <outdir>/summary_all.csv.
"""
import os
import sys
import csv
import time
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_experiments as rx


def run_one(i, job, forwarded, timeout, outdir, logdir):
    """Run job #i in a fresh process; return (i, job, status, wall seconds)."""
    which, name, method = job
    log_path = os.path.join(logdir, f"{i:05d}_{which}_{method}_{name}.log")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONWARNINGS="ignore")   # one core per job
    cmd = [sys.executable, os.path.join(HERE, "run_experiments.py"), *forwarded,
           "--index", str(i), "--quiet"]
    t0 = time.time()
    with open(log_path, "w") as log:
        try:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=timeout)
            status = "done" if proc.returncode == 0 else f"exit {proc.returncode}"
        except subprocess.TimeoutExpired:
            status = "timeout"
    wall = time.time() - t0
    summary = os.path.join(outdir, f"{which}_{method}_{name}.csv")
    if status != "done" or not os.path.exists(summary):
        # the solver never wrote its summary (timeout / crash): write one so the run is not lost
        rx.write_csv([{"problem": name, "set": which, "method": method, "success": False,
                       "status": status, "cpu_sec": wall, "error": f"see {log_path}"}], summary)
    return i, job, status, wall


def merge_summaries(jobs, outdir, path):
    rows = []
    for which, name, method in jobs:
        f = os.path.join(outdir, f"{which}_{method}_{name}.csv")
        if os.path.exists(f):
            with open(f) as fh:
                rows += list(csv.DictReader(fh))
    rx.write_csv(rows, path)
    return rows


def print_table(rows, methods):
    """problem x method table of status and CPU seconds."""
    cell = {}
    for r in rows:
        st = "ok" if r.get("success") == "True" else r.get("status", "?")
        cpu = r.get("cpu_sec") or "nan"
        cell[(r["set"], r["problem"], r["method"])] = f"{st[:9]} {float(cpu):6.1f}s"
    keys = sorted({(r["set"], r["problem"]) for r in rows}, key=lambda k: (k[0], k[1]))
    print(f"\n{'set/problem':22s}" + "".join(f"{m:>18s}" for m in methods))
    for s, p in keys:
        print(f"{s + '/' + p:22s}" + "".join(f"{cell.get((s, p, m), '-'):>18s}" for m in methods))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)),
                    help="parallel processes (default: $SLURM_CPUS_PER_TASK, else 8)")
    ap.add_argument("--job_timeout", type=float, default=3600, help="seconds per (problem, method) job")
    ap.add_argument("--logdir", default=os.path.join(HERE, "logs", "jobs"), help="one log file per job")
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="options for run_experiments.py, after --")
    args = ap.parse_args()
    forwarded = args.rest[1:] if args.rest[:1] == ["--"] else args.rest

    # same parser and job list as run_experiments.py, so --index i means the same job here and there
    p = rx.build_parser()
    rargs = p.parse_args(forwarded)
    if rargs.index is not None or rargs.list_jobs:
        p.error("do not pass --index / --list-jobs to parallel_run.py")
    jobs = rx.build_jobs(rargs, p)
    methods = list(dict.fromkeys(m for _, _, m in jobs))
    os.makedirs(rargs.outdir, exist_ok=True)
    os.makedirs(args.logdir, exist_ok=True)
    rx.save_config(rargs, os.path.join(rargs.outdir, "run_config.json"),
                   {"n_jobs": len(jobs), "workers": args.workers, "job_timeout": args.job_timeout,
                    "forwarded": " ".join(forwarded)})
    print(f"{len(jobs)} jobs, {args.workers} workers, timeout {args.job_timeout:.0f}s per job", flush=True)

    t0, done = time.time(), 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:   # threads only wait on subprocesses
        futures = [pool.submit(run_one, i, job, forwarded, args.job_timeout, rargs.outdir, args.logdir)
                   for i, job in enumerate(jobs)]
        for fut in as_completed(futures):
            i, (which, name, method), status, wall = fut.result()
            done += 1
            print(f"[{done:4d}/{len(jobs)}  {time.time() - t0:7.0f}s]  #{i:<4d} {which:7s} {name:10s} "
                  f"{method:10s} {status:8s} {wall:7.1f}s", flush=True)

    rows = merge_summaries(jobs, rargs.outdir, os.path.join(rargs.outdir, "summary_all.csv"))
    print_table(rows, methods)
    print(f"\nall done in {time.time() - t0:.0f}s; summary: {os.path.join(rargs.outdir, 'summary_all.csv')}")


if __name__ == "__main__":
    main()
