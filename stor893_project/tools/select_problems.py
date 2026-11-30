"""Select a balanced subset of the S2MPJ problem lists (run once, on a machine with S2MPJ).

    python tools/select_problems.py                         # 20 per set, defaults below
    python tools/select_problems.py --per_set 25 --max_n 300 --include MARATOS,HS71

Step 1 loads every problem in problem_lists/{equalityprobs,equalityboundsprobs,inequalityprobs}.txt
and records its size and structure in problem_lists/problem_info.csv (cached: delete the file to redo).
Step 2 picks --per_set problems per set:
  * size filter: n <= --max_n and n + m <= --max_nm (keeps the dense IPM fast),
  * at most --per_family problems per family (name prefix: HS, BT, LUKVLE, ...), so one family
    of near-identical problems cannot dominate,
  * spread over constraint-ratio bins m/n (few / some / many constraints) and over sizes,
  * problems in --include are always taken (if they load).
The choice is random but reproducible (--seed). Output: problem_lists/selected_<set>.txt, used with
    python parallel_run.py -- --sets all --problems "@problem_lists/selected_{set}.txt" ...
"""
import os
import re
import sys
import time
import argparse
import importlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from alg.common import read_bounds

FILES = {"eq": "equalityprobs.txt", "eqbound": "equalityboundsprobs.txt", "ineq": "inequalityprobs.txt"}


def family(name):
    """HS71 -> HS, LUKVLE12 -> LUKVLE, BT10 -> BT, HS35MOD -> HS, CmRELOAD -> CMRELOAD."""
    m = re.match(r"[A-Za-z]+", name)
    return (m.group(0) if m else name).upper()


def describe(name, which):
    t = time.time()
    prob = getattr(importlib.import_module(name), name)()
    xl, xu, cl, cu = read_bounds(prob)
    eq = np.abs(cu - cl) <= 1e-10
    return dict(set=which, problem=name, family=family(name), n=prob.n, m=prob.m,
                n_eq=int(eq.sum()), n_ineq=int((~eq).sum()),
                n_bounds=int(np.isfinite(xl).sum() + np.isfinite(xu).sum()),
                load_sec=round(time.time() - t, 2), error="")


def collect(listdir, info_path):
    if os.path.exists(info_path):
        print(f"using cached {info_path} (delete it to re-scan)")
        return _read_info(info_path)
    rows = []
    for which, fname in FILES.items():
        with open(os.path.join(listdir, fname)) as fh:
            names = list(dict.fromkeys(l.strip() for l in fh if l.strip()))
        for i, name in enumerate(names):
            try:
                rows.append(describe(name, which))
            except Exception as e:                     # some S2MPJ problems fail to load
                rows.append(dict(set=which, problem=name, family=family(name), error=f"{type(e).__name__}: {e}"))
            r = rows[-1]
            print(f"[{which} {i + 1}/{len(names)}] {name:12s} n={r.get('n', '?')} m={r.get('m', '?')} {r['error']}",
                  flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(info_path, index=False)
    return _read_info(info_path)


def _read_info(path):
    df = pd.read_csv(path)
    df["error"] = df["error"].fillna("").astype(str)
    return df


def select(df, which, per_set, max_n, max_nm, per_family, include, seed):
    d = df[(df.set == which) & (df.error == "")].copy()
    d["n"], d["m"] = d.n.astype(float).astype(int), d.m.astype(float).astype(int)
    d = d[(d.n <= max_n) & (d.n + d.m <= max_nm)]
    d["ratio"] = d.m / d.n
    d["ratio_bin"] = pd.cut(d.ratio, [-1, 0.25, 0.75, np.inf], labels=["few (m/n<=0.25)", "some", "many (m/n>0.75)"])
    rng = np.random.default_rng(seed)
    chosen = [p for p in include if p in set(d.problem)]
    fam_count = d[d.problem.isin(chosen)].family.value_counts().to_dict()
    # round-robin over ratio bins; inside a bin prefer families not used yet, then smaller problems
    pools = {b: d[d.ratio_bin == b].sample(frac=1, random_state=int(rng.integers(1 << 31)))
             for b in d.ratio_bin.cat.categories}
    while len(chosen) < per_set and any(len(p) for p in pools.values()):
        for b, pool in pools.items():
            if len(chosen) >= per_set or pool.empty:
                continue
            pool = pool[~pool.problem.isin(chosen)]
            ok = pool[pool.family.map(lambda f: fam_count.get(f, 0) < per_family)]
            if ok.empty:
                pools[b] = pool.iloc[0:0]
                continue
            ok = ok.assign(used=ok.family.map(lambda f: fam_count.get(f, 0))).sort_values(["used", "n"], kind="stable")
            pick = ok.iloc[0]
            chosen.append(pick.problem)
            fam_count[pick.family] = fam_count.get(pick.family, 0) + 1
            pools[b] = pool[pool.problem != pick.problem]
    return d[d.problem.isin(chosen)].set_index("problem").loc[chosen].reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per_set", type=int, default=20)
    ap.add_argument("--max_n", type=int, default=200, help="largest number of variables")
    ap.add_argument("--max_nm", type=int, default=500, help="largest n + m")
    ap.add_argument("--per_family", type=int, default=3, help="at most this many problems per name family")
    ap.add_argument("--include", default="MARATOS,HS71,HS43,HS35,HS6,HS7",
                    help="always include these (if they pass loading and the size filter)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--s2mpj", default=os.path.join(HERE, "S2MPJ"))
    ap.add_argument("--listdir", default=os.path.join(HERE, "problem_lists"))
    args = ap.parse_args()
    sys.path.append(args.s2mpj)
    sys.path.append(os.path.join(args.s2mpj, "python_problems"))

    df = collect(args.listdir, os.path.join(args.listdir, "problem_info.csv"))
    include = [p.strip() for p in args.include.split(",") if p.strip()]
    for which in FILES:
        sel = select(df, which, args.per_set, args.max_n, args.max_nm, args.per_family, include, args.seed)
        path = os.path.join(args.listdir, f"selected_{which}.txt")
        with open(path, "w") as fh:
            fh.write("\n".join(sel.problem) + "\n")
        print(f"\n{which}: {len(sel)} problems -> {path}")
        print(sel[["problem", "family", "n", "m", "n_eq", "n_ineq", "n_bounds", "ratio_bin"]].to_string(index=False))


if __name__ == "__main__":
    main()
