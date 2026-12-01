"""Recompute the independent KKT check (alg/common.py: kkt_check) for finished runs, without rerunning.

    python tools/reverify.py results_v2_E1 results_v2_E2 results_v2_E3

Needs the final points saved by --store_x (<set>_<method>_<problem>_iterates.npz, key x_final) and S2MPJ.
Updates kkt_stat, kkt_feas, kkt_comp, kkt and verified in <dir>/summary_all.csv; the previous file is
kept as summary_all.before_reverify.csv. Runs without a saved final point keep their old values.
"""
import os
import sys
import argparse
import importlib
import warnings
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from alg.common import kkt_check
from alg.toy_problems import is_toy, make_toy


def load_problem(name):
    if is_toy(name):
        return make_toy(name)
    return getattr(importlib.import_module(name), name)()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("resdirs", nargs="+")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--verify_factor", type=float, default=10.0)
    ap.add_argument("--s2mpj", default=os.path.join(HERE, "S2MPJ"))
    args = ap.parse_args()
    sys.path.append(args.s2mpj)
    sys.path.append(os.path.join(args.s2mpj, "python_problems"))
    warnings.filterwarnings("ignore")

    for d in args.resdirs:
        path = os.path.join(d, "summary_all.csv")
        s = pd.read_csv(path)
        s.to_csv(os.path.join(d, "summary_all.before_reverify.csv"), index=False)
        before = s["verified"].astype(str).eq("True").copy() if "verified" in s else None
        cache, done = {}, 0
        for i, r in s.iterrows():
            f = os.path.join(d, f"{r['set']}_{r['method']}_{r['problem']}_iterates.npz")
            if not os.path.exists(f):
                continue
            try:
                if r["problem"] not in cache:
                    cache[r["problem"]] = load_problem(r["problem"])
                chk = kkt_check(cache[r["problem"]], np.load(f)["x_final"])
            except Exception as e:
                print(f"  {r['problem']} {r['method']}: {type(e).__name__}: {e}")
                continue
            for k, v in chk.items():
                s.loc[i, k] = v
            s.loc[i, "verified"] = bool(chk["kkt"] <= args.verify_factor * args.tol)
            done += 1
        s.to_csv(path, index=False)
        after = s["verified"].astype(str).eq("True")
        print(f"{d}: re-checked {done}/{len(s)} runs")
        if before is not None:
            t = pd.DataFrame({"verified before": before.groupby(s.method).sum(),
                              "verified after": after.groupby(s.method).sum(), "runs": s.groupby("method").size()})
            print(t.to_string(), "\n")


if __name__ == "__main__":
    main()
