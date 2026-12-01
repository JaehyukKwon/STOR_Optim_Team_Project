# ── 0. Allocate a compute node (inside a tmux session on longleaf-login5) ──
tmux                                   # to re-enter later: tmux attach
srun -p general -N 1 -n 1 -c 8 --mem=32G -t 24:00:00 --pty bash      # → node c1122

# ── 1. Environment ──
module load python/3.12.4
python -m venv ~/venvs/stor893
source ~/venvs/stor893/bin/activate
pip install numpy scipy pandas matplotlib tabulate
cd ~ && unzip -o stor893_project.zip && cd ~/stor893_project
# S2MPJ is linked (symlink) as stor893_project/S2MPJ
python tests/test_solvers.py           # sanity check of the solvers (31/32 pass is expected)

# ── 2. Problem selection ──
python tools/select_problems.py --per_set 30      # → problem_lists/selected_{eq,eqbound,ineq}.txt

# ── 3. Experiments (8 workers, 1800 s limit per run) ──
# E1: 90 CUTEst problems × 7 methods (570 runs, about 1 h 40 min)
python parallel_run.py --workers 8 --job_timeout 1800 -- \
  --sets all --problems "@problem_lists/selected_{set}.txt" --methods all --store_x --outdir results_v2_E1
# E2: MARATOS from a point on the constraint circle (cos 0.3, sin 0.3)
python parallel_run.py -- --sets eq --problems MARATOS --methods all --store_x \
  --x0 0.955336,0.295520 --outdir results_v2_E2_circle
# E3: 144 toy QPs (912 runs)
python -m alg.toy_problems                        # → problem_lists/toyprobs.txt
python parallel_run.py --workers 8 --job_timeout 1800 -- \
  --sets toy --nprobs 1000 --methods all --store_x --outdir results_v2_E3

# ── 4. KKT re-check after fixing the checker (no experiments rerun) ──
python tools/reverify.py results_v2_E1 results_v2_E3

# ── 5. Analysis and digest (updated analyze.py: per-set performance profiles, verified-based, 600 dpi) ──
python analysis/analyze.py results_v2_E1 --trace HS71,HS43
python analysis/analyze.py results_v2_E2_circle --trace MARATOS
python analysis/analyze.py results_v2_E3
python analysis/digest.py --e1 results_v2_E1 --e2 results_v2_E2_circle --e3 results_v2_E3

# ── 6. Package the results for download ──
zip -r results_for_slides.zip results_digest \
  results_v2_E1/analysis results_v2_E2_circle/analysis results_v2_E3/analysis \
  results_v2_E1/summary_all.csv results_v2_E2_circle/summary_all.csv results_v2_E3/summary_all.csv \
  results_v2_E1/run_config.json -x "*/steps.csv"