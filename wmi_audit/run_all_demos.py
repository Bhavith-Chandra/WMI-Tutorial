"""Reproduce every v5 number (T1-T6 re-run with the package, B1-B5, C6, cost table) from the saved models.

    python run_all_demos.py                       # outputs in ./out (results_v5.json + v5_*.csv)
    python run_all_demos.py --results PATH.json   # also merge into an existing results.json under key "v5"
    python run_all_demos.py --train-planted       # first retrain the B1 planted models (about 3 min per model, CPU)
    python run_all_demos.py --tests               # run the pytest suite first
    python run_all_demos.py --novel               # also run scripts in novel/ and demos/novel/ (if present)

The PushBall datasets are regenerated deterministically (seed 12345) on first use and cached in models/data.npz
(set WMI_DATA to use an existing copy). Timings in the cost table are wall-clock on the machine you run on.
"""
import os, sys, subprocess, argparse, time

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--results', default=None); ap.add_argument('--csv-dir', default=None)
ap.add_argument('--train-planted', action='store_true'); ap.add_argument('--tests', action='store_true')
ap.add_argument('--novel', action='store_true', help='also run novel/*.py demo scripts if present')
ap.add_argument('--threads', default=os.environ.get('THREADS', '2'))
a = ap.parse_args()
env = dict(os.environ, THREADS=a.threads, PYTHONUNBUFFERED='1')


def run(cmd, cwd):
    print('>>', ' '.join(cmd), flush=True); t = time.time()
    subprocess.run(cmd, cwd=cwd, env=env, check=True)
    print(f'   done in {time.time() - t:.0f} s', flush=True)


if a.tests:
    run([sys.executable, '-m', 'pytest', '-q', 'tests'], HERE)
if a.train_planted:
    for v in ['mu_input', 'vel_obs']:
        for s in ['0', '1', '2']:
            run([sys.executable, 'train_planted.py', v, s], os.path.join(HERE, 'demos'))
for script in ['t1_t6.py', 'b1_planted.py', 'b1_posthoc.py', 'v5_b.py', 'cost_extra.py']:
    run([sys.executable, script], os.path.join(HERE, 'demos'))
if a.novel:                                   # optional: scripts contributed under novel/ (run in name order)
    for nd in [os.path.join(HERE, 'novel'), os.path.join(HERE, 'demos', 'novel')]:
        if os.path.isdir(nd):
            for f in sorted(x for x in os.listdir(nd) if x.endswith('.py') and not x.startswith('_')):
                run([sys.executable, f], nd)
agg = [sys.executable, 'aggregate_v5.py']
if a.results: agg += ['--results', os.path.abspath(a.results)]
if a.csv_dir: agg += ['--csv-dir', os.path.abspath(a.csv_dir)]
run(agg, os.path.join(HERE, 'demos'))
