"""Regenerate every v5 figure (figures/v5/*.pdf); each script prints the data files it reads."""
import subprocess, sys, glob, os
here = os.path.dirname(os.path.abspath(__file__))
for f in sorted(glob.glob(os.path.join(here, 'fig_*.py'))):
    r = subprocess.run([sys.executable, f], cwd=here)
    if r.returncode: sys.exit(f'failed: {f}')
