"""Run the self-contained stabilized SAFIB project from any working directory."""
from pathlib import Path
import runpy
import sys

if __name__ == '__main__':
    source = Path(__file__).resolve().parent / 'src'
    sys.path.insert(0, str(source))
    sys.argv[0] = str(source / 'main.py')
    runpy.run_path(str(source / 'main.py'), run_name='__main__')
