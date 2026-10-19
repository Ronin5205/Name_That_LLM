"""Compatibility entry point: real smoke checks for both external-data SVC notebooks.

Requires numpy/pandas/scipy/sklearn/matplotlib/nbformat. When pyarrow is absent,
Parquet IO is isolated explicitly; the classifier fits and predictions remain real.
"""
from pathlib import Path
import runpy
import sys


if __name__ == '__main__':
    validator = Path(__file__).with_name('validate_external_linearsvc.py')
    sys.argv = [str(validator), '--smoke']
    runpy.run_path(str(validator), run_name='__main__')
