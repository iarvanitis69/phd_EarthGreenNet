#!/usr/bin/env python
"""Run common-spacetime Eikonal inversion with discrete-adjoint L-BFGS-B."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from new_idea_eikonal.cli import entry
if __name__=='__main__':entry('lbfgsb')
