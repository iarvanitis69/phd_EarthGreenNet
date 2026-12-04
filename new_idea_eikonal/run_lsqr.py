#!/usr/bin/env python
"""Run common-spacetime Eikonal inversion with iterative LSQR."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from new_idea_eikonal.cli import entry
if __name__=='__main__':entry('lsqr')
