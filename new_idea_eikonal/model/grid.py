"""Cell centers and physical depths; actual axes X east/Y north/Z up."""
from dataclasses import replace
from pathlib import Path
from eikonal_inversion.data import Grid, load_grid

def load_model(folder: Path, config: dict) -> Grid:
    """Read inspected voxel schema without changing the existing grid loader."""
    grid=load_grid(folder,dict(minimum_factor=.8,maximum_factor=1.2),config['reference_velocity_model'])
    low,high=config['velocity_bounds']
    return replace(grid,minimum=grid.reference/high,maximum=grid.reference/low)
