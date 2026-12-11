"""Measure geometry and forward mismatch at identical TSVD rank."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import sparse
import yaml

from inversion import RaySVD
from verify import read_rows


def decompose(folder):
    config = yaml.safe_load((folder / "config.yaml").read_text())
    reference = 1 / config["reference_velocity_km_s"]
    pairs = read_rows(folder / "pairs.csv.gz")
    train = np.array([pair["split"] == "training" for pair in pairs])
    matrix = sparse.load_npz(folder / "ray_matrix.npz")[train]
    svd = RaySVD(matrix, config["svd_max_active_voxels"])
    metrics = []
    for row in read_rows(folder / "comparison.csv"):
        if row["experiment"] != "B":
            continue
        model = int(row["model"])
        rank = int(row["retained_rank"])
        truth = np.load(folder / f"truth_{model:04d}.npz")["slowness"].ravel() - reference
        estimate = np.load(folder / f"model_{model:04d}_B.npz")["slowness"].ravel() - reference
        vectors = svd.vt[:rank]
        # At a common cutoff the noiseless straight-data solution is P_r ds_true.
        projected = np.zeros_like(truth)
        projected[svd.active] = vectors.T @ (vectors @ truth[svd.active])
        geometry = truth - projected
        mismatch = estimate - projected
        assert np.isclose(geometry @ mismatch, 0, atol=1e-10)
        signal = np.linalg.norm(truth)
        metrics.append(dict(
            model=model, cutoff=row["cutoff"], retained_rank=rank,
            geometry_loss_l2_s_km=np.linalg.norm(geometry),
            forward_mismatch_l2_s_km=np.linalg.norm(mismatch),
            combined_error_l2_s_km=np.linalg.norm(estimate-truth),
            geometry_loss_relative_to_signal=np.linalg.norm(geometry)/signal if signal else None,
            forward_mismatch_relative_to_signal=np.linalg.norm(mismatch)/signal if signal else None))
    with (folder / "matched_cutoff.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    decompose(parser.parse_args().folder)
