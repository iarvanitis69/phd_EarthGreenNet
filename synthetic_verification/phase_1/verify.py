"""Independently verify persisted Phase 1 artifacts using the recorded real geometry."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy import sparse
import yaml


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(folder):
    audit = json.loads((folder / "audit.json").read_text())
    assert audit["completed"]
    config = yaml.safe_load((folder / "config.yaml").read_text())
    reference = 1 / config["reference_velocity_km_s"]
    pairs = read_rows(folder / "pairs.csv.gz")
    matrix = sparse.load_npz(folder / "ray_matrix.npz")
    labels = np.array([row["split"] for row in pairs])
    names = np.array([row["event"] for row in pairs])
    train, val, test = (labels == split for split in ("training", "validation", "test"))
    assert len(set(names[train]) & set(names[val | test])) == 0
    assert len(set(names[val]) & set(names[test])) == 0
    assert len({(row["event"], row["station"]) for row in pairs}) == len(pairs)
    xyz = lambda kind: np.asarray([[float(row[f"{kind}_{a}_km"]) for a in "xyz"] for row in pairs])
    source, receiver = xyz("source"), xyz("station")
    coverage = np.load(folder / "coverage.npz")
    high = coverage["origin"] + np.asarray(coverage["train_counts"].shape) * coverage["spacing"]
    direction = receiver - source
    # Every ray begins inside the box. Its first exit is the minimum over axes.
    with np.errstate(divide="ignore", invalid="ignore"):
        exit_time = np.where(direction == 0, np.inf,
                             (np.where(direction > 0, high, coverage["origin"]) - source) / direction)
    distance = np.linalg.norm(direction, axis=1)
    np.testing.assert_allclose(np.asarray(matrix.sum(axis=1)).ravel(),
                               np.minimum(1, exit_time.min(axis=1)) * distance, atol=1e-8)
    active = matrix[train].getnnz(axis=0) > 0
    if audit["pilot"]:
        dense = matrix[train][:, active].toarray()
        _, singular, direct_vt = np.linalg.svd(dense, full_matrices=False)
        archived = np.array([float(row["sigma_km"]) for row in read_rows(folder / "singular_values.csv")])
        np.testing.assert_allclose(singular, archived, rtol=1e-10, atol=1e-10)
    comparisons = read_rows(folder / "comparison.csv")
    scan = read_rows(folder / "validation.csv")
    inside_distance = np.asarray(matrix.sum(axis=1)).ravel()
    assert len(comparisons) == 2 * len(config["gaussian_counts"])
    for row in comparisons:
        count = int(row["model"])
        suffix = f"{count:04d}_{row['experiment']}"
        truth = np.load(folder / f"truth_{count:04d}.npz")["slowness"].ravel()
        outputs = np.load(folder / f"model_{suffix}.npz")
        result = outputs["slowness"].ravel()
        diagonal = outputs["resolution_diagonal"].ravel()
        retained = int(row["retained_rank"])
        valid_scores = [
            (float(score["validation_rmse_ms"]), int(score["retained_rank"]), score["cutoff"])
            for score in scan if score["model"] == row["model"] and
            score["experiment"] == row["experiment"] and score["positive_model"] == "True"
        ]
        best = min(valid_scores, key=lambda score: score[:2])
        assert (float(row["validation_rmse_ms"]), retained, row["cutoff"]) == best
        np.testing.assert_array_equal(result[~active], reference)
        np.testing.assert_allclose(diagonal.sum(), retained, atol=1e-9)
        np.testing.assert_allclose(outputs["error"].ravel(), result - truth)
        assert np.all((diagonal >= 0) & (diagonal <= 1))
        assert np.all(result > 0)
        np.testing.assert_array_equal(outputs["unreliable"].ravel(), diagonal < config["resolution_diagonal_min"])
        np.testing.assert_allclose(np.max(np.abs(truth - reference)),
                                   reference * config["max_relative_perturbation"] if count else 0)
        arrivals = read_rows(folder / f"arrivals_{suffix}.csv.gz")
        assert [(r["event"], r["station"]) for r in arrivals] == [(r["event"], r["station"]) for r in pairs]
        target = np.array([float(r["synthetic_travel_s"]) for r in arrivals])
        apparent = np.array([float(r["apparent_slowness_s_km"]) for r in arrivals])
        external = np.array([float(r["outside_reference_s"]) for r in arrivals])
        np.testing.assert_allclose(apparent * distance, target)
        np.testing.assert_allclose(external, np.maximum(0, distance - inside_distance) * reference)
        if row["experiment"] == "A":
            np.testing.assert_allclose(target, distance * reference + matrix @ (truth - reference))
        if audit["pilot"]:
            basis = direct_vt[:retained]
            expected = basis.T @ ((dense @ basis.T).T @ ((target - distance * reference)[train])
                                  / singular[:retained]**2)
            np.testing.assert_allclose(result[active] - reference, expected, rtol=1e-6, atol=1e-10)
        assert all(bool(r["test_eikonal_prediction_s"]) == held_out for r, held_out in zip(arrivals, test))
        residual = np.array([float(r["test_eikonal_residual_ms"]) for r in arrivals if r["split"] == "test"])
        np.testing.assert_allclose(np.sqrt(np.mean(residual**2)), float(row["test_reconstruction_eikonal_rmse_ms"]))
    return dict(passed=True, model_experiments=len(comparisons), rays=len(pairs), independent_dense_svd=audit["pilot"])


def save_verification(folder):
    result = verify(folder)
    (folder / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    save_verification(parser.parse_args().folder)
