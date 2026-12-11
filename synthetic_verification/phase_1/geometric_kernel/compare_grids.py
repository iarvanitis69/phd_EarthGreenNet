"""Compare the two Phase 1 grids at each common experiment setting."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from naming import ArtifactNames
from report import read


def geometry_hash(folder):
    import gzip

    with gzip.open(folder / "pairs.csv.gz", "rb") as stream:
        return sha256(stream.read()).hexdigest()


def read_grid(folder):
    audit = json.loads((folder / "audit.json").read_text())
    assert audit["completed"]
    side = audit["spacing_km"][0]
    names = ArtifactNames(side)
    inverse = {key: scale for scale, key in names.kernels.items()}
    inverse[names.straight_ray] = "straight_ray"
    rows = {}
    for row in read(folder / "comparison.csv"):
        key = (row["experiment"], inverse[row["kernel"]], int(row["model"]),
               int(row["events"]), row["solution"])
        rows[key] = row
    return side, rows


def compare(coarse, fine, output):
    if geometry_hash(coarse) != geometry_hash(fine):
        raise ValueError("Geometry or event order differs between grids")
    for filename in ("splits.csv", "geometry_counts.csv"):
        if read(coarse/filename) != read(fine/filename):
            raise ValueError(f"Different {filename} across grids")
    coarse_side, coarse_rows = read_grid(coarse)
    fine_side, fine_rows = read_grid(fine)
    if coarse_rows.keys() != fine_rows.keys():
        raise ValueError("The study grids contain different experiment settings")
    fields = ("test_rmse_ms", "test_initial_rmse_ms", "delta_relative_l2", "final_l2_all",
              "sign_recovered_pct", "retained_rank", "resolved_voxels", "nonpositive_voxels")
    results = []
    for key in coarse_rows:
        experiment, ratio, count, events, solution = key
        coarse_row, fine_row = coarse_rows[key], fine_rows[key]
        coordinates = dict(experiment=experiment, sigma_voxel=ratio, gaussians=count,
                           training_events=events, solution=solution)
        for label, side, row in (("5km", coarse_side, coarse_row), ("2p5km", fine_side, fine_row)):
            coordinates[f"{label}_inverse_sigma_km"] = side*ratio if isinstance(ratio, float) else ""
            coordinates[f"{label}_forward_sigma_km"] = side*(ratio if experiment=="A" else 1)
            coordinates[f"{label}_factorization"] = row.get("factorization","exact_svd")
            coordinates[f"{label}_captured_energy_fraction"] = row.get("captured_frobenius_energy_fraction",1)
            coordinates.update({f"{label}_{field}":row[field] for field in fields})
        results.append(coordinates)
    with (output/"grid_comparison.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)

    largest = max(row["training_events"] for row in results)
    fig,axes = plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for i, experiment in enumerate(("A","B")):
        for j, field in enumerate(("test_rmse_ms","delta_relative_l2")):
            ax = axes[i,j]
            for ratio in (0.5,1.,2.):
                subset = sorted([row for row in results if row["experiment"]==experiment
                                 and row["sigma_voxel"]==ratio and row["solution"]=="selected"
                                 and row["training_events"]==largest and row["gaussians"]],
                                key=lambda row:row["gaussians"])
                x = [row["gaussians"] for row in subset]
                line, = ax.plot(x,[float(row[f"5km_{field}"]) for row in subset],
                                "o-", label=f"5 km voxel · σ/side={ratio:g}")
                ax.plot(x,[float(row[f"2p5km_{field}"]) for row in subset],
                        "x--",color=line.get_color(),label=f"2.5 km voxel · σ/side={ratio:g}")
            ax.set(xscale="log",yscale="log",xlabel="Number of Gaussian anomalies",
                   ylabel="Test RMSE (ms)" if j==0 else "Relative δS error",
                   title=f"Experiment {experiment}")
            ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=7)
    fig.savefig(output/"grid_comparison.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coarse",type=Path)
    parser.add_argument("fine",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    compare(args.coarse,args.fine,args.output)
