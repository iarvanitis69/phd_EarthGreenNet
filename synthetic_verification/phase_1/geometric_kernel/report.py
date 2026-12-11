"""Check persisted results and render comparisons using the full held-out evaluation."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from kernels import load_kernel
from naming import ArtifactNames, training_file
from volume_view import write_volume_view


def kernel_labels(side, names):
    return {**{key: f"σ = {side * relative:g} km" for relative, key in names.kernels.items()},
            names.straight_ray: "Straight ray"}


def read(path):
    opener = gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",newline="") as stream:
        return list(csv.DictReader(stream))


def verify(folder, pilot=None):
    audit = json.loads((folder/"audit.json").read_text())
    assert audit["completed"]
    names = ArtifactNames(audit["spacing_km"][0])
    labels = kernel_labels(audit["spacing_km"][0], names)
    pairs = read(folder/"pairs.csv.gz")
    split = read(folder/"splits.csv")
    memberships = {row["event"]:row["split"] for row in split}
    assert len(memberships)==len(split)==audit["events"]
    assert len(pairs)==audit["rays"]
    assert all(memberships[row["event"]]==row["split"] for row in pairs)
    event_sites = {(row["event"],row["physical_site"]) for row in pairs}
    assert len(event_sites)==len(pairs)
    if pilot is not None:
        pilot_events = {row["event"] for row in read(pilot/"splits.csv")}
        assert pilot_events <= {event for event,group in memberships.items() if group=="training"}
    rows = read(folder/"comparison.csv")
    assert len(rows)==audit["model_experiment_rows"]
    validation = {}
    for key in labels:
        for row in read(folder/names.kernel_folder(key)/"validation.csv"):
            ident = (row["experiment"],key,row["events"],row["model"])
            val = float(row["validation_rmse_ms"])
            item = (round(val,9),int(row["rank"]),row["cutoff"],val)
            if ident not in validation or item[:2]<validation[ident][:2]:
                validation[ident] = item
    for row in rows:
        ident = (row["experiment"],row["kernel"],row["events"],row["model"])
        if row["solution"]=="selected":
            best = validation[ident]
            assert int(row["retained_rank"])==best[1] and row["cutoff"]==best[2]
            assert float(row["validation_rmse_ms"])==best[3]
        if row["experiment"]=="B":
            assert row["forward_kernel"]==names.common_forward
        if row["model"]=="0":
            assert float(row["test_rmse_ms"])==0 and row["delta_relative_l2"]==""
    largest = max(int(row["events"]) for row in rows)
    per_ray_count = 0
    for key in labels:
        predictions = folder/names.kernel_folder(key)/"test_predictions.csv.gz"
        if predictions.exists():
            summary = {(r["experiment"],r["model"],r["solution"]):float(r["test_rmse_ms"])
                       for r in rows if r["kernel"]==key and int(r["events"])==largest}
            totals = {}
            with gzip.open(predictions,"rt",newline="") as fh:
                for r in csv.DictReader(fh):
                    assert pairs[int(r["pair_row"])]["split"]=="test"
                    ident = (r["experiment"],r["model"],r["solution"])
                    total = totals.setdefault(ident,[0.,0])
                    total[0] += float(r["residual_ms"])**2
                    total[1] += 1
                    per_ray_count += 1
            for ident,(sum_sq,n) in totals.items():
                np.testing.assert_allclose(np.sqrt(sum_sq/n),summary[ident],atol=1e-10)
    gaussian = [read(folder/f"arrivals_{key}.csv.gz")[:10] if audit["pilot"] else sample_arrivals(folder,key)
                for key in names.kernels.values()]
    for key,arrivals in zip(names.kernels.values(),gaussian):
        matrix = load_kernel(folder/names.kernel_folder(f"kernel_{key}"))
        assert matrix.shape == (len(pairs),np.prod(audit["grid_shape"]))
        n = len(arrivals)//5
        lengths = [float(arrivals[i*5]["inside_km"]) for i in range(n)]
        np.testing.assert_allclose(np.asarray(matrix[:n].sum(axis=1)).ravel(),lengths,atol=1e-10)
        assert np.all(matrix[:n].data >= 0)
    return rows,largest,dict(passed=True,pilot_excluded_from_full_holdout=True if pilot is not None else None,comparison_rows=len(rows),
                            test_prediction_rows_checked=per_ray_count)


def sample_arrivals(folder,key):
    from itertools import islice
    with gzip.open(folder/f"arrivals_{key}.csv.gz","rt",newline="") as fh:
        return list(islice(csv.DictReader(fh),100))


def plot_growth(folder, rows, counts, labels):
    for phase in ("A","B"):
        fig,axes = plt.subplots(len(counts),2,figsize=(10,2.4*len(counts)),squeeze=False,layout="constrained")
        for i,count in enumerate(counts):
            for key, label in labels.items():
                subset = sorted([row for row in rows if row["experiment"]==phase and row["kernel"]==key
                                 and row["solution"]=="selected" and int(row["model"])==count],
                                key=lambda row:int(row["events"]))
                if not subset:
                    continue
                x = [int(row["events"]) for row in subset]
                for ax,field in zip(axes[i],("delta_relative_l2","test_rmse_ms")):
                    ax.plot(x,[float(row[field]) for row in subset],"o-",label=label,ms=3)
                    ax.set_xscale("log")
                    ax.set_yscale("log")
                    ax.grid(alpha=0.25)
                axes[i,1].axhline(float(subset[-1]["test_initial_rmse_ms"]),color="grey",ls=":",lw=1)
            axes[i,0].set_ylabel(f"{count} Gaussian\nRelative δS error")
            axes[i,1].set_ylabel("Test RMSE (ms)")
        for ax in axes[-1]:
            ax.set_xlabel("Training events")
        axes[0,0].legend(ncol=2,fontsize=8)
        fig.savefig(folder/f"growth_{phase}.png",dpi=135)
        plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(13,4),layout="constrained")
    fields = ("numerical_rank","effective_rank","null_dimension")
    projected_fields = ("projected_rank","effective_rank_projected",None)
    for key,label in labels.items():
        subset = sorted([row for row in rows if row["experiment"]=="B" and row["kernel"]==key
                         and row["model"]=="0" and row["solution"]=="selected"],key=lambda row:int(row["events"]))
        for ax,field,projected_field in zip(axes,fields,projected_fields):
            exact = [r for r in subset if r[field]]
            projected = [r for r in subset if projected_field and r.get(projected_field)]
            line, = ax.plot([int(r["events"]) for r in exact],
                            [float(r[field]) for r in exact],"o-",ms=3,label=label)
            if projected:
                ax.plot([int(r["events"]) for r in projected],
                        [float(r[projected_field]) for r in projected],"x--",color=line.get_color())
            ax.set(xscale="log",xlabel="Training events",ylabel=field.replace("_"," "))
            ax.grid(alpha=0.25)
    if any(r.get("factorization")=="projected_svd" for r in rows):
        fig.suptitle("Dashed × markers show projected spectra")
    axes[0].legend(fontsize=8)
    fig.savefig(folder/"rank_growth.png",dpi=150)
    plt.close(fig)


def plot_spectra(folder, n, labels, names):
    fig,ax = plt.subplots(figsize=(8,4),layout="constrained")
    for key,label in labels.items():
        rows = [r for r in read(folder/names.kernel_folder(key)/"singular_values.csv") if int(r["events"])==n and float(r["relative"])>0]
        ax.semilogy([int(r["index"]) for r in rows],[float(r["relative"]) for r in rows],label=label)
    ax.set(xlabel="Singular value index",ylabel="Relative singular value")
    if names.side_km == 2.5:
        ax.set_title("Projected training spectra")
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(folder/"singular_spectra.png",dpi=150)
    plt.close(fig)


def plot_sections(folder, n, counts, labels, names, side):
    truths = {c:np.load(folder/names.ground_truth_file(c))["delta"] for c in counts}
    voxel_label = " × ".join([f"{side:g}"]*3) + " km voxels"
    for key,label in labels.items():
        sensitivity = np.load(folder/names.kernel_folder(key)/training_file("sensitivity",key,n))["relative"]
        nz = sensitivity.shape[2]
        fig, axes = plt.subplots(1,nz,figsize=(2.7*nz,3),layout="constrained",squeeze=False)
        for z, ax in enumerate(axes.flat):
            image = ax.imshow(np.log10(np.maximum(1e-10,sensitivity[:,:,z])).T,origin="lower",
                              extent=(0,100,0,100),cmap="magma",vmin=-8,vmax=0)
            ax.set(title=f"z = {(z+.5)*side:g} km",xlabel="x (km)")
        axes[0,0].set_ylabel("y (km)")
        fig.colorbar(image,ax=axes.ravel().tolist(),label="log₁₀ relative sensitivity")
        fig.suptitle(f"{label} · {voxel_label}")
        fig.savefig(folder/names.kernel_folder(key)/"sensitivity.png",dpi=130)
        plt.close(fig)
        with np.load(folder/names.kernel_folder(key)/training_file("reconstructed_models",key,n)) as models:
            for phase in ("A","B") if key!=names.straight_ray else ("B",):
                fig,axes = plt.subplots(len(counts),4,figsize=(11,2.55*len(counts)),squeeze=False,layout="constrained")
                for i,count in enumerate(counts):
                    prefix = f"{phase}_{count:04d}_selected"
                    fields = [truths[count],models[prefix+"_slowness"]-.2,
                              models[prefix+"_error"],models[prefix+"_resolution"]]
                    z = nz//2
                    for j,(ax,field) in enumerate(zip(axes[i],fields)):
                        image = ax.imshow(field[:,:,z].T,origin="lower",extent=(0,100,0,100),
                                          cmap="viridis" if j==3 else "RdBu_r",vmin=0 if j==3 else -.04,vmax=1 if j==3 else .04)
                        if i==0:
                            ax.set_title(("Truth δS","Reconstructed δS","Error","Resolution diagonal")[j])
                        if j==0:
                            ax.set_ylabel(f"{count} Gaussian\ny (km)")
                        else:
                            ax.set_yticklabels([])
                        if i==len(counts)-1:
                            ax.set_xlabel("x (km)")
                        else:
                            ax.set_xticklabels([])
                        if j in (2,3) and i==len(counts)-1:
                            fig.colorbar(image,ax=axes[:,j],shrink=.5,label="s/km" if j==2 else None)
                fig.suptitle(f"{phase} · {label} · {voxel_label} · z = {(nz//2+.5)*side:g} km")
                fig.savefig(folder/names.kernel_folder(key)/f"sections_{phase}.png",dpi=135)
                plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--pilot",type=Path)
    args = parser.parse_args()
    folder = args.folder
    start = perf_counter()
    rows,n,summary = verify(folder,args.pilot)
    side = json.loads((folder/"audit.json").read_text())["spacing_km"][0]
    snapshot = "config_voxel_5pkm.yaml" if side == 5 else "config.yaml"
    cfg = yaml.safe_load((folder/snapshot).read_text())
    counts = [n for n in cfg["anomaly_counts"] if n]
    names = ArtifactNames(side)
    labels = kernel_labels(side, names)
    plot_growth(folder,rows,counts,labels)
    plot_spectra(folder,n,labels,names)
    plot_sections(folder,n,counts,labels,names,side)
    write_volume_view(folder,n)
    summary["verification_and_plot_seconds"] = perf_counter()-start
    (folder/"verification.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)
