"""Run Gaussian geometric-kernel Phase 1 using recorded, fixed geometry."""
import argparse
import csv
from datetime import datetime, timedelta
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
import yaml

from factorization import ProjectedSVD, StreamingQR, spectrum
from kernels import basis_axis, clipped_segments, integrate, load_kernel, sparsify, write_kernel
from naming import ArtifactNames, training_file

HERE = Path(__file__).resolve().parent
PHASE = HERE.parent
sys.path.insert(0, str(PHASE))
from geometry import configured_grid, ray_matrix  # noqa: E402


REFERENCE = 0.2


def csv_rows(path, rows):
    rows = iter(rows)
    first = next(rows)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=first.keys())
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def read_geometry(path, cfg, pilot):
    with gzip.open(path, "rt", newline="") as stream:
        groups = {}
        for row in csv.DictReader(stream):
            groups.setdefault(row["event"], []).append(row)
    for name, rows in groups.items():
        positions = {(row["origin_utc"], *(row[f"source_{a}_km"] for a in "xyz")) for row in rows}
        if len(positions) != 1 or len({row["physical_site"] for row in rows}) < cfg["minimum_sites"]:
            raise ValueError(f"Inconsistent catalog origin or insufficient sites for {name}")
        # Keep one representative actual station per physical site if a catalog has aliases.
        distinct = {}
        for row in sorted(rows, key=lambda x: x["station"]):
            distinct.setdefault(row["physical_site"], row)
        groups[name] = list(distinct.values())
    names = np.array(sorted(groups))
    order = np.random.default_rng(cfg["seed"]).permutation(names)

    def partition(order):
        n = len(order)
        test = max(1, round(n * cfg["test_fraction"]))
        val = max(1, round(n * cfg["validation_fraction"]))
        return order[test+val:], order[test:test+val], order[:test]

    full_training, validation, test = partition(order)
    training = full_training
    if pilot:
        training, validation, test = partition(full_training[:cfg["pilot_events"]])
    split_names = {"training": training, "validation": validation, "test": test}
    pairs, boundaries = [], [0]
    for split, events in split_names.items():
        for event in events:
            pairs.extend({**row, "split": split} for row in groups[event])
            if split == "training":
                boundaries.append(len(pairs))
    return pairs, split_names, np.array(boundaries)


def truth_models(output, grid, cfg, names):
    rng = np.random.default_rng(cfg["seed"])
    xyz = np.indices(grid.shape).reshape(3, -1).T
    centers = grid.origin + (xyz + 0.5)*grid.spacing
    counts, truth = cfg["anomaly_counts"], []
    overlap_rows, anomaly_rows, distribution = [], [], []
    for count in counts:
        components = np.zeros((count, len(centers)))
        overlap = np.zeros(len(centers), dtype=int)
        parameters = []
        signs = np.resize([1., -1.], count)
        rng.shuffle(signs)
        for i, sign in enumerate(signs):
            center = grid.origin + rng.uniform(0.1, 0.9, 3)*grid.spacing*grid.shape
            width = rng.uniform(*cfg["anomaly_width_voxels"], size=3)*5.0
            amplitude = sign * rng.uniform(0.5, 1)
            radius2 = np.sum(((centers-center)/width)**2, axis=1)
            components[i] = amplitude * np.exp(-0.5*radius2)
            overlap += radius2 <= cfg["overlap_radius_sigma"]**2
            parameters.append((center, width, amplitude))
        delta = components.sum(axis=0)
        scale = cfg["max_relative_perturbation"] * REFERENCE / np.max(np.abs(delta)) if count else 1.
        delta *= scale
        for i, (center, width, amplitude) in enumerate(parameters):
            anomaly_rows.append(dict(model=count, anomaly=i+1, center_x_km=center[0], center_y_km=center[1],
                                     center_z_km=center[2], sigma_x_km=width[0], sigma_y_km=width[1],
                                     sigma_z_km=width[2], signed_peak_s_km=amplitude*scale,
                                     sign=int(np.sign(amplitude))))
        total_abs = np.abs(components).sum(axis=0) * scale
        overlap_rows.append(dict(model=count, covered_voxels=np.count_nonzero(overlap),
                                 multiple_support_voxels=np.count_nonzero(overlap >= 2),
                                 max_support_multiplicity=overlap.max(), mean_multiplicity=overlap.mean(),
                                 cancellation_fraction=1-np.abs(delta).sum()/total_abs.sum() if count else None,
                                 delta_min_s_km=delta.min(), delta_max_s_km=delta.max(),
                                 delta_std_s_km=delta.std()))
        histogram, edges = np.histogram(delta, bins=np.linspace(-0.040000001, 0.040000001, 41))
        distribution.extend(dict(model=count, lower_s_km=a, upper_s_km=b, voxels=n)
                            for a,b,n in zip(edges[:-1], edges[1:], histogram))
        np.savez_compressed(output/names.ground_truth_file(count), slowness=(REFERENCE+delta).reshape(grid.shape),
                            delta=delta.reshape(grid.shape), overlap=overlap.reshape(grid.shape))
        truth.append(delta)
    csv_rows(output/"anomalies.csv", anomaly_rows)
    csv_rows(output/"anomaly_overlap.csv", overlap_rows)
    csv_rows(output/"anomaly_distribution.csv", distribution)
    return np.column_stack(truth)


def probe_kernels(source, delta, length, grid, cfg):
    # Include near-boundary and exterior endpoint examples at their real coordinates.
    high = grid.origin + grid.spacing*grid.shape
    endpoint = source+delta
    clearance = np.minimum(endpoint-grid.origin, high-endpoint).min(axis=1)
    rng = np.random.default_rng(cfg["seed"])
    ids = np.unique(np.r_[np.argsort(clearance)[:12], np.argsort(length)[-12:],
                         rng.choice(len(source), min(48, len(source)), replace=False)])
    relative_threshold = cfg["drop_row_fraction"]
    output = []
    position = np.array([[0, 0, 0], grid.shape, np.asarray(grid.shape)/2])
    for sigma in cfg["sigma_voxel"]:
        errors = []
        points = [basis_axis(position[:, a], n, sigma) for a, n in enumerate(grid.shape)]
        point_sum = (points[0][:,:,None,None] * points[1][:,None,:,None] * points[2][:,None,None,:]).sum(axis=(1,2,3))
        panel = cfg["quadrature_panel_voxels"]
        arrays = [np.concatenate([a for _, a in integrate(source[ids],delta[ids],length[ids],grid,
                                                            sigma,panel/factor,cfg["quadrature_order"])])
                  for factor in (0.5, 1, 2, 4)]
        coarse, standard, fine, reference = arrays
        for value in (coarse, standard, fine):
            errors.append(np.max(np.abs(value-reference).sum(axis=1)))
        pruned = np.max(np.abs(sparsify(standard,length[ids],relative_threshold)-standard).sum(axis=1))
        if (errors[1] > 1e-4 or errors[1] > errors[0]+1e-10 or errors[2] > errors[1]+1e-10
                or pruned > 1e-4 or np.max(np.abs(point_sum-1)) > 1e-12):
            raise ArithmeticError(f"Kernel convergence or normalization failed at sigma={sigma}: {errors}")
        output.append(dict(sigma_voxel=sigma, sampled_rays=len(ids), boundary_partition_error=np.max(np.abs(point_sum-1)),
                           coarse_l1_km=errors[0], production_l1_km=errors[1], fine_l1_km=errors[2],
                           pruning_l1_km=pruned,
                           perturbation_travel_error_bound_ms=1000*(errors[1]+pruned)*REFERENCE*cfg["max_relative_perturbation"]))
    return output


def metrics(truth, model, adequate, anomaly):
    diff = model-truth
    signal = np.linalg.norm(truth)
    fields = {}
    for key, mask in (("all", np.ones(len(truth), bool)), ("adequate", adequate), ("anomaly", anomaly)):
        norm = np.linalg.norm(REFERENCE+truth[mask])
        fields[f"initial_l2_{key}"] = np.linalg.norm(truth[mask])/norm if norm else None
        fields[f"final_l2_{key}"] = np.linalg.norm(diff[mask])/norm if norm else None
    fields.update(delta_relative_l2=np.linalg.norm(diff)/signal if signal else None,
                  delta_correlation=np.corrcoef(truth,model)[0,1] if signal and np.std(model)>0 else None,
                  sign_recovered_pct=100*np.mean(np.sign(truth[anomaly])==np.sign(model[anomaly])) if anomaly.any() else None,
                  nonpositive_voxels=np.count_nonzero(REFERENCE+model<=0))
    return fields


def timing_fields(phase, prediction, target):
    return {f"{phase}_initial_rmse_ms":1000*np.sqrt(np.mean(target**2)),
            f"{phase}_rmse_ms":1000*np.sqrt(np.mean((prediction-target)**2)),
            f"{phase}_max_abs_ms":1000*np.max(np.abs(prediction-target))}


def sparse_predict(matrix, delta, start, stop):
    # Slice in bounded blocks, including the dense-in-support sigma=2 matrix.
    return np.concatenate([matrix[i:min(i+1024, stop)] @ delta for i in range(start, stop, 1024)])


def arrival_rows(pairs, counts, prediction, distance, length, key):
    for i, pair in enumerate(pairs):
        origin = datetime.fromisoformat(pair["origin_utc"].replace("Z","+00:00"))
        for j, count in enumerate(counts):
            travel = prediction[i,j]
            yield dict(event=pair["event"], station=pair["station"], split=pair["split"], model=count,
                       forward_kernel=key, origin_utc=pair["origin_utc"],
                       synthetic_arrival_utc=(origin+timedelta(seconds=float(travel))).isoformat(),
                       synthetic_travel_s=travel, distance_km=distance[i], inside_km=length[i],
                       outside_s=(distance[i]-length[i])*REFERENCE, apparent_velocity_km_s=distance[i]/travel,
                       apparent_slowness_s_km=travel/distance[i])


def fit_kernel(key, matrix, targets, truth, output, grid, cfg, names, training, validation, ends, pilot):
    val, tst = ends[-1], ends[-1]+validation
    stop = len(targets[names.common_forward])
    cases = ([("A", key)] if key != names.straight_ray else []) + [("B", names.common_forward)]
    # A and B have identical right-hand sides for sigma=1.
    target_keys = list(dict.fromkeys(source for _, source in cases))
    rhs = np.column_stack([targets[source] for source in target_keys])
    qr = (ProjectedSVD if cfg.get("projected_svd_rank") else StreamingQR)(matrix, val, cfg)
    sizes = [n for n in cfg["event_counts"] if n < training] + [training]
    comparison, scans, spectra, runtime = [], [], [], []
    sensitivity = np.zeros(matrix.shape[1])
    folder = output/names.kernel_folder(key)
    folder.mkdir()
    for n in sizes:
        begin = perf_counter()
        ray_end = ends[n]
        previous = qr.end
        left, singular, right = qr.advance(ray_end, rhs)
        stats = spectrum(singular, ray_end, matrix.shape[1])
        numerical = stats["numerical_rank"]
        projected = getattr(qr, "projected", False)
        stats.update(factorization="projected_svd" if projected else "exact_svd",
                     captured_frobenius_energy_fraction=getattr(qr, "captured_energy", 1.))
        if projected:
            # These full-operator metrics are unknown from a restricted spectrum.
            stats.update(projected_rank=numerical, numerical_rank=None,
                         effective_rank_projected=stats["effective_rank"], effective_rank=None,
                         null_dimension=None, condition_number=None)
        else:
            stats.update(projected_rank=None, effective_rank_projected=None)
        if pilot and not projected:
            direct = matrix[:ray_end][:,qr.columns].toarray()
            np.testing.assert_allclose(np.linalg.svd(direct, compute_uv=False), singular, atol=1e-10, rtol=1e-9)
        for index in range(previous, ray_end, 512):
            sensitivity += np.asarray(matrix[index:min(index+512,ray_end)].sum(axis=0)).ravel()
        relative = sensitivity/sensitivity.max()
        adequate = relative >= cfg["sensitivity_relative_adequate"]
        inactive = relative < cfg["sensitivity_relative_floor"]
        classes = np.where(adequate,2,np.where(inactive,0,1)).reshape(grid.shape)
        full_v = right[:numerical]
        reduced_truth = truth[qr.columns]
        natural = np.zeros_like(truth)
        natural[qr.columns] = full_v.T @ (full_v @ reduced_truth)
        numerical_null = truth-natural
        levels = [("minimum_norm",numerical)] + [(str(cutoff),int(np.count_nonzero(singular[:numerical] >= cutoff*singular[0])))
                                                 for cutoff in cfg["relative_cutoffs"]]
        ranks = sorted(set(rank for _, rank in levels))
        c = (left[:,:numerical].T @ qr.y)/singular[:numerical,None]
        # Cache only the small model vectors, with one sparse validation multiply for all ranks.
        deltas = np.zeros((len(ranks),matrix.shape[1],rhs.shape[1]))
        for i, rank in enumerate(ranks):
            deltas[i,qr.columns] = right[:rank].T @ c[:rank]
        val_models = deltas.transpose(1,0,2).reshape(matrix.shape[1],-1)
        val_predictions = sparse_predict(matrix,val_models,val,tst).reshape(validation,len(ranks),-1)
        val_error = np.sqrt(np.mean((val_predictions-rhs[val:tst,None,:])**2,axis=0))*1000
        rank_index = {rank:i for i,rank in enumerate(ranks)}
        selections = []
        for j in range(rhs.shape[1]):
            chosen = min(levels, key=lambda level: (round(val_error[rank_index[level[1]],j],9),level[1]))
            selections.append(chosen)
        columns = np.arange(rhs.shape[1])
        chosen_delta = deltas[[rank_index[rank] for _,rank in selections],:,columns].T
        min_delta = deltas[rank_index[numerical]]
        predictions = {}
        for kind, field in (("selected",chosen_delta),("minimum_norm",min_delta)):
            predictions[kind] = (sparse_predict(matrix,field,0,ray_end),sparse_predict(matrix,field,tst,stop))
        if pilot and not projected:
            np.testing.assert_allclose(direct @ min_delta[qr.columns], predictions["minimum_norm"][0], atol=2e-6)
            # Verify projection onto the numerical row space for the matched data.
            if key in target_keys:
                i = target_keys.index(key)*truth.shape[1]
                np.testing.assert_allclose(min_delta[:,i:i+truth.shape[1]], natural, atol=2e-3)
        np.savez_compressed(folder/training_file("sensitivity", key, n), weight_km=sensitivity.reshape(grid.shape),
                            relative=relative.reshape(grid.shape), classes=classes)
        spectra.extend(dict(kernel=key,events=n,index=i+1,sigma_km=s,relative=s/singular[0])
                       for i,s in enumerate(singular))
        arrays = {}
        resolution_cache = {}
        for experiment, source in cases:
            start_col = target_keys.index(source)*truth.shape[1]
            for i, count in enumerate(cfg["anomaly_counts"]):
                j = start_col+i
                signal = np.linalg.norm(truth[:,i])
                anomaly = np.abs(truth[:,i]) >= cfg["anomaly_mask_relative"]*REFERENCE
                for label,rank in levels:
                    scans.append(dict(experiment=experiment,kernel=key,forward_kernel=source,events=n,model=count,
                                      cutoff=label,rank=rank,validation_rmse_ms=val_error[rank_index[rank],j]))
                for kind, (cutoff,rank), fields in (("selected",selections[j],chosen_delta),
                                                     ("minimum_norm",levels[0],min_delta)):
                    if rank not in resolution_cache:
                        vectors = right[:rank]
                        diagonal = np.zeros(matrix.shape[1])
                        diagonal[qr.columns] = np.clip(np.einsum("ij,ij->j",vectors,vectors),0,1)
                        projected_truth = np.zeros_like(truth)
                        projected_truth[qr.columns] = vectors.T @ (vectors @ reduced_truth)
                        resolution_cache[rank] = diagonal,projected_truth
                    diag,recoverable = resolution_cache[rank]
                    field = fields[:,j]
                    prefix = f"{experiment}_{count:04d}_{kind}"
                    for label, value in dict(slowness=REFERENCE+field,error=field-truth[:,i], resolution=diag,
                                             resolved_truth=recoverable[:,i], truncated_null_truth=truth[:,i]-recoverable[:,i],
                                             **{("outside_projected_row_space_truth" if projected else "numerical_null_truth"): numerical_null[:,i]}).items():
                        arrays[f"{prefix}_{label}"] = value.reshape(grid.shape)
                    train_pred,test_pred = predictions[kind]
                    comparison.append(dict(experiment=experiment,kernel=key,forward_kernel=source,events=n,
                                           training_rays=ray_end,model=count,solution=kind,cutoff=cutoff,
                                           retained_rank=rank,truncated_null_dimension=matrix.shape[1]-rank,**stats,
                                           adequate_voxels=np.count_nonzero(adequate),inactive_voxels=np.count_nonzero(inactive),
                                           weak_voxels=np.count_nonzero(~(adequate|inactive)),
                                           resolved_voxels=np.count_nonzero(diag>=cfg["resolution_diagonal_adequate"]),
                                           numerical_null_relative_l2=np.linalg.norm(numerical_null[:,i])/signal if signal and not projected else None,
                                           outside_projected_row_space_relative_l2=np.linalg.norm(numerical_null[:,i])/signal if signal and projected else None,
                                           truncated_null_relative_l2=np.linalg.norm(truth[:,i]-recoverable[:,i])/signal if signal else None,
                                           **metrics(truth[:,i],field,adequate,anomaly),
                                           validation_rmse_ms=val_error[rank_index[rank],j],
                                           **timing_fields("training",train_pred[:,j],rhs[:ray_end,j]),
                                           **timing_fields("test",test_pred[:,j],rhs[tst:,j])))
        np.savez_compressed(folder/training_file("reconstructed_models", key, n),**arrays)
        np.savez_compressed(folder/training_file("tsvd_candidates", key, n),
                            delta=deltas.reshape(len(ranks),*grid.shape,-1),
                            ranks=np.array(ranks), forward_keys=np.array(target_keys),
                            model_counts=np.array(cfg["anomaly_counts"]))
        if n == training:
            def test_rows():
                for experiment, source in cases:
                    offset = target_keys.index(source)*truth.shape[1]
                    for i, count in enumerate(cfg["anomaly_counts"]):
                        j = offset+i
                        for kind, (_,test_prediction) in predictions.items():
                            for k, residual in enumerate(test_prediction[:,j] - rhs[tst:,j]):
                                yield dict(pair_row=tst+k, experiment=experiment, kernel=key,
                                           forward_kernel=source, model=count, solution=kind,
                                           predicted_delta_time_s=test_prediction[k,j],
                                           synthetic_delta_time_s=rhs[tst+k,j], residual_ms=1000*residual)
            csv_rows(folder/"test_predictions.csv.gz",test_rows())
        runtime.append(dict(stage=f"fit_{key}_{n}",seconds=perf_counter()-begin,
                            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
        print(f"{key} n={n} rays={ray_end} rank={numerical} time={runtime[-1]['seconds']:.1f}s",flush=True)
    csv_rows(folder/"comparison.csv",comparison)
    csv_rows(folder/"validation.csv",scans)
    csv_rows(folder/"singular_values.csv",spectra)
    return comparison,runtime


def run(args, output, pilot):
    config = yaml.safe_load(args.config.read_text())
    grid,_ = configured_grid(args.grid)
    side = float(grid.spacing[0])
    names = ArtifactNames(side)
    if config["reference_velocity_km_s"] != 1/REFERENCE or config["sigma_voxel"] != list(names.kernels):
        raise ValueError("Phase 1 uses the specified 5 km/s and three kernel widths")
    if side not in (2.5, 5.) or not np.allclose(grid.spacing, side):
        raise ValueError("Phase 1 requires 2.5 or 5 km cubic voxels")
    started = perf_counter()
    pairs,splits,ends = read_geometry(args.geometry,config,pilot)
    sizes = tuple(len(split) for split in splits.values())
    if not all(sizes):
        raise ValueError("Each split needs at least one event")
    for events in splits.values():
        assert len(set(events)) == len(events)
    assert sum(sizes) == len(set(np.concatenate(list(splits.values()))))
    xyz = lambda key: np.array([[float(row[f"{key}_{a}_km"]) for a in "xyz"] for row in pairs])
    source, receiver = xyz("source"), xyz("station")
    delta,length,distance = clipped_segments(source,receiver,grid)
    output = output.with_name(names.run_folder(output.name))
    output.mkdir(parents=True,exist_ok=False)
    snapshot = "config_voxel_5pkm.yaml" if side == 5 else "config.yaml"
    (output/snapshot).write_text(args.config.read_text())
    (output/"study_area.yaml").write_text(args.grid.read_text())
    csv_rows(output/"pairs.csv.gz",pairs)
    csv_rows(output/"splits.csv",(dict(event=name,split=key) for key,events in splits.items() for name in events))
    csv_rows(output/"geometry_counts.csv",(dict(split=key,events=len(events),rays=len(entries),
                                                 sites=len({row["physical_site"] for row in entries}))
                                               for key,events in splits.items()
                                               for entries in [[row for row in pairs if row["split"]==key]]))
    truth = truth_models(output,grid,config,names)
    quadrature = probe_kernels(source,delta,length,grid,config)
    csv_rows(output/"kernel_convergence.csv",quadrature)
    targets,kernel_checks,runtime = {},[],[]
    for sigma,key in names.kernels.items():
        begin = perf_counter()
        path = output/names.kernel_folder(f"kernel_{key}")
        audit = write_kernel(path,source,delta,length,grid,sigma,config)
        matrix = load_kernel(path)
        kernel_checks.append(dict(kernel=key,sigma_voxel=sigma,**audit))
        targets[key] = sparse_predict(matrix,truth,0,len(pairs))
        absolute = targets[key] + (distance*REFERENCE)[:,None]
        csv_rows(output/f"arrivals_{key}.csv.gz",
                 arrival_rows(pairs,config["anomaly_counts"],absolute,distance,length,key))
        runtime.append(dict(stage=f"kernel_and_forward_{key}",seconds=perf_counter()-begin,
                            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
        del matrix
        print(f"{key} kernel {audit['nnz']:,} weights in {runtime[-1]['seconds']:.1f}s",flush=True)
    csv_rows(output/"kernel_checks.csv",kernel_checks)
    results = []
    for key in (*names.kernels.values(),names.straight_ray):
        if key == names.straight_ray:
            matrix = ray_matrix(source,receiver,grid)
            np.testing.assert_allclose(np.asarray(matrix.sum(axis=1)).ravel(),length,atol=1e-8)
            sparse.save_npz(output/f"kernel_{names.straight_ray}.npz",matrix)
        else:
            matrix = load_kernel(output/names.kernel_folder(f"kernel_{key}"))
        validation_rays = sum(row["split"]=="validation" for row in pairs)
        comparison,stage = fit_kernel(key,matrix,targets,truth,output,grid,config,names,
                                      sizes[0],validation_rays,ends,pilot)
        results.extend(comparison)
        runtime.extend(stage)
        del matrix
    csv_rows(output/"comparison.csv",results)
    runtime.append(dict(stage="total",seconds=perf_counter()-started,
                        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    csv_rows(output/"runtime.csv",runtime)
    audit = dict(pilot=pilot, input=str(args.geometry.resolve()), input_sha256=sha256(args.geometry.read_bytes()).hexdigest(),
                 input_provenance="Original info.json and StationXML coordinates and catalog UTC origins, persisted before old event split",
                 events=sum(sizes), rays=len(pairs), independent_sites=len({p["physical_site"] for p in pairs}),
                 exterior_segments=int(np.count_nonzero(distance-length>1e-8)), grid_shape=grid.shape,
                 spacing_km=grid.spacing.tolist(), model_experiment_rows=len(results), completed=True)
    (output/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry",type=Path,default=HERE/"inputs/catalog_geometry.csv.gz")
    parser.add_argument("--config",type=Path,default=HERE/"config_voxel_5pkm.yaml")
    parser.add_argument("--grid",type=Path,default=PHASE.parents[1]/"phd_configuration/config.yaml")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args,args.output,args.pilot)
