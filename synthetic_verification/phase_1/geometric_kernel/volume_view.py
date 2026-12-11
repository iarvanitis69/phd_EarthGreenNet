"""Build a self-contained, interactive 3D viewer from Phase 1 NPZ results."""
import argparse
import base64
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import yaml

from naming import ArtifactNames, training_file


def write_volume_view(folder, events=None):
    audit = json.loads((folder/"audit.json").read_text())
    side = audit["spacing_km"][0]
    names = ArtifactNames(side)
    if events is None:
        with (folder/"geometry_counts.csv").open(newline="") as stream:
            events = int(next(row["events"] for row in csv.DictReader(stream)
                              if row["split"]=="training"))
    config = folder/("config_voxel_5pkm.yaml" if side==5 else "config.yaml")
    counts = yaml.safe_load(config.read_text())["anomaly_counts"]
    study = yaml.safe_load((folder/"study_area.yaml").read_text())
    origin = np.min([row["local"] for row in study["STUDY_AREA"]["corners"].values()],axis=0)
    shape = tuple(audit["grid_shape"])
    fields = {}

    def add(key, values, units, signed=False, limit=None):
        data = np.asarray(values,dtype="<f4")
        if data.shape != shape or not np.isfinite(data).all():
            raise ValueError(f"{key} must be finite and have shape {shape}")
        color_limit = limit if limit is not None else max(float(np.max(np.abs(data))),1e-12)
        fields[key] = dict(values=base64.b64encode(gzip.compress(data.tobytes(),mtime=0)).decode("ascii"),
                           units=units,signed=signed,limit=color_limit)

    labels = {key:f"Gaussian σ = {side * ratio:g} km" for ratio,key in names.kernels.items()}
    labels[names.straight_ray] = "Straight ray"
    kernels = []
    for count in counts:
        with np.load(folder/names.ground_truth_file(count)) as truth:
            add(f"truth/{count}",truth["delta"],"s/km",True,.04)
    for kernel,label in labels.items():
        path = folder/names.kernel_folder(kernel)
        kernels.append(dict(id=kernel,label=label))
        with np.load(path/training_file("sensitivity",kernel,events)) as sensitivity:
            add(f"{kernel}/sensitivity",sensitivity["relative"],"relative weight",limit=1)
        with np.load(path/training_file("reconstructed_models",kernel,events)) as models:
            for phase in ("A","B") if kernel!=names.straight_ray else ("B",):
                for count in counts:
                    for solution in ("selected","minimum_norm"):
                        prefix = f"{phase}_{count:04d}_{solution}"
                        key = f"{kernel}/{phase}/{count}/{solution}"
                        add(f"{key}/model",models[f"{prefix}_slowness"]-.2,"s/km",True,.04)
                        add(f"{key}/error",models[f"{prefix}_error"],"s/km",True,.04)
                        add(f"{key}/resolution",models[f"{prefix}_resolution"],"resolution",limit=1)

    payload = dict(shape=shape,origin=origin.tolist(),spacing=audit["spacing_km"],events=events,
                   counts=counts,kernels=kernels,fields=fields)
    template = Path(__file__).with_name("volume_view.html").read_text()
    output = folder/f"volume_3d_{names.grid}_{events:04d}_training_events.html"
    output.write_text(template.replace("/* VOLUME DATA */",json.dumps(payload,separators=(",",":"))))
    return output


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--events",type=int)
    args = parser.parse_args()
    print(write_volume_view(args.folder,args.events))
