"""Read-only input adapters and exact voxel intersections."""
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from xml.etree import ElementTree

import h5py
import numpy as np
from scipy.cluster.hierarchy import fclusterdata
from scipy.sparse import csr_matrix
import yaml


@dataclass
class Grid:
    origin: np.ndarray
    spacing: np.ndarray
    shape: tuple


@dataclass
class Event:
    name: str
    time: str
    xyz: np.ndarray
    stations: dict


def configured_grid(path):
    settings = yaml.safe_load(path.read_text())
    corners = settings["STUDY_AREA"]["corners"]
    xyz = np.asarray([corner["local"] for corner in corners.values()], dtype=float)
    k = settings["k"]
    shape = (4 * k, 4 * k, k)
    return Grid(xyz.min(0), np.ptp(xyz, axis=0) / shape, shape), corners


def load_boundaries(path):
    def metadata(dataset):
        data = dataset.asstr()[()]
        record = json.loads(data if isinstance(data, str) else "\n".join(data))
        return record.get("data", record)["included"]

    with h5py.File(path, "r") as archive:
        for name, group in archive["collections/boundaries/events/included"].items():
            record = metadata(group["event.json"])
            stations = {key[:-5]: metadata(dataset)["cart"] for key, dataset in group.items()
                        if key.endswith(".json") and key != "event.json"}
            yield Event(name, record["time"], np.asarray(record["cart"], float),
                        {key: np.asarray(xyz, float) for key, xyz in stations.items()})


def station_geography(path, station_id):
    # Stop before parsing instrument response blocks.
    network, code = station_id.split(".", 1)
    target_network = target_station = False
    fields = {}
    with path.open("rb") as stream:
        for action, element in ElementTree.iterparse(stream, events=("start", "end")):
            tag = element.tag.rsplit("}", 1)[-1]
            if action == "start" and tag == "Network":
                target_network = element.get("code") == network
            elif action == "start" and tag == "Station":
                target_station = target_network and element.get("code") == code
                fields.clear()
            elif action == "end" and tag == "Station":
                target_station = False
            elif action == "end" and target_station and tag in {"Latitude", "Longitude", "Elevation"}:
                fields[tag] = float(element.text)
                if len(fields) == 3:
                    return tuple(fields[key] for key in ("Latitude", "Longitude", "Elevation"))
    raise ValueError(f"No matching station coordinates in {path}")


def load_catalog(root, corners, grid, audit):
    # Same transform as phd_configuration.utils.geo_to_cartesian_wrapper.
    reference = corners["bottom_SW"]
    lat0, lon0, depth0 = reference["geo"]
    offset = np.asarray(reference["local"])
    km_per_degree = 6371 * np.pi / 180

    def project(lat, lon, depth):
        return offset + np.array([(lon - lon0) * km_per_degree * np.cos(np.radians(lat0)),
                                  (lat - lat0) * km_per_degree, depth0 - depth])

    station_cache = {}
    for info in sorted(root.glob("[0-9][0-9][0-9][0-9]/*/info.json")):
        record = json.loads(info.read_text())
        audit["catalog_events_read"] = audit.get("catalog_events_read", 0) + 1
        xyz = project(record["latitude"], record["longitude"], record["depth_km"])
        if not inside(grid, xyz):
            audit["outside"] = audit.get("outside", 0) + 1
            continue
        stations = {}
        for folder in sorted(info.parent.iterdir()):
            if not folder.is_dir() or not any(folder.glob("*.mseed")):
                continue
            xml = folder / (folder.name + ".xml")
            if not xml.is_file():
                audit["missing_stationxml"] = audit.get("missing_stationxml", 0) + 1
                continue
            lat, lon, height = station_geography(xml, folder.name)
            geo = (lat, lon, -height / 1000)
            if geo not in station_cache:
                station_cache[geo] = project(*geo)
            stations[folder.name] = station_cache[geo]
        yield Event(info.parent.name, record["time_utc"], xyz, stations)


def inside(grid, xyz):
    return bool(np.all(xyz >= grid.origin) and np.all(xyz <= grid.origin + grid.spacing * grid.shape))


def station_sites(events, tolerance):
    # A station code can have epoch-dependent coordinates. Cluster distinct XYZ sites.
    points = sorted({tuple(xyz) for event in events for xyz in event.stations.values()})
    labels = fclusterdata(points, tolerance, criterion="distance", method="single") if len(points) > 1 else [1] * len(points)
    return dict(zip(points, map(int, labels)))


def select(events, grid, config, audit):
    events = list(events)
    if len({event.name for event in events}) != len(events):
        raise ValueError("Duplicate event identifiers")
    sites = station_sites(events, config["physical_site_tolerance_km"])
    eligible = []
    for event in events:
        if not inside(grid, event.xyz):
            audit["outside"] = audit.get("outside", 0) + 1
            continue
        if any(not np.isfinite(xyz).all() for xyz in event.stations.values()):
            raise ValueError(f"Bad station coordinates for {event.name}")
        event_sites = {sites[tuple(xyz)] for xyz in event.stations.values()}
        if len(event_sites) < config["minimum_physical_stations"]:
            audit["under_minimum_sites"] = audit.get("under_minimum_sites", 0) + 1
            continue
        if datetime.fromisoformat(event.time.replace("Z", "+00:00")).utcoffset() is None:
            raise ValueError(f"Missing UTC offset for {event.name}")
        eligible.append(event)
    return eligible, sites


def voxel_lengths(source, station, grid):
    """Split the clipped segment at grid planes, as in straight_ray_svd."""
    direction = station - source
    distance = np.linalg.norm(direction)
    start, stop = 0., 1.
    crossings = []
    for axis, count in enumerate(grid.shape):
        planes = grid.origin[axis] + grid.spacing[axis] * np.arange(count + 1)
        if direction[axis] == 0:
            if not planes[0] <= source[axis] <= planes[-1]:
                return [], []
            continue
        times = (planes - source[axis]) / direction[axis]
        start, stop = max(start, min(times[0], times[-1])), min(stop, max(times[0], times[-1]))
        crossings.extend(times[1:-1])
    if stop <= start or distance == 0:
        return [], []
    cuts = np.unique([start, *(t for t in crossings if start < t < stop), stop])
    cuts = cuts[np.r_[True, np.diff(cuts) > 16 * np.finfo(float).eps]]
    if len(cuts) < 2:
        return [], []
    cuts[-1] = stop
    midpoints = source + ((cuts[:-1] + cuts[1:]) / 2)[:, None] * direction
    cells = np.floor((midpoints - grid.origin) / grid.spacing).astype(int)
    cells = np.clip(cells, 0, np.asarray(grid.shape) - 1)
    return np.ravel_multi_index(cells.T, grid.shape), np.diff(cuts) * distance


def ray_matrix(sources, receivers, grid):
    offsets, columns, lengths = [0], [], []
    for source, receiver in zip(sources, receivers):
        indices, distances = voxel_lengths(source, receiver, grid)
        columns.extend(indices)
        lengths.extend(distances)
        offsets.append(len(columns))
    return csr_matrix((lengths, columns, offsets), shape=(len(sources), np.prod(grid.shape)))
