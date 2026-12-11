"""Shared names distinguish voxel dimensions from Gaussian kernel width."""


class ArtifactNames:
    def __init__(self, side_km):
        self.side_km = side_km
        side = self.number(side_km)
        self.grid = f"voxel_{side}x{side}x{side}km"
        self.kernels = {
            ratio: f"{self.grid}_gaussian_sigma_{self.number(side_km * ratio)}km"
            for ratio in (0.5, 1., 2.)
        }
        self.common_forward = self.kernels[1.]
        self.straight_ray = f"{self.grid}_straight_ray"

    def run_folder(self, name):
        suffix = "_voxel_5pkm" if self.side_km == 5 else "_voxel_2p5km"
        return name if name.endswith(suffix) else name + suffix

    def kernel_folder(self, name):
        return self.run_folder(name.replace(f"{self.grid}_", "", 1)) if self.side_km == 5 else name

    @staticmethod
    def number(value):
        return f"{value:g}".replace(".", "p")

    def ground_truth_file(self, count):
        return f"ground_truth_{self.grid}_{count:04d}_anomalies.npz"


def training_file(kind, kernel, events):
    return f"{kind}_{kernel}_{events:04d}_training_events.npz"
