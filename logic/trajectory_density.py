"""Smoothed position frequencies on an Å grid for mapped display coordinates."""
from dataclasses import dataclass
from math import prod

import numpy as np
from scipy.ndimage import gaussian_filter


SPACING = 0.35
SIGMA = 0.5


@dataclass
class PositionDensity:
    origin: np.ndarray
    mass: np.ndarray

    def triangles(self, coverage):
        import pyvista as pv

        if not 0 < coverage < 100:
            raise ValueError("Coverage must be between 0 and 100 percent.")
        values = np.sort(self.mass[self.mass > 0])[::-1]
        cumulative = np.cumsum(values, dtype=float)
        level = values[np.searchsorted(cumulative, cumulative[-1] * coverage / 100)]
        grid = pv.ImageData(dimensions=self.mass.shape, spacing=(SPACING,) * 3,
                            origin=tuple(self.origin))
        grid.point_data["mass"] = self.mass.ravel(order="F")
        surface = grid.contour([float(level)], scalars="mass", method="flying_edges")
        return surface.points[surface.faces.reshape(-1, 4)[:, 1:]]


def position_density(geometries, indices):
    if not len(indices):
        raise ValueError("No atoms match the density selection.")
    low = np.min([g.coordinates[indices].min(axis=0) for g in geometries], axis=0)
    high = np.max([g.coordinates[indices].max(axis=0) for g in geometries], axis=0)
    origin, counts = density_grid(low, high)
    for geometry in geometries:
        accumulate_positions(counts, origin, geometry.coordinates[indices])
    return finish_density(origin, counts)


def density_grid(low, high):
    pad = int(np.ceil(4 * SIGMA / SPACING)) + 1
    origin = (np.floor(low / SPACING) - pad) * SPACING
    shape = tuple(int(np.ceil(v)) + pad + 1 for v in (high - origin) / SPACING)
    if prod(shape) > 4_000_000:
        raise ValueError("Density grid too large. Align the structures or select fewer atoms.")
    return origin, np.zeros(shape, dtype=np.float32)


def accumulate_positions(counts, origin, positions):
    bins = np.rint((positions - origin) / SPACING).astype(np.intp)
    np.add.at(counts, tuple(bins.T), 1)


def finish_density(origin, counts):
    mass = gaussian_filter(counts, SIGMA / SPACING, mode="constant")
    mass /= mass.sum(dtype=float)
    return PositionDensity(origin, mass)
