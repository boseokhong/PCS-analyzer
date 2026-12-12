"""Numerical summaries shared by ensemble tables and mean regression."""
from itertools import chain

import numpy as np


def extrema(numbers, values):
    """Keep original frame numbers, including ties at the table tolerance."""
    statistics = []
    for value in (values.min(), values.max()):
        mask = np.abs(values - value) <= 1e-12
        matches = numbers if mask.all() else numbers[mask]
        statistics.append((float(value), matches))
    return tuple(statistics)


class EnsembleSummary:
    def __init__(self, numbers, frames, axial_scale, rhombic_scale):
        numbers = np.asarray(numbers, dtype=int)
        first = next(frames)
        self.reference = first
        self.index = {ref: i for i, ref in enumerate(first["ref_ids"])}
        shape = (len(numbers), len(self.index))
        gax, grh, pcs = (np.empty(shape) for _ in range(3))
        self.count = len(numbers)
        for row, frame in enumerate(chain((first,), frames)):
            for matrix, key in ((gax, "gax"), (grh, "grh"), (pcs, "pcs")):
                matrix[row] = [frame[key][ref] for ref in self.index]
        self.gax = gax.mean(axis=0)
        self.grh = grh.mean(axis=0)
        self.pcs = pcs.mean(axis=0)
        self.gax_sd = gax.std(axis=0, ddof=1)
        self.pcs_extrema = {}
        self.rh_ranges = {}
        for ref, col in self.index.items():
            self.pcs_extrema[ref] = extrema(numbers, pcs[:, col])
            axial = axial_scale * gax[:, col]
            full = axial + rhombic_scale * grh[:, col]
            self.rh_ranges[ref, "Range(ax)"] = extrema(numbers, axial)
            self.rh_ranges[ref, "Range(ax+rh)"] = extrema(numbers, full)
