"""Detached, raw-atom display coordinates keyed by confirmed Ref identity."""
from dataclasses import dataclass

import numpy as np

from logic.conformer_fitting import metal_centered_core_alignment


@dataclass(frozen=True)
class OverlayGeometry:
    ref_ids: tuple
    elements: tuple
    coordinates: np.ndarray
    metal: np.ndarray


def overlay_geometries(conformers, reference, core_refs=None):
    """Return all rows in reference Ref order, including fit-excluded candidates."""
    refs = reference.geometry.raw_ref_ids
    identity = dict(zip(refs, reference.elements))
    result = []
    for row in conformers:
        geom = row.geometry
        if dict(zip(geom.raw_ref_ids, row.elements)) != identity:
            raise ValueError(f"{row.name}: mapped Ref IDs or elements differ from the reference")
        lookup = dict(zip(geom.raw_ref_ids, geom.raw_coordinates))
        xyz = np.asarray([lookup[r] for r in refs], dtype=float)
        metal = np.array(geom.metal_position)
        if core_refs is not None:
            rotation, _ = metal_centered_core_alignment(row, reference, core_refs)
            xyz = (xyz - metal) @ rotation
            metal = np.zeros(3)
        result.append(OverlayGeometry(refs, reference.elements, xyz, metal))
    return result
