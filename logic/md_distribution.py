"""Molecular-frame motion distributions for Cartesian XYZ or fixed orthogonal periodic cells."""
import numpy as np

from logic.pcs_fitting_adapter import predict_pcs_from_factors
from logic.symmetry_geometry import geom_factors_ax_rh


def minimum_image(delta, cell):
    if cell is None:
        return delta
    fractional = delta @ np.linalg.inv(cell)
    return (fractional - np.rint(fractional)) @ cell


def motion_geometry(frames, refs, cell):
    if len(refs) != 4 or len(set(refs)) != 4:
        raise ValueError("Select four distinct atoms in order.")
    indices = np.asarray(refs) - 1
    chain = np.stack([xyz[indices] for xyz in frames.values()])
    bonds = minimum_image(np.diff(chain, axis=1), cell)
    first, middle, last = bonds.transpose(1, 0, 2)
    lengths = np.linalg.norm(middle, axis=1, keepdims=True)
    if np.any(lengths < 1e-10):
        raise ValueError("A selected bond has zero length.")
    axis = middle / lengths
    v = -first + (first * axis).sum(1)[:, None] * axis
    w = last - (last * axis).sum(1)[:, None] * axis
    if np.any(np.minimum(np.linalg.norm(v, axis=1), np.linalg.norm(w, axis=1)) < 1e-10):
        raise ValueError("A selected frame has an undefined dihedral (collinear atoms).")
    angle = np.degrees(np.arctan2((np.cross(axis, v) * w).sum(1), (v * w).sum(1)))
    return angle, np.linalg.norm(bonds.sum(1), axis=1)


def core_pcs(frames, reference, metal, refs, core, cell, axes, axial, rhombic, offset=(0., 0., 0.)):
    if len(set(core)) < 3 or metal in core:
        raise ValueError("Pick at least three core atoms around the metal.")
    indices = np.asarray(core) - 1
    vectors = minimum_image(np.stack([xyz[indices] - xyz[metal-1] for xyz in frames.values()]), cell)
    target = vectors[tuple(frames).index(reference)]
    u, singular, vt = np.linalg.svd(vectors.swapaxes(1, 2) @ target)
    if np.any(singular[:, 1] < 1e-9):
        raise ValueError("Core atoms must define at least two independent directions.")
    u[:, :, -1] *= np.linalg.det(u @ vt)[:, None]
    if refs[0] == metal:
        chain = np.stack([xyz[np.asarray(refs)-1] for xyz in frames.values()])
        arms = minimum_image(np.diff(chain, axis=1), cell).sum(1)
    else:
        arms = minimum_image(np.stack([xyz[refs[-1]-1] - xyz[metal-1] for xyz in frames.values()]), cell)
    aligned = np.einsum("fi,fij->fj", arms, u @ vt)
    coordinates = aligned @ axes.T + offset
    if np.any(np.linalg.norm(coordinates, axis=1) < 1e-10):
        raise ValueError("The PCS target coincides with the tensor center.")
    *_, gax, grh = geom_factors_ax_rh(coordinates)
    return predict_pcs_from_factors(gax, grh, axial, rhombic)
