"""Generate coordination-aware rotation candidates from the document's Cartesian graph.

Angles are right-handed offsets in degrees. Origins and endpoints are centroids
of the listed Ref IDs; coordinates are in angstrom and retain input Ref order.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from logic.chem_constants import VDW_RADII
from logic.torsional_ensemble import _component_without_edge, _rotate_points_about_axis


@dataclass(frozen=True)
class EnsembleMotion:
    kind: str
    fragment_id: int
    origin_refs: tuple[int, ...]
    endpoint_refs: tuple[int, ...]
    moving_refs: tuple[int, ...]


def detect_motions(graph, center_ref, fixed_refs=()):
    """Propose axes only when the moving side respects the graph's attachments."""
    if center_ref not in graph.metal_atom_ids:
        raise ValueError("Select a metal center present in the structure graph.")
    fixed = set(fixed_refs)
    if fixed.difference(graph.atoms):
        raise ValueError("Unknown fixed Ref ID.")
    motions = []
    for fragment in graph.fragments():
        if center_ref not in fragment.attached_metal_ids:
            continue
        members = set(fragment.atom_ids)
        anchors = set(fragment.donor_atom_ids)
        adj = {ref: set(graph.neighbors(ref, kinds={"covalent"})) & members for ref in members}

        def propose(kind, origin, end, moving):
            begin = np.mean([graph.atom(r).coord for r in origin], axis=0)
            direction = np.mean([graph.atom(r).coord for r in end], axis=0) - begin
            length = np.linalg.norm(direction)
            if length < 1e-10:
                return
            ids = tuple(sorted(moving))
            vectors = np.array([graph.atom(r).coord - begin for r in ids])
            off_axis = np.linalg.norm(np.cross(vectors, direction / length), axis=1) > 1e-8
            displaced = {r for r, moves in zip(ids, off_axis) if moves}
            if displaced and not displaced.intersection(fixed):
                motions.append(EnsembleMotion(kind, fragment.fragment_id, origin, end, ids))

        if len(fragment.attached_metal_ids) == 1:
            donor_refs = tuple(sorted(anchors))
            propose("Ligand twist", (center_ref,), donor_refs, members)
            if len(donor_refs) == 2 and all(graph.edge(center_ref, r).kind == "coordination"
                                             for r in donor_refs):
                propose("Bidentate hinge", donor_refs[:1], donor_refs[1:], members)

        for i in sorted(members):
            for j in sorted(adj[i]):
                if j <= i or "H" in (graph.atom(i).element, graph.atom(j).element):
                    continue
                edge = graph.edge(i, j)
                if edge.order is not None and edge.order != 1:
                    continue
                side = _component_without_edge(adj, j, i, j)
                if i in side:  # covalent ring
                    continue
                for origin, end, arm in ((i, j, side), (j, i, members - side)):
                    # Preserve every coordination attachment. An anchor at the
                    # moving endpoint stays on the axis and can serve as pivot.
                    if len(arm) > 1 and not (anchors - {end}).intersection(arm):
                        propose("Bond torsion", (origin,), (end,), arm)
                        break
    return tuple(motions)


class MotionSampler:
    """Evaluate ordered offsets without mutating the document or earlier samples."""

    def __init__(self, graph):
        self.refs = tuple(graph.atoms)
        self.index = {r: i for i, r in enumerate(self.refs)}
        self.source = np.array([graph.atom(r).coord for r in self.refs])
        self.radii = np.array([VDW_RADII.get(graph.atom(r).element, VDW_RADII["default"])
                               for r in self.refs])
        neighbors = {r: set(graph.neighbors(r)) for r in self.refs}
        self.excluded = {r: neighbors[r].union(*(neighbors[n] for n in neighbors[r]))
                         for r in self.refs}

    def coordinates(self, steps):
        """Recompute each axis in the coordinates produced by preceding steps."""
        xyz = self.source.copy()
        for motion, degrees in steps:
            if not np.isfinite(degrees):
                raise ValueError("Rotation offset must be finite.")
            origin = xyz[[self.index[r] for r in motion.origin_refs]].mean(axis=0)
            end = xyz[[self.index[r] for r in motion.endpoint_refs]].mean(axis=0)
            ids = [self.index[r] for r in motion.moving_refs]
            xyz[ids] = _rotate_points_about_axis(xyz[ids], origin, end, degrees)
        return xyz

    def worsened_contacts(self, xyz, *, clash_factor=0.65, tolerance=1e-6):
        """Return Ref pairs whose sub-threshold contact worsened vs the input."""
        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != self.source.shape or not np.isfinite(xyz).all():
            raise ValueError("Expected finite coordinates in source Ref order.")
        if not (np.isfinite(clash_factor) and clash_factor > 0 and
                np.isfinite(tolerance) and tolerance >= 0):
            raise ValueError("Invalid contact threshold.")
        hits = []
        for i, j in cKDTree(xyz).query_pairs(2 * clash_factor * self.radii.max()):
            if self.refs[j] in self.excluded[self.refs[i]]:
                continue
            distance = np.linalg.norm(xyz[i] - xyz[j])
            limit = clash_factor * (self.radii[i] + self.radii[j])
            if distance < limit and distance + tolerance < np.linalg.norm(self.source[i] - self.source[j]):
                hits.append((self.refs[i], self.refs[j]))
        return sorted(hits)

    def angle_scan(self, scans):
        """Yield (offsets, coordinates, worsened contacts) for a Cartesian grid.

        Each item is a detected motion and its offsets in degrees. Periodic
        equivalents on one axis are sampled once, preserving the first label.
        Coordinates with contacts remain available for inspection.
        """
        from itertools import product

        scans = tuple(scans)
        if not scans:
            raise ValueError("Select at least one motion.")
        axes, grids = [], []
        for motion, offsets in scans:
            unique = {}
            for value in offsets:
                angle = float(value)
                if not np.isfinite(angle):
                    raise ValueError("Rotation offsets must be finite.")
                unique.setdefault(round(angle % 360, 10) % 360, angle)
            if not unique:
                raise ValueError("Each motion needs at least one offset.")
            axes.append(motion)
            grids.append(tuple(unique.values()))
        for angles in product(*grids):
            xyz = self.coordinates(zip(axes, angles))
            yield angles, xyz, self.worsened_contacts(xyz)


