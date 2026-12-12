"""Rigid fragment geometry for the Conformer Search (adapted from Peter Kaden's proposal)."""
from __future__ import annotations

import itertools
import math
from typing import Dict, Iterable, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation


class InternalGeometry:
    """Reference bonds and bond angles of a molecular graph.

    Parameters
    ----------
    ref_coords : (N, 3) reference coordinates
    bonds      : iterable of (i, j) index pairs (0-based)
    exclude    : atom indices omitted from the diagnostics
                 (normally the paramagnetic centre)
    """

    def __init__(self, ref_coords: np.ndarray, bonds: Iterable[Tuple[int, int]],
                 exclude: Optional[Iterable[int]] = None):
        ref = np.asarray(ref_coords, float)
        excl: Set[int] = {int(e) for e in (exclude or ())}

        bond_set = sorted({(min(int(i), int(j)), max(int(i), int(j)))
                           for i, j in bonds if int(i) != int(j)})
        self.bonds = np.array([b for b in bond_set
                               if b[0] not in excl and b[1] not in excl],
                              dtype=int).reshape(-1, 2)

        adj: Dict[int, Set[int]] = {}
        for i, j in self.bonds:
            adj.setdefault(int(i), set()).add(int(j))
            adj.setdefault(int(j), set()).add(int(i))

        angles = []
        for j, nbs in adj.items():
            for i, k in itertools.combinations(sorted(nbs), 2):
                angles.append((i, j, k))
        self.angles = np.array(angles, dtype=int).reshape(-1, 3)

        self.d0 = self._bond_lengths(ref)
        self.theta0 = self._bond_angles(ref)

    # -- geometry primitives ------------------------------------------------
    def _bond_lengths(self, coords: np.ndarray) -> np.ndarray:
        if not len(self.bonds):
            return np.zeros(0)
        v = coords[self.bonds[:, 1]] - coords[self.bonds[:, 0]]
        return np.linalg.norm(v, axis=1)

    def _bond_angles(self, coords: np.ndarray) -> np.ndarray:
        if not len(self.angles):
            return np.zeros(0)
        a = coords[self.angles[:, 0]] - coords[self.angles[:, 1]]
        b = coords[self.angles[:, 2]] - coords[self.angles[:, 1]]
        na = np.maximum(np.linalg.norm(a, axis=1), 1e-12)
        nb = np.maximum(np.linalg.norm(b, axis=1), 1e-12)
        cos = np.clip(np.sum(a * b, axis=1) / (na * nb), -1.0, 1.0)
        return np.degrees(np.arccos(cos))

    # -- public API ---------------------------------------------------------
    def deviations(self, coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        coords = np.asarray(coords, float)
        return (self._bond_lengths(coords) - self.d0,
                self._bond_angles(coords) - self.theta0)

    def restraint_cost(self, coords: np.ndarray) -> float:
        """Harmonic bond and angle cost in ppm², using 0.02 Å and 2° reference scales."""
        lengths, angles = self.deviations(coords)
        return float(np.sum((lengths / 0.02) ** 2) + np.sum((angles / 2.0) ** 2))

    def diagnostics(self, coords: np.ndarray, elements: Optional[Sequence[str]] = None) -> dict:
        dd, da = self.deviations(coords)

        def lab(i):
            i = int(i)
            return f"{i + 1}({elements[i]})" if elements is not None else str(i + 1)

        out = dict(
            n_bonds=int(len(dd)), n_angles=int(len(da)),
            max_bond_dev=float(np.max(np.abs(dd))) if len(dd) else 0.0,
            rms_bond_dev=float(np.sqrt(np.mean(dd ** 2))) if len(dd) else 0.0,
            max_angle_dev_deg=float(np.max(np.abs(da))) if len(da) else 0.0,
            rms_angle_dev_deg=float(np.sqrt(np.mean(da ** 2))) if len(da) else 0.0,
            worst_bond=None, worst_angle=None,
        )
        if len(dd):
            k = int(np.argmax(np.abs(dd)))
            i, j = self.bonds[k]
            out["worst_bond"] = (f"{lab(i)}–{lab(j)}", float(self.d0[k]), float(self.d0[k] + dd[k]))
        if len(da):
            k = int(np.argmax(np.abs(da)))
            i, j, m = self.angles[k]
            out["worst_angle"] = (f"{lab(i)}–{lab(j)}–{lab(m)}",
                                  float(self.theta0[k]), float(self.theta0[k] + da[k]))
        return out


def connected_fragment(metal_idx, anchors, adjacency):
    visited = {metal_idx}
    pending = [anchors[0]]
    while pending:
        atom = pending.pop()
        if atom not in visited:
            visited.add(atom)
            pending.extend(adjacency[atom])
    if not set(anchors) <= visited:
        raise ValueError("All anchors must belong to one bonded fragment after removing the metal.")
    return sorted(visited - {metal_idx})


class RigidFragmentPose:
    """Axial and centroid-directed translations followed by spin about the metal."""

    def __init__(self, coords, metal_idx, anchors, adjacency, axis, radial_bounds, *,
                 tilt_enabled=False, spin_fixed=False):
        self.indices = connected_fragment(metal_idx, anchors, adjacency)
        self.origin = coords[metal_idx]
        self.points = coords[self.indices] - self.origin
        self.axis = axis
        centroid = self.points.mean(axis=0)
        radial = centroid - (centroid @ axis) * axis
        if np.linalg.norm(radial) <= 1e-6:
            trial = [1., 0., 0.] if abs(axis[0]) < .9 else [0., 1., 0.]
            radial = np.cross(axis, trial)
        self.radial = radial / np.linalg.norm(radial)
        self.tilt_axis = np.cross(axis, self.radial)
        self.spin_fixed = spin_fixed
        self.dofs = ([] if spin_fixed else ["spin"]) + ["axial", "radial"]
        if tilt_enabled:
            self.dofs.append("tilt")
        self.anchor_vectors = coords[anchors] - self.origin
        radii = np.linalg.norm(self.anchor_vectors, axis=1)
        lo, hi = radial_bounds
        if not (0 < lo < hi and math.isfinite(hi)) or np.any(radii < 1e-9):
            raise ValueError("Select nonzero anchor radii and finite positive radial bounds.")
        self.lower = lo * radii
        self.upper = hi * radii

    def _tilted(self, points, tilt):
        if not tilt:
            return points
        return Rotation.from_rotvec(math.radians(tilt) * self.tilt_axis).apply(points)

    def coordinates(self, x):
        return self.apply(**dict(zip(self.dofs, x)))

    def apply(self, spin=0., axial=0., radial=0., tilt=0.):
        rotation = Rotation.from_rotvec(math.radians(spin) * self.axis)
        return self.origin + rotation.apply(self._tilted(self.points, tilt) + axial * self.axis + radial * self.radial)

    def anchor_margins(self, x):
        # Spin about the metal preserves all translated anchor radii.
        params = dict(zip(self.dofs, x))
        anchors = self._tilted(self.anchor_vectors, params.get("tilt", 0.))
        radii = np.linalg.norm(anchors + params["axial"] * self.axis + params["radial"] * self.radial, axis=1)
        return np.r_[radii - self.lower, self.upper - radii]


class RayConstrainedPose:
    """Slide and rotate one bonded fragment, keeping its anchors on positive rays."""

    def __init__(self, coords, metal_idx, anchors, adjacency, radial_bounds):
        if len(anchors) not in (1, 2) or len(set(anchors)) != len(anchors):
            raise ValueError("Select one or two distinct anchors for angular_radial_rigid.")
        lo, hi = radial_bounds
        if not (0 < lo < hi and math.isfinite(hi)):
            raise ValueError("Radial bounds must be finite and satisfy 0 < lower < upper.")

        self.indices = connected_fragment(metal_idx, anchors, adjacency)
        self.origin = coords[metal_idx]
        self.points = coords[self.indices] - coords[anchors[0]]
        vectors = coords[anchors] - self.origin
        radii = np.linalg.norm(vectors, axis=1)
        if not np.all(np.isfinite(radii)) or np.any(radii < 1e-9):
            raise ValueError("Anchor radii must be finite and nonzero.")
        self.ray = vectors[0] / radii[0]
        self.normal = None
        self.axis = self.ray
        self.initial = radii[0]
        self.bounds = (lo * self.initial, hi * self.initial)
        if len(anchors) == 1:
            return

        second = vectors[1] / radii[1]
        normal = np.cross(self.ray, second)
        sine = np.linalg.norm(normal)
        if sine < 1e-8:
            raise ValueError("Choose two non-collinear anchor rays or a single anchor.")
        self.normal = normal / sine
        cosine = np.dot(self.ray, second)
        gamma = math.atan2(sine, cosine)
        chord = vectors[1] - vectors[0]
        self.axis = chord / np.linalg.norm(chord)
        self.scale = np.linalg.norm(chord) / sine
        # The sine rule gives r1 = scale*sin(t), r2 = scale*sin(t+gamma).
        # Fitting t keeps the anchor distance exact even at a radial turning point.
        self.initial = math.atan2(radii[0] * sine, radii[1] - radii[0] * cosine)
        intervals = [(0.0, math.pi - gamma)]
        for radius, offset in zip(radii, (0., gamma)):
            lower = lo * radius / self.scale
            upper = hi * radius / self.scale
            if lower > 1.0:
                raise ValueError("Anchor lower bound exceeds the largest feasible radius.")
            start = math.asin(lower)
            bands = [(start, math.pi - start)]
            if upper < 1.0:
                end = math.asin(upper)
                bands = [(start, end), (math.pi - end, math.pi - start)]
            feasible = []
            for left, right in intervals:
                for a, b in bands:
                    low, high = max(left, a - offset), min(right, b - offset)
                    if low <= high:
                        feasible.append((low, high))
            intervals = feasible
        if not intervals:
            raise ValueError("The two anchor windows allow no rigid pose on these rays.")
        # Use the connected interval containing (or closest to) the input pose.
        self.bounds = min(intervals, key=lambda pair: max(pair[0] - self.initial,
                                                           self.initial - pair[1], 0.0))

    def apply(self, angle_deg, slide):
        if not self.bounds[0] <= slide <= self.bounds[1]:
            raise ValueError("Slide is outside the feasible anchor window.")
        points, axis, radius = self.points, self.axis, slide
        if self.normal is not None:
            turn = Rotation.from_rotvec(self.normal * (slide - self.initial))
            points = turn.apply(points)
            axis = turn.apply(axis)
            radius = self.scale * math.sin(slide)
        hinge = Rotation.from_rotvec(axis * math.radians(angle_deg))
        return hinge.apply(points) + self.origin + radius * self.ray

def scan_rigid_profile(cost, reference, bounds, index):
    """Fix one pose coordinate and refine the other across sampled local minima."""
    reference = np.asarray(reference, float)
    values = np.unique(np.r_[np.linspace(*bounds[index], 61), reference[index]])
    solutions, costs = [], []
    for value in values:
        pose = reference.copy()
        pose[index] = value
        if len(pose) == 2:
            other = 1 - index
            def objective(t):
                pose[other] = t
                return cost(pose)

            # Include both limits and the original solution as possible minima.
            grid = np.unique(np.r_[np.linspace(*bounds[other], 25), reference[other]])
            samples = [objective(t) for t in grid]
            winner = int(np.argmin(samples))
            best_cost, best_t = samples[winner], grid[winner]
            for i, initial_cost in enumerate(samples):
                lo, hi = max(0, i - 1), min(len(grid) - 1, i + 1)
                if lo == hi or initial_cost > min(samples[lo], samples[hi]):
                    continue
                if samples[lo] == initial_cost == samples[hi]:
                    continue
                fit = minimize_scalar(objective, bounds=(grid[lo], grid[hi]), method="bounded",
                                      options={"xatol": 1e-10})
                if fit.success and fit.fun < best_cost:
                    best_cost, best_t = fit.fun, fit.x
            pose[other] = best_t
        solutions.append(pose)
        costs.append(float(cost(pose)))
    return values, np.asarray(costs), solutions


def profile_intervals(values, costs, cutoff):
    """Find all connected sublevel intervals of the linearly interpolated scan."""
    intervals = []
    left = values[0] if costs[0] <= cutoff else None
    for i in range(1, len(values)):
        before, after = costs[i-1], costs[i]
        if (before <= cutoff) == (after <= cutoff):
            continue
        crossing = values[i-1] + (values[i] - values[i-1]) * ((cutoff - before) / (after - before))
        if after <= cutoff:
            left = crossing
        else:
            intervals.append((float(left), float(crossing)))
            left = None
    if left is not None:
        intervals.append((float(left), float(values[-1])))
    return intervals
