# ui/conformer_search.py

"""
=========================
Conformational search by dihedral-angle optimization to fit experimental PCS data.

Problem statement
-----------------
Given a molecular structure (XYZ) with a paramagnetic metal centre, find the set
of dihedral angles around rotatable aliphatic bonds that minimises the RMSD
between predicted and experimental PCS values.

Key constraint: user-defined *fixed atoms* must not change their Cartesian
position during the search.  Any rotatable bond whose downstream subtree
contains a fixed atom is automatically excluded — the bond is shown as
'locked' in the UI and cannot be selected for rotation.

This allows the user to, e.g., pin the donor atoms of a tetrapodal ligand
(N in z-direction, known from the crystal structure) while freely optimising
the conformations of the pendant arms.

Workflow
--------
1.  Load XYZ → build connectivity graph.
2.  Detect all rotatable aliphatic bonds.
3.  Mark fixed atoms (atoms whose position must not change).
4.  For each rotatable bond: if its rotating subtree contains a fixed atom,
    the bond is 'locked' and excluded from the parameter vector.
5.  Load experimental PCS values (CSV: Ref, δ_exp).
6.  Two-stage optimization:
        Stage 1 – Differential Evolution (global)
        Stage 2 – L-BFGS-B (local refinement)
    Clash penalty keeps the structure physically valid.
7.  Save best structure as XYZ; show per-atom PCS report.

Usage
-----
GUI:  python -m utils.conformer_search          (or via PCS Suite button)
CLI:  python -m utils.conformer_search --help
"""

from __future__ import annotations

from ui.widget_style import ui_text_color, ui_label_style, ui_font_name, ui_native_colors
import os
import sys
import math
import itertools
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from typing import List, Tuple, Dict, Optional, Set

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.spatial.distance import cdist

from logic.rigid_fragment import InternalGeometry, RayConstrainedPose, RigidFragmentPose, profile_intervals, scan_rigid_profile
from logic.chem_constants import VDW_RADII, covalent_radii, METAL_ELEMENTS
from ui.style import get_app_fonts

# ─────────────────────────────────────────────────────────────────────────────
# PHYSICAL / CHEMICAL CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

# Fraction of vdW-sum below which two atoms are considered clashing
CLASH_FACTOR   = 0.65
CLASH_PENALTY_K = 500.0   # ppm-equivalent penalty per clashing pair

# Coordination penalty configuration
# can override these values directly.
DEFAULT_COORDINATION_CONFIG = {
    "enabled": True,
    "penalty_k": 1000.0,
    "fallback_scale": 0.88,
    "default_offset": 0.05,
    "donor_offsets": {
        "O": 0.00,
        "N": 0.03,
        "F": 0.00,
        "P": 0.08,
        "S": 0.10,
        "Cl": 0.12,
        "Br": 0.15,
        "I": 0.18,
        "As": 0.10,
        "Se": 0.12,
        "C": 0.02,
    },
}

ANGULAR_PENALTY_K = 1e5

# ─────────────────────────────────────────────────────────────────────────────
# BOND DETECTION CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

BOND_SCALE_DEFAULT = 1.30

# Elements that are normally allowed to form coordination bonds to metals.
# Carbon is intentionally excluded by default because long M···C contacts
# are frequently false positives in actinide/lanthanide structures.
DEFAULT_COORD_DONORS = {
    "N", "O", "F", "P", "S", "Cl", "Br", "I", "As", "Se"
}

DEFAULT_BOND_OPTIONS = {
    "scale": BOND_SCALE_DEFAULT,

    # "donor_only"  : metal bonds are kept only for donor elements above
    # "permissive"  : old behaviour; any element can bond by distance cutoff
    "metal_bond_mode": "donor_only",

    # Allow organometallic M-C bonds only when explicitly enabled.
    "allow_metal_carbon": False,

    # Optional distance ceiling for metal-ligand bonds.
    # None = use only covalent-radii cutoff.
    "max_metal_bond_distance": None,

    "coord_donors": DEFAULT_COORD_DONORS,
}


def _norm_bond(i: int, j: int) -> Tuple[int, int]:
    """Return a canonical i<j bond tuple."""
    return (i, j) if i < j else (j, i)


def _merged_bond_options(user_options: Optional[dict] = None) -> dict:
    """Merge user bond options with defaults."""
    opts = dict(DEFAULT_BOND_OPTIONS)
    opts["coord_donors"] = set(DEFAULT_BOND_OPTIONS["coord_donors"])
    if user_options:
        for k, v in user_options.items():
            if k == "coord_donors":
                opts[k] = set(v)
            else:
                opts[k] = v
    return opts


# ─────────────────────────────────────────────────────────────────────────────
# MOLECULAR GRAPH
# ─────────────────────────────────────────────────────────────────────────────

class Molecule:
    """
    Lightweight molecular graph built from element symbols and Cartesian coords.

    Bond detection supports:
    - automatic distance-based covalent bonds
    - conservative metal-donor filtering
    - manual add/remove bond overrides
    """

    def __init__(
        self,
        elements: List[str],
        coords: np.ndarray,
        *,
        bond_options: Optional[dict] = None,
        manual_add_bonds: Optional[Set[Tuple[int, int]]] = None,
        manual_remove_bonds: Optional[Set[Tuple[int, int]]] = None,
    ):
        self.n_atoms = len(elements)
        self.elements = elements
        self.coords = coords.copy()

        self.bond_options = _merged_bond_options(bond_options)

        self.manual_add_bonds = {
            _norm_bond(i, j) for i, j in (manual_add_bonds or set())
            if 0 <= i < self.n_atoms and 0 <= j < self.n_atoms and i != j
        }
        self.manual_remove_bonds = {
            _norm_bond(i, j) for i, j in (manual_remove_bonds or set())
            if 0 <= i < self.n_atoms and 0 <= j < self.n_atoms and i != j
        }

        self.bonds: List[Tuple[int, int]] = []
        self.adj: List[List[int]] = [[] for _ in range(self.n_atoms)]

        # Diagnostic list: [(i, j, distance, cutoff, reason), ...]
        self.suspicious_bonds: List[Tuple[int, int, float, float, str]] = []

        self._build_bonds()

    def _is_metal_pair(self, ei: str, ej: str) -> bool:
        return ei in METAL_ELEMENTS or ej in METAL_ELEMENTS

    def _metal_and_partner(self, ei: str, ej: str) -> Tuple[Optional[str], Optional[str]]:
        if ei in METAL_ELEMENTS and ej not in METAL_ELEMENTS:
            return ei, ej
        if ej in METAL_ELEMENTS and ei not in METAL_ELEMENTS:
            return ej, ei
        if ei in METAL_ELEMENTS and ej in METAL_ELEMENTS:
            return ei, ej
        return None, None

    def _allow_auto_bond(self, i: int, j: int, dij: float, cutoff: float) -> Tuple[bool, str]:
        """
        Decide whether an automatically detected distance-based bond should be kept.
        Returns (keep, reason).
        """
        ei = self.elements[i]
        ej = self.elements[j]

        if dij >= cutoff:
            return False, "outside cutoff"

        if not self._is_metal_pair(ei, ej):
            return True, "covalent"

        mode = str(self.bond_options.get("metal_bond_mode", "donor_only")).lower()
        metal_el, partner_el = self._metal_and_partner(ei, ej)

        # Metal-metal contacts are not useful for ligand torsion topology by default.
        if metal_el in METAL_ELEMENTS and partner_el in METAL_ELEMENTS:
            return False, "metal-metal skipped"

        if mode == "permissive":
            return True, "metal permissive"

        max_d = self.bond_options.get("max_metal_bond_distance", None)
        if max_d is not None and dij > float(max_d):
            return False, f"metal bond above max distance {float(max_d):.2f} Å"

        donors = set(self.bond_options.get("coord_donors", DEFAULT_COORD_DONORS))

        if partner_el == "C":
            if bool(self.bond_options.get("allow_metal_carbon", False)):
                return True, "metal-carbon allowed"
            return False, "metal-carbon skipped"

        if partner_el not in donors:
            return False, f"metal-{partner_el} skipped"

        return True, "metal-donor"

    def _rebuild_adjacency_from_bonds(self, bond_set: Set[Tuple[int, int]]):
        """Rebuild self.bonds and self.adj from a bond set."""
        self.bonds = sorted(bond_set)
        self.adj = [[] for _ in range(self.n_atoms)]
        for i, j in self.bonds:
            self.adj[i].append(j)
            self.adj[j].append(i)

    def _build_bonds(self):
        """
        Build molecular graph from distance criteria plus manual overrides.

        The automatic part is conservative for metal-containing bonds:
        metal-C and other non-donor contacts are excluded unless explicitly allowed.
        """
        self.suspicious_bonds.clear()
        D = cdist(self.coords, self.coords)

        bond_set: Set[Tuple[int, int]] = set()
        scale = float(self.bond_options.get("scale", BOND_SCALE_DEFAULT))

        for i in range(self.n_atoms):
            ri = covalent_radii.get(self.elements[i], covalent_radii["default"])
            for j in range(i + 1, self.n_atoms):
                rj = covalent_radii.get(self.elements[j], covalent_radii["default"])
                dij = float(D[i, j])
                cutoff = (ri + rj) * scale

                keep, reason = self._allow_auto_bond(i, j, dij, cutoff)

                if keep:
                    bond_set.add((i, j))
                else:
                    # Store diagnostics for near-cutoff or metal-related skipped bonds.
                    if dij < cutoff and self._is_metal_pair(self.elements[i], self.elements[j]):
                        self.suspicious_bonds.append((i, j, dij, cutoff, reason))

        # Manual remove wins over automatic detection.
        bond_set -= self.manual_remove_bonds

        # Manual add wins even if the automatic policy would skip the bond.
        bond_set |= self.manual_add_bonds

        self._rebuild_adjacency_from_bonds(bond_set)

    def rebuild_bonds(
        self,
        *,
        manual_add_bonds: Optional[Set[Tuple[int, int]]] = None,
        manual_remove_bonds: Optional[Set[Tuple[int, int]]] = None,
        bond_options: Optional[dict] = None,
    ):
        """Update bond options/overrides and rebuild the graph."""
        if bond_options is not None:
            self.bond_options = _merged_bond_options(bond_options)

        if manual_add_bonds is not None:
            self.manual_add_bonds = {
                _norm_bond(i, j) for i, j in manual_add_bonds
                if 0 <= i < self.n_atoms and 0 <= j < self.n_atoms and i != j
            }

        if manual_remove_bonds is not None:
            self.manual_remove_bonds = {
                _norm_bond(i, j) for i, j in manual_remove_bonds
                if 0 <= i < self.n_atoms and 0 <= j < self.n_atoms and i != j
            }

        self.bonds = []
        self.adj = [[] for _ in range(self.n_atoms)]
        self._build_bonds()

    def remove_bond(self, i: int, j: int):
        """Remove a bond manually and rebuild graph."""
        self.manual_remove_bonds.add(_norm_bond(i, j))
        self.manual_add_bonds.discard(_norm_bond(i, j))
        self.rebuild_bonds(
            manual_add_bonds=self.manual_add_bonds,
            manual_remove_bonds=self.manual_remove_bonds,
        )

    def add_bond(self, i: int, j: int):
        """Add a bond manually and rebuild graph."""
        self.manual_add_bonds.add(_norm_bond(i, j))
        self.manual_remove_bonds.discard(_norm_bond(i, j))
        self.rebuild_bonds(
            manual_add_bonds=self.manual_add_bonds,
            manual_remove_bonds=self.manual_remove_bonds,
        )

    def is_in_ring(self, i: int, j: int,
                    metal_indices: Optional[Set[int]] = None) -> bool:
        """
        True if bond i–j is part of a ring.

        Metal centres are excluded from traversal: they create pseudo-rings
        via coordination bonds, not covalent rings.  Pass metal_indices to
        ensure metal-mediated paths are ignored.

        Bug fix vs naive implementation: visited starts at {j} (not {i})
        so that a path arriving back at i is correctly detected.
        """
        block   = set(metal_indices) if metal_indices else set()
        stack   = [n for n in self.adj[j] if n != i and n not in block]
        visited = {j} | block
        while stack:
            cur = stack.pop()
            if cur == i:
                return True
            if cur not in visited:
                visited.add(cur)
                stack.extend(n for n in self.adj[cur] if n not in visited)
        return False

    def subtree_of(self, anchor: int, exclude: int) -> List[int]:
        """All atoms reachable from *anchor* without crossing anchor←exclude."""
        visited = {exclude}
        stack   = [anchor]
        result  = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            result.append(cur)
            stack.extend(n for n in self.adj[cur] if n not in visited)
        return result

    def subtree_with_barriers(self, anchor: int, exclude: int,
                               barriers: Set[int]) -> List[int]:
        """
        Atoms reachable from *anchor* (not crossing *exclude*), treating
        *barriers* as hard stops: a barrier atom is included in the result
        but traversal does not continue beyond it.

        This correctly limits the rotating subtree when fixed atoms or metal
        centres act as anchors rather than as free chain atoms.
        """
        visited = {exclude}
        stack   = [anchor]
        result  = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            result.append(cur)
            # Stop traversal at barrier atoms (but include the barrier itself)
            if cur in barriers and cur != anchor:
                continue
            stack.extend(n for n in self.adj[cur] if n not in visited)
        return result

    def find_rotatable_bonds(self,
                              metal_idx: Optional[int] = None,
                              ) -> List[Tuple[int, int]]:
        """
        Return all bonds that are candidates for dihedral rotation.

        A bond is rotatable when:
        - Connects two non-hydrogen heavy atoms.
        - Not part of a ring (metal-mediated paths excluded from ring check).
        - At least one neighbour on each side.
        - Neither atom is the metal centre.

        Note: fixed_atoms are NOT filtered here — that is done separately
        in classify_bonds_by_fixed() so the GUI can show locked bonds.
        """
        # Collect all metal atom indices for ring-detection exclusion
        metal_indices = {i for i, e in enumerate(self.elements) if e in METAL_ELEMENTS}

        rotatable = []
        for i, j in self.bonds:
            ei, ej = self.elements[i], self.elements[j]
            if ei == "H" or ej == "H":
                continue
            if metal_idx is not None and (i == metal_idx or j == metal_idx):
                continue
            if self.is_in_ring(i, j, metal_indices=metal_indices):
                continue
            if not [n for n in self.adj[i] if n != j]:
                continue
            if not [n for n in self.adj[j] if n != i]:
                continue
            rotatable.append((i, j))
        return rotatable

# ─────────────────────────────────────────────────────────────────────────────
# FIXED-ATOM CONSTRAINT
# ─────────────────────────────────────────────────────────────────────────────

def classify_bonds_by_fixed(mol: Molecule,
                             rotatable_candidates: List[Tuple[int, int]],
                             fixed_atoms: Set[int],
                             metal_idx: Optional[int] = None,
                             anchor_mode: bool = True
                             ) -> Tuple[List[Tuple[int, int]],
                                        List[Tuple[int, int]]]:
    """
    Split candidate rotatable bonds into *free* and *locked* sets.

    Rotating side (arm side)
    ------------------------
    The arm side is the subtree that does NOT contain the metal centre.
    If neither or both sides contain the metal, the smaller subtree is used.

    Two locking modes
    -----------------
    anchor_mode=True  (default, recommended for coordination chemistry)
        A bond (i→j) is LOCKED only if atoms *deeper than j* in the rotating
        subtree are fixed.  The directly-bonded arm atom j itself is treated
        as the *new pivot* for the arm beyond it: even if j is marked as
        fixed, rotating around (i→j) keeps j's position constrained via the
        fixed-atom penalty in the optimiser — it will not drift far.

        This matches the chemist's mental model for a tetrapodal ligand:
        "Fix Ca as my coordination carbon (anchor). Ca–Cb bond can still
        rotate, with Ca as the dihedral pivot. Cb is the start of the
        freely rotating arm."

    anchor_mode=False  (strict / physically exact)
        A bond is LOCKED if ANY fixed atom appears anywhere in the rotating
        subtree, including j itself.  Use this when atoms must be truly
        immovable (e.g., for symmetry-constrained heavy atoms).

    Parameters
    ----------
    mol                 : Molecule
    rotatable_candidates: bonds to classify
    fixed_atoms         : 0-based atom indices that should not move
    metal_idx           : 0-based index of the metal centre
    anchor_mode         : see above (default True)

    Returns
    -------
    free_bonds   : bonds free to optimise
    locked_bonds : bonds excluded from optimization
    """
    if not fixed_atoms:
        return list(rotatable_candidates), []

    # Metal centres are always barriers: they form coordination bonds, not
    # covalent chains, so subtree traversal must stop at them.
    metal_indices = {i for i, e in enumerate(mol.elements) if e in METAL_ELEMENTS}
    # Full barrier set: user-fixed atoms + metal centres
    barriers_full = set(fixed_atoms) | metal_indices

    free, locked = [], []
    for i, j in rotatable_candidates:
        # Use barrier-aware subtree traversal: stops at fixed atoms and metals.
        # This prevents traversal from "leaking" through coordination bonds to
        # the other side of the metal, which would make every subtree contain
        # fixed atoms and lock every bond.
        subtree_j = set(mol.subtree_with_barriers(j, exclude=i, barriers=barriers_full))
        subtree_i = set(mol.subtree_with_barriers(i, exclude=j, barriers=barriers_full))

        # Arm side = the side that does NOT contain a metal centre
        metal_in_j = bool(metal_indices & subtree_j)
        metal_in_i = bool(metal_indices & subtree_i)
        if metal_in_i and not metal_in_j:
            rotating = subtree_j; arm_anchor = j
        elif metal_in_j and not metal_in_i:
            rotating = subtree_i; arm_anchor = i
        else:
            if len(subtree_j) <= len(subtree_i):
                rotating = subtree_j; arm_anchor = j
            else:
                rotating = subtree_i; arm_anchor = i

        # Check for user-fixed atoms (NOT metals — those are already barriers)
        # in the rotating subtree.
        user_fixed = fixed_atoms - metal_indices
        if anchor_mode:
            # arm_anchor acts as the new pivot: only atoms DEEPER than it lock the bond
            check_set = rotating - {arm_anchor}
        else:
            check_set = rotating

        if check_set & user_fixed:
            locked.append((i, j))
        else:
            free.append((i, j))

    return free, locked

# ─────────────────────────────────────────────────────────────────────────────
# DIHEDRAL ROTATION
# ─────────────────────────────────────────────────────────────────────────────

def dihedral_angle(p0: np.ndarray, p1: np.ndarray,
                   p2: np.ndarray, p3: np.ndarray) -> float:
    """Dihedral angle p0–p1–p2–p3 in degrees (IUPAC sign convention)."""
    b1 = p1 - p0; b2 = p2 - p1; b3 = p3 - p2
    n1 = np.cross(b1, b2); n2 = np.cross(b2, b3)
    n1n = np.linalg.norm(n1); n2n = np.linalg.norm(n2)
    if n1n < 1e-9 or n2n < 1e-9:
        return 0.0
    n1 /= n1n; n2 /= n2n
    m1  = np.cross(n1, b2 / (np.linalg.norm(b2) + 1e-12))
    return float(np.degrees(np.arctan2(np.dot(m1, n2), np.dot(n1, n2))))


def rotate_dihedral(coords: np.ndarray,
                    mol:    Molecule,
                    bond:   Tuple[int, int],
                    angle_deg: float,
                    metal_idx: Optional[int] = None) -> np.ndarray:
    """
    Set the dihedral around *bond* (i, j) to *angle_deg*.

    The rotating side is determined as follows:
    - If *metal_idx* is given: rotate the side that does NOT contain
      the metal centre (the "arm" side).  This matches the physics of
      coordination-complex arm rotation.
    - Otherwise: rotate the smaller subtree.

    Bond lengths, bond angles, and ring geometries are preserved exactly.
    Returns a new coordinate array.
    """
    i, j = bond
    coords = coords.copy()

    axis = coords[j] - coords[i]
    alen = np.linalg.norm(axis)
    if alen < 1e-9:
        return coords
    axis /= alen

    nb_i = [n for n in mol.adj[i] if n != j]
    nb_j = [n for n in mol.adj[j] if n != i]
    if not nb_i or not nb_j:
        return coords

    # Use barrier-aware subtrees so rotation never moves across metal bonds
    _metal_set2 = {k for k, e in enumerate(mol.elements) if e in METAL_ELEMENTS}
    _barriers2  = _metal_set2 | ({metal_idx} if metal_idx is not None else set())
    subtree_j = mol.subtree_with_barriers(j, i, _barriers2)
    subtree_i = mol.subtree_with_barriers(i, j, _barriers2)

    # Determine rotating side
    if metal_idx is not None:
        metal_in_j = metal_idx in subtree_j
        metal_in_i = metal_idx in subtree_i
        if metal_in_i and not metal_in_j:
            # j-side is the arm → rotate j-side (standard orientation i→j)
            rotate_idx = subtree_j
            ref_fixed  = coords[nb_i[0]]
            ref_moving = coords[nb_j[0]]
            pivot      = coords[i]
            # axis already points i→j
        elif metal_in_j and not metal_in_i:
            # i-side is the arm → rotate i-side, flip axis to j→i
            rotate_idx = subtree_i
            ref_fixed  = coords[nb_j[0]]
            ref_moving = coords[nb_i[0]]
            pivot      = coords[j]
            axis       = -axis
        else:
            # Metal on neither or both → fall back to smaller-subtree
            if len(subtree_j) <= len(subtree_i):
                rotate_idx = subtree_j
                ref_fixed  = coords[nb_i[0]]
                ref_moving = coords[nb_j[0]]
                pivot      = coords[i]
            else:
                rotate_idx = subtree_i
                ref_fixed  = coords[nb_j[0]]
                ref_moving = coords[nb_i[0]]
                pivot      = coords[j]
                axis       = -axis
    else:
        # No metal hint → smaller subtree rotates
        if len(subtree_j) <= len(subtree_i):
            rotate_idx = subtree_j
            ref_fixed  = coords[nb_i[0]]
            ref_moving = coords[nb_j[0]]
            pivot      = coords[i]
        else:
            rotate_idx = subtree_i
            ref_fixed  = coords[nb_j[0]]
            ref_moving = coords[nb_i[0]]
            pivot      = coords[j]
            axis       = -axis

    # Measure current dihedral and compute rotation delta
    current = dihedral_angle(ref_fixed, pivot, pivot + axis, ref_moving)
    delta   = angle_deg - current
    th      = math.radians(delta)
    cos_th  = math.cos(th)
    sin_th  = math.sin(th)

    for k in rotate_idx:
        v         = coords[k] - pivot
        coords[k] = (pivot
                     + cos_th * v
                     + sin_th * np.cross(axis, v)
                     + (1 - cos_th) * np.dot(axis, v) * axis)
    return coords

# ─────────────────────────────────────────────────────────────────────────────
# PCS CALCULATION
# ─────────────────────────────────────────────────────────────────────────────

def calc_pcs(coords: np.ndarray,
             metal:  np.ndarray,
             dchi_ax: float,
             dchi_rh: float,
             euler_zyz: Tuple[float, float, float]) -> np.ndarray:
    """
    PCS [ppm] for all rows in *coords* given tensor parameters.
    δ_PCS = (Δχ_ax·G_ax + Δχ_rh·G_rh) × 1e4 / (12π)
    Δχ in 10⁻³² m³.  euler_zyz in radians (ZYZ convention).
    """
    from scipy.spatial.transform import Rotation as _Rot
    rot_mat = _Rot.from_euler("ZYZ", euler_zyz).as_matrix()
    delta   = coords - metal
    dt      = (rot_mat @ delta.T).T
    r       = np.linalg.norm(dt, axis=1)
    r_safe  = np.where(r > 1e-9, r, 1e-9)
    cos2    = (dt[:, 2] / r_safe) ** 2
    sin2    = 1.0 - cos2
    phi     = np.arctan2(dt[:, 1], dt[:, 0])
    Gax     = (3 * cos2 - 1) / r_safe ** 3
    Grh     = 1.5 * sin2 * np.cos(2 * phi) / r_safe ** 3
    from logic.pcs_fitting_adapter import predict_pcs_from_factors
    return predict_pcs_from_factors(Gax, Grh, dchi_ax, dchi_rh)

# ─────────────────────────────────────────────────────────────────────────────
# CLASH DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def _precompute_bonded_13(mol: Molecule) -> set:
    """Precompute set of (i,j) pairs that are bonded or share a common neighbour (1-3)."""
    pairs = set()
    for i, j in mol.bonds:
        pairs.add((min(i,j), max(i,j)))
    for k in range(mol.n_atoms):
        for a, b in itertools.combinations(mol.adj[k], 2):
            pairs.add((min(a,b), max(a,b)))
    return pairs


def count_clashes(coords: np.ndarray, elements: List[str],
                  bonded_pairs: set) -> int:
    """Number of non-bonded atom pairs closer than CLASH_FACTOR × vdW sum (vectorised)."""
    n = len(elements)
    radii = np.array([VDW_RADII.get(e, VDW_RADII["default"]) for e in elements])
    D     = cdist(coords, coords)
    R_sum = radii[:, None] + radii[None, :]
    clash = D < CLASH_FACTOR * R_sum

    # Upper triangle, skip 1-2
    mask = np.zeros((n, n), dtype=bool)
    idx_i, idx_j = np.triu_indices(n, k=2)
    mask[idx_i, idx_j] = True
    if bonded_pairs:
        bi = np.array([p[0] for p in bonded_pairs], dtype=int)
        bj = np.array([p[1] for p in bonded_pairs], dtype=int)
        mask[bi, bj] = False
        mask[bj, bi] = False
    return int(np.sum(clash & mask))


def clash_penalty(coords: np.ndarray, elements: List[str],
                  bonded_pairs: set) -> float:
    """
    Smooth quadratic clash penalty (ppm² units) – fully vectorised with NumPy.
    ~100× faster than the pure-Python loop for molecules with ≥20 atoms.
    """
    n = len(elements)
    radii = np.array([VDW_RADII.get(e, VDW_RADII["default"]) for e in elements])
    D = cdist(coords, coords)

    # Vectorised threshold matrix and overlap
    R_sum = radii[:, None] + radii[None, :]          # (N, N) sum of vdW radii
    thr   = CLASH_FACTOR * R_sum                      # (N, N) clash threshold
    overlap = np.maximum(0.0, thr - D)               # positive where clashing

    # Upper triangle, skip i==j and i==j+1 (too close anyway)
    mask = np.zeros((n, n), dtype=bool)
    idx_i, idx_j = np.triu_indices(n, k=2)
    mask[idx_i, idx_j] = True

    # Remove bonded and 1-3 pairs
    if bonded_pairs:
        bi = np.array([p[0] for p in bonded_pairs], dtype=int)
        bj = np.array([p[1] for p in bonded_pairs], dtype=int)
        mask[bi, bj] = False
        mask[bj, bi] = False

    penalty = float(np.sum((CLASH_PENALTY_K * overlap[mask]) ** 2))
    return penalty


# ─────────────────────────────────────────────────────────────────────────────
# FIXED-ATOM PENALTY (soft constraint — used as a backup sanity check)
# ─────────────────────────────────────────────────────────────────────────────

FIXED_PENALTY_K = 1e6   # very large ppm² per Å² displacement


def fixed_atom_penalty(coords: np.ndarray,
                        ref_coords: np.ndarray,
                        fixed_indices: List[int]) -> float:
    """
    Extra penalty if any fixed atom has moved from its reference position.

    This is a soft backup: the bond-classification filter (classify_bonds_by_fixed)
    is the *primary* constraint and should prevent fixed atoms from moving.
    This penalty catches edge cases where floating-point drift occurs.
    """
    if not fixed_indices:
        return 0.0
    delta = coords[fixed_indices] - ref_coords[fixed_indices]
    return FIXED_PENALTY_K * float(np.sum(delta ** 2))

def coordination_penalty(coords: np.ndarray,
                         elements: List[str],
                         metal_idx: int,
                         coord_cfg: Optional[dict] = None) -> float:
    """
    Penalise unrealistically short metal–donor distances.
    Uses a configurable automatic lower-bound model based on covalent radii.
    """
    cfg = get_coordination_config(coord_cfg)
    if not cfg.get("enabled", True):
        return 0.0

    metal_el = elements[metal_idx]
    metal_pos = coords[metal_idx]
    dists = np.linalg.norm(coords - metal_pos, axis=1)

    penalty_k = float(cfg.get("penalty_k", 1000.0))
    penalty = 0.0

    for i, (el, d) in enumerate(zip(elements, dists)):
        if i == metal_idx or el == "H":
            continue
        if d > 4.5:
            continue

        dmin = get_coordination_min_distance(metal_el, el, cfg)
        if d < dmin:
            violation = dmin - d
            penalty += (penalty_k * violation) ** 2

    return penalty

def angular_fixed_penalty(coords: np.ndarray,
                          ref_unit_vecs: np.ndarray,
                          fixed_indices: List[int],
                          metal_pos: np.ndarray) -> float:
    """
    Penalise angular deviation of fixed atoms from their reference
    metal-centred direction, while allowing radial relaxation.
    """
    if not fixed_indices or len(ref_unit_vecs) == 0:
        return 0.0

    current_vecs = coords[fixed_indices] - metal_pos
    norms = np.linalg.norm(current_vecs, axis=1, keepdims=True)
    norms = np.where(norms > 1e-9, norms, 1.0)
    unit_vecs = current_vecs / norms
    diff = unit_vecs - ref_unit_vecs
    return ANGULAR_PENALTY_K * float(np.sum(diff ** 2))

def get_coordination_config(user_config: Optional[dict] = None) -> dict:
    """
    Merge user-supplied coordination config onto defaults.
    Designed so future JSON / settings-dialog configs can be passed in directly.
    """
    cfg = dict(DEFAULT_COORDINATION_CONFIG)
    donor_offsets = dict(DEFAULT_COORDINATION_CONFIG.get("donor_offsets", {}))

    if user_config:
        for k, v in user_config.items():
            if k != "donor_offsets":
                cfg[k] = v
        donor_offsets.update(user_config.get("donor_offsets", {}))

    cfg["donor_offsets"] = donor_offsets
    return cfg


def get_donor_offset(donor_el: str, cfg: Optional[dict] = None) -> float:
    cfg = get_coordination_config(cfg)
    return float(cfg.get("donor_offsets", {}).get(
        donor_el,
        cfg.get("default_offset", 0.05)
    ))


def get_coordination_min_distance(
    metal_el: str,
    donor_el: str,
    cfg: Optional[dict] = None,
) -> float:
    """
    Automatic lower-bound estimate for a chemically reasonable M–donor distance.
    Uses shared covalent radii + a small donor-type offset.
    """
    cfg = get_coordination_config(cfg)
    r_m = covalent_radii.get(metal_el, covalent_radii["default"])
    r_d = covalent_radii.get(donor_el, covalent_radii["default"])
    scale = float(cfg.get("fallback_scale", 0.88))
    return scale * (r_m + r_d) + get_donor_offset(donor_el, cfg)

# ─────────────────────────────────────────────────────────────────────────────
# OPTIMISER
# ─────────────────────────────────────────────────────────────────────────────

class ConformerOptimiser:
    """
    Optimise dihedral angles of free bonds to minimise PCS RMSD + clash penalty.

    Fixed atoms are guaranteed not to move because any bond whose rotating
    subtree contains a fixed atom has already been removed from *rotatable*
    by classify_bonds_by_fixed() before this class is instantiated.
    A soft fixed-atom penalty is applied as a numerical safety net.

    Parameters
    ----------
    mol           : Molecule
    rotatable     : bonds that are free to rotate (no fixed atom in subtree)
    obs_atoms     : 0-based atom indices with experimental PCS
    obs_pcs       : experimental PCS values [ppm]
    metal         : metal position [Å]
    dchi_ax/rh    : Δχ values [×10⁻³² m³]
    euler_zyz     : tensor orientation (α,β,γ) [rad], ZYZ convention
    metal_idx     : atom index of the metal centre
    fixed_atoms   : set of atom indices whose positions must not change
    progress_cb   : optional callable(str) for status messages
    """

    def __init__(self,
                 mol: Molecule,
                 rotatable: List[Tuple[int, int]],
                 obs_atoms: List[int],
                 obs_pcs: np.ndarray,
                 metal: np.ndarray,
                 dchi_ax: float,
                 dchi_rh: float,
                 euler_zyz: Tuple[float, float, float],
                 metal_idx: Optional[int] = None,
                 fixed_atoms: Optional[Set[int]] = None,
                 progress_cb=None,
                 constraint_mode: str = "angular",
                 coordination_config: Optional[dict] = None):

        self.mol         = mol
        self.rotatable   = list(rotatable)
        self.obs_atoms   = np.array(obs_atoms, int)
        self.obs_pcs     = np.asarray(obs_pcs, float)
        self.metal       = np.asarray(metal, float)
        self.dchi_ax     = float(dchi_ax)
        self.dchi_rh     = float(dchi_rh)
        self.euler_zyz   = tuple(euler_zyz)
        self.metal_idx   = metal_idx
        self.fixed_atoms = list(fixed_atoms) if fixed_atoms else []
        self.progress_cb = progress_cb

        self._bonded13   = _precompute_bonded_13(mol)
        self._ref_coords = mol.coords.copy()

        if fixed_atoms and metal_idx is not None:
            _fixed_list = sorted(fixed_atoms)
            _metal_pos = mol.coords[metal_idx]
            _vecs = mol.coords[_fixed_list] - _metal_pos
            _norms = np.linalg.norm(_vecs, axis=1, keepdims=True)
            _norms = np.where(_norms > 1e-9, _norms, 1.0)
            self._fixed_unit_vecs = _vecs / _norms
            self._fixed_list = _fixed_list
        else:
            self._fixed_unit_vecs = np.zeros((0, 3))
            self._fixed_list = []

        self.constraint_mode = str(constraint_mode).strip().lower()
        self.coordination_config = get_coordination_config(coordination_config)

        # ── Pre-cache per-bond rotation data ──────────────────────────────
        # rotate_dihedral calls subtree_with_barriers (graph traversal) on
        # every cost evaluation. With 16 bonds × 100k DE calls that is the
        # dominant cost. Cache it once here.
        _metal_set_c = {k for k, e in enumerate(mol.elements) if e in METAL_ELEMENTS}
        _barriers_c  = _metal_set_c | (set(fixed_atoms) if fixed_atoms else set())

        self._rot_cache = []
        for bi, bj in self.rotatable:
            stj = mol.subtree_with_barriers(bj, bi, _barriers_c)
            sti = mol.subtree_with_barriers(bi, bj, _barriers_c)

            metal_in_j = bool(_metal_set_c & set(stj))
            metal_in_i = bool(_metal_set_c & set(sti))

            if metal_in_i and not metal_in_j:
                rot_idx = np.array(stj, int)
                pivot_idx = bi
                axis_sign = 1
            elif metal_in_j and not metal_in_i:
                rot_idx = np.array(sti, int)
                pivot_idx = bj
                axis_sign = -1
            else:
                if len(stj) <= len(sti):
                    rot_idx = np.array(stj, int)
                    pivot_idx = bi
                    axis_sign = 1
                else:
                    rot_idx = np.array(sti, int)
                    pivot_idx = bj
                    axis_sign = -1

            nb_i = [n for n in mol.adj[bi] if n != bj]
            nb_j = [n for n in mol.adj[bj] if n != bi]

            ref_fixed  = nb_i[0] if axis_sign ==  1 else nb_j[0]
            ref_moving = nb_j[0] if axis_sign ==  1 else nb_i[0]

            self._rot_cache.append(
                (pivot_idx, axis_sign, rot_idx, ref_fixed, ref_moving, bi, bj)
            )

        self._x0 = self._read_current_angles(mol.coords)

    def _read_current_angles(self, coords: np.ndarray) -> np.ndarray:
        angles = []
        for i, j in self.rotatable:
            nb_i = [n for n in self.mol.adj[i] if n != j]
            nb_j = [n for n in self.mol.adj[j] if n != i]
            if nb_i and nb_j:
                ang = dihedral_angle(
                    coords[nb_i[0]],
                    coords[i],
                    coords[j],
                    coords[nb_j[0]],
                )
            else:
                ang = 0.0
            angles.append(ang)
        return np.array(angles, float)

    def _apply_angles(self, angles: np.ndarray) -> np.ndarray:
        """Apply dihedral angles using pre-cached subtree data (fast path)."""
        coords = self.mol.coords.copy()

        for angle, (pivot_idx, axis_sign, rot_idx,
                    ref_fixed, ref_moving, bi, bj) in zip(angles, self._rot_cache):

            pivot    = coords[pivot_idx]
            raw_axis = coords[bj] - coords[bi]
            al       = float(np.linalg.norm(raw_axis))
            if al < 1e-9:
                continue

            axis = (raw_axis / al) * axis_sign

            current = dihedral_angle(
                coords[ref_fixed],
                pivot,
                pivot + axis,
                coords[ref_moving],
            )
            delta  = angle - current
            th     = math.radians(delta)
            cos_th = math.cos(th)
            sin_th = math.sin(th)

            vecs    = coords[rot_idx] - pivot
            dot_v   = (vecs * axis).sum(axis=1, keepdims=True)
            cross_v = np.cross(axis, vecs)

            coords[rot_idx] = (
                pivot
                + cos_th * vecs
                + sin_th * cross_v
                + (1 - cos_th) * dot_v * axis
            )

        return coords

    def _cost(self, x: np.ndarray) -> float:
        coords = self._apply_angles(x)

        pcs_pred = calc_pcs(
            coords[self.obs_atoms],
            self.metal,
            self.dchi_ax,
            self.dchi_rh,
            self.euler_zyz,
        )
        resid = pcs_pred - self.obs_pcs
        cost = float(np.dot(resid, resid))

        # common steric penalty
        cost += clash_penalty(coords, self.mol.elements, self._bonded13)

        if self.constraint_mode == "position":
            cost += fixed_atom_penalty(coords, self._ref_coords, self.fixed_atoms)

        elif self.constraint_mode == "angular":
            if self.metal_idx is not None:
                cost += coordination_penalty(
                    coords,
                    self.mol.elements,
                    self.metal_idx,
                    self.coordination_config,
                )

            if self._fixed_list and self.metal_idx is not None:
                cost += angular_fixed_penalty(
                    coords,
                    self._fixed_unit_vecs,
                    self._fixed_list,
                    coords[self.metal_idx],
                )

        else:
            # safe fallback
            cost += fixed_atom_penalty(coords, self._ref_coords, self.fixed_atoms)

        return cost

    def run(self,
            use_global: bool = True,
            de_maxiter: int = 600,
            de_popsize: int = 12,
            de_workers: int = 1,
            selected_bonds=None,
            locked_bonds=None,
            n_candidates: int = 5,
            dedup_tol_deg: float = 5.0,
            return_mode: str = "top_n") -> dict:
        """
        Run two-stage optimization and return a result dict.

        Result keys
        -----------
        coords_opt   : np.ndarray (n_atoms, 3) – optimised coordinates
        angles_opt   : dihedral angles at optimum [deg]
        angles_init  : dihedral angles of input structure [deg]
        angle_deltas : angles_opt − angles_init (wrapped to [−180, 180])
        rmsd         : RMSD of PCS fit [ppm]
        r2           : R² of PCS fit
        q_factor     : Q-factor of PCS fit
        per_atom     : list of (atom_idx, element, pcs_exp, pcs_pred, residual)
        n_clashes    : steric clashes in optimised structure
        fixed_displacement : max Cartesian displacement of any fixed atom [Å]
        """
        n_bonds = len(self.rotatable)
        if n_bonds == 0:
            raise RuntimeError(
                "No free rotatable bonds.\n\n"
                "All candidate bonds are locked because a fixed atom appears\n"
                "in their rotating subtree.  Either unfix some atoms or add\n"
                "more rotatable bonds."
            )

        bounds = [(-180.0, 180.0)] * n_bonds
        x0 = self._x0.copy()

        if self.progress_cb:
            self.progress_cb(
                f"Optimising {n_bonds} dihedral(s) "
                f"[{len(self.fixed_atoms)} atom(s) fixed, "
                f"{len(self.obs_atoms)} PCS obs.]…"
            )

        # Stage 1: Differential Evolution
        de_result = None
        if use_global:
            if self.progress_cb:
                self.progress_cb(
                    f"Stage 1 – Differential Evolution "
                    f"({de_maxiter} iter × pop {de_popsize})…"
                )

            _saved_progress_cb = self.progress_cb
            self.progress_cb = None
            try:
                de_result = differential_evolution(
                    self._cost,
                    bounds,
                    seed=42,
                    maxiter=de_maxiter,
                    popsize=de_popsize,
                    tol=1e-8,
                    mutation=(0.5, 1.5),
                    recombination=0.7,
                    updating="deferred",
                    workers=de_workers,
                    polish=False,
                    x0=x0,
                )
            finally:
                self.progress_cb = _saved_progress_cb

            x0 = de_result.x

            if self.progress_cb:
                self.progress_cb(
                    f"  DE done  cost={de_result.fun:.4f}  "
                    f"success={de_result.success}"
                )

        # Stage 2: L-BFGS-B local refinement
        if self.progress_cb:
            self.progress_cb("Stage 2 – L-BFGS-B local refinement…")

        n_candidates = max(1, int(n_candidates))
        return_mode = str(return_mode).strip().lower()

        # Collect top-N starting points from DE population.
        # de_result.population / de_result.population_energies are available
        # when updating="deferred"; fall back to [x0] if not present.
        pop = getattr(de_result, "population", None) if use_global else None
        engs = getattr(de_result, "population_energies", None) if use_global else None

        if pop is not None and engs is not None:
            order = np.argsort(engs)[:n_candidates]
            starts = [pop[i] for i in order]
        else:
            starts = [x0]

        # Stage 2: local-refine each starting point independently.
        candidates_raw = []
        for s in starts:
            r = minimize(
                self._cost,
                s,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-10},
            )
            candidates_raw.append((r.fun, r.x))

        # Sort by final cost, deduplicate near-identical solutions.
        candidates_raw.sort(key=lambda t: t[0])
        candidates_raw = _deduplicate_candidates(
            candidates_raw,
            tol_deg=dedup_tol_deg,
        )
        candidates_raw = candidates_raw[:n_candidates]

        self.candidates = [
            self._make_result(x, selected_bonds, locked_bonds)
            for _, x in candidates_raw
        ]

        if return_mode == "best":
            self.candidates = self.candidates[:1]

        # Primary return = best candidate, backward-compatible
        return self.candidates[0]

    def _make_result(self, x_opt, selected_bonds=None, locked_bonds=None) -> dict:
        """Build a full result dict for one dihedral-angle candidate."""
        coords_opt = self._apply_angles(x_opt)

        pcs_pred = calc_pcs(
            coords_opt[self.obs_atoms],
            self.metal,
            self.dchi_ax,
            self.dchi_rh,
            self.euler_zyz,
        )
        resid_v = pcs_pred - self.obs_pcs

        rmsd = float(np.sqrt(np.mean(resid_v ** 2)))
        ss_res = float(np.sum(resid_v ** 2))
        ss_tot = float(np.sum((self.obs_pcs - self.obs_pcs.mean()) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else float("nan")
        q_factor = (
            float(np.sqrt(ss_res / np.sum(self.obs_pcs ** 2)))
            if np.any(self.obs_pcs != 0)
            else float("nan")
        )

        angle_deltas = []
        for d in (x_opt - self._x0):
            while d > 180:
                d -= 360
            while d < -180:
                d += 360
            angle_deltas.append(d)

        per_atom = [
            (
                int(self.obs_atoms[k]),
                self.mol.elements[int(self.obs_atoms[k])],
                float(self.obs_pcs[k]),
                float(pcs_pred[k]),
                float(resid_v[k]),
            )
            for k in range(len(self.obs_atoms))
        ]

        if self.fixed_atoms:
            max_fd = float(
                np.linalg.norm(
                    coords_opt[self.fixed_atoms] - self._ref_coords[self.fixed_atoms],
                    axis=1,
                ).max()
            )
        else:
            max_fd = 0.0

        # diagnostics
        if self._fixed_list and self.metal_idx is not None:
            metal_pos_opt = coords_opt[self.metal_idx]
            cur_vecs = coords_opt[self._fixed_list] - metal_pos_opt
            cur_norms = np.linalg.norm(cur_vecs, axis=1, keepdims=True)
            cur_norms = np.where(cur_norms > 1e-9, cur_norms, 1.0)
            cur_unit = cur_vecs / cur_norms

            cos_ang = np.clip(
                (cur_unit * self._fixed_unit_vecs).sum(axis=1),
                -1.0,
                1.0,
            )
            ref_vecs = (
                self._ref_coords[self._fixed_list]
                - self._ref_coords[self.metal_idx]
            )
            ref_dists = np.linalg.norm(ref_vecs, axis=1)
            cur_dists = np.linalg.norm(cur_vecs, axis=1)
            # A direction is undefined at the metal (or at a collapsed vector).
            # Keep these atoms in Cartesian/radial diagnostics, not angles.
            valid_directions = (ref_dists > 1e-9) & (cur_dists > 1e-9)
            ang_devs = np.degrees(np.arccos(cos_ang[valid_directions]))
            max_ang_dev = float(ang_devs.max()) if ang_devs.size else 0.0
            max_radial_change = float(np.max(np.abs(cur_dists - ref_dists)))
        else:
            max_ang_dev = 0.0
            max_radial_change = 0.0

        if self.metal_idx is not None:
            metal_el = self.mol.elements[self.metal_idx]
            metal_opt = coords_opt[self.metal_idx]
            donor_dists = []

            for i, el in enumerate(self.mol.elements):
                if i == self.metal_idx or el == "H":
                    continue

                d = float(np.linalg.norm(coords_opt[i] - metal_opt))
                if d < 4.5:
                    dmin = get_coordination_min_distance(
                        metal_el,
                        el,
                        self.coordination_config,
                    )
                    donor_dists.append((i + 1, el, d, dmin, d < dmin))

            min_donor_dist = min((d for _, _, d, _, _ in donor_dists), default=0.0)
            coord_violations = [
                (ref, el, d, dmin)
                for ref, el, d, dmin, viol in donor_dists
                if viol
            ]
        else:
            min_donor_dist = 0.0
            coord_violations = []

        return dict(
            mode="dihedral",
            coords_opt=coords_opt,
            angles_opt=x_opt,
            angles_init=self._x0,
            angle_deltas=np.array(angle_deltas),
            rmsd=rmsd,
            r2=r2,
            q_factor=q_factor,
            per_atom=per_atom,
            n_clashes=count_clashes(coords_opt, self.mol.elements, self._bonded13),
            fixed_displacement=max_fd,
            selected_bonds=selected_bonds or [],
            locked_bonds=locked_bonds or [],
            max_angular_dev_deg=max_ang_dev,
            max_radial_change=max_radial_change,
            min_donor_dist=min_donor_dist,
            coord_violations=coord_violations,
            constraint_mode=self.constraint_mode,
            coordination_config=self.coordination_config,
        )


# ─────────────────────────────────────────────────────────────────────────────
# RIGID-BODY ANCHOR ROTATION OPTIMISER
# ─────────────────────────────────────────────────────────────────────────────

def _rotation_axis_from_anchors(
    coords: np.ndarray,
    metal_pos: np.ndarray,
    anchor_indices: List[int],
    mode: str = "bisector",
) -> np.ndarray:
    """
    Build a metal-centred rotation axis from one or more anchor atoms.

    mode
    ----
    first
        Axis = metal -> first anchor.
    bisector
        Axis = normalized sum of metal -> anchor unit vectors.
    connecting
        Axis = anchor_1 -> anchor_2, shifted to pass through the metal.
        Useful when two anchors define a structural direction.
    """
    if not anchor_indices:
        raise ValueError("At least one anchor atom is required.")

    mode = str(mode).strip().lower()

    if mode == "connecting" and len(anchor_indices) >= 2:
        v = coords[anchor_indices[1]] - coords[anchor_indices[0]]
    elif mode == "first" or len(anchor_indices) == 1:
        v = coords[anchor_indices[0]] - metal_pos
    else:
        units = []
        for idx in anchor_indices:
            d = coords[idx] - metal_pos
            n = np.linalg.norm(d)
            if n > 1e-9:
                units.append(d / n)
        v = np.sum(units, axis=0) if units else np.array([0.0, 0.0, 1.0])

    n = np.linalg.norm(v)
    if n < 1e-9:
        return np.array([0.0, 0.0, 1.0])

    return v / n


def _rotate_around_axis(
    points: np.ndarray,
    axis: np.ndarray,
    origin: np.ndarray,
    angle_deg: float,
) -> np.ndarray:
    """Rotate points around an axis passing through origin using Rodrigues' formula."""
    pts = points - origin
    a = axis / max(np.linalg.norm(axis), 1e-12)

    theta = math.radians(float(angle_deg))
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    dot = pts @ a
    cross = np.cross(np.broadcast_to(a, pts.shape), pts)

    rotated = (
        cos_t * pts
        + sin_t * cross
        + (1.0 - cos_t) * dot[:, None] * a
    )

    return rotated + origin


RIGID_LOCK_MODES = ("rigid_with_axis", "angular_only", "angular_radial_free", "angular_radial_rigid", "rigid_fragment")


class RigidBodyAnchorOptimiser:
    """
    Optimise rigid-body rotation of a molecular fragment around a metal-centred
    axis defined by anchor atoms.

    Intended use
    ------------
    Use this when no meaningful free dihedral is available, for example closed
    chelate rings, PyO/picolinate-like ligands, bipyridyl-type fragments, or
    rigid donor frameworks.

    lock_mode
    ---------
    rigid_with_axis
        All non-metal atoms rotate as one rigid body. Anchor atoms rotate too.

    angular_only
        Anchor atoms stay fixed in Cartesian space. All other non-metal atoms
        rotate around the anchor-defined axis.

    angular_radial_free
        Anchor directions from the metal are kept fixed, but each metal-anchor
        radial distance is fitted as an additional parameter.

    angular_radial_rigid
        Move one connected fragment on one or two anchor rays. The hinge
        direction is determined by the anchors and follows the coupled slide.
    """

    def __init__(
        self,
        mol: Molecule,
        obs_atoms: List[int],
        obs_pcs: np.ndarray,
        metal: np.ndarray,
        metal_idx: int,
        anchor_atoms: List[int],
        axis_mode: str = "bisector",
        dchi_ax: float = -3.0,
        dchi_rh: float = 0.0,
        euler_zyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        lock_mode: str = "angular_radial_free",
        radial_bounds_rel: Tuple[float, float] = (0.8, 1.2),
        progress_cb=None,
        coordination_config: Optional[dict] = None,
        max_hinge_deg: float = 180.0,
        fit_dchi_ax: bool = False,
        geometry_restraints: bool = False,
        max_shift: float = 0.3,
        max_tilt_deg: float = 0.0,
    ):
        if metal_idx is None:
            raise ValueError("metal_idx must be set for rigid-body mode.")
        if not anchor_atoms:
            raise ValueError("At least one anchor atom is required for rigid-body mode.")

        lock_mode = str(lock_mode).strip().lower()
        if lock_mode not in RIGID_LOCK_MODES:
            raise ValueError(f"Unknown rigid-body lock mode: {lock_mode!r}")

        self.mol = mol
        self.obs_atoms = np.asarray(obs_atoms, int)
        self.obs_pcs = np.asarray(obs_pcs, float)
        self.metal = np.asarray(metal, float)
        self.metal_idx = int(metal_idx)
        self.anchor_atoms = [int(a) for a in anchor_atoms if int(a) != int(metal_idx)]
        self.axis_mode = str(axis_mode).strip().lower()
        self.dchi_ax = float(dchi_ax)
        self.dchi_rh = float(dchi_rh)
        self.euler_zyz = tuple(euler_zyz)
        self.lock_mode = lock_mode
        self.radial_bounds_rel = tuple(radial_bounds_rel)
        self.progress_cb = progress_cb
        self.coordination_config = get_coordination_config(coordination_config)

        if not self.anchor_atoms:
            raise ValueError("Anchor list contains only the metal atom.")

        self._ref = mol.coords.copy()
        self._origin = self._ref[self.metal_idx].copy()

        self._axis = _rotation_axis_from_anchors(
            self._ref,
            self._origin,
            self.anchor_atoms,
            self.axis_mode,
        )

        all_idx = set(range(mol.n_atoms))
        all_idx.discard(self.metal_idx)

        # In angular modes, anchor atoms themselves are not rotated.
        if self.lock_mode in ("angular_only", "angular_radial_free"):
            for a in self.anchor_atoms:
                all_idx.discard(a)

        self._rot_idx = np.array(sorted(all_idx), dtype=int)

        anchor_vecs = self._ref[self.anchor_atoms] - self._origin
        anchor_norms = np.linalg.norm(anchor_vecs, axis=1)
        safe_norms = np.where(anchor_norms > 1e-9, anchor_norms, 1.0)

        self._anchor_unit_ref = anchor_vecs / safe_norms[:, None]
        self._anchor_radii_ref = anchor_norms

        self._geometry = InternalGeometry(self._ref, mol.bonds, exclude=[self.metal_idx])
        if fit_dchi_ax and lock_mode != "angular_radial_rigid":
            raise ValueError("Axial susceptibility fitting requires angular_radial_rigid mode.")
        self.fit_dchi_ax = bool(fit_dchi_ax)
        if geometry_restraints and lock_mode != "angular_radial_free":
            raise ValueError("Bond and angle restraints require angular_radial_free mode.")
        self.geometry_restraints = bool(geometry_restraints)
        self.max_hinge_deg = float(max_hinge_deg) if lock_mode == "angular_radial_rigid" else 180.0
        if not 0 <= self.max_hinge_deg <= 180:
            raise ValueError("Maximum hinge angle must be between 0 and 180 degrees.")
        self.max_tilt_deg = float(max_tilt_deg)
        if not 0 <= self.max_tilt_deg <= 180 or (self.max_tilt_deg and lock_mode != "rigid_fragment"):
            raise ValueError("Tilt requires rigid_fragment mode and a limit between 0 and 180 degrees.")
        self._fragment = None
        if lock_mode == "rigid_fragment":
            self.max_shift = float(max_shift)
            if not np.isfinite(self.max_shift) or self.max_shift <= 0:
                raise ValueError("Maximum fragment shift must be finite and positive.")
            spin_fixed = False
            if self.max_tilt_deg and self.dchi_rh == 0:
                from scipy.spatial.transform import Rotation
                tensor_z = Rotation.from_euler("ZYZ", self.euler_zyz).as_matrix()[2]
                # The PCS centre must also lie on the spin axis.
                spin_fixed = (np.linalg.norm(np.cross(self._axis, tensor_z)) < 1e-12
                              and np.linalg.norm(np.cross(self._axis, self.metal - self._origin)) < 1e-12)
            self._fragment = RigidFragmentPose(self._ref, self.metal_idx, self.anchor_atoms,
                                               mol.adj, self._axis, self.radial_bounds_rel,
                                               tilt_enabled=bool(self.max_tilt_deg), spin_fixed=spin_fixed)
            self._rot_idx = np.asarray(self._fragment.indices)
        self._pose = None
        if lock_mode == "angular_radial_rigid":
            self._pose = RayConstrainedPose(self._ref, self.metal_idx, self.anchor_atoms,
                                            mol.adj, self.radial_bounds_rel)
            self._rot_idx = np.asarray(self._pose.indices)
            self._axis = self._pose.axis
            self.axis_mode = "anchor hinge" if len(self.anchor_atoms) == 2 else "anchor ray"

        self._bonded13 = _precompute_bonded_13(mol)

    def _hinge_angle(self, x):
        if self._fragment is not None and self._fragment.spin_fixed:
            return 0.0
        return float(x[0]) if self.max_hinge_deg else 0.0

    def _apply_state(self, x: np.ndarray) -> np.ndarray:
        """
        A fixed hinge leaves only the slide in x. Otherwise x[0] is the angle in degrees.
        x[1:] = anchor radial distances, only for angular_radial_free mode.
        """
        coords = self._ref.copy()

        if self._fragment is not None:
            coords[self._rot_idx] = self._fragment.coordinates(x)
            return coords

        if self._pose is not None:
            coords[self._rot_idx] = self._pose.apply(self._hinge_angle(x), x[-1])
            return coords

        if self.lock_mode == "angular_radial_free":
            for k, atom_idx in enumerate(self.anchor_atoms):
                r_new = float(x[1 + k])
                coords[atom_idx] = self._origin + r_new * self._anchor_unit_ref[k]

            axis = _rotation_axis_from_anchors(
                coords,
                self._origin,
                self.anchor_atoms,
                self.axis_mode,
            )
        else:
            axis = self._axis

        coords[self._rot_idx] = _rotate_around_axis(
            coords[self._rot_idx],
            axis,
            self._origin,
            float(x[0]),
        )

        return coords

    def _predict_pcs(self, coords):
        observed = coords[self.obs_atoms]
        if not self.fit_dchi_ax:
            return calc_pcs(observed, self.metal, self.dchi_ax, self.dchi_rh, self.euler_zyz), None

        axial = calc_pcs(observed, self.metal, 1.0, 0.0, self.euler_zyz)
        rhombic = (calc_pcs(observed, self.metal, 0.0, self.dchi_rh, self.euler_zyz)
                   if self.dchi_rh else 0.0)
        sensitivity = float(axial @ axial)
        if sensitivity <= 1e-30:
            return self.dchi_ax * axial + rhombic, None
        fitted = float(axial @ (self.obs_pcs - rhombic)) / sensitivity
        return fitted * axial + rhombic, fitted

    def _cost(self, x: np.ndarray) -> float:
        coords = self._apply_state(x)
        pcs_pred, _ = self._predict_pcs(coords)
        return self._cost_terms(coords, pcs_pred - self.obs_pcs)["total"]

    def _cost_terms(self, coords, resid):
        pcs = float(np.dot(resid, resid))
        clash = clash_penalty(coords, self.mol.elements, self._bonded13)
        coordination = coordination_penalty(
            coords, self.mol.elements, self.metal_idx, self.coordination_config)
        angular = 0.0
        if self.lock_mode in ("angular_only", "angular_radial_free"):
            angular = angular_fixed_penalty(
                coords, self._anchor_unit_ref, self.anchor_atoms, coords[self.metal_idx])
        terms = dict(pcs=pcs, clash=clash, coordination=coordination, angular=angular,
                     total=pcs + clash + coordination + angular)
        if self.lock_mode == "angular_radial_free":
            terms["restraint"] = self._geometry.restraint_cost(coords) if self.geometry_restraints else 0.0
            terms["total"] += terms["restraint"]
        return terms

    def _make_result(self, x_opt: np.ndarray, n_parameters: int) -> dict:
        """Build a full result dict for one rigid-body candidate."""
        coords_opt = self._apply_state(x_opt)

        pcs_pred, fitted_ax = self._predict_pcs(coords_opt)
        resid_v = pcs_pred - self.obs_pcs

        rmsd = float(np.sqrt(np.mean(resid_v ** 2)))
        ss_res = float(np.sum(resid_v ** 2))
        ss_tot = float(np.sum((self.obs_pcs - self.obs_pcs.mean()) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else float("nan")
        q_factor = (
            float(np.sqrt(ss_res / np.sum(self.obs_pcs ** 2)))
            if np.any(self.obs_pcs != 0)
            else float("nan")
        )

        per_atom = [
            (
                int(self.obs_atoms[k]),
                self.mol.elements[int(self.obs_atoms[k])],
                float(self.obs_pcs[k]),
                float(pcs_pred[k]),
                float(resid_v[k]),
            )
            for k in range(len(self.obs_atoms))
        ]

        has_radial = self.lock_mode == "angular_radial_free"

        # Anchor diagnostics
        anchor_drift = 0.0
        anchor_angular_dev = 0.0
        anchor_radial_change = []

        for k, atom_idx in enumerate(self.anchor_atoms):
            disp = float(np.linalg.norm(coords_opt[atom_idx] - self._ref[atom_idx]))
            anchor_drift = max(anchor_drift, disp)

            v_now = coords_opt[atom_idx] - coords_opt[self.metal_idx]
            r_now = float(np.linalg.norm(v_now))
            u_now = v_now / max(r_now, 1e-12)

            cos_dev = float(np.clip(np.dot(u_now, self._anchor_unit_ref[k]), -1.0, 1.0))
            anchor_angular_dev = max(
                anchor_angular_dev,
                math.degrees(math.acos(cos_dev)),
            )

            anchor_radial_change.append(r_now - self._anchor_radii_ref[k])

        if self._pose is not None:
            axis_final = _rotation_axis_from_anchors(coords_opt, self._origin, self.anchor_atoms, "connecting")
            anchor_radii_opt = np.linalg.norm(coords_opt[self.anchor_atoms] - self._origin, axis=1)
        elif self._fragment is not None:
            axis_final = self._axis.copy()
            anchor_radii_opt = np.linalg.norm(coords_opt[self.anchor_atoms] - self._origin, axis=1)
        elif has_radial:
            axis_final = _rotation_axis_from_anchors(
                coords_opt,
                self._origin,
                self.anchor_atoms,
                self.axis_mode,
            )
            anchor_radii_opt = x_opt[1:].copy()
        else:
            axis_final = self._axis.copy()
            anchor_radii_opt = self._anchor_radii_ref.copy()

        # Coordination diagnostics, matching the current dihedral optimiser style.
        if self.metal_idx is not None:
            metal_el = self.mol.elements[self.metal_idx]
            metal_opt = coords_opt[self.metal_idx]
            donor_dists = []

            for i, el in enumerate(self.mol.elements):
                if i == self.metal_idx or el == "H":
                    continue

                d = float(np.linalg.norm(coords_opt[i] - metal_opt))
                if d < 4.5:
                    dmin = get_coordination_min_distance(
                        metal_el,
                        el,
                        self.coordination_config,
                    )
                    donor_dists.append((i + 1, el, d, dmin, d < dmin))

            min_donor_dist = min((d for _, _, d, _, _ in donor_dists), default=0.0)
            coord_violations = [
                (ref, el, d, dmin)
                for ref, el, d, dmin, is_violation in donor_dists
                if is_violation
            ]
        else:
            min_donor_dist = 0.0
            coord_violations = []

        return dict(
            mode="rigid",
            geometry=self._geometry.diagnostics(coords_opt, self.mol.elements),
            observed_radius_changes=(np.linalg.norm(coords_opt[self.obs_atoms] - self.metal, axis=1)
                                     - np.linalg.norm(self._ref[self.obs_atoms] - self.metal, axis=1)),
            coords_opt=coords_opt,

            **(dict(max_shift=self.max_shift, radial_bounds_rel=self.radial_bounds_rel,
                    fragment_dofs=list(self._fragment.dofs), spin_fixed=bool(self._fragment.spin_fixed),
                    tilt_deg=float(x_opt[-1]) if self.max_tilt_deg else 0., max_tilt_deg=self.max_tilt_deg,
                    fragment_indices=self._fragment.indices, radial_direction=self._fragment.radial.copy())
               if self._fragment is not None else {}),
            # Rigid-body variables
            angle_opt=self._hinge_angle(x_opt),
            n_observations=len(self.obs_atoms),
            n_parameters=n_parameters + int(fitted_ax is not None),
            cost_terms=self._cost_terms(coords_opt, resid_v),
            **({"geometry_restraints": self.geometry_restraints} if has_radial else {}),
            **(dict(max_hinge_deg=self.max_hinge_deg, fit_dchi_ax=self.fit_dchi_ax,
                    dchi_ax_input=self.dchi_ax, dchi_ax_fitted=fitted_ax)
               if self._pose is not None else {}),
            x_opt=x_opt.copy(),
            axis=self._axis.copy(),
            axis_final=axis_final.copy(),
            origin=self._origin.copy(),
            axis_mode=self.axis_mode,
            lock_mode=self.lock_mode,

            # Anchor diagnostics
            anchor_atoms=list(self.anchor_atoms),
            anchor_radii_init=self._anchor_radii_ref.copy(),
            anchor_radii_opt=anchor_radii_opt,
            anchor_radial_change=np.array(anchor_radial_change, dtype=float),
            anchor_drift=anchor_drift,
            fixed_displacement=anchor_drift,
            max_angular_dev_deg=anchor_angular_dev,

            # Fit quality
            rmsd=rmsd,
            r2=r2,
            q_factor=q_factor,
            per_atom=per_atom,
            n_clashes=count_clashes(coords_opt, self.mol.elements, self._bonded13),

            # Compatibility with existing result handling
            selected_bonds=[],
            locked_bonds=[],
            min_donor_dist=min_donor_dist,
            coord_violations=coord_violations,
            constraint_mode=f"rigid:{self.lock_mode}",
            coordination_config=self.coordination_config,
        )

    def _profile(self, parameter, candidate, bounds):
        index = 0 if parameter == "hinge" else len(bounds) - 1
        values, costs, poses = scan_rigid_profile(self._cost, candidate["x_opt"], bounds, index)
        best = int(np.argmin(costs))
        coords = self._apply_state(poses[best])
        prediction, fitted = self._predict_pcs(coords)
        residual = prediction - self.obs_pcs
        n_params = sum(lo != hi for lo, hi in bounds) + int(fitted is not None)
        dof = int(len(self.obs_pcs) - n_params)
        cutoff = float(costs[best] + residual @ residual / dof) if dof > 0 else None
        unit = "°" if parameter == "hinge" else "Å"
        if parameter == "slide" and len(self.anchor_atoms) == 2:
            unit = "rad"
        return dict(parameter=parameter, unit=unit, values=values.tolist(), costs=costs.tolist(),
                    dof=dof, cutoff=cutoff, intervals=profile_intervals(values, costs, cutoff)
                    if cutoff is not None else [], periodic=parameter == "hinge" and self.max_hinge_deg == 180,
                    lower_edge=bool(costs[0] <= cutoff) if cutoff is not None else None,
                    upper_edge=bool(costs[-1] <= cutoff) if cutoff is not None else None)

    def run(
        self,
        n_starts: int = 72,
        local_only: bool = False,
        n_candidates: int = 5,
        dedup_tol_deg: float = 5.0,
        return_mode: str = "top_n",
        profile: str = "off",
    ) -> dict:
        """
        Run rigid-body optimisation.

        Best mode:
            Grid scan over φ -> best start -> L-BFGS-B -> one result.

        Top-N mode:
            Grid scan over φ -> take several low-cost starts -> refine each
            with L-BFGS-B -> deduplicate by periodic φ -> keep Top N.

        self.candidates is populated in the same style as ConformerOptimiser.
        """
        if profile != "off":
            if self._pose is None or profile not in ("slide", "hinge"):
                raise ValueError("Choose a hinge or slide profile in angular_radial_rigid mode.")
            if profile == "hinge" and not self.max_hinge_deg:
                raise ValueError("Hinge profiling requires a nonzero hinge limit.")
            if profile == "slide" and self._pose.bounds[0] == self._pose.bounds[1]:
                raise ValueError("The slide is fixed by the anchor bounds.")
        n_anchors = len(self.anchor_atoms)
        has_radial = self.lock_mode == "angular_radial_free"
        n_params = (1 + int(self.max_hinge_deg > 0)) if self._pose is not None else 1 + (n_anchors if has_radial else 0)

        if self._fragment is not None:
            n_params = len(self._fragment.dofs)

        n_starts = max(6, int(n_starts))
        n_candidates = max(1, int(n_candidates))
        dedup_tol_deg = float(dedup_tol_deg)
        return_mode = str(return_mode).strip().lower()

        # Initial vector
        x_init = np.zeros(n_params, dtype=float)
        if self._pose is not None:
            x_init[-1] = np.clip(self._pose.initial, *self._pose.bounds)
        elif has_radial:
            x_init[1:] = self._anchor_radii_ref

        # Bounds
        bounds = [(-self.max_hinge_deg, self.max_hinge_deg)] if self.max_hinge_deg else []
        if self._pose is not None:
            bounds.append(self._pose.bounds)
        elif self._fragment is not None:
            limits = dict(spin=180., axial=self.max_shift, radial=self.max_shift, tilt=self.max_tilt_deg)
            bounds = [(-limits[name], limits[name]) for name in self._fragment.dofs]
        elif has_radial:
            lo_rel, hi_rel = self.radial_bounds_rel
            for r0 in self._anchor_radii_ref:
                bounds.append((max(float(lo_rel) * r0, 0.5), float(hi_rel) * r0))

        if self.progress_cb:
            self.progress_cb(
                f"Rigid-body mode [{self.lock_mode}]: "
                f"{len(self._rot_idx)} atom(s) rotate around axis "
                f"[{self._axis[0]:+.3f}, {self._axis[1]:+.3f}, {self._axis[2]:+.3f}]"
            )

            if has_radial:
                rstr = ", ".join(
                    f"{self.mol.elements[a]}({a + 1})={self._anchor_radii_ref[k]:.3f} Å "
                    f"[{bounds[1 + k][0]:.2f}…{bounds[1 + k][1]:.2f}]"
                    for k, a in enumerate(self.anchor_atoms)
                )
                self.progress_cb(f"  Anchor radial bounds: {rstr}")

        # Stage 1: grid scan over φ
        grid_results = []

        if local_only:
            grid_results.append((self._cost(x_init), x_init.copy()))
        else:
            grid_index = 0
            if self._fragment is not None and self._fragment.spin_fixed:
                grid_index = self._fragment.dofs.index("tilt")
                grid = np.unique(np.r_[0., np.linspace(*bounds[grid_index], n_starts)])
            elif self.max_hinge_deg == 0:
                grid = np.linspace(*self._pose.bounds, n_starts)
            elif self.max_hinge_deg < 180:
                grid = np.linspace(-self.max_hinge_deg, self.max_hinge_deg, n_starts)
            else:
                grid = (-180.0 + 360.0 * k / n_starts for k in range(n_starts))
            for value0 in grid:
                x_test = x_init.copy()
                x_test[grid_index] = value0

                value = self._cost(x_test)
                grid_results.append((value, x_test.copy()))

            grid_results.sort(key=lambda t: t[0])

            if self.progress_cb and grid_results:
                best_val, best_x = grid_results[0]
                self.progress_cb(
                    f"  Grid scan done: best initial φ ≈ {self._hinge_angle(best_x):+.1f}° "
                    f"(cost={best_val:.4f})"
                )

        # Select several low-cost grid starts. Use a slightly larger pool than
        # n_candidates because local refinement can collapse several starts into
        # the same periodic φ minimum.
        grid_results.sort(key=lambda t: t[0])
        pool_size = 1 if return_mode == "best" else min(
            len(grid_results),
            max(n_candidates * 3, n_candidates),
        )
        starts = [x.copy() for _, x in grid_results[:pool_size]]

        # Stage 2: local-refine each starting point independently.
        if self.progress_cb:
            self.progress_cb(
                f"Stage 2 – {'SLSQP' if self._fragment is not None else 'L-BFGS-B'} local refinement "
                f"from {len(starts)} rigid-body start(s)…"
            )

        candidates_raw = []
        for s in starts:
            if self._fragment is not None:
                fit = minimize(self._cost, s, method="SLSQP", bounds=bounds,
                               constraints={"type": "ineq", "fun": self._fragment.anchor_margins},
                               options={"maxiter": 800, "ftol": 1e-12})
                if fit.success and np.min(self._fragment.anchor_margins(fit.x)) >= -1e-8:
                    candidates_raw.append((float(fit.fun), fit.x.copy()))
                continue
            r = minimize(
                self._cost,
                s,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 800, "ftol": 1e-12, "gtol": 1e-10},
            )
            candidates_raw.append((float(r.fun), r.x.copy()))

        if not candidates_raw:
            raise ValueError("No converged fragment pose within the anchor and translation bounds.")
        # Sort by final cost, deduplicate near-identical periodic φ solutions.
        candidates_raw.sort(key=lambda t: t[0])
        candidates_raw = _deduplicate_rigid_candidates(
            candidates_raw,
            tol_deg=dedup_tol_deg,
            pose=self._pose,
            fragment=self._fragment,
            fixed_hinge=self.max_hinge_deg == 0 or (self._fragment is not None and self._fragment.spin_fixed),
        )
        candidates_raw = candidates_raw[:n_candidates]

        n_parameters = sum(lower != upper for lower, upper in bounds)
        self.candidates = [self._make_result(x, int(n_parameters)) for _, x in candidates_raw]

        if return_mode == "best":
            self.candidates = self.candidates[:1]

        if self.progress_cb and self.candidates:
            best = self.candidates[0]
            self.progress_cb(
                f"  Rigid-body optimisation done: "
                f"best φ={best['angle_opt']:+.3f}°, "
                f"RMSD={best['rmsd']:.4f} ppm, "
                f"candidates={len(self.candidates)}"
            )

        if profile != "off":
            if self.progress_cb:
                self.progress_cb(f"Scanning the {profile} profile for the best candidate…")
            best = self.candidates[0]
            best["profile"] = self._profile(profile, best, bounds)
        # Primary return = best candidate, matching ConformerOptimiser.
        return self.candidates[0]

# ─────────────────────────────────────────────────────────────────────────────
# FILE I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_xyz(path: str) -> Tuple[List[str], np.ndarray]:
    try:
        with open(path, encoding="utf-8-sig") as f:
            lines = f.readlines()
    except UnicodeDecodeError:
        # Retain the previous platform-codepage path for older XYZ comments.
        with open(path) as f:
            lines = f.readlines()
    n = int(lines[0].strip())
    elements, coords = [], []
    for line in lines[2:2+n]:
        p = line.split()
        if len(p) >= 4:
            elements.append(p[0])
            coords.append([float(p[1]), float(p[2]), float(p[3])])
    if len(elements) != n:
        raise ValueError(f"XYZ atom count mismatch: expected {n}, got {len(elements)}")
    return elements, np.array(coords, float)


def save_xyz(path: str, elements: List[str], coords: np.ndarray,
             comment: str = "Optimised conformer – PCS Suite"):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{len(elements)}\n{comment}\n")
        for el, (x, y, z) in zip(elements, coords):
            f.write(f"{el:<4s}  {x:12.6f}  {y:12.6f}  {z:12.6f}\n")


def load_pcs_csv(path: str, elements: List[str],
                 zero_indexed: bool = False) -> Tuple[List[int], List[float]]:
    """
    Load experimental PCS from a CSV file (columns: Ref, [Element,] δ_exp).
    Returns (0-based atom indices, pcs values).
    """
    import csv
    atom_indices, pcs_values = [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        try:
            dialect = csv.Sniffer().sniff(f.read(2048), delimiters=",\t; ")
            f.seek(0)
        except csv.Error:
            f.seek(0)
            dialect = csv.excel
        reader = csv.reader(f, dialect)
        for row in reader:
            row = [c.strip() for c in row if c.strip()]
            if not row or row[0].lower() in ("ref","id","#","atom"):
                continue
            try:
                ref = int(row[0])
                val = float(row[2]) if len(row) >= 3 else float(row[1])
            except (ValueError, IndexError):
                continue
            idx = ref if zero_indexed else ref - 1
            if 0 <= idx < len(elements):
                atom_indices.append(idx)
                pcs_values.append(val)
    return atom_indices, pcs_values

def _deduplicate_candidates(
        candidates: list,          # [(cost, x_vec), ...]
        tol_deg: float = 5.0,
) -> list:
    """Remove angle vectors within tol_deg (L-inf) of an already-kept solution."""
    kept = []
    for cost, x in candidates:
        if all(np.max(np.abs(x - kx)) > tol_deg for _, kx in kept):
            kept.append((cost, x))
    return kept

def _angle_delta_deg(a: float, b: float) -> float:
    """Smallest signed difference between two periodic angles in degrees."""
    d = float(a) - float(b)
    while d > 180.0:
        d -= 360.0
    while d < -180.0:
        d += 360.0
    return d


def _deduplicate_rigid_candidates(
    candidates: list,
    tol_deg: float = 5.0,
    pose=None,
    fixed_hinge=False,
    fragment=None,
) -> list:
    """
    Remove rigid-body candidates with nearly identical rotation angles.

    Rigid-body φ is periodic, so +179° and -179° are only 2° apart.
    """
    kept = []
    for cost, x in candidates:
        phi = 0.0 if fixed_hinge else float(x[0])
        duplicate = False

        for _, kept_x in kept:
            kept_phi = 0.0 if fixed_hinge else float(kept_x[0])
            if abs(_angle_delta_deg(phi, kept_phi)) <= tol_deg:
                if fragment is not None:
                    delta = fragment.coordinates(x) - fragment.coordinates(kept_x)
                    if np.max(np.linalg.norm(delta, axis=1)) > 1e-3:
                        continue
                if pose is not None:
                    # Equal hinge angles may describe different radial solutions.
                    delta = pose.apply(phi, x[-1]) - pose.apply(kept_phi, kept_x[-1])
                    if np.max(np.linalg.norm(delta, axis=1)) > 1e-3:
                        continue
                duplicate = True
                break

        if not duplicate:
            kept.append((cost, x))

    return kept

# ─────────────────────────────────────────────────────────────────────────────
# REPORT
# ─────────────────────────────────────────────────────────────────────────────

def format_report(result: dict, rotatable_bonds, mol, locked_bonds=None,
                  rank: int = 1, n_total: int = 1) -> str:
    rank_str = f"  [Candidate #{rank} / {n_total}]" if n_total > 1 else ""
    lines = [
        "═" * 64,
        f"  CONFORMATIONAL SEARCH – PCS FIT REPORT{rank_str}",
        "═" * 64, "",
        f"  Constraint model        : {result.get('constraint_mode', 'unknown')}",
        f"  Free rotatable bonds     : {len(rotatable_bonds)}",
        f"  Locked bonds (fixed-atom): {len(locked_bonds) if locked_bonds else 0}",
        f"  Atoms with δ_exp         : {len(result['per_atom'])}",
        f"  Steric clashes (final)   : {result['n_clashes']}",
    ]

    fd = result.get('fixed_displacement', 0.0)
    lines.append(f"  Max fixed-atom drift     : {fd:.4f} Å  "
                 f"{'✓ OK' if fd < 0.01 else '⚠ WARNING'}")

    if 'max_angular_dev_deg' in result:
        lines.append(f"  Max angular drift (fixed): {result.get('max_angular_dev_deg', 0.0):.3f}°")
    if 'max_radial_change' in result:
        lines.append(f"  Max radial change (fixed): {result.get('max_radial_change', 0.0):.3f} Å")

    min_d = result.get('min_donor_dist', 0.0)
    viols = result.get('coord_violations', [])
    if min_d > 0:
        lines.append(f"  Min M–donor distance     : {min_d:.3f} Å  "
                     f"{'✓ OK' if not viols else f'⚠ {len(viols)} violation(s)'}")

    if viols:
        lines.append("  Coordination violations:")
        for ref, el, d, dmin in viols:
            lines.append(f"    Atom {ref}({el}): {d:.3f} Å < min {dmin:.3f} Å")

    lines += [
        "", "  FIT QUALITY", "  " + "─" * 44,
        f"  RMSD     = {result['rmsd']:.4f} ppm",
        (f"  R²       = {result['r2']:.4f}"
         if not math.isnan(result['r2']) else "  R²       = —"),
        (f"  Q-factor = {result['q_factor']:.4f}"
         if not math.isnan(result['q_factor']) else "  Q-factor = —"),
        "", "  DIHEDRAL ANGLES  [degrees]", "  " + "─" * 44,
        f"  {'Bond':<12} {'Atom-i':<6} {'Atom-j':<6} "
        f"{'Initial':>9} {'Optimised':>10} {'Δ':>8}",
    ]
    for k, (i, j) in enumerate(rotatable_bonds):
        ang_i = result['angles_init'][k]
        ang_o = result['angles_opt'][k]
        d     = result['angle_deltas'][k]
        lines.append(f"  {i+1}–{j+1:<10} "
                     f"{mol.elements[i]:<6} {mol.elements[j]:<6} "
                     f"{ang_i:>9.2f} {ang_o:>10.2f} {d:>8.2f}")
    lines += [
        "", "  PER-ATOM PCS FIT  [ppm]", "  " + "─" * 44,
        f"  {'Ref':>6} {'Atom':<4} {'δ_exp':>9} {'δ_pred':>9} {'Resid':>9}",
    ]
    for idx, el, exp, pred, res in result['per_atom']:
        lines.append(f"  {idx+1:>6} {el:<4} {exp:>+9.3f} {pred:>+9.3f} {res:>+9.3f}")
    lines += ["", "═" * 64]
    return "\n".join(lines)

def format_rigid_body_report(result: dict, mol: Molecule,
                             rank: int = 1, n_total: int = 1) -> str:
    """Text report for rigid-body anchor rotation results."""
    rank_str = f"  [Candidate #{rank} / {n_total}]" if n_total > 1 else ""

    axis = result.get("axis", np.zeros(3))
    axis_final = result.get("axis_final", axis)
    anchors = result.get("anchor_atoms", [])

    lines = [
        "═" * 64,
        f"  RIGID-BODY ANCHOR ROTATION – PCS FIT REPORT{rank_str}",
        "═" * 64,
        "",
        f"  Search mode             : rigid-body anchor rotation",
        f"  Axis mode               : {result.get('axis_mode', 'unknown')}",
        f"  Anchor lock mode        : {result.get('lock_mode', 'unknown')}",
        f"  Anchor atoms            : "
        + (", ".join(f"{a + 1}({mol.elements[a]})" for a in anchors) if anchors else "—"),
        f"  Rotation angle φ        : {result.get('angle_opt', 0.0):+.3f}°",
        f"  Initial axis            : [{axis[0]:+.4f}, {axis[1]:+.4f}, {axis[2]:+.4f}]",
        f"  Final axis              : [{axis_final[0]:+.4f}, {axis_final[1]:+.4f}, {axis_final[2]:+.4f}]",
        f"  Steric clashes          : {result.get('n_clashes', 0)}",
        f"  Max anchor drift        : {result.get('anchor_drift', 0.0):.4f} Å",
        f"  Max angular drift       : {result.get('max_angular_dev_deg', 0.0):.4f}°",
    ]

    if result.get("lock_mode") == "rigid_fragment":
        names = result.get("fragment_dofs", ["spin", "axial", "radial"])
        params = dict(zip(names, result["x_opt"]))
        axial, radial = params["axial"], params["radial"]
        lines.append(f"  Fitted fragment DOFs    : {', '.join(names)}")
        tilt = result.get("tilt_deg", 0.)
        lines.append(f"  Tilt / limit            : {tilt:+.5f}° / ±{result.get('max_tilt_deg', 0.):g}°")
        if result.get("spin_fixed"):
            lines.append("  Spin fixed at 0° (PCS invariant about the tensor axis).")
        lo, hi = result["radial_bounds_rel"]
        lines += [f"  Axial / radial shift    : {axial:+.5f} / {radial:+.5f} Å",
                  f"  Shift limit per axis    : ±{result['max_shift']:g} Å",
                  f"  Anchor radius limits    : {lo:g}–{hi:g} × reference",
                  f"  Moving fragment         : {len(result['fragment_indices'])} atoms"]
    if "max_hinge_deg" in result:
        lines.append(f"  Maximum |hinge angle|   : {result['max_hinge_deg']:g}°")
    if "profile" in result:
        scan = result["profile"]
        lines += ["", f"  {scan['parameter'].upper()} PROFILE ({scan['unit']})",
                  f"  Residual degrees of freedom: {scan['dof']}"]
        if scan["cutoff"] is None:
            lines.append("  Approximate interval and edge status unavailable (residual df ≤ 0).")
        else:
            ranges = ", ".join(f"[{lo:.6g}, {hi:.6g}]" for lo, hi in scan["intervals"])
            lines.append(f"  Approx. 1σ range: {ranges} {scan['unit']}")
            edges = [side for side in ("lower", "upper") if scan[f"{side}_edge"]]
            lines.append(f"  Scan edges reached: {', '.join(edges) or 'none'}")
            lines.append(f"  Total cost cutoff (min + PCS SSE / df): {scan['cutoff']:.8g}")
            if scan["periodic"]:
                lines.append("  The two scan edges represent the same hinge orientation.")
    if "dchi_ax_input" in result:
        fitted = result["dchi_ax_fitted"]
        if fitted is not None:
            fitted_text = f"{fitted:.8g}"
        elif result["fit_dchi_ax"]:
            fitted_text = "undetermined (input used)"
        else:
            fitted_text = "off (input fixed)"
        lines.append(f"  Δχ_ax input / fitted    : {result['dchi_ax_input']:.8g} / {fitted_text} (10⁻³² m³)")
    if "cost_terms" in result:
        terms = result["cost_terms"]
        lines += [
            f"  PCS observations        : {result['n_observations']}",
            f"  Fitted variables        : {result['n_parameters']}",
            "", "  OBJECTIVE CONTRIBUTIONS",
            f"  PCS residual sum squares: {terms['pcs']:.8g}",
            f"  Steric clash penalty    : {terms['clash']:.8g}",
            f"  Coordination penalty    : {terms['coordination']:.8g}",
            f"  Angular penalty         : {terms['angular']:.8g}",
        ]
        if "restraint" in terms:
            status = "on" if result["geometry_restraints"] else "off"
            lines.append(f"  Bond/angle restraint    : {terms['restraint']:.8g} ppm² ({status})")
        lines.append(f"  Total objective         : {terms['total']:.8g}")

    geometry = result.get("geometry")
    if geometry is not None:
        lines += ["", "  INTERNAL GEOMETRY (excluding the metal)"]
        for kind, unit, suffix in (("bond", "Å", ""), ("angle", "°", "_deg")):
            count = geometry[f"n_{kind}s"]
            if not count:
                lines.append(f"  {kind.capitalize()}s: none in the reference graph")
                continue
            worst, before, after = geometry[f"worst_{kind}"]
            maximum = geometry[f"max_{kind}_dev{suffix}"]
            rms = geometry[f"rms_{kind}_dev{suffix}"]
            lines.append(f"  {kind.capitalize()}s ({count}): max |Δ|={maximum:.4f} {unit}, "
                         f"RMS={rms:.4f} {unit}; worst {worst}: {before:.4f} → {after:.4f} {unit}")
        for row, change in zip(result["per_atom"], result["observed_radius_changes"]):
            lines.append(f"  Ref {row[0]+1} ({row[1]}): Δr from PCS centre = {change:+.4f} Å")

    radial_change = result.get("anchor_radial_change", None)
    if radial_change is not None and len(radial_change):
        lines += ["", "  ANCHOR RADIAL CHANGES  [Å]", "  " + "─" * 44]
        for k, a in enumerate(anchors):
            r0 = result.get("anchor_radii_init", [])[k]
            r1 = result.get("anchor_radii_opt", [])[k]
            dr = radial_change[k]
            lines.append(
                f"  {a + 1:>6} {mol.elements[a]:<4} "
                f"r_init={r0:>8.4f}  r_opt={r1:>8.4f}  Δr={dr:>+8.4f}"
            )

    min_d = result.get("min_donor_dist", 0.0)
    viols = result.get("coord_violations", [])
    if min_d > 0:
        lines += [
            "",
            f"  Min M–donor distance    : {min_d:.3f} Å  "
            f"{'✓ OK' if not viols else f'⚠ {len(viols)} violation(s)'}",
        ]

    if viols:
        lines.append("  Coordination violations:")
        for ref, el, d, dmin in viols:
            lines.append(f"    Atom {ref}({el}): {d:.3f} Å < min {dmin:.3f} Å")

    lines += [
        "",
        "  FIT QUALITY",
        "  " + "─" * 44,
        f"  RMSD     = {result['rmsd']:.4f} ppm",
        (
            f"  R²       = {result['r2']:.4f}"
            if not math.isnan(result["r2"])
            else "  R²       = —"
        ),
        (
            f"  Q-factor = {result['q_factor']:.4f}"
            if not math.isnan(result["q_factor"])
            else "  Q-factor = —"
        ),
        "",
        "  PER-ATOM PCS FIT  [ppm]",
        "  " + "─" * 44,
        f"  {'Ref':>6} {'Atom':<4} {'δ_exp':>9} {'δ_pred':>9} {'Resid':>9}",
    ]

    for idx, el, exp, pred, res in result["per_atom"]:
        lines.append(
            f"  {idx + 1:>6} {el:<4} {exp:>+9.3f} {pred:>+9.3f} {res:>+9.3f}"
        )

    lines += ["", "═" * 64]
    return "\n".join(lines)

# ─────────────────────────────────────────────────────────────────────────────
# GUI
# ─────────────────────────────────────────────────────────────────────────────

class ConformerSearchGUI:
    """
    Four-tab GUI:
      ①  Setup           – files, metal, tensor, optimization options
      ②  Fixed atoms      – checkboxes to pin atoms in place
      ③  Rotatable bonds  – per-bond enable/disable with lock indicator
      ④  Results          – report, export, correlation plot
    """

    def __init__(
        self,
        master: Optional[tk.Misc] = None,
        *,
        on_preview_result=None,
        initial_data: Optional[dict] = None,
        embed_in: Optional[tk.Misc] = None,
        status_var: Optional[tk.StringVar] = None,
    ):
        if embed_in is not None:
            self.root = embed_in
            self._standalone = False
            self._embedded = True
        elif master is None:
            self.root = tk.Tk()
            self.root.title("Conformational Search – PCS Dihedral Optimizer")
            self.root.geometry("960x900")
            self._standalone = True
            self._embedded = False
        else:
            self.root = tk.Toplevel(master)
            self.root.title("Conformational Search – PCS Dihedral Optimizer")
            self.root.geometry("960x900")
            self._standalone = False
            self._embedded = False

        self.on_preview_result = on_preview_result
        self.initial_data = initial_data or {}
        self.fonts = get_app_fonts(self.root)

        self.mol = None
        self.rotatable_all = []
        self.bond_vars = []
        self.bond_locked = []
        self.atom_fix_vars = []
        self.result = None
        self.metal_idx = None
        self._is_running = False
        self._progress_mode = tk.StringVar(value="idle")
        self._opt_level_var = tk.StringVar(value="Balanced")
        self._run_btn = None
        self._progress_bar = None
        self._setup_summary_var = tk.StringVar(value="Search setup: 0 free bonds | 0 fixed atoms | 0 PCS points")
        self._applying_preset = False
        self._constraint_mode_var = tk.StringVar(value="angular")
        self._output_mode_var = tk.StringVar(value="top_n")
        self._n_candidates_var = tk.StringVar(value="5")
        self._dedup_tol_var = tk.StringVar(value="5.0")
        self._search_model_hint_var = tk.StringVar(value="")
        self._presentation_state_changed = None

        # Optional PCS Analyzer integration status.  Keep the full caller-owned
        # message intact; render only a compact derivative in embedded mode.
        self._external_status_var = status_var
        self._external_status_display_var = tk.StringVar(value="Ready")
        self._external_status_labels = []
        self._external_status_trace = None
        if self._external_status_var is not None:
            self._sync_external_status_display()
            try:
                self._external_status_trace = self._external_status_var.trace_add(
                    "write", self._sync_external_status_display
                )
            except Exception:
                self._external_status_trace = None

        # Search-mode selector: existing dihedral search vs rigid-body anchor rotation
        self._search_mode_var = tk.StringVar(value="dihedral")

        # Rigid-body options
        self._rb_axis_mode_var = tk.StringVar(value="bisector")
        self._rb_lock_mode_var = tk.StringVar(value="angular_radial_free")
        self._rb_profile_var = tk.StringVar(value="off")
        self._rb_tilt_var = tk.StringVar(value="0")
        self._rb_shift_var = tk.StringVar(value="0.3")
        self._rb_restraints_var = tk.BooleanVar(value=False)
        self._rb_fit_ax_var = tk.BooleanVar(value=False)
        self._rb_max_hinge_var = tk.StringVar(value="180")
        self._rb_grid_var = tk.StringVar(value="72")
        self._rb_bounds_lo_var = tk.StringVar(value="0.8")
        self._rb_bounds_hi_var = tk.StringVar(value="1.2")

        self._build_ui()
        self._prefill_from_initial_data()
        if getattr(self, '_embedded', False) and self.initial_data.get("xyz_path"):
            self.root.after(100, self._auto_detect_if_ready)

    def _auto_detect_if_ready(self):
        """embed mode autodetect - bond detection"""
        xyz_path = self._xyz_var.get().strip()
        if not xyz_path or not os.path.isfile(xyz_path):
            return
        try:
            elements, coords = load_xyz(xyz_path)
            self.mol = Molecule(elements, coords)
            self._status_var.set(
                f"Loaded {self.mol.n_atoms} atoms, {len(self.mol.bonds)} bonds.")
        except Exception:
            return
        self._detect_all()

    def _prefill_from_initial_data(self):
        """
        Fill the UI from externally supplied initial_data.
        Expected keys (all optional):
            xyz_path, pcs_path,
            metal_idx_1b,
            metal_xyz=(x,y,z),
            dchi_ax, dchi_rh,
            euler_deg=(alpha,beta,gamma)
        """
        data = self.initial_data or {}
        self._restored_pcs = None
        try:
            xyz_path = data.get("xyz_path")
            if xyz_path:
                self._xyz_var.set(str(xyz_path))

            pcs_path = data.get("pcs_path")
            if pcs_path:
                self._pcs_var.set(str(pcs_path))

            metal_idx_1b = data.get("metal_idx_1b")
            if metal_idx_1b is not None:
                self._metal_idx_var.set(str(int(metal_idx_1b)))

            metal_xyz = data.get("metal_xyz")
            if metal_xyz is not None and len(metal_xyz) == 3:
                self._mx_var.set(f"{float(metal_xyz[0]):g}")
                self._my_var.set(f"{float(metal_xyz[1]):g}")
                self._mz_var.set(f"{float(metal_xyz[2]):g}")

            if "dchi_ax" in data:
                self._dchi_ax_var.set(f"{float(data.get('dchi_ax', 0.0)):g}")
            if "dchi_rh" in data:
                self._dchi_rh_var.set(f"{float(data.get('dchi_rh', 0.0)):g}")

            euler_deg = data.get("euler_deg")
            if euler_deg is not None and len(euler_deg) == 3:
                self._ea_var.set(f"{float(euler_deg[0]):.15g}")
                self._eb_var.set(f"{float(euler_deg[1]):.15g}")
                self._eg_var.set(f"{float(euler_deg[2]):.15g}")
            self._refresh_imported_summary()
            self._refresh_search_setup_summary()

        except Exception:
            # Keep GUI robust even if initial_data is incomplete or malformed.
            pass

    # Summary helper
    def _get_imported_summary_items(self):
        pcs_points = "N/A"
        if getattr(self, "_restored_pcs", None):
            pcs_points = str(len(self._restored_pcs))
        try:
            pcs_path = self._pcs_var.get().strip()
            if pcs_path and os.path.isfile(pcs_path):
                import csv
                with open(pcs_path, "r", encoding="utf-8-sig", newline="") as f:
                    reader = csv.DictReader(f)
                    rows = list(reader)
                pcs_points = str(len(rows))
        except Exception:
            pcs_points = "N/A"

        try:
            metal_ref = self._metal_idx_var.get().strip() or "N/A"
        except Exception:
            metal_ref = "N/A"

        try:
            mx = float(self._mx_var.get())
            my = float(self._my_var.get())
            mz = float(self._mz_var.get())
            metal_xyz_text = f"({mx:.3f}, {my:.3f}, {mz:.3f}) Å"
        except Exception:
            metal_xyz_text = "N/A"

        try:
            dchi_ax = float(self._dchi_ax_var.get())
            dchi_rh = float(self._dchi_rh_var.get())
            tensor_text = f"Δχ_ax = {dchi_ax:.2f}, Δχ_rh = {dchi_rh:.2f}"
        except Exception:
            tensor_text = "N/A"

        try:
            ea = float(self._ea_var.get())
            eb = float(self._eb_var.get())
            eg = float(self._eg_var.get())
            euler_text = f"({ea:.1f}, {eb:.1f}, {eg:.1f})°"
        except Exception:
            euler_text = "N/A"

        return [
            ("Structure", "current structure from main window"),
            ("PCS data", "assigned δ_exp values from main table"),
            ("Metal atom", f"Ref {metal_ref}"),
            ("Metal position", f"{metal_xyz_text}  (from original XYZ coordinates)"),
            ("Tensor", tensor_text),
            ("Orientation", f"Euler angle = {euler_text}"),
            ("PCS points", pcs_points),
        ]

    def _refresh_imported_summary(self, *_args):
        """
        Refresh the Imported from main summary label, if present.
        """
        try:
            if not hasattr(self, "_imported_value_labels"):
                return

            items = self._get_imported_summary_items()
            for i, (_, value) in enumerate(items):
                if i < len(self._imported_value_labels):
                    self._imported_value_labels[i].configure(text=value)
        except Exception:
            pass

    # optimization preset
    def _apply_optimization_preset(self, *_args):
        preset = self._opt_level_var.get().strip().lower()

        presets = {
            "quick": (100, 8),
            "balanced": (300, 12),
            "thorough": (800, 18),
            "custom": None,
        }

        values = presets.get(preset)
        if values is None:
            return

        maxiter, popsize = values
        try:
            self._applying_preset = True
            self._de_maxiter_var.set(str(maxiter))
            self._de_popsize_var.set(str(popsize))
        finally:
            self._applying_preset = False

    def _mark_custom_optimization(self, *_args):
        try:
            if getattr(self, "_applying_preset", False):
                return
            current = self._opt_level_var.get().strip()
            if current != "Custom":
                self._opt_level_var.set("Custom")
        except Exception:
            pass

    def _set_running_state(self, running: bool, text: str = ""):
        self._is_running = running

        try:
            if self._run_btn is not None:
                self._run_btn.configure(state=("disabled" if running else "normal"))
        except Exception:
            pass

        try:
            if self._progress_bar is not None:
                if running:
                    self._progress_bar.start(10)
                else:
                    self._progress_bar.stop()
        except Exception:
            pass
        self._notify_presentation_state()

    def _notify_presentation_state(self):
        callback = self._presentation_state_changed
        if callable(callback):
            callback()

    def _worker_result_is_current(self) -> bool:
        validator = getattr(
            self, "_pcs_document_completion_validator", None
        )
        if not callable(validator):
            return True
        return bool(
            validator(getattr(self, "_worker_document_identity", None))
        )

    def _complete_search_success(self, candidates: list, recorded_run=None) -> bool:
        self._set_running_state(False, "Completed.")
        if not self._worker_result_is_current():
            self._status_var.set(
                "Search result discarded because its PCS document changed."
            )
            return False
        identity = getattr(self, "_worker_document_identity", None)
        active_validator = getattr(self, "_pcs_document_active_validator", None)
        if callable(active_validator) and not active_validator(identity):
            if candidates and callable(self.on_preview_result):
                best = candidates[0]
                report = (
                    format_rigid_body_report(best, self.mol, rank=1, n_total=len(candidates))
                    if best.get("mode") == "rigid"
                    else format_report(
                        best, best["selected_bonds"], self.mol,
                        best.get("locked_bonds"), rank=1, n_total=len(candidates)
                    )
                )
                self.on_preview_result({
                    "result": best,
                    "elements": list(self.mol.elements),
                    "coords_initial": self.mol.coords.copy(),
                    "coords_opt": best["coords_opt"].copy(),
                    "report": report,
                    "metal_idx": self.metal_idx,
                    "_document_worker_identity": identity,
                    "search_project": self._project_adapter.export(candidates=candidates,
                        run=recorded_run, preview_index=0) if getattr(self, "_project_adapter", None) and recorded_run else None,
                })
            return True
        if recorded_run is not None:
            self._recorded_run = recorded_run
            self._recorded_reports = None
        self._show_results(candidates)
        return True

    def _complete_search_error(self, title: str, traceback_text: str) -> bool:
        self._set_running_state(False, "Error.")
        if not self._worker_result_is_current():
            self._status_var.set(
                "Search stopped because its PCS document changed."
            )
            return False
        messagebox.showerror(title, traceback_text[:1200])
        self._status_var.set("Error.")
        return True

    def _build_search_setup_text(self) -> str:
        try:
            fixed_set = self._get_fixed_set()
            fixed_count = len(fixed_set) - (1 if self.metal_idx is not None else 0)
        except Exception:
            fixed_count = 0

        try:
            free_selected = sum(
                1 for v, locked in zip(self.bond_vars, self.bond_locked)
                if v.get() and not locked
            )
        except Exception:
            free_selected = 0

        pcs_points = 0
        try:
            pcs_path = self._pcs_var.get().strip()
            if pcs_path and os.path.isfile(pcs_path):
                import csv
                with open(pcs_path, "r", encoding="utf-8-sig", newline="") as f:
                    reader = csv.DictReader(f)
                    pcs_points = len(list(reader))
        except Exception:
            pcs_points = 0

        return f"Search setup: {free_selected} free bonds | {fixed_count} fixed atoms | {pcs_points} PCS points"

    def _refresh_search_setup_summary(self, *_args):
        try:
            self._setup_summary_var.set(self._build_search_setup_text())
        except Exception:
            pass

    def _sync_external_status_display(self, *_args):
        """Render caller-owned integration status as a short, stable label."""
        var = getattr(self, "_external_status_var", None)
        if var is None:
            return
        try:
            text = str(var.get() or "").strip()
        except Exception:
            text = ""

        lower = text.lower()
        if not text:
            compact = ""
        elif "structure loaded" in lower:
            compact = "Structure loaded"
        elif "update complete" in lower or "sync complete" in lower:
            compact = "Synced"
        elif "preview ready" in lower:
            if "rmsd=" in lower:
                tail = text[lower.index("rmsd="):].split("—", 1)[0].strip()
                compact = f"Preview ready · {tail}"
            else:
                compact = "Preview ready"
        elif "applied" in lower:
            compact = "Applied"
        elif "reverted" in lower:
            compact = "Reverted"
        elif "discarded" in lower:
            compact = "Discarded"
        elif "done" in lower and "rmsd=" in lower:
            tail = text[lower.index("rmsd="):].strip()
            compact = f"Done · {tail}"
        elif "running" in lower or "optim" in lower:
            compact = "Running…"
        elif text.rstrip(".").lower() == "ready":
            compact = "Ready"
        else:
            compact = text if len(text) <= 34 else text[:31].rstrip() + "…"

        self._external_status_display_var.set(compact)

    def _add_embedded_status(self, parent):
        """Place compact integration status in an existing workflow header."""
        if not getattr(self, "_embedded", False):
            return None
        if getattr(self, "_external_status_var", None) is None:
            return None

        label = ttk.Label(
            parent,
            textvariable=self._external_status_display_var,
            style=ui_label_style(parent, "muted"),
            anchor="e",
            width=28,
            font=ui_font_name(self.root, "ui_small"),
        )
        label.pack(side="right", padx=(12, 0))
        self._external_status_labels.append(label)
        return label

    # ── Layout ───────────────────────────────────────────────────────────────

    def _build_ui(self):
        self._nb = ttk.Notebook(self.root)
        self._nb.pack(fill="both", expand=True, padx=6, pady=6)

        if getattr(self, '_embedded', False):
            # embedded: Setup 탭은 "Run & Options"로 축소해서 마지막에
            t1 = ttk.Frame(self._nb); self._nb.add(t1, text="①  Fixed atoms")
            t2 = ttk.Frame(self._nb); self._nb.add(t2, text="②  Rotatable bonds")
            t3 = ttk.Frame(self._nb); self._nb.add(t3, text="③  Run & Options")
            t4 = ttk.Frame(self._nb); self._nb.add(t4, text="④  Results")

            self._build_fixed_tab(t1)
            self._build_bonds_tab(t2)
            self._build_setup_tab(t3)
            self._build_results_tab(t4)
        else:
            # standalone / Toplevel: 기존 순서 유지
            t1 = ttk.Frame(self._nb); self._nb.add(t1, text="①  Setup")
            t2 = ttk.Frame(self._nb); self._nb.add(t2, text="②  Fixed atoms")
            t3 = ttk.Frame(self._nb); self._nb.add(t3, text="③  Rotatable bonds")
            t4 = ttk.Frame(self._nb); self._nb.add(t4, text="④  Results")

            self._build_setup_tab(t1)
            self._build_fixed_tab(t2)
            self._build_bonds_tab(t3)
            self._build_results_tab(t4)

    # ─── Tab 3: Setup ────────────────────────────────────────────────────────
    def _build_setup_tab(self, p):
        pad = dict(padx=8, pady=4)
        embedded = getattr(self, '_embedded', False)

        # ── embedded: make the whole tab scrollable ────────────────────────────
        if embedded:
            outer = ttk.Frame(p)
            outer.pack(fill="both", expand=True)

            canvas = ui_native_colors(tk.Canvas(outer, highlightthickness=0), background="surface")
            vsb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
            canvas.configure(yscrollcommand=vsb.set)

            vsb.pack(side="right", fill="y")
            canvas.pack(side="left", fill="both", expand=True)

            content_parent = ttk.Frame(canvas)
            window_id = canvas.create_window((0, 0), window=content_parent, anchor="nw")

            content_parent.bind(
                "<Configure>",
                lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
            )

            # Optional: improve resizing so the inner frame follows canvas width
            def _on_canvas_configure(event):
                try:
                    canvas.itemconfigure(window_id, width=event.width)
                except Exception:
                    pass

            canvas.bind("<Configure>", _on_canvas_configure)
        else:
            content_parent = p

        if not embedded:
            # ── standalone/Toplevel:  ──────────────────────────────
            sf = ttk.LabelFrame(content_parent, text="Molecular structure (XYZ)", padding=6)
            sf.pack(fill="x", **pad)
            row = ttk.Frame(sf);
            row.pack(fill="x")
            self._xyz_var = tk.StringVar()
            ttk.Entry(row, textvariable=self._xyz_var, width=54).pack(
                side="left", fill="x", expand=True)
            ttk.Button(row, text="Browse…", command=self._load_xyz
                       ).pack(side="left", padx=(4, 0))
            mr = ttk.Frame(sf);
            mr.pack(fill="x", pady=(4, 0))
            ttk.Label(mr, text="Metal atom index (1-based):").pack(side="left")
            self._metal_idx_var = tk.StringVar(value="1")
            self._metal_idx_var.trace_add("write", self._refresh_imported_summary)
            ttk.Entry(mr, textvariable=self._metal_idx_var, width=6
                      ).pack(side="left", padx=6)
            ttk.Label(mr, text="← atom number in XYZ file").pack(side="left")

            pf = ttk.LabelFrame(content_parent, text="Experimental PCS  (CSV: Ref, δ_exp  [ppm])",
                                padding=6)
            pf.pack(fill="x", **pad)
            row2 = ttk.Frame(pf);
            row2.pack(fill="x")
            self._pcs_var = tk.StringVar()
            ttk.Entry(row2, textvariable=self._pcs_var, width=54).pack(
                side="left", fill="x", expand=True)
            ttk.Button(row2, text="Browse…", command=self._load_pcs
                       ).pack(side="left", padx=(4, 0))

            tf = ttk.LabelFrame(content_parent, text="Tensor parameters  (×10⁻³² m³ / degrees)",
                                padding=6)
            tf.pack(fill="x", **pad)
            for row_items in [
                [("Δχ_ax", "_dchi_ax_var", "-2.00"), ("Δχ_rh", "_dchi_rh_var", "0.00")],
                [("Metal x [Å]", "_mx_var", "0.00"), ("y", "_my_var", "0.00"), ("z", "_mz_var", "0.00")],
                [("Euler ZYZ α [°]", "_ea_var", "0.00"), ("β", "_eb_var", "0.00"), ("γ", "_eg_var", "0.00")],
            ]:
                r = ttk.Frame(tf);
                r.pack(fill="x", pady=2)
                for lbl, attr, default in row_items:
                    setattr(self, attr, tk.StringVar(value=default))
                    getattr(self, attr).trace_add("write", self._refresh_imported_summary)
                    ttk.Label(r, text=lbl + ":").pack(side="left", padx=(0, 2))
                    ttk.Entry(r, textvariable=getattr(self, attr),
                              width=8).pack(side="left", padx=(0, 10))

        else:
            # ── embedded:  ──────────────────────────────
            self._xyz_var = tk.StringVar()
            self._xyz_var.trace_add("write", self._refresh_imported_summary)
            self._pcs_var = tk.StringVar()
            self._pcs_var.trace_add("write", self._refresh_imported_summary)
            self._metal_idx_var = tk.StringVar(value="1")
            self._metal_idx_var.trace_add("write", self._refresh_imported_summary)
            for attr, default in [
                ("_dchi_ax_var", "-2.00"), ("_dchi_rh_var", "0.00"),
                ("_mx_var", "0.00"), ("_my_var", "0.00"), ("_mz_var", "0.00"),
                ("_ea_var", "0.00"), ("_eb_var", "0.00"), ("_eg_var", "0.00"),
            ]:
                setattr(self, attr, tk.StringVar(value=default))
                getattr(self, attr).trace_add("write", self._refresh_imported_summary)

        # ── Summary imported-from-main summary ─────────────────────
        inf = ttk.LabelFrame(
            content_parent,
            text="Starting values imported from the main window",
            padding=10
        )
        inf.pack(fill="x", **pad)

        imported_header = ttk.Frame(inf)
        imported_header.pack(fill="x", pady=(0, 4))
        ttk.Label(
            imported_header,
            text="These values are used as the starting point for the current search.",
            style=ui_label_style(imported_header, "muted"),
        ).pack(side="left", anchor="w")
        self._add_embedded_status(imported_header)

        self._imported_value_labels = []

        grid = ttk.Frame(inf)
        grid.pack(fill="x")

        items = [
            ("Structure", "No imported values available yet."),
            ("PCS data", "—"),
            ("Metal atom", "—"),
            ("Metal position", "—"),
            ("Tensor", "—"),
            ("Orientation", "—"),
            ("PCS points", "—"),
        ]

        for r, (key, value) in enumerate(items):
            ttk.Label(
                grid,
                text=key,
                font=ui_font_name(self.root, "section"),
                width=14,
                anchor="w",
            ).grid(row=r, column=0, sticky="nw", padx=(0, 10), pady=2)

            val_lbl = ttk.Label(
                grid,
                text=value,
                anchor="w",
                justify="left",
                style=ui_label_style(grid, "text"),
            )
            val_lbl.grid(row=r, column=1, sticky="w", pady=2)
            self._imported_value_labels.append(val_lbl)

        grid.columnconfigure(1, weight=1)

        # ── Search mode ─────────────────────────────────────────────────────────────
        mode_box = ttk.LabelFrame(content_parent, text="Search mode", padding=8)
        mode_box.pack(fill="x", **pad)

        ttk.Radiobutton(
            mode_box,
            text="Dihedral torsion search",
            variable=self._search_mode_var,
            value="dihedral",
            command=self._on_search_mode_change,
        ).pack(anchor="w")

        ttk.Label(
            mode_box,
            text=(
                "Use this for flexible ligand arms with meaningful rotatable bonds."
            ),
            style=ui_label_style(mode_box, "muted"),
            wraplength=850,
        ).pack(anchor="w", padx=(24, 0), pady=(0, 4))

        ttk.Radiobutton(
            mode_box,
            text="Rigid-body anchor rotation",
            variable=self._search_mode_var,
            value="rigid",
            command=self._on_search_mode_change,
        ).pack(anchor="w")

        ttk.Label(
            mode_box,
            text=(
                "Use this for closed chelate/ring-like ligands with no free dihedrals. "
                "Anchor atoms are selected in the Fixed atoms tab."
            ),
            style=ui_label_style(mode_box, "muted"),
            wraplength=850,
        ).pack(anchor="w", padx=(24, 0), pady=(0, 4))

        self._rb_options_frame = ttk.Frame(mode_box)
        self._rb_options_frame.pack(fill="x", padx=(24, 0), pady=(4, 0))

        rb_row1 = ttk.Frame(self._rb_options_frame)
        rb_row1.pack(fill="x", pady=(2, 2))

        ttk.Label(rb_row1, text="Axis mode:").pack(side="left")
        self._rb_axis_combo = ttk.Combobox(
            rb_row1,
            textvariable=self._rb_axis_mode_var,
            values=("bisector", "first", "connecting"),
            width=14,
            state="readonly",
        )
        self._rb_axis_combo.pack(side="left", padx=(6, 16))

        ttk.Label(rb_row1, text="Lock mode:").pack(side="left")
        ttk.Combobox(
            rb_row1,
            textvariable=self._rb_lock_mode_var,
            values=RIGID_LOCK_MODES,
            width=22,
            state="readonly",
        ).pack(side="left", padx=(6, 16))

        ttk.Label(rb_row1, text="Grid steps:").pack(side="left")
        ttk.Entry(
            rb_row1,
            textvariable=self._rb_grid_var,
            width=6,
        ).pack(side="left", padx=(6, 0))

        self._rb_bounds_frame = ttk.Frame(self._rb_options_frame)
        self._rb_bounds_frame.pack(fill="x", pady=(4, 0))

        ttk.Label(
            self._rb_bounds_frame,
            text="Radial bounds rel.:",
        ).pack(side="left")

        ttk.Entry(
            self._rb_bounds_frame,
            textvariable=self._rb_bounds_lo_var,
            width=6,
        ).pack(side="left", padx=(6, 2))

        ttk.Label(self._rb_bounds_frame, text="to").pack(side="left")

        ttk.Entry(
            self._rb_bounds_frame,
            textvariable=self._rb_bounds_hi_var,
            width=6,
        ).pack(side="left", padx=(2, 8))

        ttk.Label(
            self._rb_bounds_frame,
            text="× initial metal–anchor distance",
            style=ui_label_style(self._rb_bounds_frame, "muted"),
        ).pack(side="left")

        self._rb_shift_frame = ttk.Frame(self._rb_options_frame)
        ttk.Label(self._rb_shift_frame, text="Maximum axial / radial shift (Å):").pack(side="left")
        ttk.Entry(self._rb_shift_frame, textvariable=self._rb_shift_var, width=6).pack(side="left", padx=6)
        ttk.Label(self._rb_shift_frame, text="Maximum tilt (°, 0 = off):").pack(side="left")
        ttk.Entry(self._rb_shift_frame, textvariable=self._rb_tilt_var, width=6).pack(side="left", padx=6)
        self._rb_restraints_check = ttk.Checkbutton(
            self._rb_options_frame, text="Restrain bond lengths and angles",
            variable=self._rb_restraints_var)
        self._rb_hinge_frame = ttk.Frame(self._rb_options_frame)
        ttk.Label(self._rb_hinge_frame, text="Maximum |hinge angle| (°):").pack(side="left")
        ttk.Entry(self._rb_hinge_frame, textvariable=self._rb_max_hinge_var,
                  width=6).pack(side="left", padx=6)

        ttk.Checkbutton(self._rb_hinge_frame, text="Fit Δχ_ax",
                        variable=self._rb_fit_ax_var).pack(side="left", padx=6)

        ttk.Label(self._rb_hinge_frame, text="Profile scan:").pack(side="left", padx=(8, 2))
        ttk.Combobox(self._rb_hinge_frame, textvariable=self._rb_profile_var,
                     values=("off", "hinge", "slide"), width=7, state="readonly").pack(side="left")
        self._rb_lock_mode_var.trace_add("write", lambda *_: self._on_search_mode_change())
        self._on_search_mode_change()


        # ── Optimization options:  ───────────────────────────────
        of = ttk.LabelFrame(content_parent, text="Optimization options", padding=10)
        of.pack(fill="x", **pad)

        r1 = ttk.Frame(of)
        r1.pack(fill="x")

        self._use_global_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            r1,
            text="Use global search (Differential Evolution)",
            variable=self._use_global_var
        ).pack(side="left")

        r_preset = ttk.Frame(of)
        r_preset.pack(fill="x", pady=(8, 0))

        ttk.Label(
            r_preset,
            text="Optimization level:",
            font=ui_font_name(self.root, "section"),
        ).pack(side="left")

        preset_box = ttk.Combobox(
            r_preset,
            textvariable=self._opt_level_var,
            values=["Quick", "Balanced", "Thorough", "Custom"],
            state="readonly",
            width=12,
        )
        preset_box.pack(side="left", padx=6)
        preset_box.bind("<<ComboboxSelected>>", self._apply_optimization_preset)

        ttk.Label(
            r_preset,
            text="Quick = faster / Balanced = recommended / Thorough = slower but more robust",
            style=ui_label_style(r_preset, "muted"),
        ).pack(side="left", padx=(10, 0))

        r2 = ttk.Frame(of)
        r2.pack(fill="x", pady=(8, 0))

        ttk.Label(
            r2,
            text="Custom values:",
            font=ui_font_name(self.root, "section"),
        ).pack(side="left", padx=(0, 8))

        ttk.Label(r2, text="DE iterations").pack(side="left")
        self._de_maxiter_var = tk.StringVar(value="300")
        self._de_maxiter_var.trace_add("write", self._mark_custom_optimization)
        ttk.Entry(r2, textvariable=self._de_maxiter_var, width=6).pack(side="left", padx=(6, 12))

        ttk.Label(r2, text="Population size").pack(side="left")
        self._de_popsize_var = tk.StringVar(value="12")
        self._de_popsize_var.trace_add("write", self._mark_custom_optimization)
        ttk.Entry(r2, textvariable=self._de_popsize_var, width=5).pack(side="left", padx=(6, 0))

        ttk.Label(
            of,
            text="Changing the values manually switches the level to Custom.",
            style=ui_label_style(of, "muted"),
        ).pack(anchor="w", pady=(6, 0))

        # ── Search model ──────────────────────────────────────────────────────────
        mf = ttk.LabelFrame(content_parent, text="Search model", padding=10)
        mf.pack(fill="x", **pad)

        ttk.Label(
            mf,
            text=("Choose how fixed atoms are treated and how many distinct conformer "
                  "candidates should be kept."),
            style=ui_label_style(mf, "muted"),
        ).pack(anchor="w", pady=(0, 4))

        rsm1 = ttk.Frame(mf)
        rsm1.pack(fill="x", pady=2)

        ttk.Label(
            rsm1,
            text="Constraint model:",
            font=ui_font_name(self.root, "section"),
        ).pack(side="left")

        constraint_cb = ttk.Combobox(
            rsm1,
            textvariable=self._constraint_mode_var,
            values=["position", "angular"],
            state="readonly",
            width=12,
        )
        constraint_cb.pack(side="left", padx=6)

        ttk.Label(
            rsm1,
            text="position = keep fixed atoms near original XYZ / angular = keep metal-centered directions and allow radial relaxation",
            style=ui_label_style(rsm1, "muted"),
        ).pack(side="left", padx=(10, 0))

        rsm2 = ttk.Frame(mf)
        rsm2.pack(fill="x", pady=(8, 0))

        ttk.Label(
            rsm2,
            text="Output mode:",
            font=ui_font_name(self.root, "section"),
        ).pack(side="left")

        output_cb = ttk.Combobox(
            rsm2,
            textvariable=self._output_mode_var,
            values=["best", "top_n"],
            state="readonly",
            width=12,
        )
        output_cb.pack(side="left", padx=6)

        ttk.Label(rsm2, text="Top N").pack(side="left", padx=(12, 2))
        n_entry = ttk.Entry(rsm2, textvariable=self._n_candidates_var, width=5)
        n_entry.pack(side="left")

        ttk.Label(rsm2, text="Min. angle difference [deg]").pack(side="left", padx=(12, 2))
        dedup_entry = ttk.Entry(rsm2, textvariable=self._dedup_tol_var, width=6)
        dedup_entry.pack(side="left")

        ttk.Label(
            mf,
            textvariable=self._search_model_hint_var,
            style=ui_label_style(mf, "muted"),
        ).pack(anchor="w", pady=(6, 0))

        def _update_search_model_ui(*_):
            mode = self._output_mode_var.get().strip().lower()
            if mode == "best":
                n_entry.configure(state="disabled")
                dedup_entry.configure(state="disabled")
            else:
                n_entry.configure(state="normal")
                dedup_entry.configure(state="normal")

            c_mode = self._constraint_mode_var.get().strip().lower()
            if c_mode == "position":
                self._search_model_hint_var.set(
                    "Position mode: fixed atoms stay close to their original XYZ positions."
                )
            else:
                self._search_model_hint_var.set(
                    "Angular mode: fixed atoms keep their metal-centered direction while bond-length relaxation is allowed."
                )

        self._output_mode_var.trace_add("write", _update_search_model_ui)
        self._constraint_mode_var.trace_add("write", _update_search_model_ui)
        _update_search_model_ui()

        # ── Action row ─────────────────────────────────────────────────────────
        af = ttk.Frame(content_parent)
        af.pack(fill="x", **pad)

        if not embedded:
            ttk.Button(
                af,
                text="▶ Detect bonds",
                command=self._detect_all
            ).pack(side="left", padx=(0, 10))

        self._progress_bar = ttk.Progressbar(
            af,
            mode="indeterminate",
            length=100,
        )
        self._progress_bar.pack(side="left", padx=(0, 8))

        if not embedded:
            self._run_btn = ttk.Button(
                af,
                text="▶▶ Run conformer search",
                command=self._run_search
            )
            self._run_btn.pack(side="left", padx=(0, 10))

        self._status_var = tk.StringVar(
            value="Run after 'Sync structure & PCS'." if embedded else "Load an XYZ file to start."
        )

        ttk.Label(
            af,
            textvariable=self._status_var,
            style=ui_label_style(af, "muted"),
        ).pack(side="left", fill="x", expand=True)

    # ─── Tab 1: Fixed atoms ──────────────────────────────────────────────────

    def _build_fixed_tab(self, p):
        # Header explanation
        hdr = ttk.Frame(p)
        hdr.pack(fill="x", padx=10, pady=(10, 6))

        title_row = ttk.Frame(hdr)
        title_row.pack(fill="x")
        ttk.Label(
            title_row,
            text="Fix atoms that should stay unchanged",
            font=ui_font_name(self.root, "section_large"),
        ).pack(side="left", anchor="w")
        self._add_embedded_status(title_row)

        ttk.Label(
            hdr,
            text=(
                "Selected atoms remain fixed during the conformer search. "
                "Bonds connected to fixed regions are locked automatically, "
                "so the search focuses on flexible parts of the structure."
            ),
            justify="left",
            style=ui_label_style(hdr, "text"),
            wraplength=900,
        ).pack(anchor="w", pady=(4, 0))

        tip = ui_native_colors(tk.Frame(hdr, bd=0, highlightthickness=1), background="surface", highlightbackground="edge")
        tip.pack(fill="x", pady=(8, 0))

        ui_native_colors(tk.Label(
            tip,
            text=(
                "Typical use\n"
                "• Fix donor atoms (N, O, P, S...) and rigid core atoms\n"
                "• Leave pendant arms free for conformational optimization"
            ),
            justify="left",
            anchor="w",
            font=ui_font_name(self.root, "ui"),
            padx=8,
            pady=6,
        ), background="surface", foreground="text").pack(anchor="w", fill="x")

        # Filter / bulk controls
        ctrl = ttk.Frame(p); ctrl.pack(fill="x", padx=8, pady=(0, 4))
        ttk.Label(ctrl, text="Filter element:").pack(side="left")
        self._fix_filter_var = tk.StringVar()
        ttk.Entry(ctrl, textvariable=self._fix_filter_var,
                  width=5).pack(side="left", padx=4)
        ttk.Button(ctrl, text="Apply filter",
                   command=self._apply_fixed_filter).pack(side="left", padx=2)
        if not getattr(self, '_embedded', False):
            ttk.Separator(ctrl, orient="vertical").pack(
                side="left", fill="y", padx=8, pady=2)
            ttk.Button(ctrl, text="\u2714 Fix all shown",
                       command=lambda: self._set_fixed_all(True)).pack(side="left")
            ttk.Button(ctrl, text="\u2718 Unfix all",
                       command=lambda: self._set_fixed_all(False)).pack(side="left", padx=4)
            ttk.Button(ctrl, text="\u2195 Invert",
                       command=self._invert_fixed).pack(side="left")
            ttk.Separator(ctrl, orient="vertical").pack(
                side="left", fill="y", padx=8, pady=2)
            ttk.Button(ctrl,
                       text="\u27f3  Apply & show locked bonds",
                       command=self._refresh_bond_locks,
                       ).pack(side="left", padx=6)

        # Scrollable atom list
        cf = ttk.Frame(p); cf.pack(fill="both", expand=True, padx=8, pady=(0, 6))
        self._fix_canvas = ui_native_colors(tk.Canvas(cf, highlightthickness=0), background="surface")
        vsb = ttk.Scrollbar(cf, orient="vertical",
                            command=self._fix_canvas.yview)
        self._fix_canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self._fix_canvas.pack(side="left", fill="both", expand=True)
        self._fix_inner = ui_native_colors(tk.Frame(self._fix_canvas), background="surface")
        self._fix_canvas.create_window((0, 0), window=self._fix_inner, anchor="nw")
        self._fix_inner.bind("<Configure>",
                             lambda e: self._fix_canvas.configure(
                                 scrollregion=self._fix_canvas.bbox("all")))

        def _fw(event):
            self._fix_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        self._fix_canvas.bind_all("<MouseWheel>", _fw)
        self._fix_canvas.bind("<Button-4>", lambda e: self._fix_canvas.yview_scroll(-1, "units"))
        self._fix_canvas.bind("<Button-5>", lambda e: self._fix_canvas.yview_scroll(1, "units"))
        self._fix_rows: list = []
        self._visible_set: set = set()


    # ─── Tab 2: Rotatable bonds ──────────────────────────────────────────────

    def _build_bonds_tab(self, p):
        hdr = ttk.Frame(p)
        hdr.pack(fill="x", padx=10, pady=(10, 6))

        title_row = ttk.Frame(hdr)
        title_row.pack(fill="x")
        ttk.Label(
            title_row,
            text="Choose which bonds are allowed to rotate",
            font=ui_font_name(self.root, "section_large"),
        ).pack(side="left", anchor="w")
        self._add_embedded_status(title_row)

        ttk.Label(
            hdr,
            text=(
                "Free bonds can be included in the conformer search, while locked bonds "
                "are excluded automatically."
            ),
            justify="left",
            style=ui_label_style(hdr, "text"),
            wraplength=900,
        ).pack(anchor="w", pady=(4, 0))

        legend = ui_native_colors(tk.Frame(hdr, bd=0, highlightthickness=1), background="surface", highlightbackground="edge")
        legend.pack(fill="x", pady=(8, 0))

        legend_label = ui_native_colors(tk.Label(
            legend,
            text=(
                "🔓 Free to rotate    🔒 Locked and unavailable\n\n"
                "e.g. Bond 2–4: N(2)–C(4) (+0.0°) [92 atoms] " 
                "→ angle = current dihedral, atoms = rotating side size\n"
                "Anchor mode (recommended)\n"
                "Fixed atoms act as anchors, so nearby flexible bonds can still rotate. "
                "This works well for ligands with rigid donor regions and flexible side arms."
            ),
            justify="left",
            anchor="w",
            font=ui_font_name(self.root, "ui"),
            padx=8,
            pady=6,
        ), background="surface", foreground="text")
        legend_label.pack(anchor="w", fill="x")
        legend_label.bind("<Configure>", lambda event: legend_label.configure(
            wraplength=max(1, event.width - 16)))

        # Mode selector
        mode_row = ttk.Frame(p); mode_row.pack(fill="x", padx=8, pady=(0, 4))
        self._anchor_mode_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(mode_row,
                        text="Anchor mode  (recommended for tetrapodal/tripodal ligands)",
                        variable=self._anchor_mode_var,
                        command=self._refresh_bond_locks).pack(side="left")

        if not getattr(self, '_embedded', False):
            btn = ttk.Frame(p); btn.pack(fill="x", padx=8)
            ttk.Button(btn, text="\u2714 Select all free",
                       command=lambda: [v.set(True)
                                        for v, lk in zip(self.bond_vars,
                                                         self.bond_locked)
                                        if not lk]).pack(side="left")
            ttk.Button(btn, text="\u2718 Select none",
                       command=lambda: [v.set(False)
                                        for v in self.bond_vars]).pack(side="left", padx=6)
            ttk.Button(btn, text="\u2195 Invert",
                       command=lambda: [v.set(not v.get())
                                        for v, lk in zip(self.bond_vars,
                                                         self.bond_locked)
                                        if not lk]).pack(side="left")
            ttk.Separator(btn, orient="vertical").pack(
                side="left", fill="y", padx=8, pady=2
            )
            ttk.Button(btn, text="⚠ Skipped contacts",
                       command=self._show_skipped_contacts).pack(side="left", padx=(0, 4))
            ttk.Button(btn, text="− Remove bond",
                       command=self._remove_manual_bond_dialog).pack(side="left", padx=(0, 4))
            ttk.Button(btn, text="+ Add bond",
                       command=self._add_manual_bond_dialog).pack(side="left")

        cf = ttk.Frame(p); cf.pack(fill="both", expand=True, padx=8, pady=6)
        self._bond_canvas = ui_native_colors(tk.Canvas(cf, highlightthickness=0), background="surface")
        vsb = ttk.Scrollbar(cf, orient="vertical",
                            command=self._bond_canvas.yview)
        self._bond_canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self._bond_canvas.pack(side="left", fill="both", expand=True)
        self._bond_inner = ui_native_colors(tk.Frame(self._bond_canvas), background="surface")
        bond_window = self._bond_canvas.create_window((0, 0), window=self._bond_inner, anchor="nw")
        self._bond_row_styles = (f"{self._bond_canvas}.TCheckbutton",
                                 f"{self._bond_canvas}.Locked.TCheckbutton")

        def fit_bond_rows(event):
            self._bond_canvas.itemconfigure(bond_window, width=event.width)
            style = ttk.Style(self.root)
            for name in self._bond_row_styles:
                style.configure(name, wraplength=max(1, event.width - 36))

        self._bond_canvas.bind("<Configure>", fit_bond_rows)
        self._bond_inner.bind("<Configure>",
                              lambda e: self._bond_canvas.configure(
                                  scrollregion=self._bond_canvas.bbox("all")))

    # ─── Tab ④: Results ──────────────────────────────────────────────────────

    def _build_results_tab(self, p):
        # -- Candidate selector frame (initially empty; populated after run) --
        self._candidate_selector_frame = ttk.Frame(p)
        self._candidate_selector_frame.pack(fill="x", padx=8, pady=(6, 2))
        self._add_embedded_status(self._candidate_selector_frame)

        if not getattr(self, '_embedded', False):
            btn_row = ttk.Frame(p)
            btn_row.pack(fill="x", padx=8, pady=4)
            ttk.Button(btn_row, text="🔍 View structure",
                       command=self._show_structure_plot).pack(side="left", padx=(0, 4))
            ttk.Button(btn_row, text="\u2714 Select candidate…",
                       command=self._apply_selected).pack(side="left", padx=(0, 4))
            ttk.Button(btn_row, text="💾 Save XYZ…",
                       command=self._save_xyz).pack(side="left", padx=(0, 4))
            ttk.Button(btn_row, text="💾 Save report…",
                       command=self._save_report).pack(side="left", padx=(0, 4))
            ttk.Button(btn_row, text="📊 Correlation plot",
                       command=self._show_plot).pack(side="left")

        report_frame = ttk.Frame(p)
        report_frame.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self._result_box = tk.Text(
            report_frame, font=ui_font_name(self.root, "report"), state="disabled")
        report_scrollbar = ttk.Scrollbar(report_frame, orient="vertical", command=self._result_box.yview)
        self._result_box.configure(yscrollcommand=report_scrollbar.set)
        report_scrollbar.pack(side="right", fill="y")
        self._result_box.pack(side="left", fill="both", expand=True)

    # ── Actions ───────────────────────────────────────────────────────────────

    def _load_xyz(self):
        path = filedialog.askopenfilename(
            title="Open XYZ", filetypes=[("XYZ","*.xyz"),("All","*.*")])
        if not path:
            return
        try:
            elements, coords = load_xyz(path)
            self.mol = Molecule(elements, coords)
            self._xyz_var.set(path)
            self._status_var.set(
                f"Loaded {self.mol.n_atoms} atoms, {len(self.mol.bonds)} bonds.")
        except Exception as e:
            messagebox.showerror("XYZ load error", str(e))

    def _load_pcs(self):
        path = filedialog.askopenfilename(
            title="Open PCS CSV", filetypes=[("CSV","*.csv"),("All","*.*")])
        if path:
            self._restored_pcs = None
            self._pcs_var.set(path)

    def _get_metal_idx(self) -> Optional[int]:
        try:
            idx = int(self._metal_idx_var.get()) - 1
            if not (0 <= idx < self.mol.n_atoms):
                raise ValueError
            return idx
        except Exception:
            messagebox.showerror("Metal index",
                                 f"Enter a number between 1 and {self.mol.n_atoms}.")
            return None

    def _rebuild_after_connectivity_change(self, status_text: str = ""):
        """Rebuild rotatable/fixed/bond UI after manual connectivity changes."""
        if self.mol is None or self.metal_idx is None:
            return

        self.rotatable_all = self.mol.find_rotatable_bonds(self.metal_idx)
        self._populate_atom_list()
        self._refresh_bond_locks()

        if status_text:
            self._status_var.set(status_text)
        else:
            self._status_var.set(
                f"Connectivity rebuilt. {len(self.rotatable_all)} rotatable bonds detected."
            )
        self._notify_presentation_state()

    def _remove_manual_bond_dialog(self):
        """Remove a selected bond from the molecular graph."""
        if self.mol is None:
            messagebox.showwarning("No structure", "Load an XYZ file first.")
            return

        raw = simpledialog.askstring(
            "Remove bond",
            "Enter bond to remove, e.g. 1-11 or 1 11:",
            parent=self.root,
        )
        if not raw:
            return

        try:
            parts = raw.replace("-", " ").replace(",", " ").split()
            if len(parts) != 2:
                raise ValueError("Enter exactly two atom indices.")
            i = int(parts[0]) - 1
            j = int(parts[1]) - 1
            if not (0 <= i < self.mol.n_atoms and 0 <= j < self.mol.n_atoms):
                raise ValueError("Atom index out of range.")
            if i == j:
                raise ValueError("Cannot remove self-bond.")
        except Exception as exc:
            messagebox.showerror("Remove bond", f"Invalid input:\n{exc}")
            return

        self.mol.remove_bond(i, j)
        self._rebuild_after_connectivity_change(
            f"Removed bond {i+1}-{j+1}. Connectivity rebuilt."
        )

    def _add_manual_bond_dialog(self):
        """Add a user-defined bond to the molecular graph."""
        if self.mol is None:
            messagebox.showwarning("No structure", "Load an XYZ file first.")
            return

        raw = simpledialog.askstring(
            "Add bond",
            "Enter bond to add, e.g. 1-11 or 1 11:",
            parent=self.root,
        )
        if not raw:
            return

        try:
            parts = raw.replace("-", " ").replace(",", " ").split()
            if len(parts) != 2:
                raise ValueError("Enter exactly two atom indices.")
            i = int(parts[0]) - 1
            j = int(parts[1]) - 1
            if not (0 <= i < self.mol.n_atoms and 0 <= j < self.mol.n_atoms):
                raise ValueError("Atom index out of range.")
            if i == j:
                raise ValueError("Cannot add self-bond.")
        except Exception as exc:
            messagebox.showerror("Add bond", f"Invalid input:\n{exc}")
            return

        self.mol.add_bond(i, j)
        self._rebuild_after_connectivity_change(
            f"Added bond {i+1}-{j+1}. Connectivity rebuilt."
        )

    def _show_skipped_contacts(self):
        """Show skipped suspicious contacts in a message box."""
        if self.mol is None:
            messagebox.showwarning("No structure", "Load an XYZ file first.")
            return

        susp = getattr(self.mol, "suspicious_bonds", [])
        if not susp:
            messagebox.showinfo("Skipped contacts", "No suspicious metal contacts were skipped.")
            return

        lines = []
        for i, j, d, cutoff, reason in susp:
            lines.append(
                f"{i+1}({self.mol.elements[i]})–{j+1}({self.mol.elements[j]}): "
                f"d={d:.3f} Å, cutoff={cutoff:.3f} Å, {reason}"
            )

        messagebox.showinfo(
            "Skipped suspicious contacts",
            "\n".join(lines[:30]) + ("\n..." if len(lines) > 30 else ""),
        )

    def _on_search_mode_change(self, *_args):
        """Show/hide rigid-body-specific options."""
        try:
            mode = self._search_mode_var.get()
        except Exception:
            return

        if not hasattr(self, "_rb_options_frame"):
            return

        if mode == "rigid":
            self._rb_options_frame.pack(fill="x", padx=(24, 0), pady=(4, 0))
        else:
            self._rb_options_frame.pack_forget()

        if hasattr(self, "_rb_bounds_frame"):
            self._rb_axis_combo.configure(
                state="disabled" if self._rb_lock_mode_var.get() == "angular_radial_rigid" else "readonly")
            if mode == "rigid" and self._rb_lock_mode_var.get() in ("angular_radial_free", "angular_radial_rigid", "rigid_fragment"):
                self._rb_bounds_frame.pack(fill="x", pady=(4, 0))
            else:
                self._rb_bounds_frame.pack_forget()
            if mode == "rigid" and self._rb_lock_mode_var.get() == "angular_radial_rigid":
                self._rb_hinge_frame.pack(fill="x", pady=(4, 0))
            else:
                self._rb_hinge_frame.pack_forget()
            if mode == "rigid" and self._rb_lock_mode_var.get() == "angular_radial_free":
                self._rb_restraints_check.pack(anchor="w", pady=(4, 0))
            else:
                self._rb_restraints_check.pack_forget()
            if mode == "rigid" and self._rb_lock_mode_var.get() == "rigid_fragment":
                self._rb_shift_frame.pack(fill="x", pady=(4, 0))
            else:
                self._rb_shift_frame.pack_forget()
        self._notify_presentation_state()

    def _detect_all(self):
        """Detect rotatable bonds and populate the atom list in Tab 1."""
        if self.mol is None:
            messagebox.showwarning("No structure", "Load an XYZ file first.")
            return
        metal_idx = self._get_metal_idx()
        if metal_idx is None:
            return
        self.metal_idx = metal_idx

        self.rotatable_all = self.mol.find_rotatable_bonds(self.metal_idx)

        # Build atom list for fixed-atom tab
        self._populate_atom_list()
        # Build bond list
        self._refresh_bond_locks()

        susp = getattr(self.mol, "suspicious_bonds", [])
        susp_msg = ""
        if susp:
            susp_msg = f"  |  {len(susp)} suspicious metal contact(s) skipped"

        self._status_var.set(
            f"{len(self.rotatable_all)} rotatable bonds detected. "
            f"Mark fixed atoms in Tab ①, then run."
            f"{susp_msg}"
        )

        # Optional console diagnostics
        for i, j, d, cutoff, reason in susp:
            print(
                f"[Bond detection] skipped: "
                f"{i + 1}({self.mol.elements[i]})–{j + 1}({self.mol.elements[j]})  "
                f"d={d:.3f} Å  cutoff={cutoff:.3f} Å  reason={reason}"
            )

        self._nb.select(0 if getattr(self, '_embedded', False) else 1)
        self._notify_presentation_state()

    def _populate_atom_list(self):
        """Fill Tab ② with one row per heavy atom."""
        for w in self._fix_inner.winfo_children():
            w.destroy()
        self.atom_fix_vars.clear()
        self._fix_rows.clear()
        self._visible_set = set()   # Bug-fix: track visibility ourselves

        header = ttk.Frame(self._fix_inner)
        header.pack(fill="x", padx=4, pady=(2, 0))
        for txt, w in [("Fix?", 5), ("Ref", 7), ("Atom", 5),
                        ("x [Å]", 9), ("y [Å]", 9), ("z [Å]", 9),
                        ("Bonds to", 20)]:
            ttk.Label(header, text=txt, font=ui_font_name(self.root, "ui_small_bold"),
                      width=w, anchor="center").pack(side="left")
        ttk.Separator(self._fix_inner, orient="horizontal").pack(fill="x", pady=2)

        susp = getattr(self.mol, "suspicious_bonds", [])
        if susp:
            shown = ", ".join(
                f"{i + 1}({self.mol.elements[i]})–{j + 1}({self.mol.elements[j]})"
                for i, j, *_ in susp[:10]
            )
            if len(susp) > 10:
                shown += " …"

            ttk.Label(
                self._fix_inner,
                text=f"⚠ Skipped suspicious metal contacts: {shown}",
                style=ui_label_style(self._fix_inner, "warning"),
                font=ui_font_name(self.root, "ui_small_bold"),
                wraplength=850,
                justify="left",
            ).pack(anchor="w", padx=6, pady=(2, 4))

        for idx in range(self.mol.n_atoms):
            if idx == self.metal_idx:
                continue   # metal is always implicitly fixed
            el  = self.mol.elements[idx]
            xyz = self.mol.coords[idx]
            nbs = [f"{n+1}({self.mol.elements[n]})" for n in self.mol.adj[idx]]

            v = tk.BooleanVar(value=False)
            self.atom_fix_vars.append(v)

            row = ui_native_colors(tk.Frame(self._fix_inner), background="surface")
            row.pack(fill="x", padx=4, pady=1)

            # No automatic command on checkbox — user controls when to apply
            ttk.Checkbutton(row, variable=v).pack(side="left")
            ttk.Label(row, text=str(idx+1), width=7, anchor="e").pack(side="left")
            ttk.Label(row, text=el, width=5, anchor="center",
                      font=ui_font_name(self.root, "section")).pack(side="left")
            for val in xyz:
                ttk.Label(row, text=f"{val:+8.3f}", width=9,
                          anchor="e", font=ui_font_name(self.root, "report_small")).pack(side="left")
            ttk.Label(row, text=", ".join(nbs[:8]) + ("…" if len(nbs) > 8 else ""),
                      font=ui_font_name(self.root, "ui_small"), style=ui_label_style(row, "muted")
                      ).pack(side="left", padx=(4, 0))

            self._fix_rows.append((v, el, idx, row))
            self._visible_set.add(idx)   # all visible initially
            self._refresh_search_setup_summary()

        self._fix_inner.update_idletasks()
        self._fix_canvas.configure(scrollregion=self._fix_canvas.bbox("all"))

    def _apply_fixed_filter(self):
        """Show/hide atom rows by element symbol — updates _visible_set."""
        filt = self._fix_filter_var.get().strip().capitalize()
        self._visible_set = set()
        for v, el, idx, row in self._fix_rows:
            if filt and el != filt:
                row.pack_forget()
            else:
                row.pack(fill="x", padx=4, pady=1)
                self._visible_set.add(idx)
        self._update_fixed_summary()
        self._notify_presentation_state()

    def _set_fixed_all(self, value: bool):
        """Set all *visible* atoms' fixed-state to value."""
        for v, el, idx, row in self._fix_rows:
            if idx in self._visible_set:
                v.set(value)
        self._update_fixed_summary()
        self._notify_presentation_state()

    def _invert_fixed(self):
        """Invert fixed-state for all *visible* atoms."""
        for v, el, idx, row in self._fix_rows:
            if idx in self._visible_set:
                v.set(not v.get())
        self._update_fixed_summary()
        self._notify_presentation_state()

    def _update_fixed_summary(self):
        """Update the summary label in Tab ② (not the bond list yet)."""
        n = sum(1 for v, el, idx, row in self._fix_rows if v.get())
        if hasattr(self, '_fix_summary_var'):
            self._fix_summary_var.set(
                f"{n} atom(s) marked as fixed  "
                f"(click '⟳ Apply & show locked bonds')")

    def _get_fixed_set(self) -> Set[int]:
        """Return set of currently fixed atom indices (0-based)."""
        fixed = set()
        if self.metal_idx is not None:
            fixed.add(self.metal_idx)
        for v, el, idx, row in self._fix_rows:
            if v.get():
                fixed.add(idx)
        return fixed

    def _refresh_bond_locks(self):
        """
        Recompute which bonds are locked given the current fixed-atom set,
        rebuild the bond list in Tab ③, and switch focus there so the user
        sees the result immediately.
        """
        if not self.rotatable_all:
            return
        fixed_set   = self._get_fixed_set()
        use_anchor  = getattr(self, '_anchor_mode_var', None)
        use_anchor  = use_anchor.get() if use_anchor is not None else True
        free, locked_list = classify_bonds_by_fixed(
            self.mol, self.rotatable_all, fixed_set,
            metal_idx=self.metal_idx, anchor_mode=use_anchor)
        locked_set = set(map(tuple, locked_list))

        # Rebuild bond checkbox list
        for w in self._bond_inner.winfo_children():
            w.destroy()
        self.bond_vars.clear()
        self.bond_locked.clear()

        n_free   = sum(1 for b in self.rotatable_all if tuple(b) not in locked_set)
        n_locked = len(self.rotatable_all) - n_free
        ttk.Label(self._bond_inner,
                  text=(f"{len(self.rotatable_all)} rotatable bonds  "
                        f"({n_free} free 🔓,  {n_locked} locked 🔒)"),
                  font=ui_font_name(self.root, "section")
                  ).pack(anchor="w", padx=6, pady=(4, 2))

        for i, j in self.rotatable_all:
            ei = self.mol.elements[i]
            ej = self.mol.elements[j]
            is_locked = (i, j) in locked_set

            nb_i = [n for n in self.mol.adj[i] if n != j]
            nb_j = [n for n in self.mol.adj[j] if n != i]
            if nb_i and nb_j:
                ang = dihedral_angle(
                    self.mol.coords[nb_i[0]], self.mol.coords[i],
                    self.mol.coords[j],        self.mol.coords[nb_j[0]])
                ang_txt = f"  ({ang:+.1f}°)"
            else:
                ang_txt = ""

            # Count fixed atoms in the rotating subtree
            subtree = set(self.mol.subtree_of(j, i))
            fixed_in_sub = subtree & fixed_set
            lock_reason  = ""
            if is_locked and fixed_in_sub:
                lock_reason = (f"  🔒 locked — fixed atom(s): "
                               f"{', '.join(str(k+1)+'('+self.mol.elements[k]+')' for k in sorted(fixed_in_sub))}")

            v = tk.BooleanVar(value=(not is_locked))
            self.bond_vars.append(v)
            self.bond_locked.append(is_locked)

            row = ui_native_colors(tk.Frame(self._bond_inner), background="surface")
            row.pack(fill="x", padx=6, pady=1)

            state = "disabled" if is_locked else "normal"
            icon  = "🔒" if is_locked else "🔓"
            label = (f"{icon}  Bond {i+1}–{j+1}:  "
                     f"{ei}({i+1}) – {ej}({j+1})"
                     f"{ang_txt}  "
                     f"[{len(self.mol.subtree_of(j,i))} atoms]"
                     f"{lock_reason}")
            cb = ttk.Checkbutton(row, text=label, variable=v, state=state,
                                 style=self._bond_row_styles[1 if is_locked else 0])
            cb.pack(anchor="w")
            if is_locked:
                # Grey-out locked rows visually
                try:
                    cb.configure(style=self._bond_row_styles[1])
                except Exception:
                    pass

        fixed_count = len(fixed_set) - (1 if self.metal_idx is not None else 0)
        mode_str = 'anchor' if use_anchor else 'strict'
        self._status_var.set(
            f"{n_free} free bonds, {n_locked} locked  "
            f"({fixed_count} user-fixed atom(s), {mode_str} mode).")
        if n_locked == len(self.rotatable_all) and n_locked > 0 and not use_anchor:
            # All locked in strict mode — suggest switching
            ttk.Label(self._bond_inner,
                      text="⚠ All bonds locked in strict mode.\n"
                           "Try enabling 'Anchor mode' (checkbox above) — "
                           "fixed atoms then act as pivots instead of blockers.",
                      style=ui_label_style(self._bond_inner, "danger"), font=ui_font_name(self.root, "section"),
                      wraplength=700, justify='left').pack(anchor='w', padx=8, pady=4)
        self._refresh_search_setup_summary()
        self._nb.select(1 if getattr(self, '_embedded', False) else 2)
        self._notify_presentation_state()

    def _run_search(self):
        if self.mol is None:
            messagebox.showwarning("No structure", "Load an XYZ file first.")
            return

        # Rigid-body mode can run even when no rotatable bonds are available.
        # Dihedral mode still requires detected rotatable bonds.
        mode = self._search_mode_var.get().strip().lower()
        if mode != "rigid" and not self.rotatable_all:
            messagebox.showwarning(
                "No bonds",
                "Click 'Detect bonds & fill atom list' first.\n\n"
                "If this is a closed chelate/ring-like ligand, switch to "
                "'Rigid-body anchor rotation' mode."
            )
            return

        fixed_set = self._get_fixed_set()

        # Parse tensor parameters
        try:
            dchi_ax = float(self._dchi_ax_var.get())
            dchi_rh = float(self._dchi_rh_var.get())
            mx, my, mz = (float(self._mx_var.get()),
                          float(self._my_var.get()),
                          float(self._mz_var.get()))
            ea, eb, eg = (math.radians(float(self._ea_var.get())),
                          math.radians(float(self._eb_var.get())),
                          math.radians(float(self._eg_var.get())))
            metal = np.array([mx, my, mz])
            euler = (ea, eb, eg)
        except ValueError as e:
            messagebox.showerror("Tensor parameters", f"Invalid value: {e}")
            return

        # Load PCS
        pcs_path = self._pcs_var.get().strip()
        restored_pcs = getattr(self, "_restored_pcs", None)
        if not restored_pcs and (not pcs_path or not os.path.isfile(pcs_path)):
            messagebox.showerror("PCS data",
                                 "Select a valid PCS CSV file in Tab ①.")
            return
        try:
            if restored_pcs:
                atom_indices, pcs_values = map(list, zip(*restored_pcs))
            else:
                atom_indices, pcs_values = load_pcs_csv(pcs_path, self.mol.elements)
        except Exception as e:
            messagebox.showerror("PCS CSV", str(e))
            return
        if not atom_indices:
            messagebox.showerror("PCS data",
                                 "No valid data found.\n"
                                 "Expected columns: Ref (1-based), δ_exp [ppm]")
            return

        # Candidate output options
        output_mode = self._output_mode_var.get().strip().lower()
        try:
            n_candidates = max(1, int(self._n_candidates_var.get()))
        except ValueError:
            n_candidates = 5
        try:
            dedup_tol_deg = float(self._dedup_tol_var.get())
        except ValueError:
            dedup_tol_deg = 5.0

        project_adapter = getattr(self, "_project_adapter", None)
        if project_adapter:
            project_adapter.capture()
        identity_provider = getattr(self, "_pcs_document_identity_provider", None)
        self._worker_document_identity = (
            identity_provider() if callable(identity_provider) else None
        )
        recorded_run = project_adapter.begin_run(atom_indices, pcs_values) if project_adapter else None
        if recorded_run:
            recorded_run["inputs"]["effective_parameters"] = dict(
                search_mode=mode, output_mode=output_mode, n_candidates=n_candidates,
                dedup_tol_deg=dedup_tol_deg, dchi_ax=dchi_ax, dchi_rh=dchi_rh,
                metal_position=metal.tolist(), euler_zyz_radians=list(euler))
        run_molecule = self.mol
        run_metal_index = self.metal_idx
        self._status_var.set("Running optimization…")
        self._set_running_state(True, "Preparing optimization...")
        self.root.update_idletasks()

        def _progress(msg):
            self._status_var.set(msg)
            self.root.update_idletasks()

        import threading

        # ─────────────────────────────────────────────────────────────────────
        # Rigid-body anchor rotation mode
        # ─────────────────────────────────────────────────────────────────────
        # Use this branch for closed chelate/ring-like ligands where the usual
        # dihedral search has no meaningful free rotatable bonds. Anchor atoms are
        # taken from the Fixed atoms tab, excluding the metal centre itself.
        if mode == "rigid":
            anchor_atoms = [a for a in fixed_set if a != self.metal_idx]

            if not anchor_atoms:
                self._set_running_state(False, "No anchors.")
                messagebox.showwarning(
                    "No anchors",
                    "Mark at least one anchor atom in the Fixed atoms tab.\n\n"
                    "For example, choose a donor atom, Pt atom, or a rigid-core atom "
                    "that should define the metal-centred rotation axis."
                )
                return

            try:
                grid_n = max(6, int(self._rb_grid_var.get()))
            except ValueError:
                grid_n = 72

            axis_mode = self._rb_axis_mode_var.get().strip().lower()
            lock_mode = self._rb_lock_mode_var.get().strip().lower()

            max_tilt = 0.0
            max_shift = 0.3
            if lock_mode == "rigid_fragment":
                try:
                    max_shift = float(self._rb_shift_var.get())
                    if not np.isfinite(max_shift) or max_shift <= 0:
                        raise ValueError
                except ValueError:
                    self._set_running_state(False, "Invalid fragment shift.")
                    messagebox.showwarning("Fragment shift", "Enter a finite positive shift in Å.")
                    return
                try:
                    max_tilt = float(self._rb_tilt_var.get())
                    if not 0 <= max_tilt <= 180:
                        raise ValueError
                except ValueError:
                    self._set_running_state(False, "Invalid fragment tilt.")
                    messagebox.showwarning("Fragment tilt", "Enter a tilt limit from 0 to 180 degrees.")
                    return
            restraints = lock_mode == "angular_radial_free" and self._rb_restraints_var.get()
            fit_ax = lock_mode == "angular_radial_rigid" and self._rb_fit_ax_var.get()
            profile = self._rb_profile_var.get() if lock_mode == "angular_radial_rigid" else "off"
            max_hinge = 180.0
            if lock_mode == "angular_radial_rigid":
                try:
                    max_hinge = float(self._rb_max_hinge_var.get())
                    if not 0 <= max_hinge <= 180:
                        raise ValueError
                except ValueError:
                    self._set_running_state(False, "Invalid hinge limit.")
                    messagebox.showwarning("Hinge limit", "Enter an angle from 0 to 180 degrees.")
                    return
            if profile == "hinge" and not max_hinge:
                self._set_running_state(False, "Hinge angle is fixed.")
                messagebox.showwarning("Profile scan", "Choose slide or set a nonzero hinge limit.")
                return
            try:
                rb_lo = float(self._rb_bounds_lo_var.get())
                rb_hi = float(self._rb_bounds_hi_var.get())
                if rb_lo <= 0 or rb_hi <= rb_lo:
                    raise ValueError
                radial_bounds = (rb_lo, rb_hi)
            except ValueError:
                if lock_mode in ("angular_radial_rigid", "rigid_fragment"):
                    self._set_running_state(False, "Invalid radial bounds.")
                    messagebox.showwarning("Radial bounds", "Enter finite bounds with 0 < lower < upper.")
                    return
                radial_bounds = (0.8, 1.2)
            if recorded_run:
                recorded_run["inputs"]["effective_parameters"].update(
                    grid_n=grid_n, axis_mode=axis_mode, lock_mode=lock_mode,
                    radial_bounds=list(radial_bounds))
                if lock_mode == "rigid_fragment":
                    recorded_run["inputs"]["effective_parameters"].update(max_shift=max_shift, max_tilt_deg=max_tilt)
                if lock_mode == "angular_radial_free":
                    recorded_run["inputs"]["effective_parameters"]["geometry_restraints"] = restraints
                if lock_mode == "angular_radial_rigid":
                    recorded_run["inputs"]["effective_parameters"].update(
                        max_hinge_deg=max_hinge, fit_dchi_ax=fit_ax, profile=profile)

            def _run_rigid():
                try:
                    opt = RigidBodyAnchorOptimiser(
                        mol=run_molecule,
                        obs_atoms=atom_indices,
                        obs_pcs=np.array(pcs_values, float),
                        metal=metal,
                        metal_idx=run_metal_index,
                        anchor_atoms=anchor_atoms,
                        axis_mode=axis_mode,
                        dchi_ax=dchi_ax,
                        dchi_rh=dchi_rh,
                        euler_zyz=euler,
                        lock_mode=lock_mode,
                        radial_bounds_rel=radial_bounds,
                        max_hinge_deg=max_hinge,
                        fit_dchi_ax=fit_ax,
                        geometry_restraints=restraints,
                        max_shift=max_shift, max_tilt_deg=max_tilt,
                        progress_cb=_progress,
                        coordination_config=None,  # future: pass loaded JSON/settings dict here
                    )

                    result = opt.run(
                        n_starts=grid_n, profile=profile,
                        n_candidates=n_candidates,
                        dedup_tol_deg=dedup_tol_deg,
                        return_mode=output_mode,
                    )

                    # opt.candidates is populated by run(); each dict already has rigid metadata.
                    candidates = opt.candidates  # list[dict], sorted by RMSD

                    self.root.after(
                        0, lambda c=candidates: self._complete_search_success(c, recorded_run)
                    )

                except Exception:
                    import traceback
                    tb = traceback.format_exc()
                    self.root.after(
                        0,
                        lambda t=tb: self._complete_search_error(
                            "Rigid-body optimization error", t
                        ),
                    )

            threading.Thread(target=_run_rigid, daemon=True).start()
            return

        # ─────────────────────────────────────────────────────────────────────
        # Classical dihedral-angle mode
        # ─────────────────────────────────────────────────────────────────────
        use_anchor2 = getattr(self, '_anchor_mode_var', None)
        use_anchor2 = use_anchor2.get() if use_anchor2 is not None else True

        _, locked_bonds = classify_bonds_by_fixed(
            self.mol, self.rotatable_all, fixed_set,
            metal_idx=self.metal_idx, anchor_mode=use_anchor2)

        # Only use bonds that are both free and user-selected
        selected_bonds = [b for b, v, lk in zip(self.rotatable_all,
                                                self.bond_vars,
                                                self.bond_locked)
                          if v.get() and not lk]

        if not selected_bonds:
            self._set_running_state(False, "No free bonds selected.")
            messagebox.showwarning(
                "No free bonds selected",
                "Select at least one free (🔓) rotatable bond.\n\n"
                "For closed chelate/ring-like ligands with no free dihedrals, "
                "switch to 'Rigid-body anchor rotation' mode."
            )
            return

        try:
            de_maxiter = int(self._de_maxiter_var.get())
            de_popsize = int(self._de_popsize_var.get())
        except ValueError:
            de_maxiter, de_popsize = 600, 12

        constraint_mode = self._constraint_mode_var.get().strip().lower()

        use_global = self._use_global_var.get()
        if recorded_run:
            recorded_run["inputs"]["effective_parameters"].update(
                constraint_mode=constraint_mode, anchor_mode=use_anchor2, use_global=bool(use_global),
                de_maxiter=de_maxiter, de_popsize=de_popsize, de_workers=-1)

        def _run():
            try:
                opt = ConformerOptimiser(
                    mol=run_molecule,
                    rotatable=selected_bonds,
                    obs_atoms=atom_indices,
                    obs_pcs=np.array(pcs_values, float),
                    metal=metal,
                    dchi_ax=dchi_ax,
                    dchi_rh=dchi_rh,
                    euler_zyz=euler,
                    metal_idx=run_metal_index,
                    fixed_atoms=fixed_set,
                    progress_cb=_progress,
                    constraint_mode=constraint_mode,
                    coordination_config=None,  # future: pass loaded JSON/settings dict here
                )
                opt.run(
                    use_global=use_global,
                    de_maxiter=de_maxiter,
                    de_popsize=de_popsize,
                    de_workers=-1,
                    selected_bonds=selected_bonds,
                    locked_bonds=locked_bonds,
                    n_candidates=n_candidates,
                    dedup_tol_deg=dedup_tol_deg,
                    return_mode=output_mode,
                )

                # opt.candidates is populated by run(); each dict already has selected/locked.
                candidates = opt.candidates  # list[dict], sorted by RMSD
                for cand in candidates:
                    cand["mode"] = "dihedral"

                self.root.after(
                    0, lambda c=candidates: self._complete_search_success(c, recorded_run)
                )

            except Exception:
                import traceback
                tb = traceback.format_exc()
                self.root.after(
                    0,
                    lambda t=tb: self._complete_search_error(
                        "Optimization error", t
                    ),
                )

        threading.Thread(target=_run, daemon=True).start()

    def _show_results(self, candidates: list):
        """Store all candidates; populate the selector widget; show best report."""
        self.candidates = candidates
        self.result = candidates[0]  # backward-compat: best result

        if len(candidates) <= 1:
            self._candidate_selector_frame.pack_forget()
        else:
            self._candidate_selector_frame.pack(fill="x", padx=8, pady=(6, 2))
            self._build_candidate_selector()

        # -- Show report for best candidate --
        self._display_candidate_report(0)

        fd = candidates[0].get('fixed_displacement', 0.0)
        self._status_var.set(
            f"Done.  {len(candidates)} candidates  "
            f"Best RMSD={candidates[0]['rmsd']:.4f} ppm  R²={candidates[0]['r2']:.4f}"
            + (f"  ⚠ {candidates[0]['n_clashes']} clashes" if candidates[0]['n_clashes'] else "")
            + (f"  ⚠ fixed drift {fd:.3f} Å" if fd > 0.01 else "")
        )
        self._nb.select(3)
        self._notify_presentation_state()

        if callable(self.on_preview_result):
            best = candidates[0]

            if best.get("mode") == "rigid":
                preview_report = format_rigid_body_report(
                    best,
                    self.mol,
                    rank=1,
                    n_total=len(candidates),
                )
            else:
                preview_report = format_report(
                    best,
                    best["selected_bonds"],
                    self.mol,
                    best.get("locked_bonds"),
                    rank=1,
                    n_total=len(candidates),
                )

            payload = {
                "result": best,
                "elements": list(self.mol.elements),
                "coords_initial": self.mol.coords.copy(),
                "coords_opt": best["coords_opt"].copy(),
                "report": preview_report,
                "metal_idx": self.metal_idx,
                "_document_worker_identity": getattr(self, "_worker_document_identity", None),
            }
            if getattr(self, "_project_adapter", None):
                payload["search_project"] = self._project_adapter.export(preview_index=0)

            try:
                self.on_preview_result(payload)
            except Exception as e:
                messagebox.showwarning(
                    "Preview callback warning",
                    f"Result computed, but preview callback failed:\n{e}",
                )

    def _build_candidate_selector(self):
        """(Re)build radio-button row in the results tab."""
        frame = self._candidate_selector_frame
        style = ttk.Style()
        style.configure("Candidate.TRadiobutton", font=ui_font_name(self.root, "ui_small"))
        for w in frame.winfo_children():
            w.destroy()
        self._candidate_var = tk.IntVar(value=0)
        buttons = []
        for i, cand in enumerate(self.candidates):
            clash_warn = " ⚠" if cand['n_clashes'] else ""
            lbl = (f"#{i + 1}  RMSD {cand['rmsd']:.4f}"
                   + (f"  R² {cand['r2']:.4f}" if not math.isnan(cand['r2']) else "")
                   + clash_warn)
            rb = ttk.Radiobutton(
                frame,
                text=lbl,
                style="Candidate.TRadiobutton",
                variable=self._candidate_var,
                value=i,
                command=lambda idx=i: self._display_candidate_report(idx),
            )
            buttons.append(rb)

        def arrange(_event=None):
            if not buttons:
                return
            slot = max(button.winfo_reqwidth() for button in buttons) + 12
            columns = max(1, min(len(buttons), (frame.winfo_width() + 12) // slot))
            for index, button in enumerate(buttons):
                button.grid(row=index // columns, column=index % columns,
                            padx=(0, 12), pady=2, sticky="w")

        frame.bind("<Configure>", arrange)
        for button in buttons:
            button.bind("<Configure>", arrange)
        arrange()

    def _apply_selected(self):
        """
        Open a dialog to select one candidate and send it to the host application
        as a preview payload.  The host's '✅ Apply Preview' button then commits
        the coordinates to the main structure.  If no host callback is registered
        (standalone mode), apply the coordinates immediately.
        """
        if not getattr(self, 'candidates', None):
            messagebox.showwarning("No result", "Run the search first.")
            return

        dlg = tk.Toplevel(self.root)
        dlg.title("Select candidate to apply")
        dlg.resizable(False, False)

        if callable(self.on_preview_result):
            hint = ("Select a candidate.  The result will be sent to the main window as a preview.\n"
                    "Click '✅ Apply Preview' in the main toolbar to commit the structure.")
        else:
            hint = "Select a candidate to apply directly."
        ttk.Label(dlg, text=hint, wraplength=360).pack(padx=16, pady=(14, 8), anchor="w")

        sel_var = tk.IntVar(value=0)
        for i, cand in enumerate(self.candidates):
            r2_str = f"  R²={cand['r2']:.4f}" if not math.isnan(cand['r2']) else ""
            clash_str = "  ⚠ clash" if cand['n_clashes'] else ""
            best_str = "  ★ best" if i == 0 else ""
            lbl = f"#{i + 1}  RMSD {cand['rmsd']:.4f} ppm{r2_str}{clash_str}{best_str}"
            ttk.Radiobutton(dlg, text=lbl, variable=sel_var, value=i).pack(
                anchor="w", padx=24, pady=2)

        def _do_apply():
            idx = sel_var.get()
            cand = self.candidates[idx]
            self.result = cand  # keep internal reference in sync

            payload = {
                "result": cand,
                "elements": list(self.mol.elements),
                "coords_initial": self.mol.coords.copy(),
                "coords_opt": cand["coords_opt"].copy(),
                "report": (self._recorded_reports[idx] if getattr(self, "_recorded_reports", None) is not None
                    else format_rigid_body_report(cand, self.mol, rank=idx+1, n_total=len(self.candidates))
                    if cand.get("mode") == "rigid" else format_report(
                    cand, cand['selected_bonds'], self.mol, cand.get('locked_bonds'),
                    rank=idx + 1, n_total=len(self.candidates))),
                "metal_idx": self.metal_idx,
                "_document_worker_identity": getattr(self, "_worker_document_identity", None),
            }
            if getattr(self, "_project_adapter", None):
                payload["search_project"] = self._project_adapter.export(preview_index=idx)
            dlg.destroy()

            if callable(self.on_preview_result):
                # Embedded mode: push payload to host; host's Apply button commits it.
                try:
                    self.on_preview_result(payload)
                except Exception as e:
                    messagebox.showwarning("Preview send warning", str(e))
            else:
                # Standalone mode: no host to apply to — just confirm to user.
                messagebox.showinfo(
                    "Candidate selected",
                    f"Candidate #{idx + 1} set as active result.\n"
                    f"Use 'Save XYZ…' to export the structure."
                )

        btn_row = ttk.Frame(dlg)
        btn_row.pack(padx=16, pady=12, anchor="e")
        ttk.Button(btn_row, text="Cancel", command=dlg.destroy).pack(side="left", padx=(0, 6))
        ttk.Button(btn_row, text="Select candidate", command=_do_apply).pack(side="left")

    def _show_structure_plot(self):
        """Open an interactive 2D polar structure viewer for conformer candidates."""
        if not getattr(self, "candidates", None):
            messagebox.showwarning("No result", "Run the search first.")
            return

        import matplotlib
        matplotlib.use("TkAgg")
        import numpy as np
        import tkinter as tk
        from tkinter import ttk, filedialog
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.lines import Line2D

        try:
            from logic.chem_constants import CPK_COLORS
            def cpk(el):
                return CPK_COLORS.get(el, CPK_COLORS.get("default", "#aaaaaa"))
        except Exception:
            _CPK = {
                "H": "#ffffff", "C": "#444444", "N": "#3050f8", "O": "#ff0d0d",
                "F": "#90e050", "S": "#ffff30", "default": "#aaaaaa"
            }

            def cpk(el):
                return _CPK.get(el, _CPK["default"])

        # original + candidates
        CAND_COLORS = ["#A0A7B4", "#1a8c5e", "#3b7dd8", "#c47a1a", "#9b4fc4", "#c44f4f"]

        win = tk.Toplevel(self.root)
        win.title("Conformer Candidates — 2D Polar Structure View")
        win.geometry("1120x760")
        win.minsize(980, 680)

        # =========================
        # Main layout
        # =========================
        outer = ttk.Frame(win, padding=10)
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 8))

        ttk.Label(
            header,
            text="Conformer Candidates",
            font=ui_font_name(self.root, "title")
        ).pack(side="left")

        ttk.Label(
            header,
            text="2D polar view of original structure and optimized candidates",
            style=ui_label_style(header, "muted")
        ).pack(side="left", padx=(10, 0))

        body = ttk.Frame(outer)
        body.pack(fill="both", expand=True)

        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)

        right = ttk.Frame(body, width=280)
        right.pack(side="right", fill="y", padx=(10, 0))
        right.pack_propagate(False)

        # =========================
        # Figure
        # =========================
        fig = plt.Figure(figsize=(7.4, 6.4), dpi=120, facecolor="#F7F8FA")
        ax = fig.add_subplot(1, 1, 1, projection="polar")
        fig.subplots_adjust(left=0.06, right=0.94, top=0.95, bottom=0.08)

        canvas = FigureCanvasTkAgg(fig, master=left)
        canvas.get_tk_widget().pack(fill="both", expand=True)

        toolbar = NavigationToolbar2Tk(canvas, left)
        toolbar.update()

        metal_pos = np.array([
            float(self._mx_var.get()),
            float(self._my_var.get()),
            float(self._mz_var.get()),
        ], dtype=float)

        # =========================
        # UI state
        # =========================
        v_original = tk.BooleanVar(value=True)
        v_best = tk.BooleanVar(value=True)
        v_2 = tk.BooleanVar(value=True)
        v_3 = tk.BooleanVar(value=False)
        v_4 = tk.BooleanVar(value=False)
        v_5 = tk.BooleanVar(value=False)

        v_show_h = tk.BooleanVar(value=True)
        v_show_bonds = tk.BooleanVar(value=True)
        v_show_atoms = tk.BooleanVar(value=False)

        proj_var = tk.StringVar(value="0-180")

        summary_var = tk.StringVar(value="")

        # =========================
        # Helpers
        # =========================
        def _polar_coords(coords):
            rel = np.asarray(coords, float) - metal_pos
            r = np.linalg.norm(rel, axis=1)
            theta = np.where(
                r > 1e-9,
                np.arccos(np.clip(rel[:, 2] / (r + 1e-15), -1.0, 1.0)),
                0.0
            )
            return theta, r

        def _candidate_visible(idx):
            if idx == -1:
                return v_original.get()
            if idx == 0:
                return v_best.get()
            if idx == 1:
                return v_2.get()
            if idx == 2:
                return v_3.get()
            if idx == 3:
                return v_4.get()
            if idx == 4:
                return v_5.get()
            return False

        def _project_theta(theta):
            if proj_var.get() == "0-90":
                return np.where(theta > np.pi / 2, np.pi - theta, theta), np.pi / 2
            return theta, np.pi

        def _draw_structure(coords, elements, bonds, color, alpha, lw, zorder, ms, edge_alpha=1.0):
            theta, r = _polar_coords(coords)
            theta_plot, theta_max = _project_theta(theta)

            if v_show_bonds.get():
                for bi, bj in bonds:
                    e1 = elements[bi]
                    e2 = elements[bj]
                    if (not v_show_h.get()) and (e1 == "H" or e2 == "H"):
                        continue
                    ax.plot(
                        [theta_plot[bi], theta_plot[bj]],
                        [r[bi], r[bj]],
                        color=color,
                        alpha=alpha * 0.55,
                        lw=lw,
                        solid_capstyle="round",
                        zorder=zorder,
                    )

            if v_show_atoms.get():
                for k, el in enumerate(elements):
                    if (not v_show_h.get()) and el == "H":
                        continue
                    ax.scatter(
                        theta_plot[k], r[k],
                        color=cpk(el),
                        edgecolors=color,
                        linewidths=max(0.6, lw),
                        s=ms,
                        zorder=zorder + 1,
                        alpha=alpha * edge_alpha,
                    )

            return theta_max

        def _legend_handles():
            handles = []

            if v_original.get():
                handles.append(
                    Line2D([0], [0], color=CAND_COLORS[0], lw=1.8, label="original")
                )

            labels = []
            if v_best.get() and len(self.candidates) >= 1:
                labels.append((0, "#1 best"))
            if v_2.get() and len(self.candidates) >= 2:
                labels.append((1, "#2"))
            if v_3.get() and len(self.candidates) >= 3:
                labels.append((2, "#3"))
            if v_4.get() and len(self.candidates) >= 4:
                labels.append((3, "#4"))
            if v_5.get() and len(self.candidates) >= 5:
                labels.append((4, "#5"))

            for idx, label in labels:
                col = CAND_COLORS[min(idx + 1, len(CAND_COLORS) - 1)]
                handles.append(Line2D([0], [0], color=col, lw=2.0, label=label))

            return handles

        def _build_summary_text():
            lines = []
            for i, cand in enumerate(self.candidates[:5], start=1):
                rmsd = cand.get("rmsd", float("nan"))
                tag = "best" if i == 1 else ""
                lines.append(f"#{i:<1}  RMSD {rmsd:.4f} {tag}".rstrip())
            return "\n".join(lines)

        def _configure_axes(r_max):
            ax.set_facecolor("white")
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)

            if proj_var.get() == "0-90":
                ax.set_thetamax(90)
                ax.set_xticks([0, np.pi / 6, np.pi / 3, np.pi / 2])
                ax.set_xticklabels(["0°", "30°", "60°", "90°"], fontsize=self.fonts.get("plot_label", 9))
            else:
                ax.set_thetamax(180)
                ax.set_xticks([0, np.pi / 6, np.pi / 3, np.pi / 2, 2 * np.pi / 3, 5 * np.pi / 6, np.pi])
                ax.set_xticklabels(["0°", "30°", "60°", "90°", "120°", "150°", "180°"], fontsize=self.fonts.get("plot_label", 9))

            ax.set_ylim(0, r_max)

            # cleaner radial ticks
            rticks = np.linspace(0, r_max, 5)
            ax.set_yticks(rticks[1:])
            ax.set_yticklabels([f"{v:.1f}" for v in rticks[1:]], fontsize=self.fonts.get("plot_annotation", 8), color="#666666")

            ax.grid(True, alpha=0.22, lw=0.8, color="#7F8C99")
            ax.spines["polar"].set_color("#D5DAE0")
            ax.spines["polar"].set_linewidth(1.0)

        def _redraw(*_):
            ax.clear()

            # original
            if _candidate_visible(-1):
                _draw_structure(
                    self.mol.coords, self.mol.elements, self.mol.bonds,
                    color=CAND_COLORS[0], alpha=0.55, lw=0.8, zorder=2, ms=22
                )

            # candidates
            for i, cand in enumerate(self.candidates[:5]):
                if not _candidate_visible(i):
                    continue

                color = CAND_COLORS[min(i + 1, len(CAND_COLORS) - 1)]

                alpha = max(0.35, 1.0 - i * 0.12)
                lw = 0.8
                ms = max(14, 28 - i * 2)
                zorder = 10 - i

                _draw_structure(
                    cand["coords_opt"], self.mol.elements, self.mol.bonds,
                    color=color, alpha=alpha, lw=lw, zorder=zorder, ms=ms
                )

            # metal marker
            ax.scatter(
                [0.0], [0.0],
                s=120,
                color="#3D4652",
                edgecolors="white",
                linewidths=1.1,
                zorder=50
            )

            all_rmax = [np.linalg.norm(self.mol.coords - metal_pos, axis=1).max()]
            all_rmax += [np.linalg.norm(c["coords_opt"] - metal_pos, axis=1).max() for c in self.candidates[:5]]
            r_max = max(all_rmax) * 1.08

            _configure_axes(r_max)

            handles = _legend_handles()
            if handles:
                leg = ax.legend(
                    handles=handles,
                    fontsize=self.fonts.get("plot_annotation", 8),
                    loc="upper right",
                    frameon=True,
                    fancybox=True,
                    framealpha=0.92,
                    borderpad=0.6,
                )
                leg.get_frame().set_edgecolor("#D9DEE5")
                leg.get_frame().set_linewidth(0.8)

            ax.set_title("Polar structure comparison", fontsize=self.fonts.get("plot_title", 11), pad=16)
            summary_var.set(_build_summary_text())

            canvas.draw_idle()

        def _save_plot():
            path = filedialog.asksaveasfilename(
                parent=win,
                title="Save structure plot",
                defaultextension=".png",
                filetypes=[
                    ("PNG image", "*.png"),
                    ("PDF file", "*.pdf"),
                    ("SVG file", "*.svg"),
                    ("All files", "*.*"),
                ],
            )
            if not path:
                return
            try:
                fig.savefig(path, dpi=600, bbox_inches="tight", facecolor=fig.get_facecolor())
                messagebox.showinfo("Saved", f"Saved:\n{path}", parent=win)
            except Exception as exc:
                messagebox.showerror("Save failed", str(exc), parent=win)

        # =========================
        # Right panel
        # =========================
        box_candidates = ttk.LabelFrame(right, text="Candidates", padding=8)
        box_candidates.pack(fill="x", pady=(0, 8))

        ttk.Checkbutton(box_candidates, text="Original", variable=v_original, command=_redraw).pack(anchor="w")
        ttk.Checkbutton(box_candidates, text="#1 best", variable=v_best, command=_redraw).pack(anchor="w")
        ttk.Checkbutton(box_candidates, text="#2", variable=v_2, command=_redraw).pack(anchor="w")
        ttk.Checkbutton(box_candidates, text="#3", variable=v_3, command=_redraw).pack(anchor="w")
        ttk.Checkbutton(box_candidates, text="#4", variable=v_4, command=_redraw).pack(anchor="w")
        ttk.Checkbutton(box_candidates, text="#5", variable=v_5, command=_redraw).pack(anchor="w")

        box_projection = ttk.LabelFrame(right, text="Projection", padding=8)
        box_projection.pack(fill="x", pady=(0, 8))

        ttk.Radiobutton(box_projection, text="0–180°", value="0-180", variable=proj_var, command=_redraw).pack(
            anchor="w")
        ttk.Radiobutton(box_projection, text="0–90°", value="0-90", variable=proj_var, command=_redraw).pack(anchor="w")

        box_display = ttk.LabelFrame(right, text="Display", padding=8)
        box_display.pack(fill="x", pady=(0, 8))

        ttk.Checkbutton(box_display, text="Show H", variable=v_show_h, command=_redraw).pack(anchor="w")
        ttk.Checkbutton(box_display, text="Show bonds", variable=v_show_bonds, command=_redraw).pack(anchor="w")
        ttk.Checkbutton(box_display, text="Show atom markers", variable=v_show_atoms, command=_redraw).pack(anchor="w")

        box_info = ttk.LabelFrame(right, text="RMSD summary", padding=8)
        box_info.pack(fill="x", pady=(0, 8))

        ttk.Label(
            box_info,
            textvariable=summary_var,
            justify="left",
            style=ui_label_style(box_info, "text")
        ).pack(anchor="w")

        ttk.Button(right, text="Save figure…", command=_save_plot).pack(fill="x", pady=(4, 0))

        _redraw()

    def _display_candidate_report(self, idx: int):
        """Render the report for candidate idx in the result text box."""
        cand = self.candidates[idx]
        self.result = cand

        if cand.get("mode") == "rigid":
            report = format_rigid_body_report(
                cand,
                self.mol,
                rank=idx + 1,
                n_total=len(self.candidates),
            )
        else:
            report = format_report(
                cand,
                cand["selected_bonds"],
                self.mol,
                cand.get("locked_bonds"),
                rank=idx + 1,
                n_total=len(self.candidates),
            )

        if getattr(self, "_recorded_reports", None) is not None:
            report = self._recorded_reports[idx]
        self._result_box.config(state="normal")
        self._result_box.delete("1.0", "end")
        self._result_box.insert("end", report)
        self._result_box.config(state="disabled")

        if cand.get("mode") == "rigid":
            radial_change = cand.get("anchor_radial_change", None)
            extra = ""
            if radial_change is not None and len(radial_change):
                extra = f"  Δr_max={float(np.max(np.abs(radial_change))):.3f} Å"

            self._status_var.set(
                f"Showing rigid-body result  "
                f"φ={cand.get('angle_opt', 0.0):+.2f}°  "
                f"RMSD={cand['rmsd']:.4f} ppm"
                + (f"  R²={cand['r2']:.4f}" if not math.isnan(cand["r2"]) else "")
                + (f"  ⚠ {cand['n_clashes']} clashes" if cand["n_clashes"] else "")
                + extra
            )
        else:
            fd = cand.get("fixed_displacement", 0.0)
            self._status_var.set(
                f"Showing candidate #{idx + 1}/{len(self.candidates)}  "
                f"RMSD={cand['rmsd']:.4f} ppm"
                + (f"  R²={cand['r2']:.4f}" if not math.isnan(cand["r2"]) else "")
                + (f"  ⚠ {cand['n_clashes']} clashes" if cand["n_clashes"] else "")
                + (f"  ⚠ fixed drift {fd:.3f} Å" if fd > 0.01 else "")
            )

        self._notify_presentation_state()

    def _save_xyz(self):
        if not getattr(self, 'candidates', None):
            messagebox.showwarning("No result", "Run the search first.")
            return

        dlg = tk.Toplevel(self.root)
        dlg.title("Save optimised XYZ")
        dlg.resizable(False, False)
        ttk.Label(dlg, text="Select candidates to include in the multi-model XYZ file:",
                  wraplength=380).pack(padx=16, pady=(14, 6), anchor="w")

        chk_vars = []
        for i, cand in enumerate(self.candidates):
            var = tk.BooleanVar(value=(i == 0))
            clash_str = "  ⚠ clash" if cand['n_clashes'] else ""
            r2_str = f"  R²={cand['r2']:.4f}" if not math.isnan(cand['r2']) else ""
            lbl = f"#{i + 1}  RMSD {cand['rmsd']:.4f} ppm{r2_str}{clash_str}"
            ttk.Checkbutton(dlg, text=lbl, variable=var).pack(
                anchor="w", padx=24, pady=2)
            chk_vars.append(var)

        info_var = tk.StringVar(value="")
        ttk.Label(dlg, textvariable=info_var,
                  style=ui_label_style(dlg, "muted")).pack(padx=16, pady=(4, 0), anchor="w")

        def _update_info(*_):
            n = sum(v.get() for v in chk_vars)
            info_var.set(f"{n} selected → {n}-frame XYZ")

        for v in chk_vars:
            v.trace_add("write", _update_info)
        _update_info()

        def _do_save():
            chosen = [self.candidates[i]
                      for i, v in enumerate(chk_vars) if v.get()]
            if not chosen:
                messagebox.showwarning("Nothing selected",
                                       "Check at least one candidate.", parent=dlg)
                return
            path = filedialog.asksaveasfilename(
                parent=dlg, title="Save multi-model XYZ",
                defaultextension=".xyz",
                filetypes=[("XYZ", "*.xyz"), ("All", "*.*")])
            if not path:
                return
            with open(path, "w", encoding="utf-8") as f:
                for rank, cand in enumerate(chosen, 1):
                    comment = (f"Candidate #{rank} | "
                               f"RMSD={cand['rmsd']:.4f} ppm | "
                               f"R²={cand['r2']:.4f}")
                    f.write(f"{self.mol.n_atoms}\n{comment}\n")
                    for el, (x, y, z) in zip(self.mol.elements, cand['coords_opt']):
                        f.write(f"{el:<4s}  {x:12.6f}  {y:12.6f}  {z:12.6f}\n")
            dlg.destroy()
            messagebox.showinfo("Saved", f"Saved {len(chosen)}-frame XYZ:\n{path}")

        btn_row = ttk.Frame(dlg)
        btn_row.pack(padx=16, pady=12, anchor="e")
        ttk.Button(btn_row, text="Cancel", command=dlg.destroy).pack(side="left", padx=(0, 6))
        ttk.Button(btn_row, text="Save file…", command=_do_save).pack(side="left")

    def _save_report(self):
        if not getattr(self, "result", None):
            messagebox.showwarning("No result", "Run the search first.")
            return

        path = filedialog.asksaveasfilename(
            title="Save report",
            defaultextension=".txt",
            filetypes=[("Text", "*.txt"), ("All", "*.*")],
        )
        if not path:
            return

        if self.result.get("mode") == "rigid":
            rpt = format_rigid_body_report(self.result, self.mol)
        else:
            rpt = format_report(
                self.result,
                self.result["selected_bonds"],
                self.mol,
                self.result.get("locked_bonds"),
            )

        with open(path, "w", encoding="utf-8") as f:
            f.write(rpt)

        messagebox.showinfo("Saved", f"Saved:\n{path}")

    def _show_plot(self):
        if self.result is None:
            messagebox.showwarning("No result", "Run the search first.")
            return

        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        per = self.result['per_atom']
        exp = np.array([p[2] for p in per])
        pred = np.array([p[3] for p in per])
        res = np.array([p[4] for p in per])
        lbl = [f"{p[0] + 1}{p[1]}" for p in per]

        scan = self.result.get("profile")
        fig = plt.Figure(figsize=(10, 7 if scan else 4.5), dpi=120,
                         constrained_layout=bool(scan))
        gs = GridSpec(2 if scan else 1, 2, figure=fig, wspace=0.42, hspace=0.55)
        if scan:
            ax = fig.add_subplot(gs[1, :])
            ax.plot(scan["values"], scan["costs"])
            if scan["cutoff"] is not None:
                ax.axhline(scan["cutoff"], color="gray", linestyle="--", label="Approx. 1σ cutoff")
                for low, high in scan["intervals"]:
                    ax.axvspan(low, high, alpha=0.15)
                ax.legend()
            ax.set(xlabel=f"{scan['parameter'].capitalize()} [{scan['unit']}]", ylabel="Total cost",
                   title=f"Profile scan (residual df = {scan['dof']})")

        ax1 = fig.add_subplot(gs[0, 0])
        vl = min(exp.min(), pred.min()) * 1.12 - 0.05
        vh = max(exp.max(), pred.max()) * 1.12 + 0.05
        ax1.plot([vl, vh], [vl, vh], "k--", lw=0.8, alpha=0.35)
        vabs = max(abs(res)) if len(res) else 1.0
        sc = ax1.scatter(exp, pred, c=res, cmap="RdBu_r",
                         vmin=-vabs, vmax=vabs, s=60,
                         edgecolors="none", alpha=0.85, zorder=3)
        for i, t in enumerate(lbl):
            ax1.annotate(t, (exp[i], pred[i]),
                         xytext=(3, 3), textcoords="offset points",
                         fontsize=max(self.fonts.get("plot_annotation", 7) - 2, 5), color="gray")
        fig.colorbar(sc, ax=ax1, label="Residual [ppm]", fraction=0.04)
        ax1.set_xlabel("δ_exp [ppm]")
        ax1.set_ylabel("δ_pred [ppm]")
        r2s = f"{self.result['r2']:.4f}" if not math.isnan(self.result['r2']) else "—"
        ax1.set_title(f"Correlation  R²={r2s}  RMSD={self.result['rmsd']:.4f} ppm", fontsize=self.fonts.get("plot_label", 9))
        ax1.set_aspect("equal", adjustable="box")

        ax2 = fig.add_subplot(gs[0, 1])
        colours = ["#2ca02c" if abs(r) <= 0.05 else
                   "#ff7f0e" if abs(r) <= 0.15 else "#d62728" for r in res]
        ax2.bar(range(len(res)), res, color=colours, alpha=0.82, edgecolor="none")
        ax2.axhline(0, color="gray", lw=0.8, ls="--")
        ax2.set_xticks(range(len(res)))
        ax2.set_xticklabels(lbl, rotation=45, ha="right", fontsize=self.fonts.get("plot_legend", 6))
        ax2.set_ylabel("pred − exp [ppm]")
        ax2.set_title("Residuals", fontsize=self.fonts.get("plot_label", 9))

        fig.suptitle("Conformer search – PCS fit", fontsize=self.fonts.get("plot_title", 10))
        if not scan:
            fig.tight_layout()

        win = tk.Toplevel(self.root)
        win.title("Correlation plot")
        win.geometry("980x760" if scan else "980x520")

        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill="both", expand=True)

        toolbar = NavigationToolbar2Tk(canvas, win)
        toolbar.update()

        canvas.draw_idle()

    def run(self):
        if self._standalone:
            self.root.mainloop()


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def run_conformer_search_gui(master=None, embed_in=None, **kwargs):
    app = ConformerSearchGUI(master, embed_in=embed_in, **kwargs)
    if master is None and embed_in is None:
        app.run()
    return app

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def cli_main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Conformational search to fit PCS data."
    )

    # ── Common input files and tensor parameters ─────────────────────────────
    parser.add_argument("--xyz", required=True)
    parser.add_argument("--pcs", required=True)
    parser.add_argument("--metal", type=int, default=1)
    parser.add_argument(
        "--fix",
        type=int,
        nargs="*",
        default=[],
        help=(
            "1-based atom indices to fix in dihedral mode, or to use as "
            "anchor atoms in rigid-body mode."
        ),
    )
    parser.add_argument("--dchi-ax", type=float, default=-2.0)
    parser.add_argument("--dchi-rh", type=float, default=0.0)
    parser.add_argument(
        "--euler-zyz",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        metavar=("A", "B", "G"),
        help="Tensor orientation in degrees, ZYZ convention.",
    )
    parser.add_argument(
        "--metal-xyz",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        metavar=("X", "Y", "Z"),
        help="Metal position used for PCS calculation.",
    )
    parser.add_argument("--out", default="optimised.xyz")

    # ── Dihedral-mode options ────────────────────────────────────────────────
    parser.add_argument(
        "--no-global",
        action="store_true",
        help="Skip Differential Evolution and run only local L-BFGS-B refinement.",
    )
    parser.add_argument("--de-maxiter", type=int, default=600)
    parser.add_argument("--de-popsize", type=int, default=12)
    parser.add_argument(
        "--de-workers",
        type=int,
        default=1,
        help="Number of workers for Differential Evolution. Use -1 for all cores.",
    )
    parser.add_argument(
        "--constraint-mode",
        choices=("angular", "position"),
        default="angular",
        help="Fixed-atom constraint model in dihedral mode.",
    )
    # ── Rigid-body mode options ──────────────────────────────────────────────
    parser.add_argument(
        "--rigid-body",
        action="store_true",
        help=(
            "Use rigid-body anchor rotation instead of dihedral search. "
            "Recommended for closed chelate/ring-like ligands without free dihedrals."
        ),
    )
    parser.add_argument(
        "--axis-mode",
        choices=("bisector", "first", "connecting"),
        default="bisector",
        help="Rotation axis definition in rigid-body mode.",
    )
    parser.add_argument(
        "--lock-mode",
        choices=RIGID_LOCK_MODES,
        default="angular_radial_free",
        help=(
            "Anchor locking strategy in rigid-body mode. "
            "rigid_with_axis: anchors rotate with the fragment. "
            "angular_only: anchors stay Cartesian-fixed. "
            "angular_radial_free: anchor directions are fixed, but radial distances are fitted. "
            "angular_radial_rigid: move a bonded fragment on one or two anchor rays. "
            "rigid_fragment: spin and translate a connected fragment."
        ),
    )
    parser.add_argument(
        "--rb-grid",
        type=int,
        default=72,
        help="Number of grid-scan starting angles in rigid-body mode.",
    )
    parser.add_argument("--profile", choices=("off", "hinge", "slide"), default="off",
                        help="Profile the best angular_radial_rigid fit and print its cost curve.")
    parser.add_argument("--max-tilt", type=float, default=0.0, metavar="DEG",
                        help="Maximum absolute rigid_fragment tilt, in degrees (0 = off).")
    parser.add_argument("--max-shift", type=float, default=0.3,
                        help="Maximum absolute axial and radial shifts in Å for rigid_fragment.")
    parser.add_argument("--geometry-restraints", action="store_true",
                        help="Restrain non-metal bond lengths and angles in angular_radial_free mode.")
    parser.add_argument("--fit-dchi-ax", action="store_true",
                        help="Fit axial susceptibility at each angular_radial_rigid pose.")
    parser.add_argument("--max-hinge", type=float, default=180.0, metavar="DEG",
                        help="Maximum absolute hinge angle for angular_radial_rigid (0–180 degrees).")
    parser.add_argument(
        "--radial-bounds",
        type=float,
        nargs=2,
        default=[0.8, 1.2],
        metavar=("LO_REL", "HI_REL"),
        help=(
            "Relative metal–anchor distance bounds for modes with variable anchor radii. "
            "Default 0.8 1.2 means 80–120%% of the initial metal-anchor distance."
        ),
    )
    parser.add_argument(
        "--n-candidates",
        type=int,
        default=5,
        help="Number of final candidates to keep.",
    )
    parser.add_argument(
        "--dedup-tol",
        type=float,
        default=5.0,
        help="Angular tolerance in degrees for candidate deduplication.",
    )
    parser.add_argument(
        "--best-only",
        action="store_true",
        help="Return only the best candidate.",
    )

    args = parser.parse_args()
    if not 0 <= args.max_tilt <= 180 or (args.max_tilt and not (args.rigid_body and args.lock_mode == "rigid_fragment")):
        parser.error("--max-tilt requires rigid_fragment mode and a limit between 0 and 180 degrees.")
    if args.profile != "off" and not (args.rigid_body and args.lock_mode == "angular_radial_rigid"):
        parser.error("--profile requires --rigid-body --lock-mode angular_radial_rigid.")
    if args.profile == "hinge" and args.max_hinge == 0:
        parser.error("Hinge profiling requires a nonzero hinge limit.")
    if args.geometry_restraints and not (args.rigid_body and args.lock_mode == "angular_radial_free"):
        parser.error("--geometry-restraints requires --rigid-body --lock-mode angular_radial_free.")
    if args.fit_dchi_ax and not (args.rigid_body and args.lock_mode == "angular_radial_rigid"):
        parser.error("--fit-dchi-ax requires --rigid-body --lock-mode angular_radial_rigid.")

    # ── Load structure ───────────────────────────────────────────────────────
    print(f"Loading: {args.xyz}")
    elements, coords = load_xyz(args.xyz)
    mol = Molecule(elements, coords)

    metal_idx = args.metal - 1
    if metal_idx < 0 or metal_idx >= mol.n_atoms:
        raise SystemExit(
            f"ERROR: --metal {args.metal} is outside the atom range 1–{mol.n_atoms}."
        )

    fixed_set = {metal_idx} | {i - 1 for i in (args.fix or [])}
    fixed_set = {i for i in fixed_set if 0 <= i < mol.n_atoms}

    print(
        f"  {mol.n_atoms} atoms | metal: {args.metal}({elements[metal_idx]})"
        f" | fixed/anchors: {[i + 1 for i in sorted(fixed_set)]}"
    )

    # ── Load PCS ─────────────────────────────────────────────────────────────
    print(f"\nLoading PCS: {args.pcs}")
    atom_idx, pcs_vals = load_pcs_csv(args.pcs, elements)

    if not atom_idx:
        raise SystemExit(
            "ERROR: no valid PCS observations found.\n"
            "Expected CSV columns: Ref, δ_exp or Ref, Element, δ_exp."
        )

    print(f"  {len(atom_idx)} observations")

    metal = np.array(args.metal_xyz, dtype=float)
    euler = tuple(math.radians(a) for a in args.euler_zyz)

    # ────────────────────────────────────────────────────────────────────────
    # Rigid-body anchor rotation mode
    # ────────────────────────────────────────────────────────────────────────
    if args.rigid_body:
        anchor_atoms = [a for a in sorted(fixed_set) if a != metal_idx]

        if not anchor_atoms:
            raise SystemExit(
                "ERROR: --rigid-body requires at least one --fix anchor atom.\n"
                "Example: --metal 1 --fix 12 18 --rigid-body"
            )

        if args.lock_mode == "angular_radial_rigid" and not 0 <= args.max_hinge <= 180:
            parser.error("--max-hinge must be between 0 and 180 degrees.")
        lo_rel, hi_rel = args.radial_bounds
        if lo_rel <= 0 or hi_rel <= lo_rel:
            raise SystemExit(
                "ERROR: --radial-bounds must satisfy 0 < LO_REL < HI_REL."
            )

        print("\nRigid-body mode")
        print(f"  axis mode   : {args.axis_mode}")
        print(f"  lock mode   : {args.lock_mode}")
        print(f"  grid steps  : {args.rb_grid}")
        print(
            "  anchors     : "
            + ", ".join(f"{i + 1}({elements[i]})" for i in anchor_atoms)
        )
        if args.lock_mode in ("angular_radial_free", "angular_radial_rigid", "rigid_fragment"):
            print(f"  radial bounds: {lo_rel:.3f}–{hi_rel:.3f} × initial distance")

        opt = RigidBodyAnchorOptimiser(
            mol=mol,
            obs_atoms=atom_idx,
            obs_pcs=np.array(pcs_vals, dtype=float),
            metal=metal,
            metal_idx=metal_idx,
            anchor_atoms=anchor_atoms,
            axis_mode=args.axis_mode,
            dchi_ax=args.dchi_ax,
            dchi_rh=args.dchi_rh,
            euler_zyz=euler,
            lock_mode=args.lock_mode,
            radial_bounds_rel=(lo_rel, hi_rel),
            max_hinge_deg=args.max_hinge,
            fit_dchi_ax=args.fit_dchi_ax,
            geometry_restraints=args.geometry_restraints,
            max_shift=args.max_shift, max_tilt_deg=args.max_tilt,
            progress_cb=print,
            coordination_config=None,
        )

        return_mode = "best" if args.best_only else "top_n"

        result = opt.run(
            n_starts=args.rb_grid, profile=args.profile,
            n_candidates=args.n_candidates,
            dedup_tol_deg=args.dedup_tol,
            return_mode=return_mode,
        )

        # opt.candidates is populated by run(); primary result is the best candidate.
        candidates_out = getattr(opt, "candidates", [result])

        for cand in candidates_out:
            cand["mode"] = "rigid"

        print(format_rigid_body_report(candidates_out[0], mol))
        if "profile" in result:
            scan = result["profile"]
            print(f"{scan['parameter']} [{scan['unit']}]\tTotal cost")
            for value, cost in zip(scan["values"], scan["costs"]):
                print(f"{value:.10g}\t{cost:.10g}")

        if len(candidates_out) > 1:
            print("\nRigid-body candidates:")
            for i, cand in enumerate(candidates_out, start=1):
                extra = ""
                radial_change = cand.get("anchor_radial_change", None)
                if radial_change is not None and len(radial_change):
                    extra = f", Δr_max={float(np.max(np.abs(radial_change))):.4f} Å"

                print(
                    f"  #{i:<2d} "
                    f"φ={cand.get('angle_opt', 0.0):+9.3f}°  "
                    f"RMSD={cand['rmsd']:.4f} ppm  "
                    f"R²={cand['r2']:.4f}"
                    f"{extra}"
                )

        save_xyz(args.out, elements, candidates_out[0]["coords_opt"])

        print(f"Saved: {args.out}")
        return

    # ────────────────────────────────────────────────────────────────────────
    # Classical dihedral-angle mode
    # ────────────────────────────────────────────────────────────────────────
    candidates = mol.find_rotatable_bonds(metal_idx)
    free, locked = classify_bonds_by_fixed(
        mol,
        candidates,
        fixed_set,
        metal_idx=metal_idx,
        anchor_mode=True,
    )

    print(
        f"\nDihedral mode\n"
        f"  {len(candidates)} rotatable bonds: {len(free)} free, {len(locked)} locked"
    )

    if not free:
        raise SystemExit(
            "ERROR: no free rotatable bonds.\n"
            "TIP: for closed chelate/ring-like ligands, use --rigid-body "
            "and provide one or more --fix anchor atoms."
        )

    opt = ConformerOptimiser(
        mol=mol,
        rotatable=free,
        obs_atoms=atom_idx,
        obs_pcs=np.array(pcs_vals, dtype=float),
        metal=metal,
        dchi_ax=args.dchi_ax,
        dchi_rh=args.dchi_rh,
        euler_zyz=euler,
        metal_idx=metal_idx,
        fixed_atoms=fixed_set,
        progress_cb=print,
        constraint_mode=args.constraint_mode,
        coordination_config=None,
    )

    return_mode = "best" if args.best_only else "top_n"

    result = opt.run(
        use_global=not args.no_global,
        de_maxiter=args.de_maxiter,
        de_popsize=args.de_popsize,
        de_workers=args.de_workers,
        selected_bonds=free,
        locked_bonds=locked,
        n_candidates=args.n_candidates,
        dedup_tol_deg=args.dedup_tol,
        return_mode=return_mode,
    )

    # opt.candidates is populated by run(); primary result is the best candidate.
    candidates_out = getattr(opt, "candidates", [result])
    for cand in candidates_out:
        cand["mode"] = "dihedral"

    print(format_report(candidates_out[0], free, mol, locked))

    # CLI saves only the best candidate by default.
    save_xyz(args.out, elements, candidates_out[0]["coords_opt"])
    print(f"Saved: {args.out}")

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()

    if len(sys.argv) > 1:
        cli_main()
    else:
        run_conformer_search_gui()
