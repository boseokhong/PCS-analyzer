"""Per-document display scope for the structural plots."""
import numpy as np


def scoped_atoms(state, atoms, refs):
    mode = state.get("atom_display_mode", "Full frame")
    if mode == "Full frame" or not atoms:
        return atoms, set(refs)
    if mode == "Selected atoms":
        return atoms, set(state.get("atom_display_refs", ())).intersection(refs)
    center = np.array([state["x0"], state["y0"], state["z0"]])
    delta = np.asarray([a[1:] for a in atoms]) - center
    cell = state.get("structure_cell")
    if cell is not None:
        cell = np.asarray(cell)
        fractional = np.linalg.solve(cell.T, delta.T).T
        delta = (fractional - np.rint(fractional)) @ cell
        atoms = [(a[0], *point) for a, point in zip(atoms, delta + center)]
    inside = np.linalg.norm(delta, axis=1) <= state.get("atom_display_radius", 8.0)
    return atoms, {rid for rid, keep in zip(refs, inside) if keep}


def scoped_polar_data(state):
    """Reuse the active rotation and effective-atom path on a view-local copy."""
    cache = state.get("_rotation_data")
    if cache is not None and "scoped_polar" in cache:
        return cache["scoped_polar"]
    view = state.copy()
    view.pop("_rotation_data", None)
    effective = state.get("atom_data_eff") or state["atom_data"]
    refs = state.get("atom_ids_eff") or state.get("atom_ids") or range(1, len(effective)+1)
    view["atom_data_eff"], allowed = scoped_atoms(state, effective, refs)
    raw = state.get("atom_data_raw") or state["atom_data"]
    raw_ids = state.get("atom_ids_raw") or range(1, len(raw)+1)
    view["atom_data_raw"], raw_allowed = scoped_atoms(state, raw, raw_ids)
    polar, xyz = state["filter_atoms"](view)
    rows = [(p, x, rid) for p, x, rid in zip(polar, xyz, view["current_selected_ids"]) if rid in allowed]
    reference = [p for p, rid in zip(view["torsion_reference_polar_data"], view["torsion_reference_ref_ids"]) if rid in raw_allowed]
    result = [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], reference
    if cache is not None:
        cache["scoped_polar"] = result
    return result
