"""Frame-local geometry and PCS values for the linked structure plots."""
import numpy as np

from logic.atom_display import scoped_atoms
from logic.molecule_view_data import prepare_molecule_view_data
from logic.pcs_prediction_model import get_prediction_model, prediction_tensor_from_components
from logic.pcs_forward_model import PCSForwardEngine
from logic.symmetry_geometry import effective_geometry_factors
from logic.visibility import visible_ref_id_set


def active_frame_tensor(state):
    return prediction_tensor_from_components(
        dchi_ax=float(state.get("tensor", 0)), dchi_rh=float(state.get("rh_dchi_rh") or 0),
        rhombic_enabled=bool(state.get("rh_calc_enabled")), model=get_prediction_model(state),
    )


def displayed_frames(state):
    """Selected generated frames in display order, or an empty list for Source."""
    layers = state.get("ensemble_overlay_data", lambda: [])()
    if layers:
        return layers
    frame = state.get("ensemble_frame_data", lambda: None)()
    return [frame] if frame is not None else []


def prepare_frame(state, number, refs, labels, xyz, *, for_table=False, use_scope=True):
    atoms = [(label, *point) for label, point in zip(labels, xyz)]
    atoms, allowed = scoped_atoms(state, atoms, refs) if use_scope and not for_table else (atoms, set(refs))
    angles = tuple(float(state[key].get()) for key in ("angle_x_var", "angle_y_var", "angle_z_var"))
    raw = prepare_molecule_view_data(
        atoms, refs, metal=(state["x0"], state["y0"], state["z0"]), angles=angles,
        fit_override=state.get("fit_override"), visible_ids=set(refs),
    )
    raw_by_id = dict(zip(raw["ref_ids"], raw["coords"]))
    positions = dict(raw_by_id)
    members = state.get("symavg_members_by_pseudo_id", {})
    torsions = state.get("torsion_avg_groups", []) if (
        state.get("torsion_avg_enabled_var") and state["torsion_avg_enabled_var"].get()) else []
    if torsions:
        from logic.torsional_ensemble import average_coordinates_independent
        positions.update(zip(refs, average_coordinates_independent(raw["coords"], refs, torsions)))
    for pseudo, group in members.items():
        positions[pseudo] = np.mean([positions[r] for r in group], axis=0)
        if any(r in allowed for r in group):
            allowed.add(pseudo)
    effective = state.get("atom_data_eff") if members else None
    ids = state["atom_ids_eff"] if effective else refs
    elements = [a[0] for a in effective] if effective else labels
    visible = allowed if for_table else visible_ref_id_set(
        state, atom_data=effective or atoms, ref_ids=ids) & allowed
    keep = [(r, el) for r, el in zip(ids, elements) if for_table or r in visible]
    ids = [r for r, _ in keep]
    elements = [el for _, el in keep]
    coords = np.array([positions[r] for r in ids]).reshape(-1, 3)
    overrides = state.get("ref_label_overrides", {})
    labels = [overrides.get(r, el) for r, el in zip(ids, elements)]
    data = dict(ref_ids=ids, labels=labels, elements=elements, coords=coords)
    radius, theta, phi, gax, grh = effective_geometry_factors(
        ids, coords, pseudo_members=members, raw_coords_by_id=raw_by_id if members or torsions else {},
        torsion_groups=torsions)
    tensor = active_frame_tensor(state)
    pcs = PCSForwardEngine.predict_factor_array(tensor, gax, grh)
    return dict(data, number=number, radius=radius, theta=theta, phi=phi, grh=dict(zip(ids, grh)),
                gax=dict(zip(data["ref_ids"], gax)), pcs=dict(zip(data["ref_ids"], pcs)))

def read_ensemble_frames(index, numbers):
    """Validate row-based atom correspondence before replacing the active structure."""
    frames = {}
    labels = None
    for number in numbers:
        atoms = index.read_frame(number)
        elements = tuple(atom[0] for atom in atoms)
        if labels is None:
            labels = elements
        elif elements != labels:
            raise ValueError(f"Geometry {number}: atom count or element order differs from geometry {numbers[0]}.")
        xyz = np.asarray([atom[1:] for atom in atoms], dtype=float)
        if not np.isfinite(xyz).all():
            raise ValueError(f"Geometry {number}: nonfinite coordinates.")
        frames[number] = xyz
    return frames
