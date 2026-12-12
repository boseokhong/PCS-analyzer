# logic/include_rhombic.py
# PCS_PATCH_TORSIONAL_ENSEMBLE_PHASE3

import numpy as np
from logic.pcs_forward_api import PCSAtom, PCSPredictionRequest, PCSTensor
from logic.pcs_forward_model import PCSForwardEngine
from logic.symmetry_geometry import effective_geometry_factors


_PCS_FORWARD_ENGINE = PCSForwardEngine()


def geom_factors_ax_rh(coords, metal):
    """
    coords : (N,3) array, already rotated into tensor frame (z = principal axis)
    metal  : (3,) metal center

    Returns:
        r, theta, phi, Gax, Grh
    """
    coords = np.asarray(coords, float)
    metal  = np.asarray(metal, float)

    vecs = coords - metal
    x, y, z = vecs[:, 0], vecs[:, 1], vecs[:, 2]

    r = np.linalg.norm(vecs, axis=1)
    r_safe = np.where(r == 0.0, np.inf, r)

    cos_theta = np.clip(z / r_safe, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    phi   = np.arctan2(y, x)   # azimuth in tensor frame

    Gax = (3.0 * np.cos(theta)**2 - 1.0) / (r_safe**3)
    Grh = (1.5 * np.sin(theta)**2 * np.cos(2.0 * phi)) / (r_safe**3)

    return r, theta, phi, Gax, Grh

def _pcs_from_effective_geometry(Gax, Grh, tensor):
    """Evaluate compatibility-array geometry through the canonical engine."""
    gax_values, grh_values = np.broadcast_arrays(
        np.asarray(Gax, dtype=float),
        np.asarray(Grh, dtype=float),
    )
    shape = gax_values.shape
    flat_gax = gax_values.reshape(-1)
    flat_grh = grh_values.reshape(-1)
    atoms = tuple(
        PCSAtom(ref_id=index, position=(0.0, 0.0, 0.0))
        for index in range(len(flat_gax))
    )
    request = PCSPredictionRequest(
        tensor=tensor,
        atoms=atoms,
        request_id="rhombicity-compatibility",
    )
    prediction = _PCS_FORWARD_ENGINE.predict_with_effective_geometry(
        request,
        {
            index: (float(flat_gax[index]), float(flat_grh[index]))
            for index in range(len(flat_gax))
        },
    )
    values = np.asarray(
        [item.pcs_ppm for item in prediction.atom_predictions],
        dtype=float,
    ).reshape(shape)
    return float(values) if values.ndim == 0 else values


def pcs_ax_only(Gax, dchi_ax):
    """Axial-only PCS compatibility interface backed by the forward engine."""
    return _pcs_from_effective_geometry(
        Gax,
        np.zeros_like(np.asarray(Gax, dtype=float)),
        PCSTensor(dchi_ax=float(dchi_ax)),
    )

def pcs_ax_rh(Gax, Grh, dchi_ax, dchi_rh):
    """Axial+rhombic PCS compatibility interface backed by the forward engine."""
    return _pcs_from_effective_geometry(
        Gax,
        Grh,
        PCSTensor(
            dchi_ax=float(dchi_ax),
            dchi_rh=float(dchi_rh),
            rhombic_enabled=True,
        ),
    )

def build_rh_table_rows(state, filter_atoms_fn, *, frames=None, ranges=None, summary=None):
    """
    Rhombicity 탭 전용 테이블에 넣을 rows 생성.
    반환: list[tuple]  (Treeview values로 바로 넣을 수 있게)
    """
    dv = state.get("delta_exp_values", {})

    # NEW: pseudo label overrides (Ref-ID -> "MeH@Cxx" etc.)
    label_overrides = state.get("ref_label_overrides", {}) or {}

    # PCS_PATCH_TORSIONAL_ENSEMBLE_PHASE4
    torsion_var = state.get("torsion_avg_enabled_var")
    torsion_enabled = bool(torsion_var.get()) if torsion_var is not None else False
    torsion_avg_ref_ids = set()
    if torsion_enabled:
        for group in (state.get("torsion_avg_groups", []) or []):
            if bool(group.get("enabled", True)):
                torsion_avg_ref_ids.update(int(r) for r in group.get("rotating_atoms", ()))
    pseudo_ref_ids = set(state.get("symavg_pseudo_ref_ids", set()) or set())

    # Δχ_ax(tensor) Entry에서
    tensor = 0.0
    try:
        if "tensor_entry" in state and state["tensor_entry"] is not None:
            s = str(state["tensor_entry"].get()).strip()
            tensor = float(s) if s else 0.0
        else:
            tensor = float(state.get("tensor", 0.0))
    except Exception:
        tensor = 0.0

    dchi_rh = float(state.get("rh_dchi_rh", 0.0))

    polar_data, rotated_coords = filter_atoms_fn(state)

    ids = state.get("current_selected_ids", [])
    if not ids:
        ids = list(range(1, len(rotated_coords) + 1))

    metal = np.zeros(3, dtype=float)

    if frames is None:
        summary = state.get("ensemble_summary", lambda: None)()
        frames = [summary.reference] if summary else state.get("ensemble_table_frames", lambda: [])()
    multiple = summary is not None or len(frames) > 1
    mean_mode = multiple and ranges is not None
    if frames:
        reference = frames[0]
        indices = {r: i for i, r in enumerate(reference["ref_ids"])}
        pairs = [(r, atom) for r, atom in zip(ids, polar_data) if r in indices]
        ids = [r for r, _ in pairs]
        polar_data = [atom for _, atom in pairs]
        ix = [indices[r] for r in ids]
        r_arr, theta_arr, phi_arr = (reference[k][ix] for k in ("radius", "theta", "phi"))
        if summary:
            Gax_arr, Grh_arr = summary.gax[ix], summary.grh[ix]
        else:
            Gax_arr, Grh_arr = (np.array([np.mean([f[k][r] for f in frames]) for r in ids])
                                for k in ("gax", "grh"))
    elif "geometry_factors" in state.get("_rotation_data", {}):
        r_arr, theta_arr, phi_arr, Gax_arr, Grh_arr = state["_rotation_data"]["geometry_factors"]
    else:
        r_arr, theta_arr, phi_arr, Gax_arr, Grh_arr = effective_geometry_factors(
            ids,
            rotated_coords,
            metal,
            pseudo_members=state.get("symavg_members_by_pseudo_id", {}) or {},
            raw_coords_by_id=state.get("last_rotated_raw_by_id", {}) or {},        torsion_groups=(state.get("torsion_avg_groups", []) or [])
            if bool(getattr(state.get("torsion_avg_enabled_var"), "get", lambda: False)()) else [],
        )
    d_ax_arr = pcs_ax_only(Gax_arr, tensor)
    d_axrh_arr = pcs_ax_rh(Gax_arr, Grh_arr, tensor, dchi_rh)

    if mean_mode and not summary:
        # PCS is linear in effective geometry factors at a fixed tensor.
        ax_scale = pcs_ax_only(1., tensor)
        rh_scale = pcs_ax_rh(0., 1., tensor, dchi_rh)
        numbers = np.array([frame["number"] for frame in frames])
    rows = []
    for i, (atom, _, _) in enumerate(polar_data):
        ref_id = ids[i] if i < len(ids) else (i + 1)

        atom_disp = label_overrides.get(ref_id, atom)
        if ref_id in torsion_avg_ref_ids and ref_id not in pseudo_ref_ids:
            atom_disp = f"{atom_disp} ⟨avg⟩"

        r_val = float(r_arr[i])
        theta_deg = float(theta_arr[i] * 180.0 / np.pi)
        phi_deg   = float(phi_arr[i]   * 180.0 / np.pi)

        gax = float(Gax_arr[i])
        grh = float(Grh_arr[i])

        d_ax = float(d_ax_arr[i])
        d_axrh = float(d_axrh_arr[i])

        dexp = dv.get(ref_id, None)
        if dexp is None:
            dexp_str = ""
            resid_ax = ""
            resid_rh = ""
        else:
            dexp = float(dexp)
            dexp_str = f"{dexp:g}"
            resid_ax = f"{(dexp - d_ax): .2f}"
            resid_rh = f"{(dexp - d_axrh): .2f}"

        spreads = []
        if mean_mode and summary:
            for column in ("Range(ax)", "Range(ax+rh)"):
                bounds = summary.rh_ranges[ref_id, column]
                ranges[ref_id, column] = bounds
                spreads.append(f"{bounds[1][0] - bounds[0][0]:.3f}")
        elif mean_mode:
            axial = ax_scale * np.array([f["gax"][ref_id] for f in frames])
            full = axial + rh_scale * np.array([f["grh"][ref_id] for f in frames])
            for column, predictions in (("Range(ax)", axial), ("Range(ax+rh)", full)):
                low, high = float(predictions.min()), float(predictions.max())
                spreads.append(f"{high - low:.3f}")
                ranges[ref_id, column] = tuple(
                    (value, numbers[np.abs(predictions - value) <= 1e-12])
                    for value in (low, high))
        rows.append((
            ref_id,
            atom_disp,
            "" if multiple else f"{r_val:.2f}",
            "" if multiple else f"{theta_deg:.2f}",
            "" if multiple else f"{phi_deg:.2f}",
            f"{gax:.4e}",
            f"{grh:.4e}",
            f"{d_ax:.3f}" if mean_mode else f"{d_ax: .2f}",
            f"{d_axrh:.3f}" if mean_mode else f"{d_axrh: .2f}",
            dexp_str,
            resid_ax,
            resid_rh,
            *spreads,
        ))
    return rows
