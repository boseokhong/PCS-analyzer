# logic/export_utils.py

import numpy as np
import pandas as pd
from logic.pcs_inverse import axial_pcs_radius

def _safe_r(pcs_value, theta, tensor):
    return axial_pcs_radius(pcs_value, theta, tensor)

def build_pcs_frames(pcs_values, theta_values, tensor, polar_data, geom_values=None):
    """공통 계산 → (pcs_df, polar_df) 반환. 엑셀/CSV가 이걸 재사용."""
    theta_values = np.asarray(theta_values, float)

    cols = {'Theta': theta_values}
    for i, pcs_value in enumerate(pcs_values, start=1):
        r_vals = _safe_r(pcs_value, theta_values, tensor)
        x_cart = r_vals * np.sin(theta_values)
        y_cart = r_vals * np.cos(theta_values)
        cols[f'PCS (ppm) {i}'] = np.full(theta_values.shape, float(pcs_value), dtype=float)
        cols[f'R {i}'] = r_vals
        cols[f'X Cartesian {i}'] = x_cart
        cols[f'Y Cartesian {i}'] = y_cart
    pcs_df = pd.DataFrame(cols)

    if polar_data:
        atoms, r_list, th_list = zip(*polar_data)
        r_arr = np.asarray(r_list, float)
        th_arr = np.asarray(th_list, float)
    else:
        atoms, r_arr, th_arr = [], np.array([], float), np.array([], float)

    if geom_values is not None and len(geom_values) == len(r_arr):
        Gi = np.asarray(geom_values, dtype=float)
    else:
        with np.errstate(divide='ignore', invalid='ignore'):
            Gi = (3 * np.cos(th_arr)**2 - 1) / np.where(r_arr == 0, np.nan, r_arr**3)

    polar_df = pd.DataFrame({
        'Atom': atoms,
        'R': r_arr,
        'Theta': th_arr,
        'G_ax': Gi
    })
    return pcs_df, polar_df

def save_to_excel(pcs_values, theta_values, tensor, file_name, polar_data, geom_values=None):
    pcs_df, polar_df = build_pcs_frames(pcs_values, theta_values, tensor, polar_data, geom_values=geom_values)
    with pd.ExcelWriter(file_name) as writer:
        pcs_df.to_excel(writer, sheet_name='PCS Data', index=False)
        polar_df.to_excel(writer, sheet_name='Atom Coordinates', index=False)

def save_to_csv(pcs_values, theta_values, tensor, base_path, polar_data, geom_values=None):
    """
    base_path: 사용자가 고른 csv 경로(예: C:/out.csv).
    실제 저장은 out_pcs.csv, out_atoms.csv 두 파일로 만듭니다.
    반환: (pcs_path, atoms_path)
    """
    import os
    pcs_df, polar_df = build_pcs_frames(pcs_values, theta_values, tensor, polar_data, geom_values=geom_values)
    base, _ = os.path.splitext(base_path)
    pcs_path = base + "_pcs.csv"
    atoms_path = base + "_atoms.csv"
    pcs_df.to_csv(pcs_path, index=False, encoding="utf-8-sig")
    polar_df.to_csv(atoms_path, index=False, encoding="utf-8-sig")
    return pcs_path, atoms_path

def export_table_to_excel(tree, file_path):
    _main_table_df(tree).to_excel(file_path, index=False)

def export_table_to_csv(tree, file_path):
    _main_table_df(tree).to_csv(file_path, index=False, encoding="utf-8-sig")

def _main_table_df(tree):
    columns = tuple(tree["columns"])
    frame = _tree_to_df(tree, columns)
    if "Min PCS" in columns:
        return frame.loc[:, list(tree["displaycolumns"])].rename(columns={"δ_PCS": "Mean PCS"})
    return frame


def _tree_to_df(tree, cols):
    """Treeview -> DataFrame (values 그대로)."""
    data = [tree.item(i)["values"] for i in tree.get_children()]
    return pd.DataFrame(data, columns=cols)

# Rhombicity 탭 테이블 컬럼 (Important! components.py의 cols names)
_RH_COLS = ("Ref", "Atom", "r", "theta(deg)", "phi(deg)",
            "Gi_ax", "Gi_rh", "δ_PCS(ax)", "δ_PCS(ax+rh)", "δ_Exp", "res(ax)", "res(ax+rh)")

def _rh_table_df(tree):
    if "Range(ax)" in tree["columns"]:
        frame = _tree_to_df(tree, tree["columns"])
        return frame.loc[:, list(tree["displaycolumns"])].rename(
            columns={"δ_PCS(ax)": "Mean PCS(ax)", "δ_PCS(ax+rh)": "Mean PCS(ax+rh)"})
    return _tree_to_df(tree, _RH_COLS)


def frame_list_text(numbers):
    """Preserve order and compress long consecutive runs for trajectory exports."""
    values = list(numbers)
    parts = []
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[end] == values[end-1] + 1:
            end += 1
        if end - start >= 4:
            parts.append(f"{values[start]}–{values[end-1]}")
        else:
            parts.extend(str(n) for n in values[start:end])
        start = end
    return ", ".join(parts)


def _ensemble_export_df(tree, context, *, rhombic=False):
    df = _rh_table_df(tree) if rhombic else _main_table_df(tree)
    if not context:
        return df
    summary = context["summary"]
    if summary is not None:
        refs = [int(ref) for ref in df["Ref"]]
        frame_ids = context["frame_ids"]

        def frame_text(matches):
            if len(matches) == summary.count:
                return "All"
            return frame_list_text(frame_ids[n] for n in matches)

        if rhombic:
            for model in ("ax", "ax+rh"):
                bounds = [summary.rh_ranges[ref, f"Range({model})"] for ref in refs]
                for i, side in enumerate(("Min", "Max")):
                    df[f"{side} PCS({model})"] = [pair[i][0] for pair in bounds]
                    df[f"{side} frame({model})"] = [frame_text(pair[i][1]) for pair in bounds]
        else:
            for i, side in enumerate(("Min", "Max")):
                df[f"{side} frame"] = [frame_text(summary.pcs_extrema[ref][i][1])
                                       if ref in summary.index else "" for ref in refs]
    for column, value in context["metadata"].items():
        df[column] = value
    return df


def export_tables_to_excel(main_tree, file_path, rh_tree=None, *, context=None):
    """
    Save table 버튼용:
    - 메인 테이블은 항상 저장 (sheet: 'Table')
    - rh_tree가 있고 데이터가 있으면 Rhombicity 시트를 추가 저장
    """
    main_df = _ensemble_export_df(main_tree, context)

    with pd.ExcelWriter(file_path) as writer:
        main_df.to_excel(writer, sheet_name='Table', index=False)

        if rh_tree is not None and len(rh_tree.get_children()) > 0:
            rh_df = _ensemble_export_df(rh_tree, context, rhombic=True)
            rh_df.to_excel(writer, sheet_name='Rhombicity', index=False)

def export_tables_to_csv(main_tree, file_path, rh_tree=None, *, context=None):
    """
    Save table 버튼용 (CSV):
    - <base>_table.csv 는 항상 저장
    - rh_tree가 있고 데이터가 있으면 <base>_rhombicity.csv 도 추가 저장
    반환: (table_path, rh_path_or_None)
    """
    import os
    base, _ = os.path.splitext(file_path)

    main_df = _ensemble_export_df(main_tree, context)
    table_path = base + "_table.csv"
    main_df.to_csv(table_path, index=False, encoding="utf-8-sig")

    rh_path = None
    if rh_tree is not None and len(rh_tree.get_children()) > 0:
        rh_df = _ensemble_export_df(rh_tree, context, rhombic=True)
        rh_path = base + "_rhombicity.csv"
        rh_df.to_csv(rh_path, index=False, encoding="utf-8-sig")

    return table_path, rh_path
