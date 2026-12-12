# logic/plot_pcs.py
# PCS_PATCH_TORSIONAL_ENSEMBLE_PHASE3

import numpy as np
from logic.pcs_inverse import axial_pcs_radius
from logic.selection_context import ensure_selection_hub, publish_ref_selection
from matplotlib.lines import Line2D
from logic.chem_constants import CPK_COLORS, covalent_radii


# PCS_PATCH_TORSIONAL_ENSEMBLE_PHASE4
SYMAVG_CH3_COLOR = "#D97706"   # warm orange
SYMAVG_CF3_COLOR = "#008C95"   # teal

def _symavg_kind(label):
    s = str(label).strip()
    if s.startswith("MeH@"):
        return "ch3"
    if s.startswith("CF3F@"):
        return "cf3"
    return None

def get_cpk_color(atom):
    kind = _symavg_kind(atom)
    if kind == "ch3":
        return SYMAVG_CH3_COLOR
    if kind == "cf3":
        return SYMAVG_CF3_COLOR
    return CPK_COLORS.get(atom, CPK_COLORS["default"])


def calculate_r(pcs_value, theta, tensor):
    """
    r = cbrt( denom / (12*pi*pcs) ),  denom = 1e4 * tensor * (3*cos^2(theta) - 1)
    - pcs == 0 또는 denom == 0 → NaN
    - 물리적으로 의미없는 음수 비율 → NaN
    - np.cbrt 사용으로 음수의 3제곱근도 안전 (하지만 r은 거리이므로 양수 비율만 사용)
    """
    return axial_pcs_radius(pcs_value, theta, tensor)


def _polar_geometry(state, polar_data, rotated_coords):
    if rotated_coords is None and state.get("atom_data"):
        rotated_coords = state.get("_pcs_last_rotated_coords")

    ids = state.get("current_selected_ids", []) or []
    ref_polar = state.get("torsion_reference_polar_data", []) or []
    frame = state.get("ensemble_frame_data", lambda: None)()
    if state.get("ensemble_overlay_active", lambda: False)():
        polar_data, rotated_coords, ids, ref_polar = [], [], [], []
    elif frame is not None:
        ids = frame["ref_ids"]
        polar_data = list(zip(frame["labels"], frame["radius"], frame["theta"]))
        rotated_coords = frame["coords"].tolist()
        ref_polar = []
    elif state.get("atom_display_mode", "Full frame") != "Full frame" and state.get("atom_data"):
        from logic.atom_display import scoped_polar_data
        polar_data, rotated_coords, ids, ref_polar = scoped_polar_data(state)

    return polar_data, rotated_coords, ids, ref_polar


def _draw_single_pcs_plot(fig, canvas, state, pcs_values, theta_values, tensor, polar_data=None, rotated_coords=None, store_click_key=None):
    """
    Draw one PCS polar plot onto the given figure/canvas pair.

    store_click_key:
        state key used to store the mpl click callback id
        e.g. "pcs_click_cid" or "pcs_popup_click_cid"
    """
    if fig is None or canvas is None:
        return

    plot_90 = state["plot_90_var"].get()
    fonts = state.get("fonts", {}) or {}
    plot_tick = fonts.get("plot_tick", 8)
    plot_legend = fonts.get("plot_legend", 6)

    if state.get("_rotation_preview"):
        refresh = getattr(fig, "_rotate_polar", None)
        if refresh and refresh(polar_data, rotated_coords):
            return
    fig._rotate_polar = None
    fig.clear()
    ax = fig.add_subplot(1, 1, 1, projection="polar")

    pcs_min = float(np.min(pcs_values))
    pcs_max = float(np.max(pcs_values))

    if plot_90:
        theta_range = theta_values[theta_values <= np.pi / 2]
        ax.set_position([0.2, 0.1, 0.4, 0.8])
        ax.set_thetamax(90)
        ax.set_xticks([0, np.pi / 12, np.pi / 6, np.pi / 4, np.pi / 3, 5 * np.pi / 12, np.pi / 2])
        ax.set_xticklabels(["0°", "15°", "30°", "45°", "60°", "75°", "90°"], fontsize=plot_tick)
        bbox = (1.3, 0.5)
    else:
        theta_range = theta_values
        ax.set_position([0.0, 0.1, 0.8, 0.8])
        ax.set_thetamax(180)
        ax.set_xticks([0, np.pi / 6, np.pi / 3, np.pi / 2, 2 * np.pi / 3, 5 * np.pi / 6, np.pi])
        ax.set_xticklabels(["0°", "30°", "60°", "90°", "120°", "150°", "180°"], fontsize=plot_tick)
        bbox = (0.9, 0.5)

    # PCS contour lines
    for pcs_value in pcs_values:
        rvals = calculate_r(pcs_value, theta_range, tensor)

        if np.isclose(pcs_value, 0):
            color = "white"
        elif pcs_value > 0:
            intensity = max(0, 1 - pcs_value / pcs_max)
            color = (1, intensity, intensity)
        else:
            intensity = max(0, 1 + pcs_value / abs(pcs_min))
            color = (intensity, intensity, 1)

        rvals_plot = np.where(np.isfinite(rvals), rvals, 0.0)

        if plot_90:
            mirrored_theta = np.pi - theta_range
            ax.plot(
                np.concatenate([theta_range, mirrored_theta]),
                np.concatenate([rvals_plot, rvals_plot]),
                color=color,
                label=f"{pcs_value: .1f}",
            )
        else:
            ax.plot(theta_range, rvals_plot, color=color, label=f"{pcs_value: .1f}")

    # Magic angle lines — distinct from grid (gray, thicker)
    magic_angle = np.arccos(1.0 / np.sqrt(3))  # ~54.74 deg
    for ma_ang in [magic_angle, np.pi - magic_angle]:
        if plot_90 and ma_ang > np.pi / 2:
            continue
        ax.axvline(x=ma_ang, color="#BCCBD8", linewidth=1.2, linestyle="--", alpha=0.75)

    # Options from state
    use_radii_scale = bool(state.get("atom_scale_var").get()) if state.get("atom_scale_var") is not None else False
    show_bonds      = bool(state.get("show_bonds_var").get()) if state.get("show_bonds_var") is not None else False
    try:
        atom_scale = float(state["atom_scale_entry"].get()) if "atom_scale_entry" in state else 1.0
    except Exception:
        atom_scale = 1.0
    try:
        bond_width = float(state["bond_width_entry"].get()) if "bond_width_entry" in state else 0.9
    except Exception:
        bond_width = 0.9
    try:
        bond_tol = float(state["bond_tol_entry"].get()) if "bond_tol_entry" in state else 0.03
    except Exception:
        bond_tol = 0.03

    polar_data, rotated_coords, ids, ref_polar = _polar_geometry(state, polar_data, rotated_coords)
    bond_segments = []
    moving_markers = []

    # Bond drawing
    # - Bond detection still uses real 3D distances from rotated_coords.
    # - The color-splitting midpoint is computed in the displayed 2D polar plane,
    #   so the midpoint lies visually on the A-B line in the polar plot.
    if show_bonds and polar_data and rotated_coords and len(rotated_coords) == len(polar_data):
        n_pd = len(polar_data)
        coords = np.array(rotated_coords)  # shape (n, 3)

        def _fold_theta_for_plot(theta):
            """Map theta to the displayed angular range."""
            if plot_90 and theta > np.pi / 2:
                return np.pi - theta
            return theta

        def _polar_to_plot_xy(theta, r):
            """
            Convert displayed polar data to a 2D plotting-plane coordinate.

            The PCS polar plot uses:
            - theta zero at North
            - theta direction clockwise

            Therefore:
            x = r * sin(theta)
            y = r * cos(theta)
            """
            x = r * np.sin(theta)
            y = r * np.cos(theta)
            return x, y

        def _plot_xy_to_polar(x, y):
            """
            Convert 2D plotting-plane coordinate back to polar data coordinates.
            This gives a midpoint that lies on the visual A-B line.
            """
            r = float(np.hypot(x, y))
            if r < 1e-10:
                return None, None

            theta = float(np.arctan2(x, y))

            # Keep theta in the visible positive angular domain.
            if theta < 0:
                theta += 2 * np.pi

            if plot_90:
                # After folding, the intended displayed range is 0–90°.
                # Numerical safety only; normally midpoint should already be in range.
                theta = min(max(theta, 0.0), np.pi / 2)
            else:
                # The intended displayed range is 0–180°.
                theta = min(max(theta, 0.0), np.pi)

            return theta, r

        for i in range(n_pd):
            atom_i, r_i, theta_i = polar_data[i]
            th_i = _fold_theta_for_plot(theta_i)
            rad_i = covalent_radii.get(atom_i, covalent_radii["default"])

            for j in range(i + 1, n_pd):
                atom_j, r_j, theta_j = polar_data[j]
                th_j = _fold_theta_for_plot(theta_j)
                rad_j = covalent_radii.get(atom_j, covalent_radii["default"])

                # Keep bond detection chemically/geometrically based on 3D distance.
                dist3d = float(np.linalg.norm(coords[i] - coords[j]))

                if dist3d <= (rad_i + rad_j) * (1.0 + bond_tol):
                    # Midpoint in the displayed 2D polar plotting plane, not in 3D.
                    x_i, y_i = _polar_to_plot_xy(th_i, r_i)
                    x_j, y_j = _polar_to_plot_xy(th_j, r_j)

                    x_mid = 0.5 * (x_i + x_j)
                    y_mid = 0.5 * (y_i + y_j)

                    th_mid, r_mid = _plot_xy_to_polar(x_mid, y_mid)
                    if th_mid is None:
                        continue

                    left, = ax.plot(
                        [th_i, th_mid],
                        [r_i, r_mid],
                        color=get_cpk_color(atom_i),
                        linewidth=bond_width,
                        alpha=0.7,
                        zorder=2,
                    )
                    right, = ax.plot(
                        [th_mid, th_j],
                        [r_mid, r_j],
                        color=get_cpk_color(atom_j),
                        linewidth=bond_width,
                        alpha=0.7,
                        zorder=2,
                    )
                    bond_segments.append((i, j, left, right))

    # PCS_PATCH_TORSIONAL_ENSEMBLE_PHASE3
    # PCS_PATCH_TORSIONAL_ENSEMBLE_PHASE4
    # Optional reference-structure overlay for enabled torsional fragments.
    # Reference positions are filled element-coloured markers; averaged positions
    # below are hollow markers of the same element colour.
    if ref_polar:
        for ref_index, (ref_atom, rr, th) in enumerate(ref_polar):
            th_plot = np.pi - th if (plot_90 and th > np.pi / 2) else th
            pt = ax.scatter(
                [th_plot],
                [rr],
                s=16,
                facecolors=get_cpk_color(ref_atom),
                edgecolors=get_cpk_color(ref_atom),
                linewidths=0.6,
                alpha=0.72,
                marker="o",
                zorder=3.5,
            )

            moving_markers.append((pt, ref_index, True))

    click_pairs = []

    selected_ref = ensure_selection_hub(state).context.primary_ref_id

    pseudo_ref_ids = state.get("symavg_pseudo_ref_ids", None)
    if pseudo_ref_ids is None:
        pseudo_ref_ids = set()
    else:
        pseudo_ref_ids = set(pseudo_ref_ids)

    torsion_var = state.get("torsion_avg_enabled_var")
    torsion_enabled = bool(torsion_var.get()) if torsion_var is not None else False
    torsion_avg_ref_ids = set()
    if torsion_enabled:
        for group in (state.get("torsion_avg_groups", []) or []):
            if bool(group.get("enabled", True)):
                torsion_avg_ref_ids.update(int(r) for r in group.get("rotating_atoms", ()))

    # Base scatter sizes
    BASE_SIZE = 15
    BASE_SIZE_PSEUDO = 30

    if polar_data:
        n = min(len(polar_data), len(ids))

        for i in range(n):
            atom, r, theta = polar_data[i]
            ref_id = ids[i]

            if plot_90 and theta > np.pi / 2:
                theta = np.pi - theta

            is_pseudo = ref_id in pseudo_ref_ids
            is_avg = (ref_id in torsion_avg_ref_ids) and not is_pseudo

            marker = "x" if is_pseudo else "o"
            lw = 1.4 if is_pseudo else (1.25 if is_avg else 0.8)

            # Atom size: radii-proportional or fixed
            if use_radii_scale and not is_pseudo:
                rad = covalent_radii.get(atom, covalent_radii["default"])
                ref_rad = covalent_radii.get("C", 0.76)
                size = BASE_SIZE * (rad / ref_rad) ** 2 * atom_scale
            else:
                size = (BASE_SIZE_PSEUDO if is_pseudo else BASE_SIZE) * atom_scale
            if is_avg:
                size *= 1.18

            is_selected = (selected_ref is not None and ref_id == selected_ref)
            point_color = get_cpk_color(atom)
            if is_pseudo:
                scatter_kwargs = dict(
                    color=point_color,
                    zorder=7 if is_selected else 6,
                    s=(size * 2.2) if is_selected else size,
                    marker="x",
                    linewidths=lw,
                )
            elif is_avg:
                scatter_kwargs = dict(
                    facecolors="none",
                    edgecolors=point_color,
                    zorder=7 if is_selected else 6,
                    s=(size * 1.35) if is_selected else size,
                    marker="o",
                    linewidths=lw,
                )
            else:
                scatter_kwargs = dict(
                    color=point_color,
                    zorder=7 if is_selected else 5,
                    s=(size * 2.2) if is_selected else size,
                    marker="o",
                    linewidths=lw,
                )

            pt = ax.scatter(theta, r, **scatter_kwargs)
            moving_markers.append((pt, i, False))
            # Selection remains a separate yellow ring so averaged markers keep
            # their element-coloured outline.
            if is_selected and marker != "x":
                ring = ax.scatter(
                    theta,
                    r,
                    s=size * 3.2,
                    facecolors="none",
                    edgecolors="yellow",
                    linewidths=1.6,
                    zorder=8,
                )
                moving_markers.append((ring, i, False))
            click_pairs.append((pt, ref_id))

    entry = state.get("plot_radius_entry")
    try:
        limit = float(entry.get()) if entry is not None else 10.0
    except (ValueError, TypeError):
        limit = 10.0
    if not np.isfinite(limit) or limit <= 0:
        limit = 10.0
    r_ticks = np.linspace(0, limit, 6)
    ax.set_yticks(r_ticks)
    ax.set_yticklabels([f"{r:g} Å" for r in r_ticks])
    ax.tick_params(axis="y", labelsize=plot_tick)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, limit)
    ax.set_thetamax(90 if plot_90 else 180)

    leg = ax.legend(
        fontsize=plot_legend,
        bbox_to_anchor=bbox,
        loc="center left",
        ncol=2,
        frameon=False,
        handletextpad=0.8,
        labelspacing=0.5,
        columnspacing=1.0,
        borderpad=0,
        borderaxespad=0.5,
        handlelength=1.0,
        handleheight=1.0,
    )
    leg.set_title("PCS legend (ppm)", prop={"size": plot_legend, "weight": "bold"})
    ax.add_artist(leg)

    # Dynamic averaging legend: show only representations that are actually
    # present.  Reference appears only when a keep-reference/original option is ON.
    visible_ids = set(ids[:len(polar_data)]) if polar_data else set()
    avg_visible = bool(visible_ids & torsion_avg_ref_ids)
    visible_pseudo_labels = [
        str(polar_data[i][0])
        for i in range(min(len(polar_data or []), len(ids)))
        if ids[i] in pseudo_ref_ids
    ]
    ch3_visible = any(_symavg_kind(lbl) == "ch3" for lbl in visible_pseudo_labels)
    cf3_visible = any(_symavg_kind(lbl) == "cf3" for lbl in visible_pseudo_labels)

    keep_local_var = state.get("symavg_keep_original_var")
    keep_local = bool(keep_local_var.get()) if keep_local_var is not None else False
    keep_rot_var = state.get("torsion_avg_keep_reference_var")
    keep_rot = bool(keep_rot_var.get()) if keep_rot_var is not None else False
    reference_visible = bool(ref_polar) or (keep_local and (ch3_visible or cf3_visible))

    avg_handles = []
    if reference_visible:
        avg_handles.append(Line2D([], [], marker="o", linestyle="None",
                                  markerfacecolor="0.35", markeredgecolor="0.35",
                                  markersize=5.5, label="Reference"))
    if avg_visible:
        avg_handles.append(Line2D([], [], marker="o", linestyle="None",
                                  markerfacecolor="none", markeredgecolor="0.35",
                                  markeredgewidth=1.2, markersize=6.0, label="Ensemble avg"))
    if ch3_visible:
        avg_handles.append(Line2D([], [], marker="x", linestyle="None",
                                  color=SYMAVG_CH3_COLOR, markeredgewidth=1.4,
                                  markersize=6.0, label="CH₃ avg"))
    if cf3_visible:
        avg_handles.append(Line2D([], [], marker="x", linestyle="None",
                                  color=SYMAVG_CF3_COLOR, markeredgewidth=1.4,
                                  markersize=6.0, label="CF₃ avg"))

    if avg_handles:
        compact = not plot_90 and len(avg_handles) == 4
        legend_scale = 0.85 if compact else 1.0
        legend_size = plot_legend * legend_scale
        legend_y = 0.0 if plot_90 else (-0.12 if compact else -0.1)
        avg_leg = ax.legend(
            handles=avg_handles,
            markerscale=legend_scale,
            fontsize=legend_size,
            loc="upper center" if plot_90 else "lower center",
            bbox_to_anchor=(0.75, legend_y),
            frameon=True,
            framealpha=0.85,
            handletextpad=0.6,
            labelspacing=0.5 if compact else 0.4,
            borderpad=0.4,
            borderaxespad=0.7 if plot_90 else 0.3,
        )
        avg_leg.set_title(
            "Averaging",
            prop={"size": legend_size, "weight": "bold"}
        )

    # Disconnect previous click handler for this specific figure
    if store_click_key:
        old_cid = state.get(store_click_key)
        if old_cid is not None:
            try:
                fig.canvas.mpl_disconnect(old_cid)
            except Exception:
                pass
            state[store_click_key] = None

    from ui.ensemble_overlay_plot import draw_overlay
    from ui.rotation_artists import RotationArtists
    before_overlay = set(ax.get_children())
    pick_overlay = draw_overlay(state, ax, "polar")
    moving = RotationArtists(ax, [pt for pt, _, _ in moving_markers] +
                             [line for _, _, left, right in bond_segments for line in (left, right)])
    moving.overlay = [a for a in ax.get_children() if a not in before_overlay]
    moving.artists.extend(moving.overlay)

    batches = []
    sticks = None
    edges = np.asarray([(i, j) for i, j, _, _ in bond_segments], dtype=int)
    def rotate(polar, coords):
        nonlocal sticks
        current, _, current_ids, reference = _polar_geometry(state, polar, coords)
        if tuple(current_ids) != tuple(ids) or len(reference) != len(ref_polar):
            return False
        def points(rows):
            xy = np.array([(theta, radius) for _, radius, theta in rows]).reshape(-1, 2)
            if plot_90:
                xy[:, 0] = np.minimum(xy[:, 0], np.pi - xy[:, 0])
            return xy
        pos = points(current or [])
        ref_pos = points(reference)
        if moving_markers and not batches:
            groups = {}
            for artist, i, original in moving_markers:
                path = artist.get_paths()[0]
                key = (original, artist.get_zorder(), path.vertices.tobytes(),
                       len(artist.get_facecolors()) > 0, artist.get_alpha())
                groups.setdefault(key, []).append((i, artist))
                artist.set_visible(False)
                moving.artists.remove(artist)
            for (original, z, _, filled, alpha), group in groups.items():
                indices, pts = zip(*group)
                batch = ax.scatter([], [], zorder=z, alpha=alpha)
                batch.set_paths(pts[0].get_paths())
                batch.set_sizes([pt.get_sizes()[0] for pt in pts])
                batch.set_linewidths([pt.get_linewidths()[0] for pt in pts])
                batch.set_facecolors([pt.get_facecolors()[0] for pt in pts] if filled else "none")
                batch.set_edgecolors([pt.get_edgecolors()[0] for pt in pts])
                batches.append((batch, list(indices), original))
                moving.artists.append(batch)
        for batch, indices, original in batches:
            batch.set_offsets((ref_pos if original else pos)[indices])
        if edges.size:
            if sticks is None:
                from matplotlib.collections import LineCollection
                lines = [line for _, _, left, right in bond_segments for line in (left, right)]
                sticks = LineCollection([], colors=[line.get_color() for line in lines],
                                        linewidths=bond_width, alpha=.7, zorder=2)
                ax.add_collection(sticks, autolim=False)
                for line in lines:
                    line.set_visible(False)
                    moving.artists.remove(line)
                moving.artists.append(sticks)
            theta, radius = pos.T
            xy = np.column_stack((radius*np.sin(theta), radius*np.cos(theta)))
            x, y = xy[edges].mean(axis=1).T
            mid = np.column_stack((np.arctan2(x, y), np.hypot(x, y)))
            halves = np.stack((pos[edges[:, 0]], mid, mid, pos[edges[:, 1]]), axis=1)
            sticks.set_segments(halves.reshape(-1, 2, 2))
        if pick_overlay and not pick_overlay.rotate():
            return False
        moving.paint()
        return True
    fig._rotate_polar = rotate
    def on_click(event):
        if pick_overlay and pick_overlay(event):
            return
        if event.inaxes != ax:
            return
        if batches:
            for batch, indices, original in batches:
                if original:
                    continue
                hit, info = batch.contains(event)
                if hit:
                    publish_ref_selection(state, [ids[indices[info["ind"][0]]]], source="pcs_polar")
                    break
            return
        for artist, ref_id in click_pairs:
            contains, _ = artist.contains(event)
            if contains:
                publish_ref_selection(
                    state,
                    [ref_id],
                    source="pcs_polar",
                )
                break

    if store_click_key:
        state[store_click_key] = fig.canvas.mpl_connect("button_press_event", on_click)

    canvas.draw_idle()


def plot_graph(state, pcs_values, theta_values, tensor, polar_data=None, rotated_coords=None):
    """
    Draw the embedded PCS plot and, if open, the popup PCS plot as well.

    rotated_coords is required for 3D-distance-based bond detection.
    Some redraw paths, such as table selection or atom highlighting, call this
    function without rotated_coords. In that case, reuse the last valid
    rotated coordinates so that visible bonds do not disappear after redraw.
    """
    if rotated_coords is not None:
        state["_pcs_last_rotated_coords"] = rotated_coords
    elif state.get("atom_data"):
        rotated_coords = state.get("_pcs_last_rotated_coords")
    else:
        state["_pcs_last_rotated_coords"] = None

    # Main embedded PCS plot
    _draw_single_pcs_plot(
        fig=state.get("pcs_figure"),
        canvas=state.get("pcs_canvas"),
        state=state,
        pcs_values=pcs_values,
        theta_values=theta_values,
        tensor=tensor,
        polar_data=polar_data,
        rotated_coords=rotated_coords,
        store_click_key="pcs_click_cid",
    )

    # Popup PCS plot (same rendering)
    _draw_single_pcs_plot(
        fig=state.get("pcs_figure_popup"),
        canvas=state.get("pcs_canvas_popup"),
        state=state,
        pcs_values=pcs_values,
        theta_values=theta_values,
        tensor=tensor,
        polar_data=polar_data,
        rotated_coords=rotated_coords,
        store_click_key="pcs_popup_click_cid",
    )


def update_figsize(state):
    canvas = state.get("pcs_canvas")
    fig = state.get("pcs_figure")

    if canvas is None or fig is None:
        return

    canvas_widget = canvas.get_tk_widget()
    parent = canvas_widget.master
    canvas_widget.destroy()

    if state["plot_90_var"].get():
        fig.set_size_inches(4, 2, forward=True)
    else:
        fig.set_size_inches(4, 4, forward=True)

    state["pcs_canvas"] = state["FigureCanvas"](fig, master=parent)
    state["pcs_canvas"].get_tk_widget().pack(fill=state["tk"].BOTH, expand=True)
    state["pcs_click_cid"] = None
