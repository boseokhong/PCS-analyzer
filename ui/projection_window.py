# ui/projection_window.py

import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from logic.ensemble_view import displayed_frames
from logic.selection_context import ensure_selection_hub, publish_ref_selection
from logic.chem_constants import CPK_COLORS
from logic.pcs_forward_api import PCSTensor
from logic.pcs_forward_model import PCSForwardEngine
from logic.pcs_prediction_model import (
    get_prediction_model,
    prediction_uses_rhombic_term,
)
from ui.document_integrations import active_document_title
from ui.theme_palette import presentation_palette, theme_id


_PCS_PROJECTION_ENGINE = PCSForwardEngine()


def atom_projection_angles(coords):
    radius = np.maximum(np.linalg.norm(coords, axis=1), 1e-6)
    return np.arctan2(coords[:, 1], coords[:, 0]), np.arccos(np.clip(coords[:, 2] / radius, -1., 1.))


def style_geometry_axes(ax, window, fonts):
    palette = presentation_palette(theme_id(window))
    ax.figure.set_facecolor(palette["surface"])
    ax.set_facecolor(palette["field"])
    axes = [ax.xaxis, ax.yaxis]
    if hasattr(ax, "zaxis"):
        axes.append(ax.zaxis)
    for axis in axes:
        axis.label.set(color=palette["text"], fontsize=fonts.get("plot_label", 9))
        axis.set_tick_params(colors=palette["text"], labelsize=fonts.get("plot_tick", 8))
        if hasattr(axis, "pane"):
            axis.pane.set_facecolor(palette["field"])
    for spine in ax.spines.values():
        spine.set_edgecolor(palette["edge"])
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False,
              labelcolor=palette["text"], fontsize=fonts.get("plot_legend", 8))


class GeometryProjection:
    """Geometry-only projection of an open comparison, in its display axes."""

    def __init__(self, comparison):
        from matplotlib.figure import Figure
        self.comparison = comparison
        self.window = tk.Toplevel(comparison.window)
        self.window.title(f"Projection Viewer — {comparison.window.title()}")
        self.mode = tk.StringVar(self.window, value="φ / cos(θ)")
        bar = ttk.Frame(self.window, padding=6)
        bar.pack(fill="x")
        ttk.Label(bar, text="Projection").pack(side="left", padx=(0, 6))
        box = ttk.Combobox(bar, textvariable=self.mode, values=("φ / cos(θ)", "Mollweide"),
                           state="readonly", width=14)
        box.pack(side="left")
        box.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        self.ref_label = ttk.Label(bar, padding=(8, 0))
        self.ref_label.pack(side="left")
        self.figure = Figure(figsize=(6, 4), layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.window)
        NavigationToolbar2Tk(self.canvas, self.window)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self.pick)
        self.refresh()

    def refresh(self):
        model = self.comparison
        self.figure.clear()
        spherical = self.mode.get() == "Mollweide"
        ax = self.figure.add_subplot(projection="mollweide" if spherical else None)
        self.targets = {}
        self.rings = []
        for geometry, label, color in zip(model.data, model.labels, model.colors):
            coords = geometry.coordinates - geometry.metal
            valid = np.linalg.norm(coords, axis=1) > 1e-6
            refs = np.asarray(geometry.ref_ids)[valid]
            phi, theta = atom_projection_angles(coords[valid])
            y = np.pi / 2 - theta if spherical else np.cos(theta)
            artist = ax.scatter(phi, y, color=color, s=22, label=label)
            self.targets[artist] = refs
        if not spherical:
            ax.set(xlim=(-np.pi, np.pi), ylim=(-1.05, 1.05), xlabel="φ [rad]", ylabel="cos(θ)")
        ax.grid(True, alpha=.3)
        style_geometry_axes(ax, self.window, model.fonts)
        self.highlight()

    def highlight(self):
        model = self.comparison
        self.ref_label.configure(text=f"Metal-relative directions · {model.ref_text()}")
        for ring in self.rings:
            ring.remove()
        self.rings.clear()
        for (artist, refs), color in zip(self.targets.items(), model.colors):
            points = artist.get_offsets()[refs == model.selected_ref]
            if len(points):
                ring = artist.axes.scatter(*points.T, s=95, edgecolors=color, facecolors="none", linewidths=2)
                self.rings.append(ring)
        self.canvas.draw_idle()

    def pick(self, event):
        if event.button != 1 or not event.inaxes or self.canvas.toolbar.mode:
            return
        nearest = None
        for artist, refs in self.targets.items():
            if len(refs):
                pixels = artist.get_offset_transform().transform(artist.get_offsets())
                distances = np.linalg.norm(pixels - (event.x, event.y), axis=1)
                i = int(distances.argmin())
                candidate = (distances[i], int(refs[i]))
                if nearest is None or candidate < nearest:
                    nearest = candidate
        if nearest is not None and nearest[0] <= 8:
            self.comparison.select_ref(nearest[1])


def open_projection_window(state, *, comparison=None):
    """
    Open or focus the integrated projection viewer.
    This viewer supports both phi/cos(theta) and Mollweide projections.
    """
    if comparison is not None:
        return GeometryProjection(comparison)
    root = state["root"]
    win = state.get("projection_popup")

    if win is not None:
        try:
            if win.winfo_exists():
                win.lift()
                win.focus_force()
                return
        except Exception:
            pass

    win = tk.Toplevel(root)
    win.title(active_document_title(state, "Projection"))
    win.geometry("980x600")

    outer = ttk.Frame(win)
    outer.pack(fill=tk.BOTH, expand=True)

    state["projection_fonts"] = state.get("fonts", {}) or getattr(root, "_app_fonts", {}) or {}

    control = ttk.Frame(outer)
    control.pack(fill=tk.X, padx=8, pady=8)

    ttk.Label(control, text="Projection mode:").pack(side=tk.LEFT)

    mode_var = tk.StringVar(value="φ / cos(θ)")
    state["projection_mode_var"] = mode_var

    mode_box = ttk.Combobox(
        control,
        textvariable=mode_var,
        values=["φ / cos(θ)", "Mollweide"],
        state="readonly",
        width=18,
    )
    mode_box.pack(side=tk.LEFT, padx=(6, 10))

    ttk.Label(control, text="Fixed r [Å]:").pack(side=tk.LEFT)

    r_var = tk.StringVar(value="10.0")
    state["projection_r_var"] = r_var
    r_entry = ttk.Entry(control, textvariable=r_var, width=8)
    r_entry.pack(side=tk.LEFT, padx=(6, 10))

    from ui.atom_display import add_scope_button
    add_scope_button(control, state)
    show_atoms_var = tk.BooleanVar(value=True)
    state["projection_show_atoms_var"] = show_atoms_var
    ttk.Checkbutton(
        control,
        text="Show atoms",
        variable=show_atoms_var,
        command=lambda: _draw_projection_plot(state),
    ).pack(side=tk.LEFT, padx=(0, 10))

    show_h_var = tk.BooleanVar(value=True)
    state["projection_show_h_var"] = show_h_var
    ttk.Checkbutton(
        control,
        text="Show H",
        variable=show_h_var,
        command=lambda: _draw_projection_plot(state),
    ).pack(side=tk.LEFT, padx=(0, 10))

    ttk.Button(
        control,
        text="⟳ Refresh",
        command=lambda: _draw_projection_plot(state),
    ).pack(side=tk.RIGHT, padx=(6, 0))

    ttk.Button(
        control,
        text="💾 Export Figure",
        command=lambda: _export_projection_figure(state),
    ).pack(side=tk.RIGHT)

    fig_frame = ttk.Frame(outer)
    fig_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

    fig = plt.Figure(figsize=(7, 6), dpi=120)
    canvas = FigureCanvasTkAgg(fig, master=fig_frame)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    toolbar = NavigationToolbar2Tk(canvas, fig_frame)
    toolbar.update()

    state["projection_popup"] = win
    state["projection_figure"] = fig
    state["projection_canvas"] = canvas

    mode_box.bind("<<ComboboxSelected>>", lambda e: _draw_projection_plot(state))
    r_entry.bind("<Return>", lambda e: _draw_projection_plot(state))
    r_entry.bind("<FocusOut>", lambda e: _draw_projection_plot(state))

    hub = ensure_selection_hub(state)
    def selection_changed(context):
        highlight = state.get("projection_highlight")
        if highlight:
            highlight(context.primary_ref_id)
    token = hub.subscribe(selection_changed)

    def _on_close():
        hub.unsubscribe(token)
        state.pop("projection_highlight", None)
        try:
            win.destroy()
        finally:
            state["projection_popup"] = None
            state["projection_figure"] = None
            state["projection_canvas"] = None
            state["projection_mode_var"] = None
            state["projection_r_var"] = None
            state["projection_show_atoms_var"] = None
            state["projection_show_h_var"] = None
            state["projection_click_cid"] = None

    win.protocol("WM_DELETE_WINDOW", _on_close)

    _draw_projection_plot(state)


def _get_projection_tensor(state):
    """
    Return active-model axial and effective rhombic values in 1e-32 m^3.
    """
    try:
        dchi_ax = float(state["tensor_entry"].get() or 1.0)
    except Exception:
        dchi_ax = 1.0

    try:
        dchi_rh = float(state.get("rh_dchi_rh", 0.0) or 0.0)
    except Exception:
        dchi_rh = 0.0

    if not prediction_uses_rhombic_term(
        get_prediction_model(state),
        rhombic_enabled=bool(state.get("rh_calc_enabled", False)),
    ):
        dchi_rh = 0.0
    return dchi_ax, dchi_rh


def _get_projection_coords(state):
    """
    Return rotated coordinates, display labels, and ref_ids using the current app state.
    This uses the same filtered and rotated coordinates as the main PCS view.
    """
    fn = state.get("filter_atoms")
    if fn is None:
        return None, None, None

    if not state.get("atom_data"):
        return None, None, None

    if state.get("atom_display_mode", "Full frame") != "Full frame":
        from logic.atom_display import scoped_polar_data
        polar, coords, refs, _ = scoped_polar_data(state)
        if not refs:
            return None, None, None
        return np.asarray(coords), [row[0] for row in polar], refs

    try:
        polar_data, rotated_sel = fn(state)
    except Exception:
        return None, None, None

    if not rotated_sel:
        return None, None, None

    coords = np.array([[x, y, z] for x, y, z in rotated_sel], dtype=float)
    labels = [row[0] for row in polar_data]
    ref_ids = list(state.get("current_selected_ids", []) or [])

    n = min(len(coords), len(labels), len(ref_ids))
    if n == 0:
        return None, None, None

    return coords[:n], labels[:n], ref_ids[:n]


def _pcs_from_grid(gax, grh, dchi_ax, dchi_rh):
    """
    Compute PCS values on a projection grid through the canonical engine.

    The projection owns its established spherical grid geometry; the engine
    owns tensor enable semantics, units, and PCS numerical evaluation.
    """
    gax_values, grh_values = np.broadcast_arrays(
        np.asarray(gax, dtype=float),
        np.asarray(grh, dtype=float),
    )
    tensor = PCSTensor(dchi_ax=float(dchi_ax), dchi_rh=float(dchi_rh), rhombic_enabled=True)
    values = _PCS_PROJECTION_ENGINE.predict_factor_array(tensor, gax_values, grh_values)
    return float(values) if values.ndim == 0 else values


def _get_atom_color(label):
    """
    Resolve a display color from an atom label.
    Supports labels such as H, C, Cl, Br, N1, C12, etc.
    """
    if not label:
        return CPK_COLORS["default"]

    if len(label) >= 2 and label[:2] in CPK_COLORS:
        return CPK_COLORS[label[:2]]

    return CPK_COLORS.get(label[0], CPK_COLORS["default"])


def _nice_levels(vlim):
    """
    Return visually nice contour levels with human-friendly spacing.
    """
    if vlim <= 0:
        return np.array([-1.0, 1.0])

    candidates = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20]
    step = next((c for c in candidates if vlim / c <= 6), 20)

    levels = np.arange(-vlim, vlim + step * 0.1, step)
    levels = levels[np.abs(levels) > step * 0.01]

    if len(levels) < 2:
        levels = np.array([-step, step], dtype=float)

    return levels


def _projection_background(fig, mode, r_fixed, dchi_ax, dchi_rh, plot_title, plot_label, plot_tick):
    n_theta, n_phi = 180, 360
    theta_grid = np.linspace(1e-3, np.pi - 1e-3, n_theta)
    phi_grid = np.linspace(-np.pi, np.pi, n_phi)

    TH, PH = np.meshgrid(theta_grid, phi_grid)
    cos2 = np.cos(TH) ** 2
    sin2 = 1.0 - cos2

    gax = (3.0 * cos2 - 1.0) / (r_fixed ** 3)
    grh = 1.5 * sin2 * np.cos(2.0 * PH) / (r_fixed ** 3)
    pcs_map = _pcs_from_grid(gax, grh, dchi_ax, dchi_rh)

    vlim = max(
        abs(float(np.nanpercentile(pcs_map, 2))),
        abs(float(np.nanpercentile(pcs_map, 98))),
        0.01,
    )

    if mode == "φ / cos(θ)":
        cos_theta = np.cos(theta_grid)

        # Fixed square-style layout similar to the original integrated code
        ax = fig.add_axes([0.10, 0.10, 0.72, 0.82])

        cf = ax.contourf(
            phi_grid,
            cos_theta,
            pcs_map.T,
            levels=60,
            cmap="RdBu_r",
            vmin=-vlim,
            vmax=vlim,
        )
        ax.contour(
            phi_grid,
            cos_theta,
            pcs_map.T,
            levels=_nice_levels(vlim),
            colors="white",
            linewidths=0.5,
            alpha=0.5,
        )

        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("φ [rad]", fontsize=plot_label)
        ax.set_ylabel(r"$\cos\theta$", fontsize=plot_label)
        ax.set_xlim(-np.pi, np.pi)
        ax.set_ylim(-1.0, 1.0)
        ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        ax.set_xticklabels(["−π", "−π/2", "0", "π/2", "π"], fontsize=plot_tick)
        ax.axhline(0, color="gray", lw=0.5, ls="--", alpha=0.4)
        ax.axvline(0, color="gray", lw=0.5, ls="--", alpha=0.4)
        ax.tick_params(labelsize=plot_tick)
        ax.set_title(
            rf"$\phi$ / $\cos\theta$ projection   r={r_fixed:.2f} Å   "
            rf"$\Delta\chi_{{ax}}$={dchi_ax:+.2f}   "
            rf"$\Delta\chi_{{rh}}$={dchi_rh:+.2f}",
            fontsize=plot_label,
        )

        cax = fig.add_axes([0.85, 0.10, 0.03, 0.82])
        cb = fig.colorbar(cf, cax=cax)
        cb.set_label("PCS (ppm)", fontsize=plot_tick)
        cb.ax.tick_params(labelsize=plot_tick)

    else:
        lat = np.pi / 2.0 - TH

        ax = fig.add_subplot(111, projection="mollweide")
        cf = ax.contourf(
            PH,
            lat,
            pcs_map,
            levels=60,
            cmap="RdBu_r",
            vmin=-vlim,
            vmax=vlim,
        )
        ax.contour(
            PH,
            lat,
            pcs_map,
            levels=_nice_levels(vlim),
            colors="white",
            linewidths=0.5,
            alpha=0.5,
        )

        ax.set_xlabel("φ [rad]", fontsize=plot_tick)
        ax.set_ylabel(r"$\frac{\pi}{2}-\theta$ [rad]", fontsize=plot_tick)
        ax.grid(True, alpha=0.3)
        ax.set_title(
            rf"Mollweide projection   r={r_fixed:.2f} Å   "
            rf"$\Delta\chi_{{ax}}$={dchi_ax:+.2f}   "
            rf"$\Delta\chi_{{rh}}$={dchi_rh:+.2f}",
            fontsize=plot_label,
        )

        cb = fig.colorbar(cf, ax=ax, fraction=0.025, pad=0.05)
        cb.set_label("PCS (ppm)", fontsize=plot_tick)
        cb.ax.tick_params(labelsize=plot_tick)

    return ax


def _draw_projection_plot(state):
    fig = state.get("projection_figure")
    canvas = state.get("projection_canvas")
    if fig is None or canvas is None:
        return

    old_cid = state.pop("projection_click_cid", None)
    if old_cid is not None:
        fig.canvas.mpl_disconnect(old_cid)
    win = state.get("projection_popup")
    try:
        if win is not None and win.winfo_exists():
            win.title(active_document_title(state, "Projection"))
    except Exception:
        pass
    fonts = state.get("projection_fonts", {}) or state.get("fonts", {}) or {}
    plot_title = fonts.get("plot_title", 10)
    plot_label = fonts.get("plot_label", 9)
    plot_tick = fonts.get("plot_tick", 8)
    plot_legend = fonts.get("plot_legend", 8)
    state.pop("projection_highlight", None)

    if not state.get("atom_data"):
        fig._projection_background = None
        fig.clear()
        ax = fig.add_subplot(111)
        ax.text(
            0.5,
            0.5,
            "No structure loaded.",
            transform=ax.transAxes,
            ha="center",
            va="center",
        )
        ax.set_axis_off()
        state["projection_click_cid"] = None
        canvas.draw_idle()
        return

    mode_var = state.get("projection_mode_var")
    r_var = state.get("projection_r_var")
    show_atoms_var = state.get("projection_show_atoms_var")
    show_h_var = state.get("projection_show_h_var")

    mode = mode_var.get() if mode_var is not None else "φ / cos(θ)"

    try:
        r_fixed = float(r_var.get()) if r_var is not None else 10.0
        if r_fixed <= 0:
            r_fixed = 10.0
    except Exception:
        r_fixed = 10.0

    show_atoms = bool(show_atoms_var.get()) if show_atoms_var is not None else True
    show_h = bool(show_h_var.get()) if show_h_var is not None else True

    dchi_ax, dchi_rh = _get_projection_tensor(state)

    key = (mode, r_fixed, dchi_ax, dchi_rh, plot_title, plot_label, plot_tick)
    previous = getattr(fig, "_projection_background", None)
    if previous and previous[0] == key and previous[1] in fig.axes:
        _, ax, overlays = previous
        for artist in overlays:
            artist.remove()
    else:
        fig.clear()
        ax = _projection_background(fig, mode, r_fixed, dchi_ax, dchi_rh, plot_title, plot_label, plot_tick)
    overlays = []
    fig._projection_background = (key, ax, overlays)

    markers = []
    if show_atoms:
        frames = displayed_frames(state)
        if not frames:
            coords, labels, refs = _get_projection_coords(state)
            if coords is not None:
                frames = [dict(coords=coords, labels=labels, ref_ids=refs)]
        for frame in frames:
            ids = np.asarray(frame["ref_ids"], dtype=int)
            xyz = np.asarray(frame["coords"])
            elements = frame.get("elements", frame["labels"])
            visible = np.array([show_h or not label.startswith("H") for label in frame["labels"]], dtype=bool)
            if "number" in frame:
                visible = np.array([show_h or str(el).strip().upper() != "H" for el in elements], dtype=bool)
                visible &= np.linalg.norm(xyz, axis=1) > 1e-8
            if not np.any(visible):
                continue
            phi, theta = atom_projection_angles(xyz[visible])
            ordinate = np.cos(theta) if mode == "φ / cos(θ)" else np.pi / 2 - theta
            points = np.column_stack((phi, ordinate))
            color = frame.get("color")
            colors = color or [_get_atom_color(label) for label, keep in zip(frame["labels"], visible) if keep]
            atoms = ax.scatter(*points.T, c=colors, s=22 if color else 30, alpha=.5 if color else 1,
                       edgecolors="white", linewidths=.4, zorder=5)
            marker = ax.scatter([], [], s=65, facecolors=color or "none",
                                edgecolors="black" if color else "gold", linewidths=1.5, zorder=8)
            overlays.extend((atoms, marker))
            markers.append((ids[visible], points, marker))

    def highlight(ref, *, redraw=True):
        for ids, points, marker in markers:
            marker.set_offsets(points[ids == ref])
        if redraw:
            canvas.draw_idle()

    state["projection_highlight"] = highlight
    highlight(ensure_selection_hub(state).context.primary_ref_id, redraw=False)
    def _on_click(event):
        if event.inaxes != ax or event.button != 1:
            return
        best = None
        for ids, points, _ in markers:
            delta = ax.transData.transform(points) - [event.x, event.y]
            distance = np.einsum("ij,ij->i", delta, delta)
            i = int(np.argmin(distance))
            if distance[i] <= 49 and (best is None or distance[i] < best[0]):
                best = (distance[i], int(ids[i]))
        if best:
            publish_ref_selection(state, [best[1]], source="projection")

    state["projection_click_cid"] = fig.canvas.mpl_connect("button_press_event", _on_click)

    if state.get("_rotation_preview"):
        from ui.rotation_artists import RotationArtists
        moving = getattr(fig, "_rotation_artists", None)
        if moving is None or moving.ax is not ax:
            moving = fig._rotation_artists = RotationArtists(ax, overlays)
        moving.artists = overlays
        moving.paint()
        return
    fig._rotation_artists = None
    try:
        if mode != "φ / cos(θ)":
            fig.tight_layout(pad=0.3)
    except Exception:
        pass

    canvas.draw_idle()


def _export_projection_figure(state):
    fig = state.get("projection_figure")
    if fig is None:
        state["messagebox"].showerror("Projection", "No figure available.")
        return

    path = state["filedialog"].asksaveasfilename(
        title="Export projection figure",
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
        fig.savefig(path, dpi=600, bbox_inches="tight")
        state["messagebox"].showinfo("Projection", f"Saved:\n{path}")
    except Exception as exc:
        state["messagebox"].showerror("Projection", f"Export failed:\n{exc}")
