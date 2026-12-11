"""Modeless geometry comparison of a fixed selection of mapped conformers."""
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from logic.conformer_overlay import overlay_geometries
from logic.trajectory_density import position_density
from ui.document_integrations import active_document_title
from ui.plot_3d_window import calculate_bonds, set_axes_equal
from ui.projection_window import open_projection_window
from ui.theme_palette import presentation_palette, theme_id


class ConformerOverlay:
    def __init__(self, state, rows, core_refs):
        self.rows = tuple(rows)
        self.state = state
        self.fonts = state.get("projection_fonts") or state.get("fonts") or {}
        self.data = overlay_geometries(rows, rows[0])
        self.reference_index = 0
        self.bonds = self.bond_indices()
        self.selected_ref = None
        self.projection = None
        self.rings = []
        self.press_xy = None
        self.applied_mode = "Original coordinates"
        self.density_cache = {}
        self.surface_artists = []
        self.surface_meshes = []
        self.figure_preview = None
        self.surface_note = ""
        self.labels = []
        single_source = len({row.source_path for row in rows}) == 1
        for i, row in enumerate(rows, 1):
            source = f"{Path(row.source_path).name} #{row.source_frame}" if row.source_frame else row.name
            self.labels.append(f"Frame {row.source_frame}" if single_source and row.source_frame else f"{i}. {source}")
        palette = colormaps["tab10" if len(rows) <= 10 else "turbo"].resampled(len(rows))
        self.colors = [palette(i) for i in range(len(rows))]
        self.window = tk.Toplevel(state["root"])
        self.window.title(active_document_title(state, "Conformer overlay"))
        bar = ttk.Frame(self.window, padding=8)
        bar.pack(fill="x")
        ttk.Label(bar, text="Reference").grid(row=0, column=0, sticky="w")
        self.reference = ttk.Combobox(bar, values=self.labels, state="readonly")
        self.reference.current(0)
        self.reference.grid(row=0, column=1, sticky="ew")
        self.reference.bind("<<ComboboxSelected>>", lambda _: self.apply())
        self.mode = ttk.Combobox(bar, values=("Original coordinates", "Metal-centered core"), state="readonly")
        self.mode.current(0)
        ttk.Label(bar, text="Alignment").grid(row=0, column=2, padx=(12, 4))
        self.mode.grid(row=0, column=3, sticky="ew")
        self.mode.bind("<<ComboboxSelected>>", lambda _: self.apply())
        ttk.Label(bar, text="Core Ref IDs").grid(row=1, column=0, sticky="w")
        self.core = ttk.Entry(bar)
        self.core.insert(0, " ".join(map(str, core_refs)))
        self.core.grid(row=1, column=1, sticky="ew")
        self.core.bind("<Return>", lambda _: self.apply())
        ttk.Button(bar, text="Apply alignment", command=self.apply).grid(row=1, column=3, sticky="e", pady=(4, 0))
        ttk.Button(bar, text="2D projection…", command=self.open_projection).grid(row=0, column=4, padx=(12, 0))
        bar.columnconfigure(1, weight=1)
        ttk.Button(bar, text="Figure view…", command=self.open_figure).grid(row=1, column=4, padx=(12, 0))
        display = ttk.Frame(bar)
        display.grid(row=2, column=0, columnspan=5, sticky="w", pady=(6, 0))
        self.show_atoms = tk.BooleanVar(self.window, False)
        self.show_cloud = tk.BooleanVar(self.window, False)
        for label, variable in (("Atom markers", self.show_atoms), ("Atom trajectory cloud", self.show_cloud)):
            ttk.Checkbutton(display, text=label, variable=variable,
                            command=self.redraw_display).pack(side="left", padx=(0, 10))
        self.show_density = tk.BooleanVar(self.window, False)
        ttk.Checkbutton(display, text="Density surface", variable=self.show_density,
                        command=self.toggle_density).pack(side="left")
        self.surface_bar = ttk.Frame(bar)
        self.surface_bar.grid(row=3, column=0, columnspan=5, sticky="w", pady=(5, 0))
        self.surface_bar.grid_remove()
        self.group = tk.StringVar(self.window, "Heavy atoms")
        self.coverage = tk.StringVar(self.window, "90")
        self.opacity = tk.StringVar(self.window, "25")
        self.surface_style = tk.StringVar(self.window, "Surface")
        for label, var, choices, width in (
                ("Atoms", self.group, ("Heavy atoms", "All atoms", "Selected Ref", "Heavy atoms + Ref"), 19),
                ("Coverage (%)", self.coverage, ("50", "75", "90", "95"), 4),
                ("Opacity (%)", self.opacity, ("10", "25", "40", "65"), 4),
                ("Style", self.surface_style, ("Surface", "Mesh"), 8)):
            ttk.Label(self.surface_bar, text=label).pack(side="left")
            box = ttk.Combobox(self.surface_bar, textvariable=var, values=choices, state="readonly", width=width)
            box.pack(side="left", padx=(4, 10))
            callback = self.update_opacity if var is self.opacity else self.redraw_display
            box.bind("<<ComboboxSelected>>", lambda _, action=callback: action())
        self.status = ttk.Label(self.window, padding=(8, 2))
        self.status.pack(fill="x")
        self.figure = Figure(figsize=(7, 4.5), layout="constrained")
        self.axes = self.figure.add_subplot(projection="3d")
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.window)
        NavigationToolbar2Tk(self.canvas, self.window)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self.press)
        self.canvas.mpl_connect("button_release_event", self.release)
        self.draw()

    def ref_text(self):
        if self.selected_ref is None:
            return "Click an atom to select its Ref"
        geo = self.data[0]
        element = geo.elements[geo.ref_ids.index(self.selected_ref)]
        return f"Ref {self.selected_ref} ({element})"

    def apply(self):
        try:
            aligned = self.mode.current() == 1
            refs = tuple(map(int, self.core.get().replace(",", " ").split())) if aligned else None
            data = overlay_geometries(self.rows, self.rows[self.reference.current()], refs)
        except ValueError as exc:
            self.status.configure(text=f"Previous view retained · {exc}")
            return
        self.data = data
        self.density_cache.clear()
        if self.reference_index != self.reference.current():
            self.reference_index = self.reference.current()
            self.bonds = self.bond_indices()
        self.applied_mode = self.mode.get()
        self.draw()
        if self.projection and self.projection.window.winfo_exists():
            self.projection.refresh()

    def bond_indices(self):
        return [np.asarray(calculate_bonds(g.coordinates, g.elements), dtype=int).reshape(-1, 2)
                for g in self.data]

    def redraw_display(self):
        limits = self.axes.get_xlim3d(), self.axes.get_ylim3d(), self.axes.get_zlim3d()
        self.draw()
        self.axes.set(xlim=limits[0], ylim=limits[1], zlim=limits[2])

    def toggle_density(self):
        if self.show_density.get():
            self.surface_bar.grid()
        else:
            self.surface_bar.grid_remove()
        self.redraw_display()

    def update_opacity(self):
        for artist, _, _ in self.surface_artists:
            artist.set_alpha(float(self.opacity.get()) / 100)
        self.canvas.draw_idle()

    def draw_surfaces(self):
        geo = self.data[0]
        group = self.group.get()
        groups = []
        if group != "Selected Ref":
            all_atoms = group == "All atoms"
            indices = tuple(i for i, el in enumerate(geo.elements) if all_atoms or el not in ("H", "D", "T"))
            groups.append(("All atoms" if all_atoms else "Heavy atoms", indices, "#529cd3"))
        if "Ref" in group:
            if self.selected_ref is None:
                self.surface_note = "Click an atom to choose a density Ref"
            else:
                groups.append((f"Ref {self.selected_ref}", (geo.ref_ids.index(self.selected_ref),), "#ec922c"))
        keep = {indices for _, indices, _ in groups}
        self.density_cache = {k: v for k, v in self.density_cache.items() if k in keep}
        coverage = int(self.coverage.get())
        for label, indices, color in groups:
            try:
                if indices not in self.density_cache:
                    self.density_cache[indices] = (position_density(self.data, list(indices)), None, None)
                grid, previous, triangles = self.density_cache[indices]
                if coverage != previous:
                    triangles = grid.triangles(coverage)
                    self.density_cache[indices] = (grid, coverage, triangles)
            except (ValueError, ImportError) as exc:
                self.surface_note = f"Density surface: {exc}"
                continue
            if self.surface_style.get() == "Mesh":
                artist = Line3DCollection(triangles[:, [0, 1, 2, 0]], colors=color, linewidths=.35)
            else:
                artist = Poly3DCollection(triangles, facecolors=color, edgecolors="none")
            artist.set_alpha(float(self.opacity.get()) / 100)
            self.axes.add_collection3d(artist)
            self.surface_artists.append((artist, label, color))
            self.surface_meshes.append((triangles, color))

    def draw(self):
        ax = self.axes
        view = (ax.elev, ax.azim, ax.roll)
        ax.clear()
        ax.view_init(*view)
        cloud = self.show_cloud.get()
        density = self.show_density.get()
        self.surface_artists = []
        self.surface_meshes = []
        self.surface_note = ""
        for i, (geo, pairs, color) in enumerate(zip(self.data, self.bonds, self.colors)):
            xyz = geo.coordinates
            if not (cloud or density) or i == self.reference_index:
                if len(pairs):
                    ax.add_collection3d(Line3DCollection(xyz[pairs], colors=[color], linewidths=1))
                isolated = np.ones(len(xyz), dtype=bool)
                isolated[pairs.ravel()] = False
                if isolated.any() and not self.show_atoms.get():
                    ax.scatter(*xyz[isolated].T, s=8, color=color, depthshade=False)
            if self.show_atoms.get():
                ax.scatter(*xyz.T, s=22, color=color, depthshade=False)
        positions = np.concatenate([g.coordinates for g in self.data])
        if cloud:
            ax.scatter(*positions.T, s=7, alpha=.18, linewidths=0, color="tab:cyan",
                       depthshade=False)
        ax.auto_scale_xyz(*positions.T)
        if density:
            self.draw_surfaces()
        set_axes_equal(ax)
        ax.set_box_aspect((1, 1, 1))
        palette = presentation_palette(theme_id(self.window))
        self.figure.set_facecolor(palette["surface"])
        ax.set_facecolor(palette["surface"])
        ax.set_axis_off()
        self.draw_legend(palette["text"])
        self.rings = []
        self.highlight()

    def draw_legend(self, text_color):
        count = len(self.data)
        cloud = self.show_cloud.get()
        markers = self.show_atoms.get()
        indices = range(count)
        title = None
        single_skeleton = cloud or self.show_density.get()
        if single_skeleton and not markers:
            indices = [self.reference_index]
        elif count > 10:
            indices = sorted({*np.linspace(0, count - 1, 5, dtype=int), self.reference_index})
            title = f"{count} structures (sampled colors)"
        handles = []
        for i in indices:
            reference = i == self.reference_index
            bonds = len(self.bonds[i]) > 0 and (reference or not single_skeleton)
            label = self.labels[i] + (" (reference)" if reference else "")
            handles.append(Line2D([], [], color=self.colors[i], linestyle="-" if bonds else "none",
                                  marker="o" if markers or not bonds else "", markersize=4, label=label))
        if cloud:
            handles.append(Line2D([], [], color="tab:cyan", marker=".", linestyle="none",
                                  label=f"Atom cloud ({count} frames)"))
        for _, label, color in self.surface_artists:
            handles.append(Patch(facecolor=color, label=f"{label} · {self.coverage.get()}% coverage"))
        size = self.fonts.get("plot_legend", 8)
        legend = self.axes.legend(handles=handles, loc="upper left", bbox_to_anchor=(1, 1),
                                  title=title, title_fontsize=size, fontsize=size,
                                  frameon=False, labelcolor=text_color)
        legend.get_title().set_color(text_color)

    def highlight(self):
        for ring in self.rings:
            ring.remove()
        self.rings = []
        if self.selected_ref is not None:
            for geo, color in zip(self.data, self.colors):
                xyz = geo.coordinates[geo.ref_ids.index(self.selected_ref)]
                self.rings.append(self.axes.scatter(*xyz, s=120, facecolors="none", edgecolors=[color], linewidths=2))
        note = f" · {self.surface_note}" if self.surface_note else ""
        self.status.configure(text=f"{len(self.data)} structures · {self.applied_mode} · {self.ref_text()}{note}")
        self.canvas.draw_idle()

    def select_ref(self, ref):
        self.selected_ref = ref
        if self.show_density.get() and "Ref" in self.group.get():
            self.redraw_display()
        else:
            self.highlight()
        if self.projection and self.projection.window.winfo_exists():
            self.projection.highlight()

    def press(self, event):
        self.press_xy = (event.x, event.y) if event.inaxes is self.axes and event.button == 1 else None

    def release(self, event):
        start, self.press_xy = self.press_xy, None
        if start is None or event.inaxes is not self.axes or self.canvas.toolbar.mode:
            return
        mouse = np.asarray((event.x, event.y))
        if np.linalg.norm(mouse - start) > 4:
            return
        # Pick in screen coordinates after camera rotation. Ref identity always
        # comes from the source mapping, independent of Matplotlib's depth sort.
        nearest = None
        for geo in self.data:
            x, y, z = proj3d.proj_transform(*geo.coordinates.T, self.axes.get_proj())
            pixels = self.axes.transData.transform(np.column_stack((x, y)))
            distances = np.linalg.norm(pixels - mouse, axis=1)
            i = int(distances.argmin())
            candidate = (distances[i], z[i], geo.ref_ids[i])
            if nearest is None or candidate < nearest:
                nearest = candidate
        if nearest is not None and nearest[0] <= 8:
            self.select_ref(nearest[2])

    def open_projection(self):
        if self.projection and self.projection.window.winfo_exists():
            self.projection.window.lift()
        else:
            self.projection = open_projection_window(self.state, comparison=self)

    def open_figure(self):
        from tkinter import messagebox
        from ui.conformer_figure import show_figure
        try:
            self.figure_preview = show_figure(self, self.figure_preview)
        except (ImportError, RuntimeError, ValueError, OSError) as exc:
            messagebox.showerror("Figure view", str(exc), parent=self.window)
