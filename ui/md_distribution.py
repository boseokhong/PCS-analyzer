"""Interactive ordered atom picking and molecular-frame trajectory analysis."""
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.text import Annotation
from matplotlib.transforms import Bbox, IdentityTransform
from mpl_toolkits.mplot3d import proj3d

from logic.md_distribution import core_pcs, minimum_image, motion_geometry
from logic.ensemble_view import active_frame_tensor
from logic.molecule_view_data import apply_molecule_fit_override
from logic.rotate_align import rotate_coordinates
from ui.style import get_app_fonts


class StructureLabels(Artist):
    """Place short callouts in display coordinates for the current 3D camera."""
    def __init__(self, labels):
        super().__init__()
        self.labels = labels
        self.set_zorder(20)

    def draw(self, renderer):
        ax = self.axes
        points = np.array([point for point, _, _ in self.labels])
        x, y, _ = proj3d.proj_transform(*points.T, ax.get_proj())
        pixels = ax.transData.transform(np.column_stack((x, y)))
        bounds = ax.figure.bbox.padded(-3)
        occupied = [Bbox.from_bounds(px-4, py-4, 8, 8) for px, py in pixels]
        for (point, label, color), anchor in zip(self.labels, pixels):
            if not bounds.contains(*anchor):
                continue
            note = Annotation(label, xy=anchor, xycoords=IdentityTransform(),
                              textcoords=IdentityTransform(), xytext=anchor,
                              ha="center", va="center", fontsize=9, color=color,
                              arrowprops=dict(arrowstyle="-", color=color, lw=.7))
            note.set_figure(ax.figure)
            width, height, _ = renderer.get_text_width_height_descent(
                label, note.get_fontproperties(), ismath=False)
            width += 5
            height += 5
            radial = anchor - pixels.mean(axis=0)
            theta = np.arctan2(radial[1], radial[0])
            best = None
            for radius in (16, 25, 36, 48):
                for turn in (0, 1, -1, 2, -2, 3, -3, 4):
                    angle = theta + turn*np.pi/4
                    pos = anchor + renderer.points_to_pixels(radius)*np.array([np.cos(angle), np.sin(angle)])
                    pos = np.clip(pos, bounds.min + [width/2,height/2], bounds.max - [width/2,height/2])
                    box = Bbox.from_bounds(pos[0]-width/2, pos[1]-height/2, width, height)
                    hits = sum(box.overlaps(other) for other in occupied)
                    if best is None or hits < best[0]:
                        best = hits, pos, box
                    if hits == 0:
                        break
                if best[0] == 0:
                    break
            _, pos, box = best
            occupied.append(box)
            note.set_position(pos)
            note.draw(renderer)


class MDDistribution(ttk.Frame):
    def __init__(self, parent, owner):
        super().__init__(parent, padding=4)
        self.owner = owner
        self.mode = tk.StringVar(self, "Distance")
        self.full = tk.BooleanVar(self, False)
        self.columnconfigure(0, weight=1, uniform="panels")
        self.columnconfigure(1, weight=2, uniform="panels")
        self.rowconfigure(0, weight=1)
        structure = ttk.Frame(self, padding=4)
        structure.grid(row=0, column=0, sticky="nsew")
        plots = ttk.Frame(self, padding=4)
        plots.grid(row=0, column=1, sticky="nsew")
        header = ttk.Frame(structure)
        header.pack(fill="x")
        ttk.Label(header, text="Structure", font=get_app_fonts(owner.state)["section"]).pack(side="left")
        ttk.Checkbutton(header, text="Full structure", variable=self.full,
                        command=self.structure).pack(side="right")
        selection = ttk.Frame(structure)
        selection.pack(fill="x", pady=(3, 4))
        selection.columnconfigure(1, weight=1)
        self.dihedral_refs = ttk.Label(selection, anchor="w", justify="left", width=1)
        self.alignment_refs = ttk.Label(selection, anchor="w", justify="left", width=1)
        for row, (caption, value) in enumerate((
                ("Dihedral", self.dihedral_refs), ("Alignment core", self.alignment_refs))):
            ttk.Label(selection, text=caption).grid(row=row, column=0, sticky="nw", padx=(0, 8))
            value.grid(row=row, column=1, sticky="ew")
            value.bind("<Configure>", self.wrap_refs)
        bar = ttk.Frame(structure)
        bar.pack(fill="x", pady=(0, 2))
        plot_header = ttk.Frame(plots)
        plot_header.pack(fill="x")
        for col in (0, 1):
            plot_header.columnconfigure(col, weight=1, uniform="headers")
        hist_header = ttk.Frame(plot_header)
        hist_header.grid(row=0, column=0, sticky="w")
        ttk.Label(hist_header, text="Dihedral distribution",
                  font=get_app_fonts(owner.state)["section"]).pack(side="left")
        self.bin_width = ttk.Combobox(hist_header, state="readonly", values=("5°", "1°"), width=3)
        self.bin_width.pack(side="left", padx=(6, 0))
        self.bin_width.bind("<<ComboboxSelected>>", self.update_histogram)
        modes = ttk.Frame(plot_header)
        modes.grid(row=0, column=1, sticky="w")
        for label in ("Distance", "Predicted PCS"):
            ttk.Radiobutton(modes, text=label, variable=self.mode, value=label,
                            command=self.change_mode).pack(side="left")
        self.pick_mode = tk.StringVar(self, "Dihedral")
        for name, caption in (("Dihedral", "Pick dihedral"), ("Core", "Pick alignment core")):
            button = ttk.Radiobutton(bar, text=caption, value=name,
                                     variable=self.pick_mode)
            button.pack(side="left", padx=(0, 6))
            if name == "Core":
                self.core_button = button
        ttk.Button(bar, text="Undo", command=self.undo).pack(side="right")
        self.settings = ttk.Frame(structure)
        self.tensor_label = ttk.Label(self.settings)
        self.tensor_label.pack(side="left")
        self.calc = ttk.Button(self.settings, text="Calculate", command=self.calculate)
        self.calc.pack(side="right")
        owner.state["refresh_md_tensor"] = self.refresh_tensor
        self.info = ttk.Label(self)
        self.info.grid(row=1, column=0, columnspan=2, sticky="w", padx=4)
        self.structure_figure = Figure(figsize=(2.7, 2.4), dpi=90)
        self.ax = self.structure_figure.add_axes([0, 0, 1, 1], projection="3d")
        self.structure_canvas = FigureCanvasTkAgg(self.structure_figure, master=structure)
        self.structure_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.figure = Figure(figsize=(3.6, 3.6), dpi=90, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=plots)
        toolbar = NavigationToolbar2Tk(self.canvas, plots, pack_toolbar=False)
        toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.clear()
        self.structure_canvas.mpl_connect("button_press_event", self.press)
        self.structure_canvas.mpl_connect("button_release_event", self.release)

    @staticmethod
    def wrap_refs(event):
        width = max(1, event.width)
        if str(event.widget.cget("wraplength")) != str(width):
            event.widget.configure(wraplength=width)

    def clear(self):
        self.bin_width.current(0)
        self.chain, self.core = [], []
        self.geometry = self.pcs = self.reference = self.start = None
        self.mode.set("Distance")
        self.pick_mode.set("Dihedral")
        self.full.set(False)
        self.tensor_key = None

    def active(self):
        return self.owner.tabs.select() == str(self) and bool(self.owner.imported)

    def preview(self):
        number = self.owner.frame.get()
        number = next(iter(self.owner.imported)) if number == "Source" else int(number)
        if number != self.reference:
            self.reference = number
            self.pcs = None
        self.change_mode()

    def change_mode(self):
        pcs = self.mode.get() == "Predicted PCS"
        self.core_button.state(["!disabled" if pcs else "disabled"])
        self.pick_mode.set("Core" if pcs and len(self.chain) == 4 else "Dihedral")
        if pcs:
            self.settings.pack(fill="x", before=self.structure_canvas.get_tk_widget())
        else:
            self.settings.pack_forget()
        self.render()

    def refresh_tensor(self):
        if self.reference is not None and self.active() and self.mode.get() == "Predicted PCS":
            self.render()

    @property
    def cell(self):
        return getattr(self.owner.source_index, "cell", None)

    def tensor(self):
        tab = self.owner
        state = tab.state
        tensor = active_frame_tensor(state)
        center = np.array([state[k] for k in ("x0", "y0", "z0")])
        metal = state["metal_ref_id"]
        # Map a basis through the same fitted and manual rotations as the frame viewer.
        # Donor-based fits additionally need their actual reference-frame positions.
        override = state.get("fit_override") or {}
        donors = list(override.get("donor_ids") or ())
        ref = tab.imported[self.reference]
        source = tab.sampler.source[tab.sampler.index[metal]]
        offsets = ref[np.asarray(donors, dtype=int)-1] - ref[metal-1]
        points = source + np.vstack((offsets, np.zeros(3), np.eye(3)))
        points, origin = apply_molecule_fit_override(
            points, [*donors, -1, -2, -3, -4], center, override)
        angles = [float(state[k].get()) for k in ("angle_x_var", "angle_y_var", "angle_z_var")]
        basis = rotate_coordinates(points[-4:] - origin, *angles, (0, 0, 0))
        axes = (basis[1:] - basis[0]).T
        return axes, tensor.dchi_ax, tensor.effective_dchi_rh, basis[0]

    def undo(self):
        values = self.core if self.pick_mode.get() == "Core" else self.chain
        if values:
            values.pop()
            if values is self.chain:
                self.geometry = None
            self.pcs = None
            self.render()

    def press(self, event):
        self.start = (event.x, event.y) if self.active() and event.button == 1 else None

    def release(self, event):
        if not self.start or not self.active() or event.inaxes != self.ax:
            return
        start, self.start = self.start, None
        if np.hypot(event.x-start[0], event.y-start[1]) > 4:
            return
        ax = self.ax
        x, y, depth = proj3d.proj_transform(*self.points.T, ax.get_proj())
        pixels = ax.transData.transform(np.column_stack((x, y)))
        distances = np.linalg.norm(pixels - (event.x, event.y), axis=1)
        hits = np.where(distances <= 9)[0]
        if len(hits):
            index = min(hits, key=lambda i: (distances[i], depth[i]))
            self.pick(int(self.ids[index]))

    def pick(self, ref):
        if self.pick_mode.get() == "Core":
            if ref == self.owner.state["metal_ref_id"]:
                return
            if ref in self.core:
                self.core.remove(ref)
            else:
                self.core.append(ref)
        else:
            if ref in self.chain or len(self.chain) == 4:
                return
            self.chain.append(ref)
            self.geometry = None
        self.pcs = None
        self.render()

    def structure(self):
        tab = self.owner
        xyz = tab.imported[self.reference]
        metal = tab.state["metal_ref_id"]
        cell = self.cell
        local = minimum_image(xyz - xyz[metal-1], cell)
        if self.chain:
            idx = np.array(self.chain)-1
            local[idx[1:]] = local[idx[0]] + np.cumsum(minimum_image(np.diff(xyz[idx], axis=0), cell), axis=0)
        visible = np.ones(len(xyz), dtype=bool) if self.full.get() else np.linalg.norm(local, axis=1) <= 6
        visible[np.asarray([metal, *self.chain, *self.core])-1] = True
        self.ids = np.flatnonzero(visible)+1
        self.points = local[visible]
        ax = self.ax
        color = tab.figure.get_facecolor()
        self.structure_figure.set_facecolor(color)
        ax.set_facecolor(color)
        tab.draw(self.points, refs=list(self.ids), ax=ax)
        if not self.full.get():
            ax.set_box_aspect((1, 1, 1), zoom=1.65)
        labels = []
        if self.chain:
            path = local[np.array(self.chain)-1]
            ax.plot(*path.T, marker="o", color="#ce7339", lw=2, ms=4)
            for ref, point in zip(self.chain, path):
                labels.append((point, str(ref), "#c36b32"))
        if self.core:
            ax.scatter(*local[np.array(self.core)-1].T, s=84, linewidths=1.7, depthshade=False, facecolors="none", edgecolors="#159588")
        if self.mode.get() == "Predicted PCS":
            try:
                axes, axial, rhombic, offset = self.tensor()
                key = (*axes.ravel(), axial, rhombic, *offset)
                if self.tensor_key != key:
                    self.pcs = None
                self.tensor_key = key
                self.tensor_label.configure(text=f"Document Δχ (10⁻³² m³)   ax {axial:g}   rh {rhombic:g}")
                origin = -offset @ axes
            except ValueError:
                return
            for axis, color, label in zip(axes, ("#b86070","#71974f","#916dbe"), ("χ(x)", "χ(y)", "χ(z)")):
                ax.quiver(*origin, *axis, length=3.5, color=color, arrow_length_ratio=.12)
                labels.append((origin + axis*3.5, label, color))
        if labels:
            ax.add_artist(StructureLabels(labels))
        self.structure_canvas.draw_idle()

    def draw_histogram(self, hist, angles, active):
        width = int(self.bin_width.get().rstrip("°"))
        first = int(np.floor(angles.min() / width))
        last = max(first + 1, int(np.ceil(angles.max() / width)))
        hist.hist(angles, bins=width * np.arange(first, last + 1), color="#69a2af")
        hist.axvline(angles[active], color="#c26b30")
        hist.set(xlabel="Dihedral (°)", ylabel="Frame count")

    def update_histogram(self, _event):
        if self.geometry is None or not self.figure.axes:
            return
        hist = self.figure.axes[0]
        hist.clear()
        active = tuple(self.owner.imported).index(self.reference)
        self.draw_histogram(hist, self.geometry[0], active)
        self.canvas.draw_idle()

    def render(self):
        tab = self.owner
        self.dihedral_refs.configure(text=" → ".join(map(str, self.chain)) or "Pick four atoms in order")
        self.alignment_refs.configure(text=", ".join(map(str, self.core)) or "—")
        self.structure()
        self.figure.clear()
        ready = len(self.chain) == 4
        try:
            if ready and self.geometry is None:
                self.geometry = motion_geometry(tab.imported, self.chain, self.cell)
            if self.mode.get() == "Predicted PCS":
                self.tensor()
            valid = ready and len(self.core) >= 3
        except ValueError as exc:
            self.info.configure(text=str(exc))
            self.calc.state(["disabled"])
            self.canvas.draw_idle()
            return
        self.calc.state(["!disabled" if valid else "disabled"])
        if self.cell is None:
            source = "ORCA" if tab.source_index.path.suffix.lower() in (".out", ".log") else "XYZ"
            boundary = f"{source} · no periodic boundaries"
        else:
            boundary = "minimum image per bond"
        msg = f"{len(tab.imported):,} frames · Frame {self.reference} · {boundary}"
        if ready:
            angles, distance = self.geometry
            i = tuple(tab.imported).index(self.reference)
            msg += f" · {angles[i]:.2f}° · {distance[i]:.3f} Å"
            hist, scatter = self.figure.subplots(1, 2)
            self.draw_histogram(hist, angles, i)
            y = distance if self.mode.get() == "Distance" else self.pcs
            if y is None:
                scatter.set_axis_off()
                scatter.text(.5,.5,"Pick alignment core atoms, review axes, then Calculate.",ha="center",
                             va="center", wrap=True,transform=scatter.transAxes)
            else:
                pcs = self.mode.get() == "Predicted PCS"
                scatter.scatter(angles, y, s=7, alpha=.55, color="#458896", linewidths=0)
                scatter.scatter(angles[i], y[i], s=34, color="#c26b30")
                scatter.set(xlabel="Dihedral (°)", ylabel=f"Ref {self.chain[-1]} PCS (ppm)" if pcs
                            else f"Ref {self.chain[0]}–{self.chain[-1]} (Å)")
                if pcs:
                    msg += f" · {y[i]:+.3f} ppm"
        self.info.configure(text=msg)
        self.canvas.draw_idle()

    def calculate(self):
        tab = self.owner
        try:
            self.structure()  # Synchronize the preview before caching this prediction.
            self.pcs = core_pcs(tab.imported, self.reference, tab.state["metal_ref_id"],
                                self.chain, self.core, self.cell, *self.tensor())
        except ValueError as exc:
            self.info.configure(text=str(exc))
            return
        self.render()
