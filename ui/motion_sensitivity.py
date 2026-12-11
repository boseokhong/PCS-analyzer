"""Angle scans of predicted PCS relative to the unperturbed source geometry."""
from time import perf_counter
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import Normalize

from logic.ensemble_view import prepare_frame


class MotionSensitivity(ttk.Frame):
    def __init__(self, notebook, owner):
        super().__init__(notebook)
        self.owner = owner
        self.job = None
        self.values = []
        self.ready = False
        self.points = None
        self.marker = None
        self.annotations = []
        self.refs = {}
        bar = ttk.Frame(self, padding=(4, 3))
        bar.pack(fill="x")
        ttk.Label(bar, text="Atom").pack(side="left")
        self.ref = ttk.Combobox(bar, width=14, state="readonly")
        self.ref.pack(side="left", padx=4)
        self.ref.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        self.baseline = ttk.Label(bar)
        self.baseline.pack(side="right")
        self.figure = Figure(figsize=(3.2, 2.4), dpi=90)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        self.toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self.pick)
        self.canvas.mpl_connect("resize_event", self.layout_plot)
        self.bind("<Map>", lambda _: self.refresh())
        self.bind("<Unmap>", lambda _: self.invalidate())
        self.bind("<Destroy>", lambda event: self.cancel() if event.widget is self else None)

    def cancel(self):
        if self.job is not None:
            self.after_cancel(self.job)
            self.job = None

    def invalidate(self):
        self.cancel()
        self.ready = False
        self.points = None
        self.annotations.clear()
        self.values.clear()

    def refresh(self):
        self.invalidate()
        if not self.winfo_ismapped():
            return
        tab = self.owner
        if not tab.current() or not tab.rows or tab.job or len(tab.scans) not in (1, 2):
            return
        source = prepare_frame(tab.state, 0, tab.sampler.refs,
                               [tab.graph.atom(r).element for r in tab.sampler.refs],
                               tab.sampler.source, for_table=True)
        self.refs = {f"Ref {r} · {el}": r for r, el in zip(source["ref_ids"], source["labels"])
                     if r != tab.state.get("metal_ref_id") and np.isfinite(source["pcs"][r])}
        self.ref.configure(values=list(self.refs))
        if self.ref.get() not in self.refs:
            from logic.selection_context import ensure_selection_hub
            selected = ensure_selection_hub(tab.state).context.primary_ref_id
            self.ref.set(next((k for k, r in self.refs.items() if r == selected), next(iter(self.refs), "")))
        self.figure.clear()
        self.toolbar.update()
        self.canvas.draw_idle()
        if not self.ref.get():
            tab.status.set("No valid PCS reference.")
            return
        self.atom = self.refs[self.ref.get()]
        self.source = source["pcs"][self.atom]
        number = tab.state.get("structure_frame_number")
        self.baseline.configure(text=f"Baseline · Source frame {number}" if number else "Baseline · Source")
        tab.status.set("Calculating motion sensitivity…")
        self.job = self.after_idle(self.advance)

    def advance(self):
        self.job = None
        tab = self.owner
        start = perf_counter()
        while len(self.values) < len(tab.rows):
            n = len(self.values) + 1
            pcs = tab.prepare_frame(n, for_table=True)["pcs"].get(self.atom, np.nan)
            self.values.append(pcs - self.source)
            if perf_counter() - start > .018:
                self.job = self.after(1, self.advance)
                return
        self.plot()

    def plot(self):
        tab = self.owner
        self.ax = self.figure.add_subplot()
        self.figure.subplots_adjust(left=.16, right=.95, top=.92)
        self.points = np.asarray([angles for angles, _ in tab.rows])
        labels = [f"{tab.motions[k].kind} ({tab.axis_label(tab.motions[k])})  [°]" for k in tab.scans]
        self.ax.set_xlabel(labels[0], fontsize=9)
        self.ax.tick_params(labelsize=8)
        self.axes_values = [np.unique(axis) for axis in self.points.T]
        self.by_angles = {tuple(p): i for i, p in enumerate(self.points)}
        if len(labels) == 1:
            self.ax.plot(self.points[:, 0], self.values, ".-", lw=1)
            self.ax.set_ylabel("ΔPCS (ppm)")
        else:
            xs, ys = self.axes_values
            grid = np.full((len(ys), len(xs)), np.nan)
            grid[np.searchsorted(ys, self.points[:, 1]), np.searchsorted(xs, self.points[:, 0])] = self.values
            finite = np.abs(grid[np.isfinite(grid)])
            limit = float(finite.max()) if finite.size and finite.max() else 1.
            cmap = colormaps["RdBu_r"].with_extremes(bad="#aab1b8")
            norm = Normalize(-limit, limit)
            def edges(values):
                if len(values) == 1:
                    return [values[0] - .5, values[0] + .5]
                mids = (values[:-1] + values[1:]) / 2
                return np.r_[2*values[0]-mids[0], mids, 2*values[-1]-mids[-1]]

            mesh = self.ax.pcolormesh(edges(xs), edges(ys), grid, shading="flat", cmap=cmap, norm=norm)
            self.edges = mesh.get_coordinates()
            cb = self.figure.colorbar(mesh, ax=self.ax, pad=.04)
            cb.ax.tick_params(labelsize=8)
            cb.set_label("ΔPCS (ppm)", fontsize=9)
            self.ax.set_ylabel(labels[1], fontsize=9)
            if grid.size <= 100:
                for point, value in zip(self.points, self.values):
                    if np.isfinite(value):
                        self.annotations.append(self.ax.text(*point, f"{value:+.3f}" if abs(value) >= .0005 else "0.000",
                            ha="center", va="center", fontsize=8,
                            color="white" if abs(value) > .67 * limit else "#182738"))
        for axis, values in zip((self.ax.xaxis, self.ax.yaxis), self.axes_values):
            if len(values) <= 5:
                axis.set_ticks(values)
            else:
                axis.set_major_locator(MaxNLocator(nbins=5))
        if len(labels) == 2:
            self.marker = Rectangle((0, 0), 0, 0, fill=False, edgecolor="#e29e27", lw=1.8)
            self.ax.add_patch(self.marker)
        else:
            self.marker, = self.ax.plot([], [], "o", ms=9, mfc="none", mec="#e29e27", mew=2)
        self.ax.format_coord = self.hover
        self.ready = True
        self.toolbar.update()
        self.layout_plot()
        self.preview()

    def layout_plot(self, event=None):
        # Reserve a constant typographic margin for ticks, axis title and padding.
        height_points = self.figure.get_figheight() * 72
        self.figure.subplots_adjust(bottom=min(.75, 34 / max(1, height_points)))
        if self.annotations:
            xs, ys = self.axes_values
            visible = self.ax.bbox.width / len(xs) >= 48 and self.ax.bbox.height / len(ys) >= 20
            for annotation in self.annotations:
                annotation.set_visible(visible)

    def nearest(self, x, y):
        point = tuple(values[np.argmin(abs(values - v))] for values, v in zip(self.axes_values, (x, y)))
        return self.by_angles.get(point)

    def hover(self, x, y):
        i = self.nearest(x, y)
        if i is None:
            return ""
        angles = " / ".join(f"{a:g}°" for a in self.points[i])
        return f"{angles}   ΔPCS {self.values[i]:+.3f} ppm"

    def pick(self, event):
        if self.ready and not self.toolbar.mode and event.button == 1 and event.inaxes is self.ax:
            i = self.nearest(event.xdata, event.ydata)
            if i is not None:
                self.owner.choose_frame(i + 1)

    def preview(self):
        if not self.ready:
            return
        tab = self.owner
        active = tab.frame.get()
        n = int(active) if active != "Source" else 0
        if n:
            point = self.points[n-1]
            value = self.values[n-1]
            self.marker.set_visible(True)
            if len(point) == 2:
                i, j = (np.searchsorted(axis, v) for axis, v in zip(self.axes_values, point))
                lo = self.edges[j, i]
                width, height = self.edges[j+1, i+1] - lo
                self.marker.set_bounds(*lo, width, height)
            else:
                self.marker.set_data([point[0]], [value])
            xyz = tab.result_xyz(n)
            label = f"Frame {n} · " + " / ".join(f"{v:g}°" for v in point)
        else:
            xyz = tab.sampler.source
            value = 0.
            self.marker.set_visible(False)
            label = "Source"
        tab.draw(xyz)
        members = tab.state.get("symavg_members_by_pseudo_id", {}).get(self.atom, [self.atom])
        ids = [tab.sampler.index[r] for r in members if r in tab.sampler.index]
        if ids:
            tab.ax.scatter(*xyz[ids].T, s=56, c="#eba132", edgecolors="#704315")
        tab.status.set(f"{label} · Ref {self.atom} · ΔPCS {value:+.3f} ppm")
        tab.sensitivity_detail.configure(text=f"Source {self.source:.3f}   ·   Frame {self.source+value:.3f} ppm")
        tab.canvas.draw_idle()
        self.canvas.draw_idle()

