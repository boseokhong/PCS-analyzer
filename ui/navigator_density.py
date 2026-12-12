"""Modeless streamed density analysis for Geometry Navigator."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from time import perf_counter
import tkinter as tk
from tkinter import ttk

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from logic.streamed_geometry import stream_density
from ui.conformer_figure import render_scene, show_snapshot
from ui.density_atom_picker import DensityAtomPicker
from ui.dialog_layout import dialog_actions, fit_dialog
from ui.plot_3d_window import calculate_bonds


class NavigatorDensity:
    def __init__(self, parent, source, reference="last"):
        self.source = source
        self.window = tk.Toplevel(parent)
        name = Path(getattr(source, "path", source)).name
        self.window.title(f"Geometry Navigator — Trajectory density — {name}")
        footer = dialog_actions(self.window)
        footer.pack(side="bottom", fill="x")
        body = ttk.Frame(self.window, padding=(12, 12, 12, 0))
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        self.inputs = []
        for i, (label, default) in enumerate((
                ("Reference frame", str(reference)), ("Skeleton / density atom IDs", "heavy"),
                ("Center atom ID", ""), ("Core atom IDs (optional)", ""),
                ("Additional density Ref (optional)", ""))):
            var = tk.StringVar(body, default)
            self.inputs.append(var)
            ttk.Label(body, text=label).grid(row=i, column=0, sticky="w", padx=(0, 8))
            ttk.Entry(body, textvariable=var, width=48).grid(row=i, column=1, sticky="ew", pady=2)
        ttk.Label(body, style="Muted.TLabel", text="Use file atom IDs or ranges (e.g. 1-6 10). “heavy” selects all non-H atoms.\n"
                  "Use “last” or a frame number. Periodic trajectories require a center atom.").grid(
                      row=5, columnspan=2, sticky="w", pady=6)
        display = ttk.Frame(body)
        display.grid(row=6, columnspan=2, sticky="w")
        self.style = tk.StringVar(body, "Surface")
        self.coverage = tk.StringVar(body, "90")
        self.opacity = tk.StringVar(body, "25")
        for label, var, choices in (("Style", self.style, ("Surface", "Mesh")),
                                    ("Coverage (%)", self.coverage, ("50", "75", "90", "95")),
                                    ("Opacity (%)", self.opacity, ("10", "25", "40", "65"))):
            ttk.Label(display, text=label).pack(side="left")
            ttk.Combobox(display, textvariable=var, values=choices, state="readonly",
                         width=8).pack(side="left", padx=(3, 8))
        self.build = ttk.Button(footer, text="Show density figure", style="Primary.TButton", command=self.start)
        self.build.pack(side="right", padx=(8, 0))
        self.status = ttk.Label(footer, wraplength=320)
        self.status.pack(side="left", fill="x", expand=True)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.picker = DensityAtomPicker(body, source, self.inputs, self.pool)
        ttk.Separator(body).grid(row=7, columnspan=2, sticky="ew", pady=(10, 6))
        self.picker.grid(row=8, columnspan=2, sticky="nsew")
        body.rowconfigure(8, weight=1)
        self.cancel = Event()
        self.cached_key = self.result = self.preview = None
        self.window.bind("<Destroy>", self.closed)
        fit_dialog(self.window)

    def closed(self, event):
        if event.widget is self.window:
            self.cancel.set()
            self.pool.shutdown(wait=False, cancel_futures=True)

    def start(self):
        key = tuple(v.get().strip() for v in self.inputs)
        style, coverage, opacity = self.style.get(), int(self.coverage.get()), int(self.opacity.get())/100
        try:
            stat = Path(getattr(self.source, "path", self.source)).stat()
        except OSError as exc:
            self.status.configure(text=str(exc))
            return
        cache_key = (key, stat.st_size, stat.st_mtime_ns)
        cached = self.result if cache_key == self.cached_key else None
        def compute():
            result = cached or stream_density(self.source, *key, cancelled=self.cancel.is_set)
            surfaces = [(grid.triangles(coverage), col) for (_, grid), col in
                        zip(result.grids, ("#529cd3", "#ec922c"))]
            return result, surfaces
        self.build.state(["disabled"])
        self.status.configure(text="Preparing density figure…")
        started = perf_counter()
        future = self.pool.submit(compute)
        def finish():
            if not future.done():
                self.window.after(50, finish)
                return
            try:
                result, surfaces = future.result()
                self.result, self.cached_key = result, cache_key
                geo = result.reference
                bonds = np.asarray(calculate_bonds(geo.coordinates, geo.elements), dtype=int).reshape(-1, 2)
                handles = [Line2D([], [], color="#535963")]
                labels = [f"Frame {result.number} (reference)"]
                for (label, _), (_, color) in zip(result.grids, surfaces):
                    handles.append(Patch(facecolor=color))
                    labels.append(f"{label} · {coverage}% coverage")
                image = render_scene([geo], [bonds], [(.33,.35,.39)], 0, True, False, False,
                                     surfaces, style, opacity, (-60, 30, 0), handles, labels,
                                     f"{result.total} frames")
                self.preview = show_snapshot(self.window, image, self.preview)
                self.status.configure(text=f"{result.total} frames · {len(geo.ref_ids)} atoms · "
                                           f"{perf_counter()-started:.2f} s")
            except Exception as exc:
                self.status.configure(text=f"Density figure failed: {exc}")
            finally:
                self.build.state(["!disabled"])
        self.window.after(50, finish)
