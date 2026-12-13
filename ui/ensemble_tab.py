"""Ensemble motion selection, preview and ordered angle scans."""
import math
import pickle
from collections import OrderedDict
import os
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.colors import TABLEAU_COLORS
from matplotlib.figure import Figure

from logic.ensemble_sampling import EnsembleMotion, MotionSampler, detect_motions
from logic.pcs_document import active_document_id
from logic.structure_graph_state import build_structure_graph_from_state
from ui.control_panel_style import ControlPanelSlider, control_panel_palette


FRAME_COLORS = tuple(TABLEAU_COLORS.values())


def frame_color(number):
    return FRAME_COLORS[(number - 1) % len(FRAME_COLORS)]


class EnsembleTab(ttk.Frame):
    def __init__(self, parent, state):
        super().__init__(parent, padding=5)
        self.state = state
        self.key = None
        self.job = None
        self.motions = {}
        self.scans = {}
        self.rows = []
        self.imported = {}
        self.source_index = None
        self.frame_bytes = {}
        self.xyz_metadata = {}
        self.source_signature = None
        self.state["capture_imported_ensemble"] = self.capture_imported
        self.state["restore_imported_ensemble"] = self.restore_imported
        self.state["restore_motion_scan"] = self.restore_scan
        self.state["import_ensemble_frames"] = self.import_frames
        self.state["ensemble_frame_numbers"] = self.frame_numbers
        self.table_mean = tk.BooleanVar(self, False)
        self.suspended_means = None
        self.mean_summaries = OrderedDict()
        self.frame = tk.StringVar(self, "Source")
        self.state["ensemble_frame_var"] = self.frame
        self.state["ensemble_frame_count"] = self.frame_count
        self.state["choose_ensemble_frame"] = self.choose_frame
        self.overlay = ()
        self.state["ensemble_selected_numbers"] = lambda: self.overlay if self.frame.get() != "Source" else ()
        self.state["ensemble_regression_frames"] = lambda numbers: (
            self.prepare_frame(n, use_scope=False) for n in numbers
        )
        self.state["ensemble_unscoped_layers"] = lambda: self.overlay_data(use_scope=False)
        self.state["ensemble_unscoped_frame"] = lambda: self.frame_data(use_scope=False)
        self.state["ensemble_overlay_data"] = self.overlay_data
        self.state["ensemble_table_frames"] = self.table_frames
        self.state["ensemble_summary"] = self.selection_summary
        self.state["ensemble_table_export"] = self.table_export_context
        self.state["ensemble_frame_provenance"] = self.frame_provenance
        self.controls = []
        self.commands = []
        self.state["ensemble_frame_data"] = self.frame_data
        self.state["add_ensemble_frame_control"] = self.add_frame_control
        self.status = tk.StringVar(self, "Load a structure and detect motions.")
        body = ttk.Panedwindow(self, orient="horizontal", style="PCS.TPanedwindow")
        body.pack(fill="both", expand=True)
        left, right = ttk.Frame(body), ttk.Frame(body)
        body.add(left, weight=1)
        body.add(right, weight=1)
        self.body, self.preview_pane = body, right
        self.preview_sash = None
        def set_initial_split(event):
            if event.width > 1 and len(body.panes()) == 2:
                body.sashpos(0, round(event.width * 0.55))
                body.unbind("<Configure>", initial_split_binding)

        initial_split_binding = body.bind("<Configure>", set_initial_split, add="+")
        ttk.Label(right, textvariable=self.status, anchor="w", width=1).pack(fill="x", padx=6, pady=(2, 0))
        tabs = ttk.Notebook(left)
        tabs.pack(fill="both", expand=True)
        setup, results = ttk.Frame(tabs), ttk.Frame(tabs)
        tabs.add(setup, text="Motions")
        tabs.add(results, text="Frames")
        from ui.motion_sensitivity import MotionSensitivity
        self.sensitivity = MotionSensitivity(tabs, self)
        tabs.add(self.sensitivity, text="Motion sensitivity", state="disabled")
        self.sensitivity_detail = ttk.Label(right, anchor="center")
        self.tabs, self.results_page = tabs, results
        self.state["refresh_motion_sensitivity"] = self.sensitivity.refresh
        self.tree = self.table(setup, ("Use", "Axis (Ref)", "Range (°)", "Step (°)"), "tree headings")
        self.tree.configure(style="Motion.Treeview")
        self.tree.column("Use", width=48, stretch=False)
        self.tree.column("Range (°)", width=98, minwidth=76)
        self.tree.column("Step (°)", width=62, minwidth=55, stretch=False)
        self.tree.heading("#0", text="Ligand / motion")
        self.tree.column("#0", width=140)
        self.tree.bind("<<TreeviewSelect>>", self.select)
        self.tree.bind("<Button-1>", self.click)
        self.tree.bind("<space>", lambda _: self.toggle(self.tree.focus()))
        fields = ttk.Frame(setup)
        fields.pack(fill="x", before=self.tree.master, pady=(3, 5))
        self.range_vars = []
        for name, value in zip(("Start °", "End °", "Step °"), (-30, 30, 30)):
            ttk.Label(fields, text=name).pack(side="left")
            var = tk.StringVar(self, str(value))
            ttk.Entry(fields, textvariable=var, width=5).pack(side="left")
            self.range_vars.append(var)
        ttk.Button(fields, text="Apply range", command=self.apply_range).pack(side="left", padx=(8, 0))
        display = ttk.Frame(results, padding=0)
        display.pack(fill="x", pady=(3, 4))
        for key, label in (("ensemble_atom_markers", "Atom markers"),
                           ("ensemble_atom_cloud", "Atom trajectory cloud")):
            var = tk.BooleanVar(self, False)
            self.state[key] = var
            ttk.Checkbutton(display, text=label, variable=var,
                            command=self.refresh_structure_overlay).pack(side="left", padx=4)
        self.state["ensemble_overlay_active"] = lambda: bool(self.overlay) and self.current()
        selection_bar = ttk.Frame(results)
        selection_bar.pack(side="bottom", fill="x", padx=4, pady=(6, 4))
        self.density_button = ttk.Button(selection_bar, text="Full trajectory density…", command=self.imported_density)
        for label, select_all in (("Select all", True), ("Clear all", False)):
            ttk.Button(selection_bar, text=label, style="Utility.TButton",
                       command=lambda enabled=select_all: self.select_results(enabled)).pack(side="left", padx=(0, 4))
        self.result = self.table(results, ("Frame", "Offsets (°)", "Contacts"), "headings")
        self.result.configure(show="tree headings", selectmode="extended",
                              displaycolumns=("Offsets (°)", "Contacts"))
        self.result.heading("#0", text="Frame")
        self.result.column("#0", width=85, minwidth=65)
        size = max(6, self.winfo_pixels("7p"))
        self.frame_swatches = {}
        for color in FRAME_COLORS:
            swatch = tk.PhotoImage(master=self, width=size + self.winfo_pixels("5p"), height=size)
            swatch.put(color, to=(0, 0, size, size))
            self.frame_swatches[color] = swatch
        self.result.bind("<Control-a>", lambda _: self.select_results(True))
        self.result.bind("<<TreeviewSelect>>", self.show_result)
        self.figure = Figure(figsize=(3.5, 2.3), dpi=90)
        self.ax = self.figure.add_axes([0, 0, 1, 1], projection="3d")
        self.ax.set_axis_off()
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        from ui.md_distribution import MDDistribution
        self.md_distribution = MDDistribution(tabs, self)
        tabs.add(self.md_distribution, text="Motion distribution", state="disabled")
        sliderbar = ttk.Frame(right)
        sliderbar.pack(side="bottom", fill="x")
        ttk.Label(sliderbar, text="Rotation offset (°)").pack(side="left")
        self.rotation_controls = sliderbar
        self.offset = tk.DoubleVar(self, 0)
        self.rotation_slider = ControlPanelSlider(sliderbar, variable=self.offset, from_=-180, to=180,
                           resolution=1, command=lambda _: self.preview())
        self.rotation_slider.pack(side="left", fill="x", expand=True)
        self.offset_text = tk.StringVar(self, "0")
        def sync_offset(*_):
            self.offset_text.set(f"{self.offset.get():g}")
        self.offset.trace_add("write", sync_offset)
        def enter_offset(*_):
            try:
                value = float(self.offset_text.get())
                if not -180 <= value <= 180:
                    raise ValueError
            except ValueError:
                self.status.set("Enter a rotation offset between −180° and 180°.")
                return
            self.offset.set(value)
            self.preview()
        entry = ttk.Spinbox(sliderbar, from_=-180, to=180, increment=1,
                            textvariable=self.offset_text, width=5, command=enter_offset)
        entry.pack(side="left")
        entry.bind("<Return>", enter_offset)
        entry.bind("<KP_Enter>", enter_offset)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.tabs.bind("<<NotebookTabChanged>>", lambda _: self.preview())
        self.bind("<Map>", lambda _: self.current())
        self.bind("<<ThemeChanged>>", self.sync_preview_theme)
        self.sync_preview_theme()

    def sync_preview_theme(self, *_):
        from ui.theme_palette import presentation_palette, theme_id
        from matplotlib.colors import to_rgba
        color = presentation_palette(theme_id(self))["surface"]
        surface = ttk.Style(self).lookup("TFrame", "background") or color
        self.rotation_slider.apply_theme({**control_panel_palette(self), "body": surface})
        if self.figure.get_facecolor() != to_rgba(color):
            self.figure.set_facecolor(color)
            self.ax.set_facecolor(color)
            self.canvas.draw_idle()

    def select_results(self, enabled):
        if not self.job:
            if enabled:
                self.result.selection_set(self.result.get_children())
            else:
                self.result.selection_remove(*self.result.selection())
        return "break"

    def table(self, parent, columns, show):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        tree = ttk.Treeview(frame, columns=columns, show=show, height=5, selectmode="browse")
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=65, minwidth=35)
        scroll = ttk.Scrollbar(frame, command=tree.yview)
        scroll.pack(side="right", fill="y")
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(fill="both", expand=True)
        return tree

    def add_frame_control(self, parent, *, main_table=False):
        bar = ttk.Frame(parent)
        ttk.Label(bar, text="Table frame" if main_table else "Ensemble frame").pack(side="left", padx=(4, 3))
        combo = ttk.Combobox(bar, width=8, state="readonly", textvariable=self.frame,
                             postcommand=lambda: combo.configure(values=("Source", *self.frame_numbers())))
        combo.pack(side="left")
        combo.bind("<<ComboboxSelected>>", self.frame_changed)
        if main_table:
            self.mean_count = ttk.Label(bar)
            self.mean_button = ttk.Checkbutton(bar, text="Mean of selected frames",
                                              variable=self.table_mean, command=self.refresh_table)
        self.controls.append(bar)
        self.sync_controls()

    def sync_controls(self):
        for command in self.commands:
            command.refresh()
        self.controls = [bar for bar in self.controls if bar.winfo_exists()]
        for bar in self.controls:
            if (self.rows or self.imported) and not self.job:
                bar.pack(side="left", padx=4)
            else:
                bar.pack_forget()
        sync_scope = self.state.get("sync_atom_display")
        if sync_scope:
            sync_scope(len(self.frame_numbers()) if not self.job else 0)

    def frame_numbers(self):
        return tuple(self.imported) if self.imported else range(1, len(self.rows)+1)

    def capture_imported(self):
        if not self.imported or not self.key or self.key[0] != active_document_id(self.state):
            return None
        from logic.selection_context import ensure_selection_hub
        return dict(frames=self.frame_bytes, active=int(self.frame.get()) if self.frame.get() != "Source" else 0,
                    selected=list(self.overlay), refs=list(ensure_selection_hub(self.state).context.ref_ids),
                    table_mean=self.table_mean.get(), fit_mean=self.state["plot_mean_frames_var"].get(),
                    source_signature=self.source_signature, xyz_metadata=self.xyz_metadata)

    def restore_imported(self, saved):
        if not saved:
            if self.imported:
                self.reset()
            return
        from logic.selection_context import apply_context_to_tree, publish_ref_selection
        index = None
        path = self.state.get("current_structure_path")
        if path and saved.get("source_signature"):
            try:
                stat = Path(path).stat()
                if [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == list(saved["source_signature"]):
                    from ui.components import _current_source_index
                    index = _current_source_index(path)
            except (OSError, ValueError):
                index = None
        self.import_frames(index, saved["frames"], saved["active"], saved=saved)
        self.refresh_views()
        context = publish_ref_selection(self.state, saved["refs"], source="imported_ensemble")
        apply_context_to_tree(self.state, context)

    def import_frames(self, index, coordinates, active, *, saved=None):
        metadata = saved.get("xyz_metadata", {}) if saved else {}
        if coordinates and not metadata and index is not None and index.path.suffix.lower() == ".xyz":
            metadata = {}
            for n in coordinates:
                frame = index.frames[n-1]
                record = {"comment": frame.comment}
                if isinstance(frame.layout, tuple):
                    record["atom_rows"] = index.read_property_rows(n)
                metadata[n] = record
        self.current()
        self.reset()
        self.xyz_metadata = metadata
        if coordinates is None:
            return
        self.graph = build_structure_graph_from_state(self.state)
        self.sampler = MotionSampler(self.graph)
        self.source_index = index
        self.source_signature = saved.get("source_signature") if saved else index.signature
        self.frame_bytes = saved["frames"] if saved else {
            n: np.asarray(xyz, dtype="<f8").tobytes() for n, xyz in coordinates.items()
        }
        self.imported = {n: np.frombuffer(raw, dtype="<f8").reshape(-1, 3)
                         for n, raw in self.frame_bytes.items()}
        # A matched source supplies the periodic cell for XDATCAR. XYZ and
        # ORCA coordinate blocks are already Cartesian and have no cell.
        if index is not None and len(self.imported) > 1:
            self.tabs.tab(self.md_distribution, state="normal")
        self.result.configure(displaycolumns=())
        self.result.heading("#0", text="Source frame")
        for number in coordinates:
            color = frame_color(number)
            self.result.insert("", "end", str(number), text=str(number), image=self.frame_swatches[color])
        self.frame.set(str(active) if active else "Source")
        from logic.molecule_viewer_protocol import MAX_ATOMS
        small = len(coordinates) * len(self.sampler.refs) <= MAX_ATOMS and len(coordinates) <= 64
        self.overlay = tuple(coordinates) if small else ()
        if saved:
            self.overlay = tuple(saved["selected"])
            self.table_mean.set(saved["table_mean"] and bool(self.overlay))
            self.state["plot_mean_frames_var"].set(saved["fit_mean"] and len(self.overlay) > 1)
        if active:
            self.result.selection_set(tuple(map(str, self.overlay or (active,))))
            self.result.focus(str(active))
            self.result.see(str(active))
        if index is not None:
            self.density_button.pack(side="right")
        self.status.set(f"{len(coordinates)} frames loaded" + ("" if small else " · showing active frame"))
        self.master.select(self)
        self.tabs.select(self.results_page)
        self.sync_controls()
        if not saved:
            self.refresh_views()

    def imported_density(self):
        from ui.navigator_density import NavigatorDensity
        if self.source_index:
            NavigatorDensity(self.winfo_toplevel(), self.source_index,
                             next(iter(self.imported)) if self.frame.get() == "Source" else int(self.frame.get()))

    def frame_count(self):
        return len(self.frame_numbers()) if not self.job and self.current() else 0

    def choose_frame(self, number):
        count = self.frame_count()
        if count and (number == 0 or number in self.frame_numbers()):
            self.frame.set(str(number) if number else "Source")
            self.frame_changed()

    def set_selected_overlay(self, numbers):
        fit_mean = self.state["plot_mean_frames_var"]
        if len(self.overlay) > 1 and len(numbers) < 2:
            self.suspended_means = (self.table_mean.get(), fit_mean.get())
            self.table_mean.set(False)
            fit_mean.set(False)
        elif len(numbers) > 1 and self.suspended_means is not None:
            table, fit = self.suspended_means
            self.table_mean.set(table)
            fit_mean.set(fit)
            self.suspended_means = None
        self.overlay = numbers

    def frame_changed(self, *_):
        if not self.current():
            return
        self.set_selected_overlay(())
        n = self.frame.get()
        if n == "Source":
            self.result.selection_remove(*self.result.selection())
        else:
            self.result.selection_set(n)
            self.result.focus(n)
            self.result.see(n)
        self.refresh_views()

    def refresh_structure_overlay(self):
        if self.overlay:
            self.preview()
            from ui.components import _on_tree_select_update_pcs
            from ui.plot_3d_window import _draw_3d_plot
            _on_tree_select_update_pcs(self.state)
            _draw_3d_plot(self.state)

    def refresh_table(self):
        from logic.table_utils import display_ensemble_table
        if not self.overlay:
            self.table_mean.set(False)
        if hasattr(self, "mean_button"):
            if self.overlay:
                self.mean_button.pack(side="left", padx=4)
            else:
                self.mean_button.pack_forget()
            if self.overlay and self.table_mean.get():
                self.mean_count.configure(text=f"{len(self.overlay)} frames")
                self.mean_count.pack(side="left", after=self.mean_button, padx=(3, 5))
            else:
                self.mean_count.pack_forget()
        display_ensemble_table(self.state)
        refresh = self.state.get("rh_refresh_table")
        if refresh:
            refresh()

    def refresh_views(self):
        self.preview()
        self.refresh_table()
        from ui.components import _on_tree_select_update_pcs
        from logic.plot_cartesian import plot_cartesian_graph, _clear_existing_selector
        from ui.plot_3d_window import _draw_3d_plot
        _clear_existing_selector(self.state)
        _on_tree_select_update_pcs(self.state)
        plot_cartesian_graph(self.state)
        _draw_3d_plot(self.state)
        if self.state.get("projection_popup") is not None:
            from ui.projection_window import _draw_projection_plot
            _draw_projection_plot(self.state)
        if self.state.get("pyvista_field_plotter") is not None:
            from ui.plot_3d_pyvista import refresh_pcs_viewer
            refresh_pcs_viewer(self.state, **self.state.get("pcs_scene_kwargs", {}))

    def frame_provenance(self):
        if self.frame.get() == "Source" or not self.current():
            return {}
        from logic.conformer_workflow import xyz_scan_frames
        from logic.export_utils import frame_list_text

        active = int(self.frame.get())
        selected = self.overlay or (active,)
        identities = {}
        origins = []
        kinds = set()
        for n in selected:
            if self.imported:
                generated, source = xyz_scan_frames(self.xyz_metadata.get(n, {}).get("comment", ""))
                if source is None and generated is None:
                    source = n
            else:
                generated, source = n, self.state.get("structure_frame_number") or 1
            identities[n] = generated or source or n
            kinds.add("generated" if generated else "source")
            if source is not None:
                origins.append(source)
        if len(kinds) == 1:
            heading = "Selected generated frames" if "generated" in kinds else "Selected source frames"
        else:
            # Mixed XYZ records have no single original numbering scheme.
            heading = "Selected XYZ frames"
            identities = {n: n for n in selected}
        metadata = {
            "Source frames": frame_list_text(dict.fromkeys(origins)),
            heading: frame_list_text(identities.values()),
            "Active frame at export": identities[active],
        }
        return dict(metadata=metadata, frame_ids=identities)

    def table_export_context(self):
        context = self.frame_provenance()
        if context:
            summary = self.selection_summary()
            context["summary"] = summary
            context["metadata"]["Frame weighting"] = "Equal" if summary else "Active frame only"
        return context

    def selection_summary(self, numbers=None):
        if numbers is None:
            numbers = self.overlay if self.table_mean.get() else ()
        if len(numbers) < 2 or not self.current():
            return None
        from logic.ensemble_summary import EnsembleSummary
        from logic.include_rhombic import pcs_ax_only, pcs_ax_rh
        s = self.state
        try:
            axial = float(s["tensor_entry"].get() or 0)
        except ValueError:
            axial = 0.0
        rhombic = float(s.get("rh_dchi_rh") or 0)
        # Numerical inputs may be edited in place, especially group definitions.
        # Frame generation/import and document changes clear the cache separately.
        inputs = tuple(s.get(k) for k in (
            "metal_ref_id", "x0", "y0", "z0", "fit_override", "tensor", "rh_calc_enabled",
            "pcs_prediction_model", "symavg_members_by_pseudo_id", "atom_ids_eff",
            "ref_label_overrides", "torsion_avg_groups"))
        angles = tuple(s["angle_" + axis + "_var"].get() for axis in "xyz")
        elements = tuple(row[0] for row in (s.get("atom_data_eff") or []))
        key = (tuple(numbers), angles, axial, rhombic, s["torsion_avg_enabled_var"].get(),
               elements, pickle.dumps(inputs))
        if key not in self.mean_summaries:
            frames = (self.prepare_frame(n, for_table=True) for n in numbers)
            summary = EnsembleSummary(numbers, frames, pcs_ax_only(1., axial),
                                      pcs_ax_rh(0., 1., axial, rhombic))
            self.mean_summaries[key] = summary
            if len(self.mean_summaries) > 3:
                self.mean_summaries.popitem(last=False)
        self.mean_summaries.move_to_end(key)
        return self.mean_summaries[key]

    def table_frames(self):
        n = self.frame.get()
        if n == "Source" or not self.current():
            return []
        numbers = self.overlay if self.overlay and self.table_mean.get() else (int(n),)
        return [self.prepare_frame(number, for_table=True) for number in numbers]

    def frame_data(self, *, use_scope=True):
        n = self.frame.get()
        if n == "Source" or not self.current():
            return None
        return self.prepare_frame(int(n), use_scope=use_scope)

    def overlay_data(self, *, use_scope=True):
        if not self.overlay or not self.current():
            return []
        layers = []
        numbers = self.overlay
        if self.imported:
            from logic.molecule_viewer_protocol import MAX_ATOMS
            limit = max(1, min(64, MAX_ATOMS // len(self.sampler.refs)))
            if len(numbers) > limit:
                numbers = tuple(numbers[i] for i in np.linspace(0, len(numbers)-1, limit, dtype=int))
                self.status.set(f"{len(self.imported)} loaded · {len(self.overlay)} selected · {limit} overlaid")
        active = int(self.frame.get())
        if active not in numbers:
            numbers = tuple(sorted((*numbers[:-1], active)))
        for n in numbers:
            frame = self.prepare_frame(n, use_scope=use_scope)
            frame["active"] = n == active
            index = {r: i for i, r in enumerate(frame["ref_ids"])}
            frame["edges"] = [(index[a], index[b]) for a, b in self.graph.edges if a in index and b in index]
            # Connect a representative pseudo atom to the same external neighbours as its members.
            for pseudo, members in self.state.get("symavg_members_by_pseudo_id", {}).items():
                if pseudo in index:
                    neighbors = {r for member in members for r in self.graph.neighbors(member)}
                    frame["edges"].extend((index[pseudo], index[r]) for r in sorted(neighbors) if r in index)
            frame["color"] = frame_color(n)
            layers.append(frame)
        return layers

    def prepare_frame(self, n, *, for_table=False, use_scope=True):
        cache = self.state.get("_rotation_data")
        # A table includes filtered-out Refs. Only share equivalent display scopes.
        scoped = use_scope and self.state.get("atom_display_mode", "Full frame") != "Full frame"
        key = ("frame", n, for_table, scoped)
        if cache is not None and key in cache:
            return cache[key].copy()
        if cache is not None and not for_table and not scoped:
            table = cache.get(("frame", n, True, False))
            if table is not None:
                from logic.visibility import visible_ref_id_set
                atoms = self.state.get("atom_data_eff") or list(zip(table["elements"], *table["coords"].T))
                visible = visible_ref_id_set(self.state, atom_data=atoms, ref_ids=table["ref_ids"])
                if visible.issuperset(table["ref_ids"]):
                    return table.copy()
        from logic.ensemble_view import prepare_frame
        xyz = self.result_xyz(int(n))
        if self.imported:
            center = self.sampler.index[self.state["metal_ref_id"]]
            xyz = xyz - xyz[center] + self.sampler.source[center]
        frame = prepare_frame(self.state, n, self.sampler.refs,
                             [self.graph.atom(r).element for r in self.sampler.refs],
                             xyz, for_table=for_table, use_scope=use_scope)
        # Keep a bounded working set even for a streamed MD mean.
        if cache is not None and len(cache) < 200:
            cache[key] = frame.copy()
        return frame

    def clear_frames(self):
        self.mean_summaries.clear()
        if self.tabs.select() == str(self.md_distribution):
            self.tabs.select(self.results_page)
        self.tabs.tab(self.md_distribution, state="disabled")
        self.md_distribution.clear()
        self.sensitivity.invalidate()
        if self.tabs.select() == str(self.sensitivity):
            self.tabs.select(self.results_page)
        self.tabs.tab(self.sensitivity, state="disabled")
        linked = self.frame.get() != "Source"
        self.suspended_means = None
        self.overlay = ()
        self.frame.set("Source")
        self.rows.clear()
        if self.imported:
            self.imported = {}
            self.frame_bytes = {}
            self.xyz_metadata = {}
            self.source_signature = None
            self.source_index = None
            self.density_button.pack_forget()
            self.result.heading("#0", text="Frame")
            self.result.configure(displaycolumns=("Offsets (°)", "Contacts"))
        self.sync_controls()
        if linked:
            self.after_idle(self.refresh_views)

    def current(self):
        s = self.state
        key = (active_document_id(s), s.get("metal_ref_id"), s.get("structure_frame_number"),
               repr(s.get("atom_data_raw") or s.get("atom_data")), repr(s.get("atom_ids_raw")),
               repr([s.get(k) for k in ("structure_graph_manual_add_edges","structure_graph_manual_remove_edges","structure_graph_config")]))
        if key == self.key:
            return True
        if self.key and self.key[0] == key[0]:
            self.state.pop("motion_scan", None)
        self.key = key
        self.reset()
        return False

    def reset(self):
        if self.job:
            self.after_cancel(self.job)
        self.job = None
        self.motions.clear()
        self.scans.clear()
        self.clear_frames()
        for tree in (self.tree,self.result):
            tree.delete(*tree.get_children())
        self.ax.clear()
        self.ax.set_axis_off()
        self.canvas.draw_idle()
        self.status.set("Detect motions for the current structure.")

    def detect(self):
        self.current()
        if self.imported or self.rows:
            from tkinter import messagebox
            count = len(self.frame_numbers())
            if not messagebox.askokcancel("Detect motions",
                    f"Replace the {count} ensemble frames and detect motions on the source structure?",
                    parent=self.winfo_toplevel(), default="cancel"):
                return
        self.reset()
        self.store_scan()
        self.populate_motions()

    def populate_motions(self, saved=()):
        self.tabs.select(0)
        try:
            self.graph = build_structure_graph_from_state(self.state)
            motions = detect_motions(self.graph, self.state.get("metal_ref_id"))
            self.sampler = MotionSampler(self.graph)
        except ValueError as exc:
            self.status.set(str(exc))
            return
        motions = tuple(dict.fromkeys((*motions, *saved)))
        for n,m in enumerate(motions):
            parent = f"L{m.fragment_id}"
            if not self.tree.exists(parent):
                self.tree.insert("", "end", parent, text=parent, open=True)
            if m.kind == "Bond torsion":
                group = parent+"torsions"
                if not self.tree.exists(group):
                    self.tree.insert(parent, "end", group, text="Bond torsions")
                parent = group
            key = str(n)
            self.motions[key] = m
            axis = self.axis_label(m)
            self.tree.insert(parent, "end", key, text=m.kind, values=("☐", axis))
        if motions:
            self.tree.selection_set("0")
        self.status.set(f"{len(motions)} candidates · check Use to include")

    def store_scan(self):
        from logic.pcs_document import mark_document_mutated
        steps = []
        for key, spec in self.scans.items():
            motion = self.motions[key]
            steps.append(dict(kind=motion.kind, fragment_id=motion.fragment_id,
                              origin_refs=list(motion.origin_refs), endpoint_refs=list(motion.endpoint_refs),
                              moving_refs=list(motion.moving_refs), range=list(spec)))
        if steps != (self.state.get("motion_scan") or []):
            if steps:
                self.state["motion_scan"] = steps
            else:
                self.state.pop("motion_scan", None)
            mark_document_mutated(self.state, "structure")

    def restore_scan(self, steps):
        if not steps:
            if self.scans:
                self.reset()
            return
        self.current()
        self.reset()
        self.state["motion_scan"] = steps
        motions = [EnsembleMotion(s["kind"], s["fragment_id"], tuple(s["origin_refs"]),
                                  tuple(s["endpoint_refs"]), tuple(s["moving_refs"])) for s in steps]
        self.populate_motions(motions)
        keys = {m: k for k, m in self.motions.items()}
        for motion, step in zip(motions, steps):
            self.scans[keys[motion]] = tuple(step["range"])
        self.changed()
        first = next(iter(self.scans))
        self.tree.selection_set(first)
        self.tree.see(first)
        self.select()

    @staticmethod
    def axis_label(m):
        return ",".join(map(str,m.origin_refs))+" → "+",".join(map(str,m.endpoint_refs))

    def click(self,event):
        if self.tree.identify_region(event.x,event.y)=="cell" and self.tree.identify_column(event.x)=="#1":
            key=self.tree.identify_row(event.y)
            if key in self.motions:
                self.tree.selection_set(key)
                return self.toggle(key)

    def toggle(self,key):
        if not self.current() or key not in self.motions or self.job:
            return "break"
        if key in self.scans:
            del self.scans[key]
        else:
            self.scans[key]=(-30.,30.,30.)
        self.changed()
        self.store_scan()
        self.select()
        return "break"

    def changed(self):
        counts=[]
        for key in self.motions:
            self.tree.set(key,"Use","☐")
            self.tree.set(key, "Range (°)", "")
            self.tree.set(key, "Step (°)", "")
        for i,(key,spec) in enumerate(self.scans.items(),1):
            self.tree.set(key,"Use",f"☑ {i}")
            start, end, step = spec
            self.tree.set(key, "Range (°)", f"{start:g} … {end:g}")
            self.tree.set(key, "Step (°)", f"{step:g}")
            counts.append(len(self.angles(spec)))
        self.clear_frames()
        self.result.delete(*self.result.get_children())
        self.status.set(f"{math.prod(counts) if counts else 0} candidate structures")

    @staticmethod
    def angles(spec):
        lo,hi,step=spec
        if not all(map(math.isfinite,spec)) or not -180<=lo<=hi<=180 or step<=0:
            raise ValueError("Use −180 ≤ start ≤ end ≤ 180 and a positive step.")
        size=(hi-lo)/step
        if size>100000:
            raise ValueError("Increase the step for this scan.")
        values=lo+step*np.arange(math.floor(size+1e-10)+1)
        if len(values)>1 and abs(values[-1]-values[0]-360)<1e-9:
            return values[:-1]
        return values

    def selected(self):
        return next(iter(self.tree.selection()),"")

    def apply_range(self):
        key=self.selected()
        if not self.current() or self.job or key not in self.motions:
            return
        try:
            spec=tuple(float(v.get()) for v in self.range_vars)
            self.angles(spec)
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.scans[key]=spec
        self.changed()
        self.store_scan()

    def select(self,*_):
        spec=self.scans.get(self.selected(),(-30,30,30))
        for var,v in zip(self.range_vars,spec):
            var.set(f"{v:g}")
        self.preview()

    def preview(self):
        if not self.current():
            return
        distribution = self.tabs.select() == str(self.md_distribution)
        if distribution and str(self.preview_pane) in self.body.panes():
            self.preview_sash = self.body.sashpos(0)
            self.body.forget(self.preview_pane)
        elif not distribution and str(self.preview_pane) not in self.body.panes():
            self.body.add(self.preview_pane, weight=1)
            if self.preview_sash is not None:
                self.body.sashpos(0, self.preview_sash)
        if distribution:
            self.rotation_controls.pack_forget()
            self.sensitivity_detail.pack_forget()
            self.md_distribution.preview()
            return
        if self.tabs.select() == str(self.sensitivity):
            self.rotation_controls.pack_forget()
            self.sensitivity_detail.pack(side="bottom", fill="x", before=self.canvas.get_tk_widget())
            self.sensitivity.preview()
            return
        self.sensitivity_detail.pack_forget()
        if self.tabs.select() == str(self.results_page):
            self.rotation_controls.pack_forget()
            if self.overlay:
                from ui.ensemble_overlay_plot import draw_overlay
                from ui.plot_3d_window import set_axes_equal
                self.ax.clear()
                self.ax.set_axis_off()
                draw_overlay(self.state, self.ax, "3d")
                set_axes_equal(self.ax)
                self.ax.set_box_aspect((1, 1, 1))
                self.canvas.draw_idle()
            elif self.imported or self.rows:
                number = self.frame.get()
                if number == "Source":
                    self.draw(self.sampler.source)
                else:
                    frame = self.frame_data()
                    if frame and frame["ref_ids"]:
                        self.draw(frame["coords"], refs=frame["ref_ids"])
                    else:
                        self.ax.clear()
                        self.ax.set_axis_off()
                        self.canvas.draw_idle()
            else:
                self.ax.clear()
                self.ax.set_axis_off()
                self.canvas.draw_idle()
            return
        self.rotation_controls.pack(side="bottom", fill="x", before=self.canvas.get_tk_widget())
        m=self.motions.get(self.selected())
        if m:
            self.draw(self.sampler.coordinates([(m,self.offset.get())]),m)

    def draw(self,xyz,m=None,refs=None, *, ax=None):
        ax = self.ax if ax is None else ax
        ax.clear()
        ax.set_axis_off()
        ids=self.sampler.index if refs is None else {r:i for i,r in enumerate(refs)}
        bonds=[(ids[a],ids[b]) for a,b in self.graph.edges if a in ids and b in ids]
        if bonds:
            ax.add_collection3d(Line3DCollection(xyz[np.asarray(bonds)],colors="#8c9aaa",linewidths=.8))
        ax.scatter(*xyz.T,s=5,color="#8995a0")
        if m:
            moving=[ids[r] for r in m.moving_refs]
            moving_set = set(moving)
            arm = [(i,j) for i,j in bonds if i in moving_set and j in moving_set]
            if arm:
                edges = np.asarray(arm)
                ax.add_collection3d(Line3DCollection(self.sampler.source[edges],
                                    colors="#8794a2",linestyles="dashed",linewidths=.8))
                ax.add_collection3d(Line3DCollection(xyz[edges],colors="#c46d2e",linewidths=1.5))
            ax.scatter(*xyz[moving].T,s=14,color="#d57b32")
            start,end=[xyz[[ids[r] for r in refs]].mean(axis=0) for refs in (m.origin_refs,m.endpoint_refs)]
            ax.quiver(*start,*(end-start),color="#2389bc",linewidth=2,arrow_length_ratio=.22)
        source=self.sampler.source if refs is None else xyz
        mid=(source.max(axis=0)+source.min(axis=0))/2
        span=max(np.max(np.abs(xyz-mid)),np.max(np.abs(source-mid)),.5)*1.05
        for n,setlim in enumerate((ax.set_xlim,ax.set_ylim,ax.set_zlim)):
            setlim(mid[n]-span,mid[n]+span)
        ax.set_box_aspect((1,1,1))
        ax.figure.canvas.draw_idle()

    def generate(self):
        if not self.current() or self.job or not self.scans:
            return
        self.changed()
        scans=[(self.motions[k],self.angles(v)) for k,v in self.scans.items()]
        samples=self.sampler.angle_scan(scans)
        self.tabs.select(self.results_page)
        def advance():
            self.job=None
            if not self.current():
                return
            try:
                angles,xyz,hits=next(samples)
            except StopIteration:
                self.status.set(f"{len(self.rows)} generated · select rows to export")
                self.sync_controls()
                if self.rows:
                    if len(self.scans) in (1, 2):
                        self.tabs.tab(self.sensitivity, state="normal")
                    self.result.selection_set("1")
                return
            except ValueError as exc:
                self.status.set(str(exc))
                return
            self.rows.append((angles,len(hits)))
            n=len(self.rows)
            self.result.insert("", "end", str(n), text=str(n), image=self.frame_swatches[frame_color(n)],
                               values=(n," / ".join(f"{a:g}" for a in angles),len(hits)))
            self.job=self.after(1,advance)
        self.job=self.after_idle(advance)

    def result_xyz(self,n):
        if self.imported:
            return self.imported[n][np.asarray(self.sampler.refs)-1]
        angles,hits=self.rows[n-1]
        return self.sampler.coordinates(zip((self.motions[k] for k in self.scans),angles))

    def show_result(self,*_):
        for command in self.commands:
            command.refresh()
        if not self.job and self.current():
            selected = self.result.selection()
            if not selected:
                if self.frame.get() != "Source":
                    self.set_selected_overlay(())
                    self.frame.set("Source")
                    self.refresh_views()
                return
            focused = self.result.focus()
            active = focused if focused in selected else selected[0]
            overlay = tuple(sorted(map(int, selected))) if len(selected) > 1 else ()
            if self.overlay != overlay or self.frame.get() != active:
                self.set_selected_overlay(overlay)
                self.frame.set(active)
                self.refresh_views()

    def use_in_multiconformer(self):
        if self.job or not self.current() or self.state.get("advfit_mc_running"):
            return
        numbers = sorted(map(int, self.result.selection()))
        if len(numbers) >= 2:
            self.state["mc_workspace"].use_ensemble(self, numbers)

    def export(self):
        if not self.current() or self.job or not (self.rows or self.imported):
            return
        selected=sorted(map(int,self.result.selection()))
        if not selected:
            self.status.set("Select result rows to export.")
            return
        path=filedialog.asksaveasfilename(parent=self,defaultextension=".xyz",filetypes=[("XYZ","*.xyz")])
        if path:
            self.write_xyz(Path(path),selected)

    def write_xyz(self,path,selected):
        temp=None
        try:
            with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False,encoding="utf-8") as out:
                temp=Path(out.name)
                for n in selected:
                    if self.imported:
                        metadata = self.xyz_metadata.get(n, {})
                        comment = metadata.get("comment", f"source_frame={n}")
                        print(len(self.sampler.refs), comment, sep="\n", file=out)
                        if "atom_rows" in metadata:
                            for ref in self.sampler.refs:
                                print(metadata["atom_rows"][ref-1], file=out)
                            continue
                        for ref, point in zip(self.sampler.refs, self.result_xyz(n)):
                            print(self.graph.atom(ref).element, *[f"{v:.12f}" for v in point], file=out)
                        continue
                    angles,hits=self.rows[n-1]
                    fields=[f"{self.motions[k].kind.replace(' ','_')}[{self.axis_label(self.motions[k])}]={a:g}" for k,a in zip(self.scans,angles)]
                    print(len(self.sampler.refs),f"generated_frame={n} source_frame={self.state.get('structure_frame_number') or 1} "+" ".join(fields)+f" worsened_contacts={hits}",sep="\n",file=out)
                    for ref,point in zip(self.sampler.refs,self.result_xyz(n)):
                        print(self.graph.atom(ref).element,*[f"{v:.12f}" for v in point],file=out)
            os.replace(temp,path)
        except (OSError, ValueError) as exc:
            self.status.set(str(exc))
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

