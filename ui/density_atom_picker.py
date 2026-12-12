"""Reference structure and file-ID picking for streamed trajectory density."""
from threading import Event
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from logic.chem_constants import CPK_COLORS
from logic.streamed_geometry import atom_ids, preview_frame
from ui.plot_3d_window import calculate_bonds
from ui.theme_palette import presentation_palette, theme_id, theme_mode


class DensityAtomPicker(ttk.Frame):
    roles = ("Density", "Center", "Core", "Extra Ref")
    colors = ("#398fc4", "#d05b28", "#8b64ab", "#da9b21")

    def __init__(self, parent, source, fields, pool):
        super().__init__(parent)
        self.source, self.fields, self.pool = source, fields, pool
        self.frame_data = self.request = self.timer = self.draw_timer = self.press = None
        self.geometry_key = None
        self.view_key = None
        self.role = tk.StringVar(self, "Center")
        self.view = tk.StringVar(self, "All atoms")
        self.radius = tk.StringVar(self, "5")
        views = ttk.Frame(self)
        views.pack(fill="x", pady=(0, 4))
        ttk.Label(views, text="View").pack(side="left")
        ttk.Radiobutton(views, text="All atoms", value="All atoms", variable=self.view,
                        command=self.queue_draw).pack(side="left", padx=3)
        self.local_button = ttk.Radiobutton(views, text="Around center", value="Around center",
                                           variable=self.view, command=self.queue_draw)
        self.local_button.pack(side="left", padx=3)
        self.local_button.state(["disabled"])
        ttk.Label(views, text="Radius (Å)").pack(side="left", padx=(8, 3))
        self.radius_box = ttk.Combobox(views, textvariable=self.radius, values=("3", "5", "7", "10"),
                                       width=4, state="disabled")
        self.radius_box.pack(side="left")
        self.radius_box.bind("<<ComboboxSelected>>", self.queue_draw)
        controls = ttk.Frame(self)
        controls.pack(fill="x")
        ttk.Label(controls, text="Click to select").pack(side="left")
        for role in self.roles:
            ttk.Radiobutton(controls, text=role, value=role, variable=self.role).pack(side="left", padx=3)
        ttk.Button(controls, text="Clear group", style="Utility.TButton", command=self.clear).pack(side="right")
        palette = presentation_palette(theme_id(self))
        figure = Figure(figsize=(5, 3.4), facecolor=palette["surface"])
        self.ax = figure.add_axes((0, 0, 1, 1), projection="3d", facecolor=palette["surface"])
        self.ax.set_axis_off()
        self.ax.set_box_aspect((1, 1, 1))
        self.canvas = FigureCanvasTkAgg(figure, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.info = ttk.Label(self)
        self.info.pack(fill="x")
        self.hover = ttk.Label(self, style="Muted.TLabel", text="Drag to rotate · Scroll to zoom")
        self.hover.pack(fill="x")
        self.canvas.mpl_connect("button_press_event", self.on_press)
        self.canvas.mpl_connect("button_release_event", self.on_release)
        self.canvas.mpl_connect("motion_notify_event", self.on_hover)
        self.canvas.mpl_connect("scroll_event", self.zoom)
        fields[0].trace_add("write", self.reload)
        for field in fields[1:]:
            field.trace_add("write", self.queue_draw)
        self.bind("<Destroy>", self.closed)
        self.bind("<<ThemeChanged>>", self.refresh_background, add="+")
        self.reload()

    def refresh_background(self, _event=None):
        color = ttk.Style(self).lookup("TFrame", "background")
        if color:
            rgba = tuple(channel / 65535 for channel in self.winfo_rgb(color)) + (1.0,)
            if self.ax.figure.get_facecolor() != rgba:
                self.ax.figure.set_facecolor(rgba)
                self.ax.set_facecolor(rgba)
                self.queue_draw()

    def clear(self):
        self.fields[self.roles.index(self.role.get())+1].set("")

    def closed(self, event):
        if event.widget is self:
            if self.request:
                self.request.set()
            for timer in (self.timer, self.draw_timer):
                if timer:
                    self.after_cancel(timer)

    def reload(self, *_):
        if self.request:
            self.request.set()
        if self.timer:
            self.after_cancel(self.timer)
        self.request = token = Event()
        self.frame_data = self.geometry_key = self.view_key = None
        self.info.configure(text="Loading reference structure…")
        self.clear_artists()
        self.canvas.draw_idle()
        def submit():
            self.timer = None
            future = self.pool.submit(preview_frame, self.source, self.fields[0].get(), token.is_set)
            def finish():
                self.timer = None
                if token.is_set():
                    return
                if not future.done():
                    self.timer = self.after(40, finish)
                    return
                try:
                    self.frame_data = future.result()
                except (ValueError, OSError, IndexError) as exc:
                    self.info.configure(text=str(exc))
                    return
                self.draw()
            finish()
        self.timer = self.after(180, submit)

    def clear_artists(self):
        for artist in list(self.ax.collections):
            artist.remove()

    def queue_draw(self, *_):
        if self.draw_timer is None:
            self.draw_timer = self.after_idle(self.draw)

    def draw(self):
        self.draw_timer = None
        if self.frame_data is None:
            return
        number, elements, raw, cell = self.frame_data
        groups, errors = [], []
        for role, field in zip(self.roles, self.fields[1:]):
            try:
                group = atom_ids(field.get(), elements)
                if role in ("Center", "Extra Ref") and len(group) > 1:
                    raise ValueError("Choose one atom.")
            except ValueError as exc:
                errors.append(f"{role}: {exc}")
                group = []
            groups.append(group)
        center = groups[1][0] if groups[1] else None
        self.local_button.state(["disabled" if center is None else "!disabled"])
        if center is None:
            self.view.set("All atoms")
        local = self.view.get() == "Around center"
        self.radius_box.configure(state="readonly" if local else "disabled")
        key = (number, center)
        if key != self.geometry_key:
            coords = raw if center is None else raw - raw[center]
            if cell is not None:
                coords = ((coords - np.floor(coords)) if center is None else
                          (coords - np.rint(coords))) @ cell
            self.xyz = coords
            self.bonds = np.asarray(calculate_bonds(coords, elements), dtype=int).reshape(-1, 2)
            self.geometry_key = key
        cutoff = float(self.radius.get()) if local else None
        if self.view_key != (key, cutoff):
            mask = (np.linalg.norm(self.xyz, axis=1) <= cutoff if local else np.ones(len(elements), dtype=bool))
            self.visible_ids = np.flatnonzero(mask)
            self.visible_bonds = self.bonds[mask[self.bonds].all(axis=1)]
            coords = self.xyz[self.visible_ids]
            radius = cutoff * 1.04 if local else max(np.ptp(coords, axis=0).max()*.54, .5)
            mid = self.xyz[center] if local else (coords.max(0)+coords.min(0))/2
            for val, setter in zip(mid, (self.ax.set_xlim, self.ax.set_ylim, self.ax.set_zlim)):
                setter(val-radius, val+radius)
            self.view_key = (key, cutoff)
        self.clear_artists()
        dark = theme_mode(theme_id(self)) == "dark"
        if len(self.visible_bonds):
            self.ax.add_collection3d(Line3DCollection(self.xyz[self.visible_bonds],
                colors="#a9b8c5" if dark else "#87959e", linewidths=1.1 if local else .8,
                alpha=.88 if dark else .72))
        colors = ["#c2c9d0" if dark and elements[i] == "C" else CPK_COLORS.get(elements[i], CPK_COLORS["default"])
                  for i in self.visible_ids]
        self.ax.scatter(*self.xyz[self.visible_ids].T, s=22, c=colors,
                        linewidths=.35, edgecolors="#89949c", depthshade=False)
        for ids, color, size in zip(groups, self.colors, (39, 130, 84, 175)):
            ids = np.intersect1d(ids, self.visible_ids)
            if len(ids):
                self.ax.scatter(*self.xyz[ids].T, s=size, facecolors="none", edgecolors=color,
                                linewidths=1.1, depthshade=False)
        count = f"{len(self.visible_ids)} / {len(elements)} atoms" if local else f"{len(elements)} atoms"
        self.info.configure(text=" · ".join(errors or [f"Frame {number}", count,
                            *(f"{role} {len(g)}" for role,g in zip(self.roles, groups))]))
        self.canvas.draw_idle()

    def nearest(self, event):
        if self.frame_data is None or self.geometry_key is None or event.inaxes is not self.ax:
            return None
        x,y,z = proj3d.proj_transform(*self.xyz[self.visible_ids].T, self.ax.get_proj())
        xy = self.ax.transData.transform(np.column_stack((x,y)))
        dist = np.linalg.norm(xy-(event.x,event.y), axis=1)
        i = np.lexsort((z,dist))[0]
        return int(self.visible_ids[i]) if dist[i] <= 8 else None

    def on_hover(self, event):
        i = self.nearest(event)
        self.hover.configure(text=f"{self.frame_data[1][i]} · ID {i+1}" if i is not None
                             else "Drag to rotate · Scroll to zoom")

    def on_press(self, event):
        self.press = (event.x,event.y) if event.button == 1 and event.inaxes is self.ax else None

    def on_release(self, event):
        start, self.press = self.press, None
        if start is None or np.linalg.norm(np.array(start)-(event.x,event.y)) > 4:
            return
        i = self.nearest(event)
        if i is None:
            return
        role = self.roles.index(self.role.get())
        field = self.fields[role+1]
        if role in (1,3):
            field.set(str(i+1))
        else:
            try:
                ids = set(atom_ids(field.get(), self.frame_data[1]))
            except ValueError as exc:
                self.info.configure(text=str(exc))
                return
            ids.symmetric_difference_update([i])
            field.set(" ".join(str(k+1) for k in sorted(ids)))

    def zoom(self, event):
        if event.inaxes is self.ax and event.step:
            for limits, setter in ((self.ax.get_xlim(), self.ax.set_xlim),
                                   (self.ax.get_ylim(), self.ax.set_ylim),
                                   (self.ax.get_zlim(), self.ax.set_zlim)):
                mid = np.mean(limits)
                setter(*(mid+(np.asarray(limits)-mid)*(.85 if event.step>0 else 1/.85)))
            self.canvas.draw_idle()
