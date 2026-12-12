"""Publication figure preview for the current mapped geometry comparison."""
from io import BytesIO
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from PIL import Image, ImageTk

from logic.chem_constants import CPK_COLORS


def _sticks(plotter, pv, geo, pairs, frame_color, element_colors):
    xyz = geo.coordinates
    if not len(pairs):
        return
    midpoints = xyz[pairs].mean(axis=1)
    ends = pairs.ravel()
    colors = np.array([CPK_COLORS.get(e, "#777777") if e != "C" else "#535963"
                       for e in geo.elements]) if element_colors else None
    halves = np.stack((xyz[ends], np.repeat(midpoints, 2, axis=0)), axis=1)
    for color in np.unique(colors[ends]) if element_colors else [frame_color]:
        segments = halves[colors[ends] == color] if element_colors else halves
        lines = pv.line_segments_from_points(segments.reshape(-1, 3))
        plotter.add_mesh(lines.tube(radius=.075, n_sides=12), color=color, smooth_shading=True)


def render_figure(view):
    cloud = view.show_cloud.get()
    single = cloud or view.show_density.get()
    markers = view.show_atoms.get()
    legend = view.axes.get_legend()
    handles = list(legend.legend_handles)
    labels = [t.get_text() for t in legend.get_texts()]
    if single:
        for i, label in enumerate(labels):
            if label.endswith(" (reference)"):
                handles[i] = Line2D([], [], color="#535963", marker="o" if markers else "",
                                    markerfacecolor=view.colors[view.reference_index])
                labels[i] += " · element-colored sticks"
    return render_scene(view.data, view.bonds, view.colors, view.reference_index, single, markers, cloud,
                        view.surface_meshes, view.surface_style.get(), float(view.opacity.get()) / 100,
                        (view.axes.azim, view.axes.elev, view.axes.roll), handles, labels,
                        legend.get_title().get_text())


def render_scene(data, bonds, colors, reference_index, single, markers, cloud, surfaces, style,
                 opacity, angles, handles, labels, title):
    import pyvista as pv

    plotter = pv.Plotter(off_screen=True, window_size=(1500, 1500))
    try:
        plotter.set_background("white")
        plotter.enable_depth_peeling(number_of_peels=32, occlusion_ratio=0)
        for i, (geo, pairs, color) in enumerate(zip(data, bonds, colors)):
            xyz = geo.coordinates
            visible = not single or i == reference_index
            if visible:
                _sticks(plotter, pv, geo, pairs, color[:3], single)
            if markers or visible:
                points = xyz if markers else xyz[~np.isin(np.arange(len(xyz)), pairs)]
                if len(points):
                    plotter.add_points(points, color=color[:3], point_size=14,
                                       render_points_as_spheres=True)
        if cloud:
            plotter.add_points(np.concatenate([g.coordinates for g in data]),
                               color="#17becf", point_size=5, opacity=.18, render_points_as_spheres=True)
        for triangles, color in surfaces:
            faces = np.column_stack((np.full(len(triangles), 3), np.arange(triangles.size // 3).reshape(-1, 3)))
            mesh = pv.PolyData(triangles.reshape(-1, 3), faces).clean()
            wire = style == "Mesh"
            plotter.add_mesh(mesh, color=color, style="wireframe" if wire else "surface",
                             line_width=1, smooth_shading=not wire, opacity=opacity,
                             ambient=.35, diffuse=.65, specular=.12)
        az, el, roll = np.radians(angles)
        eye = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
        right = np.array([-np.sin(az), np.cos(az), 0])
        up = np.cross(eye, right)*np.cos(roll) + right*np.sin(roll)
        center = np.asarray(plotter.center)
        plotter.camera_position = [center + eye * max(plotter.length, 1), center, up]
        plotter.enable_parallel_projection()
        plotter.reset_camera()
        pixels = plotter.screenshot(return_img=True)
    finally:
        plotter.close()

    # Keep text and swatches at print resolution independently of the 3D viewport.
    fig = Figure(figsize=(5, 5), dpi=300, facecolor="white")
    panel = fig.add_axes((0, 0, 1, 1))
    panel.imshow(pixels)
    panel.set_axis_off()
    panel.legend(handles, labels, title=title, loc="upper left",
                 bbox_to_anchor=(.98, .96), frameon=False, fontsize=8)
    payload = BytesIO()
    fig.savefig(payload, format="png", dpi=300, bbox_inches="tight", pad_inches=.08)
    payload.seek(0)
    with Image.open(payload) as image:
        return image.convert("RGB")


def show_figure(view, previous):
    image = render_figure(view)
    return show_snapshot(view.window, image, previous, view.open_figure)


def show_snapshot(parent, image, previous=None, refresh=None):
    if previous is not None and previous.winfo_exists():
        window = previous
    else:
        window = tk.Toplevel(parent)
        window.title(f"Figure view — {parent.title()}")
        footer = ttk.Frame(window, padding=6)
        footer.pack(side="bottom", fill="x")
        def save():
            path = filedialog.asksaveasfilename(parent=window, defaultextension=".png",
                                                filetypes=[("PNG image", "*.png")])
            if path:
                try:
                    window.figure_image.save(path, format="PNG", dpi=(300, 300))
                except OSError as exc:
                    messagebox.showerror("Save figure", str(exc), parent=window)
        ttk.Button(footer, text="Save PNG…", command=save).pack(side="right")
        if refresh is not None:
            ttk.Button(footer, text="Refresh from overlay", command=refresh).pack(side="left")
        window.panel = ttk.Label(window, anchor="center")
        window.panel.pack(fill="both", expand=True)
        def resize(event):
            preview = window.figure_image.copy()
            preview.thumbnail((max(event.width, 1), max(event.height, 1)), Image.Resampling.LANCZOS)
            window.preview = ImageTk.PhotoImage(preview, master=window)
            window.panel.configure(image=window.preview)
        window.panel.bind("<Configure>", resize)
        window.geometry(f"{min(900, window.winfo_screenwidth()*4//5)}x{min(650, window.winfo_screenheight()*4//5)}")
    window.figure_image = image
    window.panel.event_generate("<Configure>", width=window.panel.winfo_width(), height=window.panel.winfo_height())
    window.lift()
    return window
