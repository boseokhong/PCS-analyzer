"""Detached selection dialog for indexed XYZ and ORCA geometries."""
from dataclasses import dataclass
import tkinter as tk
import re
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from matplotlib.colors import TABLEAU_COLORS
from logic.chem_constants import CPK_COLORS
from logic.logic_structure_helpers import calculate_bonds, covalent_radii
from ui.control_panel_style import ControlPanelMetrics, ControlPanelSlider, control_panel_palette
from ui.dialog_layout import dialog_actions, fit_dialog


def frame_summary(comment):
    """Put the ORCA trajectory energy ahead of its repeated job path."""
    if comment.startswith("Coordinates from ORCA-job "):
        match = re.search(r"\sE\s+([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)\s*$", comment)
        if match:
            return f"E = {match[1]} Eh"
    return comment


@dataclass(frozen=True)
class EnsembleLoad:
    numbers: tuple
    active: int


def preview_bonds(xyz, elements):
    if len(xyz) <= 300:
        return calculate_bonds(xyz, elements)
    from scipy.spatial import cKDTree
    radii = np.array([covalent_radii.get(el, 0.) for el in elements])
    pairs = cKDTree(xyz).query_pairs(2.1 * radii.max(), output_type="ndarray")
    i, j = pairs.T
    cutoff = 1.05 * (radii[i] + radii[j])
    return pairs[(cutoff > 0) & (np.linalg.norm(xyz[i] - xyz[j], axis=1) <= cutoff)].tolist()


def choose_geometry(parent, index, *, has_shifts=False, for_conformers=False, initial_frame=None):
    """Return one frame, a main Ensemble load, checked conformers, or cancellation."""
    window = tk.Toplevel(parent)
    window.title(f"Geometry Navigator — {index.path.name}")
    window.transient(parent)
    footer = dialog_actions(window)
    footer.pack(side="bottom", fill="x")
    body = ttk.Frame(window, padding=10)
    body.pack(fill="both", expand=True)
    body.columnconfigure(0, weight=1)
    body.columnconfigure(2, weight=2)
    body.rowconfigure(1, weight=1)
    file_label = ttk.Label(body, text=index.path.name)
    file_label.grid(row=0, column=0, sticky="w")
    status = ttk.Label(body)
    status.grid(row=0, column=2, sticky="w", padx=8)
    tree = ttk.Treeview(body, columns=("set", "number", "atoms", "comment"), show="headings",
                        height=13, selectmode="extended")
    for key, title, width in (("set", "Load", 46), ("number", "#", 45), ("atoms", "Atoms", 55), ("comment", "Comment", 190)):
        tree.heading(key, text=title)
        tree.column(key, width=width, minwidth=35, stretch=key == "comment")
    tree.grid(row=1, column=0, sticky="nsew")
    scroll = ttk.Scrollbar(body, orient="vertical", command=tree.yview)
    scroll.grid(row=1, column=1, sticky="ns")
    tree.configure(yscrollcommand=scroll.set)
    for frame in index.frames:
        tree.insert("", "end", iid=str(frame.number), values=("☐", frame.number, frame.atom_count, frame_summary(frame.comment)))

    background = ttk.Style(window).lookup("TFrame", "background") or window.cget("background")
    rgb = window.winfo_rgb(background)
    figure = Figure(figsize=(4.1, 2.85), facecolor=tuple(v / 65535 for v in rgb))
    axes = figure.add_subplot(projection="3d", facecolor=figure.get_facecolor())
    axes.set_axis_off()
    axes.set_box_aspect((1, 1, 1))
    figure.subplots_adjust(0, 0, 1, 1)
    canvas = FigureCanvasTkAgg(figure, master=body)
    canvas.get_tk_widget().grid(row=1, column=2, sticky="nsew")

    metrics = ControlPanelMetrics.from_widget(body)
    controls = ttk.Frame(body)
    controls.grid(row=2, column=2, sticky="ew", padx=(metrics.body_x, 0), pady=(metrics.row_y, 0))
    controls.columnconfigure(1, weight=1)
    total = len(index.frames)
    last_clicked = None
    current = 0
    displayed = None
    result = None
    pending = None
    fitted_radius = None

    def preview():
        nonlocal pending, displayed, fitted_radius
        pending = None
        old_width = abs(np.diff(axes.get_xlim3d())[0])
        zoom = old_width / (2 * fitted_radius) if fitted_radius else 1.0
        for artist in list(axes.collections):
            artist.remove()
        numbers = tuple(map(int, tree.selection()))
        if not numbers:
            status.configure(text="3D preview · No frames selected")
            canvas.draw_idle()
            return
        count = len(numbers)
        # Bound interactive previews, retaining both endpoints of the selection.
        budget = max(1, min(64, 10000 // max(index.frames[n-1].atom_count for n in numbers)))
        if count > budget:
            numbers = tuple(numbers[i] for i in np.linspace(0, count-1, budget, dtype=int))
        colors = tuple(TABLEAU_COLORS.values())
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        elements = None
        try:
            for i, n in enumerate(numbers):
                atoms = index.read_frame(n)
                labels = [a[0] for a in atoms]
                xyz = np.asarray([a[1:] for a in atoms])
                if i == 0:
                    elements = labels
                    bonds = preview_bonds(xyz, labels)
                elif labels != elements:
                    raise ValueError(f"Geometry {n}: atom count or element order differs.")
                low, high = np.minimum(low, xyz.min(axis=0)), np.maximum(high, xyz.max(axis=0))
                color = colors[(n-1) % len(colors)]
                if bonds and (i == 0 or not cloud.get()):
                    axes.add_collection3d(Line3DCollection(xyz[np.asarray(bonds)],
                        colors="#89949c" if count == 1 else color, linewidths=1))
                if count == 1:
                    axes.scatter(*xyz.T, c=[CPK_COLORS.get(e, CPK_COLORS["default"]) for e in labels],
                                 s=26, edgecolors="#89949c", linewidths=.4)
                else:
                    if markers.get() or (not bonds and not cloud.get()):
                        axes.scatter(*xyz.T, color=color, s=12, alpha=.7, linewidths=0)
                    elif not cloud.get() or i == 0:
                        isolated = ~np.isin(np.arange(len(xyz)), bonds)
                        if isolated.any():
                            axes.scatter(*xyz[isolated].T, color=color, s=8)
                    if cloud.get():
                        axes.scatter(*xyz.T, color="#399cb7", s=8, alpha=.28, linewidths=0)
        except (ValueError, OSError) as exc:
            for artist in list(axes.collections):
                artist.remove()
            status.configure(text=str(exc), wraplength=310)
            canvas.draw_idle()
            return
        fitted_radius = max(.5, max(high - low) * .55)
        radius = fitted_radius * zoom
        for center, setter in zip((low + high) / 2, (axes.set_xlim, axes.set_ylim, axes.set_zlim)):
            setter(center - radius, center + radius)
        caption = f"Geometry {current} / {total}" if count == 1 else f"{count} frames"
        if count > budget:
            caption += f" · showing {len(numbers)}"
        status.configure(text=f"3D preview · {caption}")
        displayed = current
        accept.state(["!disabled"])
        if not index.issue:
            density.state(["!disabled"])
        canvas.draw()

    def select(number):
        nonlocal current, displayed, pending, last_clicked
        last_clicked = None
        number = max(1, min(total, int(round(float(number)))))
        if tree.selection() != (str(number),):
            tree.selection_set(str(number))
        tree.focus(str(number))
        tree.see(str(number))
        sync_selection()

    def sync_selection(*_):
        nonlocal current, displayed, pending
        selected = tree.selection()
        focus = last_clicked if last_clicked in selected else tree.focus()
        number = int(focus if focus in selected else selected[0]) if selected else current
        current = number
        displayed = None
        position.set(number)
        jump.set(str(number))
        density.state(["disabled"])
        refresh_actions()
        previous.state(["disabled" if number == 1 else "!disabled"])
        following.state(["disabled" if number == total else "!disabled"])
        if pending is None:
            pending = window.after_idle(preview)

    checked = set()
    accept_ready = False

    def refresh_actions():
        count = len(checked)
        file_label.configure(text=f"{index.path.name} · {count} checked for loading")
        if accept_ready:
            accept.state(["!disabled" if checked or displayed == current else "disabled"])
        add.configure(text=f"Add to Multi-Conformer ({count})")
        add.state(["!disabled" if count else "disabled"])
        select_all.state(["disabled" if count == total else "!disabled"])
        clear_all.state(["!disabled" if count else "disabled"])

    def set_all(enabled):
        desired = {frame.number for frame in index.frames} if enabled else set()
        for number in checked ^ desired:
            tree.set(str(number), "set", "☑" if enabled else "☐")
        checked.clear()
        checked.update(desired)
        refresh_actions()

    def toggle_candidate(number):
        if not number:
            return
        number = int(number)
        if number in checked:
            checked.remove(number)
        else:
            checked.add(number)
        tree.set(str(number), "set", "☑" if number in checked else "☐")
        refresh_actions()
        return "break"

    def click_set(event):
        nonlocal last_clicked
        if tree.identify_region(event.x, event.y) == "cell" and tree.identify_column(event.x) == "#1":
            tree.focus_set()
            return toggle_candidate(tree.identify_row(event.y))
        last_clicked = tree.identify_row(event.y)

    def select_all_preview(_):
        tree.selection_set(tree.get_children())
        return "break"

    def keyboard_navigation(_):
        nonlocal last_clicked
        last_clicked = None

    def accept_set():
        nonlocal result
        if checked:
            result = tuple(sorted(checked))
            window.destroy()

    def accept_frame():
        nonlocal result
        if checked or displayed == current:
            numbers = tuple(sorted(checked))
            if len(numbers) > 1:
                result = numbers if for_conformers else EnsembleLoad(numbers, current if current in checked else numbers[0])
            else:
                result = numbers[0] if numbers else current
            window.destroy()

    previous = ttk.Button(controls, text="Previous", command=lambda: select(current - 1))
    previous.grid(row=0, column=0)
    position = tk.DoubleVar(window)
    slider = ControlPanelSlider(controls, from_=1, to=total, variable=position,
                                resolution=1, command=select, metrics=metrics)
    palette = control_panel_palette(controls)
    slider.apply_theme({**palette, "body": background})
    slider.configure(highlightthickness=1, highlightbackground=background,
                     highlightcolor=palette["primary"], state="disabled" if total == 1 else "normal")
    slider.grid(row=0, column=1, sticky="ew", padx=metrics.column_gap)
    following = ttk.Button(controls, text="Next", command=lambda: select(current + 1))
    following.grid(row=0, column=2)
    jump = tk.StringVar(window)
    entry = ttk.Spinbox(controls, from_=1, to=total, width=5, textvariable=jump)
    def go_to_frame(*_):
        try:
            select(int(jump.get()))
        except ValueError:
            pass
        jump.set(str(current))
    entry.configure(command=go_to_frame)
    entry.grid(row=0, column=3, padx=(6, 0))
    entry.bind("<Return>", go_to_frame)
    modes = ttk.Frame(body)
    modes.grid(row=2, column=0, sticky="w", pady=(metrics.row_y, 0))
    markers, cloud = tk.BooleanVar(window), tk.BooleanVar(window)
    for label, variable in (("Atom markers", markers), ("Atom trajectory cloud", cloud)):
        ttk.Checkbutton(modes, text=label, variable=variable, command=sync_selection).pack(side="left", padx=3)
    if index.issue:
        ttk.Label(body, text=index.issue, wraplength=540).grid(row=3, columnspan=3, sticky="w")
    if has_shifts:
        ttk.Label(body, text="Load Geometry clears current PCS and shift assignments.",
                  wraplength=540).grid(row=4, columnspan=3, sticky="w")
    add = ttk.Button(footer, text="Add to Multi-Conformer (0)", command=accept_set)
    add.pack(side="right", padx=(6, 0))
    list_actions = ttk.Frame(footer)
    list_actions.pack(side="left")
    select_all = ttk.Button(list_actions, text="Select all", style="Utility.TButton", command=lambda: set_all(True))
    clear_all = ttk.Button(list_actions, text="Clear all", style="Utility.TButton", command=lambda: set_all(False))
    select_all.pack(side="left")
    clear_all.pack(side="left", padx=(metrics.body_y, 0))
    refresh_actions()
    def open_density():
        from ui.navigator_density import NavigatorDensity
        window.destroy()
        parent.after_idle(lambda: NavigatorDensity(parent, index, current))
    density = ttk.Button(footer, text="Trajectory density…", command=open_density)
    density.pack(side="right", padx=4)
    if index.issue:
        density.state(["disabled"])
    tree.bind("<Button-1>", click_set)
    tree.bind("<KeyPress>", keyboard_navigation)
    tree.bind("<Control-a>", select_all_preview)
    tree.bind("<space>", lambda _: toggle_candidate(tree.focus()))
    accept = ttk.Button(footer, text="Add Geometry" if for_conformers else "Load Geometry",
                        command=accept_frame)
    accept.pack(side="right")
    accept_ready = True
    ttk.Button(footer, text="Cancel", command=window.destroy).pack(side="right", padx=6)
    tree.bind("<<TreeviewSelect>>", sync_selection)
    window.bind("<Escape>", lambda _: window.destroy())
    select(initial_frame or (1 if index.path.suffix.lower() == ".xyz" else total))
    try:
        fit_dialog(window)
        tree.focus_set()
        window.grab_set()
        parent.wait_window(window)
    finally:
        if pending is not None:
            parent.after_cancel(pending)
        figure.clear()
        if window.winfo_exists():
            window.destroy()
    return result
