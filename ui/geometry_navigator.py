"""Detached selection dialog for indexed XYZ and ORCA geometries."""
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from logic.chem_constants import CPK_COLORS
from logic.logic_structure_helpers import calculate_bonds
from ui.dialog_layout import dialog_actions, fit_dialog


def choose_geometry(parent, index, *, has_shifts=False, for_conformers=False):
    """Return the previewed ordinal, a tuple of checked candidates, or None."""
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
    ttk.Label(body, text=index.path.name).grid(row=0, column=0, sticky="w")
    status = ttk.Label(body)
    status.grid(row=0, column=2, sticky="w", padx=8)
    tree = ttk.Treeview(body, columns=("set", "number", "atoms", "comment"), show="headings",
                        height=13, selectmode="browse")
    for key, title, width in (("set", "Set", 40), ("number", "#", 45), ("atoms", "Atoms", 55), ("comment", "Comment", 190)):
        tree.heading(key, text=title)
        tree.column(key, width=width, minwidth=35, stretch=key == "comment")
    tree.grid(row=1, column=0, sticky="nsew")
    scroll = ttk.Scrollbar(body, orient="vertical", command=tree.yview)
    scroll.grid(row=1, column=1, sticky="ns")
    tree.configure(yscrollcommand=scroll.set)
    for frame in index.frames:
        tree.insert("", "end", iid=str(frame.number), values=("☐", frame.number, frame.atom_count, frame.comment))

    background = ttk.Style(window).lookup("TFrame", "background") or window.cget("background")
    rgb = window.winfo_rgb(background)
    figure = Figure(figsize=(4.1, 3.2), facecolor=tuple(v / 65535 for v in rgb))
    axes = figure.add_subplot(projection="3d", facecolor=figure.get_facecolor())
    axes.set_axis_off()
    axes.set_box_aspect((1, 1, 1))
    figure.subplots_adjust(0, 0, 1, 1)
    canvas = FigureCanvasTkAgg(figure, master=body)
    canvas.get_tk_widget().grid(row=1, column=2, sticky="nsew")

    controls = ttk.Frame(body)
    controls.grid(row=2, column=2, sticky="ew", padx=6)
    controls.columnconfigure(1, weight=1)
    total = len(index.frames)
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
        try:
            atoms = index.read_frame(current)
        except (ValueError, OSError) as exc:
            status.configure(text=str(exc), wraplength=310)
            canvas.draw()
            return
        elements = [a[0] for a in atoms]
        xyz = np.array([a[1:] for a in atoms])
        # The existing distance-based bond helper allocates N x N distances.
        # Keep large previews responsive by drawing atoms alone.
        if len(atoms) <= 300:
            bonds = calculate_bonds(xyz, elements)
            if bonds:
                axes.add_collection3d(Line3DCollection(xyz[np.asarray(bonds)], colors="#89949c", linewidths=1))
        axes.scatter(*xyz.T, c=[CPK_COLORS.get(e, CPK_COLORS["default"]) for e in elements],
                     s=26, edgecolors="#89949c", linewidths=.4)
        # Fit coordinates without resetting camera angles when the frame changes.
        low, high = xyz.min(axis=0), xyz.max(axis=0)
        fitted_radius = max(.5, max(high - low) * .55)
        radius = fitted_radius * zoom
        for center, setter in zip((low + high) / 2, (axes.set_xlim, axes.set_ylim, axes.set_zlim)):
            setter(center - radius, center + radius)
        status.configure(text=f"3D preview · Geometry {current} / {total}")
        displayed = current
        accept.state(["!disabled"])
        canvas.draw()

    def select(number):
        nonlocal current, displayed, pending
        number = max(1, min(total, int(round(float(number)))))
        if number == current:
            return
        current = number
        displayed = None
        tree.selection_set(str(number))
        tree.focus(str(number))
        tree.see(str(number))
        position.set(number)
        jump.set(str(number))
        accept.configure(text=f"Add Geometry #{number}" if for_conformers else f"Load Geometry #{number}")
        accept.state(["disabled"])
        previous.state(["disabled" if number == 1 else "!disabled"])
        following.state(["disabled" if number == total else "!disabled"])
        if pending is None:
            pending = window.after_idle(preview)

    checked = set()

    def toggle_candidate(number):
        if not number:
            return
        number = int(number)
        if number in checked:
            checked.remove(number)
        else:
            checked.add(number)
        tree.set(str(number), "set", "☑" if number in checked else "☐")
        add.configure(text=f"Add to Multi-Conformer ({len(checked)})")
        add.state(["!disabled" if checked else "disabled"])
        return "break"

    def click_set(event):
        if tree.identify_region(event.x, event.y) == "cell" and tree.identify_column(event.x) == "#1":
            tree.focus_set()
            return toggle_candidate(tree.identify_row(event.y))

    def accept_set():
        nonlocal result
        if checked:
            result = tuple(sorted(checked))
            window.destroy()

    def accept_frame():
        nonlocal result
        if displayed == current:
            result = current
            window.destroy()

    previous = ttk.Button(controls, text="Previous", command=lambda: select(current - 1))
    previous.grid(row=0, column=0)
    position = tk.DoubleVar(window)
    ttk.Scale(controls, from_=1, to=max(2, total), variable=position, command=select).grid(
        row=0, column=1, sticky="ew", padx=5)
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
    if index.issue:
        ttk.Label(body, text=index.issue, wraplength=540).grid(row=3, columnspan=3, sticky="w")
    if has_shifts:
        ttk.Label(footer, text="Load Geometry clears current PCS and shift assignments.",
                  wraplength=260).pack(side="left")
    add = ttk.Button(footer, text="Add to Multi-Conformer (0)", command=accept_set)
    add.state(["disabled"])
    add.pack(side="right", padx=(6, 0))
    tree.bind("<Button-1>", click_set)
    tree.bind("<space>", lambda _: toggle_candidate(tree.focus()))
    accept = ttk.Button(footer, command=accept_frame)
    accept.pack(side="right")
    ttk.Button(footer, text="Cancel", command=window.destroy).pack(side="right", padx=6)
    tree.bind("<<TreeviewSelect>>", lambda _: select(tree.selection()[0]) if tree.selection() else None)
    window.bind("<Escape>", lambda _: window.destroy())
    select(1 if index.path.suffix.lower() == ".xyz" else total)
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
