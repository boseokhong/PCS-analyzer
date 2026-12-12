"""Shared document display scope for the structural plot windows."""
import math
import tkinter as tk
from tkinter import simpledialog, ttk


def show_trajectory_atoms(state, frame_count):
    return bool(state.get("structure_frame_number") or frame_count
                or state.get("atom_display_mode", "Full frame") != "Full frame")


def scope_caption(state):
    mode = state.get("atom_display_mode", "Full frame")
    if mode == "Around metal center":
        return f"Trajectory atoms · {state.get('atom_display_radius', 8):g} Å"
    if mode == "Selected atoms":
        return f"Trajectory atoms · {len(state.get('atom_display_refs', ()))} selected"
    return "Trajectory atoms"


def set_atom_scope(state, mode, radius=None):
    if mode == "Selected atoms":
        tree = state["tree"]
        state["atom_display_refs"] = tuple(int(tree.item(row, "values")[0]) for row in tree.selection())
    if radius is not None:
        state["atom_display_radius"] = radius
    state["atom_display_mode"] = mode
    sync = state.get("sync_atom_display")
    if sync:
        sync()
    from ui.components import _on_tree_select_update_pcs
    from ui.plot_3d_window import _draw_3d_plot
    from ui.projection_window import _draw_projection_plot
    _on_tree_select_update_pcs(state)
    _draw_3d_plot(state)
    win = state.get("projection_popup")
    if win is not None and win.winfo_exists():
        _draw_projection_plot(state)
    if state.get("pyvista_field_plotter") is not None:
        from ui.plot_3d_pyvista import refresh_pcs_viewer
        refresh_pcs_viewer(state, **(state.get("pcs_scene_kwargs") or {}))


def add_scope_button(parent, state, *, hide_empty_toolbar=False):
    caption = state.get("atom_scope_caption_var")
    if caption is None:
        caption = tk.StringVar(state["root"], scope_caption(state))
        state["atom_scope_caption_var"] = caption
        controls = state["atom_scope_buttons"] = {}

        def sync(frame_count=None):
            if frame_count is None:
                frame_count = state.get("ensemble_frame_count", lambda: 0)()
            visible = show_trajectory_atoms(state, frame_count)
            caption.set(scope_caption(state))
            for widget, standalone in list(controls.items()):
                if not widget.winfo_exists():
                    del controls[widget]
                    continue
                if visible and not widget.winfo_manager():
                    siblings = widget.master.pack_slaves()
                    widget.pack(side="right", padx=4, before=siblings[0] if siblings else None)
                elif not visible:
                    widget.pack_forget()
                if standalone:
                    if visible:
                        widget.master.grid()
                    else:
                        widget.master.grid_remove()

        state["sync_atom_display"] = sync
    button = ttk.Menubutton(parent, textvariable=caption, style="AtomScope.TMenubutton")
    state["atom_scope_buttons"][button] = hide_empty_toolbar
    state["sync_atom_display"]()
    menu = tk.Menu(button, tearoff=False)
    button.configure(menu=menu)

    def around():
        from logic.pcs_document import active_document_id
        owner = active_document_id(state)
        radius = simpledialog.askfloat("Around metal center", "Radius (Å)", parent=button.winfo_toplevel(),
                                       initialvalue=state.get("atom_display_radius", 8.0), minvalue=0.001)
        if radius is not None and math.isfinite(radius) and active_document_id(state) == owner:
            set_atom_scope(state, "Around metal center", radius)

    menu.add_command(label="Full frame", command=lambda: set_atom_scope(state, "Full frame"))
    menu.add_command(label="Use selected table atoms", command=lambda: set_atom_scope(state, "Selected atoms"))
    menu.add_command(label="Around metal center…", command=around)
    return button

