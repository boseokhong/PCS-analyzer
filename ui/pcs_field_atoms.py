"""Ref-aware structure layers for the PCS field plotter."""
import numpy as np
from logic.selection_context import ensure_selection_hub, publish_ref_selection


class FieldAtoms:
    def __init__(self, plotter, state):
        from vtkmodules.vtkRenderingCore import vtkCellPicker
        self.plotter = plotter
        self.state = state
        self.picker = vtkCellPicker()
        self.picker.PickFromListOn()
        self.targets = {}
        self.layers = []
        self.marks = []
        self.observers = []
        self.subscription = None
        self.press_xy = None

    def target(self, actor, refs):
        self.picker.AddPickList(actor)
        self.targets[actor.GetAddressAsString("")] = refs

    def layer(self, refs, xyz, color):
        self.layers.append((dict(zip(refs, xyz)), color))

    def highlight(self, ref):
        for actor in self.marks:
            self.plotter.remove_actor(actor, reset_camera=False, render=False)
        self.marks.clear()
        if ref is not None:
            for positions, color in self.layers:
                if ref in positions:
                    actor = self.plotter.add_points(np.array([positions[ref]]), color=color,
                        point_size=17, render_points_as_spheres=True, pickable=False,
                        reset_camera=False, render=False)
                    self.marks.append(actor)
        if self.subscription is not None:
            self.plotter.render()

    def attach(self):
        iren = self.plotter.iren.interactor
        style = iren.GetInteractorStyle()
        def press(*_):
            self.press_xy = iren.GetEventPosition()
        def release(*_):
            xy = iren.GetEventPosition()
            start, self.press_xy = self.press_xy, None
            if start is not None and np.linalg.norm(np.subtract(start, xy)) <= 3:
                self.pick(*xy)
        for obj, event, callback in ((iren, "LeftButtonPressEvent", press),
                                     (style, "LeftButtonReleaseEvent", release)):
            self.observers.append((obj, obj.AddObserver(event, callback)))
        hub = ensure_selection_hub(self.state)
        self.subscription = hub.subscribe(lambda context: self.highlight(context.primary_ref_id))

    def pick(self, x, y):
        if self.picker.Pick(x, y, 0, self.plotter.renderer):
            actor = self.picker.GetActor()
            refs = self.targets.get(actor.GetAddressAsString("")) if actor is not None else None
            if refs is not None:
                index = 0 if len(refs) == 1 else self.picker.GetPointId()
                if 0 <= index < len(refs):
                    ref = int(refs[index])
                    def publish():
                        if self.state.get("_pcs_field_atoms") is self:
                            publish_ref_selection(self.state, [ref], source="pcs_field_3d")
                    self.state["root"].after_idle(publish)

    def detach(self):
        if self.subscription is not None:
            ensure_selection_hub(self.state).unsubscribe(self.subscription)
            self.subscription = None
        for owner, tag in self.observers:
            owner.RemoveObserver(tag)
        self.observers.clear()


def add_field_layers(plotter, state, data, frames, base_actors, show_atoms, show_h, show_bonds):
    import pyvista as pv
    display = FieldAtoms(plotter, state)
    for actor, ref in base_actors:
        display.target(actor, [ref])
    for frame in frames or [data]:
        refs = np.asarray(frame["ref_ids"], dtype=int)
        visible = np.array([show_h or str(e).strip().upper() != "H" for e in frame["elements"]], dtype=bool)
        xyz = np.asarray(frame["coords"])
        color = frame.get("color", "gold")
        if show_atoms and np.any(visible):
            display.layer(refs[visible], xyz[visible], color)
            if frames:
                cloud = plotter.add_points(xyz[visible], color=color, point_size=6,
                    opacity=.6, render_points_as_spheres=True, reset_camera=False)
                display.target(cloud, refs[visible])
        if frames and show_bonds:
            edges = [(i,j) for i,j in frame["edges"] if visible[i] and visible[j]]
            if edges:
                mesh = pv.PolyData(xyz)
                mesh.lines = np.column_stack((np.full(len(edges), 2), edges)).ravel()
                plotter.add_mesh(mesh, style="wireframe", color=color, opacity=.4,
                                 line_width=1, pickable=False, reset_camera=False)
    display.highlight(ensure_selection_hub(state).context.primary_ref_id)
    if state.get("pyvista_field_plotter") is plotter:
        state["_pcs_field_atoms"] = display
        display.attach()


def detach_field_atoms(state):
    display = state.pop("_pcs_field_atoms", None)
    if display is not None:
        display.detach()
