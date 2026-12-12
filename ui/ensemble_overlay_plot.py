"""Frame-coloured comparison layers on the existing Matplotlib plot axes."""
import numpy as np
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from logic.selection_context import ensure_selection_hub, publish_ref_selection


def draw_overlay(state, ax, view):
    key = "ensemble_unscoped_layers" if view == "cartesian" else "ensemble_overlay_data"
    layers = state.get(key, lambda: [])()
    if not layers:
        return None
    selected = ensure_selection_hub(state).context.primary_ref_id
    targets = []
    shifts = state.get("delta_exp_values", {})
    markers = bool(state.get("ensemble_atom_markers") and state["ensemble_atom_markers"].get())
    cloud = bool(state.get("ensemble_atom_cloud") and state["ensemble_atom_cloud"].get())
    mean_fit = view == "cartesian" and bool(state.get("cartesian_mean_description"))
    def positions(frame):
        refs = np.asarray(frame["ref_ids"], dtype=int)
        if view == "polar":
            theta = frame["theta"]
            if state["plot_90_var"].get():
                theta = np.minimum(theta, np.pi - theta)
            points = np.column_stack((theta, frame["radius"]))
        elif view == "cartesian":
            from logic.plot_cartesian import _safe_float
            refs = np.array([r for r in refs if _safe_float(shifts.get(r)) is not None
                             and np.isfinite(float(shifts[r]))], dtype=int)
            points = np.array([(frame["gax"][r], float(shifts[r])) for r in refs]).reshape(-1, 2)
        else:
            points = frame["coords"]
        return refs, points

    updates = []
    for frame in layers:
        refs, points = positions(frame)
        color = frame["color"]
        if not len(points):
            continue
        artists = []
        def scatter(index, **style):
            artist = ax.scatter(*points[index].T, **style)
            artists.append((artist, index, False))
            return artist

        if view == "cartesian":
            scatter(slice(None), s=12, color=color, alpha=.18 if mean_fit else .4,
                       linewidths=0, zorder=1 if mean_fit else 6)
        else:
            edges = np.asarray(frame["edges"], dtype=int).reshape(-1, 2)
            active = frame.get("active", frame is layers[0])
            muted = view == "polar" and not active
            if active or not cloud:
                if len(edges):
                    collection = Line3DCollection if view == "3d" else LineCollection
                    lines = collection(points[edges], colors=color, alpha=.21 if muted else .8,
                                       linewidths=.55 if muted else 1.15, zorder=4 if active else 3)
                    artists.append((lines, edges, True))
                    if view == "3d":
                        ax.add_collection3d(lines)
                    else:
                        ax.add_collection(lines)
                isolated = ~np.isin(np.arange(len(points)), edges)
                if isolated.any() and not markers:
                    scatter(isolated, s=9, color=color, linewidths=0)
            if cloud:
                scatter(slice(None), s=9, color="#399cb7", alpha=.28, linewidths=0, zorder=5)
            if markers:
                scatter(slice(None), s=19, color=color, alpha=.78, linewidths=0, zorder=6)
            if view == "3d":
                ax.auto_scale_xyz(*points.T, had_data=True)
        indices = np.flatnonzero(refs == selected)
        if len(indices):
            marker = scatter(indices, s=58, facecolors=color if view == "cartesian" else "none",
                                edgecolors="#242424" if view == "cartesian" else color,
                                linewidths=.9, alpha=.35 if mean_fit else 1, zorder=2 if mean_fit else 12)
            marker.set_gid(f"ensemble-{frame['number']}-ref-{selected}")
        updates.append((frame["number"], artists))
        targets.append((refs, points))
    def pick(event, *, max_distance_sq=49):
        if event.inaxes is not ax or event.button != 1:
            return False
        best = None
        for refs, points in targets:
            projected = points
            if view == "3d":
                projected = np.column_stack(proj3d.proj_transform(*points.T, ax.get_proj())[:2])
            delta = ax.transData.transform(projected) - [event.x, event.y]
            distances = np.einsum("ij,ij->i", delta, delta)
            i = int(np.argmin(distances))
            if distances[i] <= max_distance_sq and (best is None or distances[i] < best[0]):
                best = (distances[i], int(refs[i]))
        if best is not None:
            publish_ref_selection(state, [best[1]], source="ensemble_overlay")
        return best is not None
    def rotate():
        frames = state[key]()
        if [f["number"] for f in frames] != [n for n, _ in updates]:
            return False
        for i, (frame, (_, artists)) in enumerate(zip(frames, updates)):
            refs, points = positions(frame)
            if not np.array_equal(refs, targets[i][0]):
                return False
            for artist, index, line in artists:
                coords = points[index]
                if line:
                    artist.set_segments(coords)
                elif view == "3d":
                    artist._offsets3d = tuple(coords.T)
                else:
                    artist.set_offsets(coords)
            targets[i] = (refs, points)
        return True

    pick.rotate = rotate
    return pick
