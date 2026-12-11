"""Replay a trajectory into density grids; retain one reference geometry."""
from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np

from logic.conformer_overlay import OverlayGeometry
from logic.trajectory_density import accumulate_positions, density_grid, finish_density


from logic.xdatcar import XdatcarIndex, is_xdatcar, xdatcar_frames


def preview_frame(source, frame, cancelled):
    """Return one reference frame with stable file-row identities."""
    number = None if frame.strip().lower() == "last" else int(frame)
    if number is not None and number < 1:
        raise ValueError("Reference frames start at 1.")
    if isinstance(source, XdatcarIndex):
        number = len(source.frames) if number is None else number
        return number, source.elements, source.read_fractional(number), source.cell
    if hasattr(source, "read_frame"):
        number = len(source.frames) if number is None else number
        atoms = source.read_frame(number)
        return number, tuple(a[0] for a in atoms), np.array([a[1:] for a in atoms]), None
    result = None
    for i, (elements, xyz, cell) in enumerate(xdatcar_frames(source), 1):
        if cancelled():
            raise InterruptedError()
        if number is None or i == number:
            result = i, elements, xyz, cell
        if i == number:
            break
    if result is None:
        raise ValueError("Reference frame is outside the trajectory.")
    return result


def atom_ids(text, elements):
    tokens = text.replace(",", " ").split()
    if tokens == ["heavy"]:
        return [i for i, el in enumerate(elements) if el not in ("H", "D", "T")]
    indices = []
    for token in tokens:
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", token)
        if not match:
            raise ValueError("Enter atom IDs or inclusive ranges, for example 1-6 10.")
        first, last = int(match[1]), int(match[2] or match[1])
        if not 1 <= first <= last <= len(elements):
            raise ValueError("Atom ID range is outside the input file.")
        indices.extend(range(first-1, last))
    if len(set(indices)) != len(indices) or any(i < 0 or i >= len(elements) for i in indices):
        raise ValueError("Use distinct 1-based atom IDs within the input file.")
    return indices


@dataclass
class StreamedDensity:
    reference: OverlayGeometry
    number: int
    total: int
    grids: list


def stream_density(source, frame, selected, center, core, focus, cancelled=lambda: False):
    path = Path(getattr(source, "path", source))
    signature = path.stat()

    def frames():
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (signature.st_size, signature.st_mtime_ns):
            raise ValueError("Trajectory changed during analysis.")
        if is_xdatcar(path):
            yield from xdatcar_frames(path, getattr(source, "signature", None))
        else:
            for entry in source.frames:
                atoms = source.read_frame(entry.number)
                yield tuple(a[0] for a in atoms), np.array([a[1:] for a in atoms]), None
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (signature.st_size, signature.st_mtime_ns):
            raise ValueError("Trajectory changed during analysis.")

    number = None if frame.lower().strip() == "last" else int(frame)
    total = 0
    reference = None
    for total, (elements, xyz, cell) in enumerate(frames(), 1):
        if cancelled():
            raise InterruptedError()
        if number is None or total == number:
            reference = elements, xyz, cell
    if reference is None:
        raise ValueError("Reference frame is outside the trajectory.")
    elements, raw, cell = reference
    keep = atom_ids(selected, elements)
    centers = atom_ids(center, elements)
    anchors = atom_ids(core, elements)
    target = atom_ids(focus, elements)
    if not keep or len(centers) > 1 or (cell is not None and not centers):
        raise ValueError("Select skeleton atoms and one center atom for a periodic cell.")
    if anchors and (not centers or len(anchors) < 3):
        raise ValueError("Core alignment needs a center and three or more distinct core IDs.")
    if len(target) > 1 or any(i not in keep for i in target):
        raise ValueError("The optional Ref must be one of the selected skeleton atoms.")

    def relative(x):
        delta = x - x[centers[0]] if centers else x
        return (delta - np.rint(delta)) @ cell if cell is not None else delta

    ref = relative(raw)
    groups = [keep] + ([target] if target else [])
    def aligned_frames():
        for syms, x, _ in frames():
            if cancelled():
                raise InterruptedError()
            if syms != elements:
                raise ValueError("Atom count or element order changed between frames.")
            coords = relative(x)
            if anchors:
                a = coords[anchors]
                b = ref[anchors]
                if min(np.linalg.matrix_rank(a-a.mean(0)), np.linalg.matrix_rank(b-b.mean(0))) < 2:
                    raise ValueError("Degenerate alignment core.")
                u, _, vt = np.linalg.svd(a.T @ b)
                rot = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
                coords = coords @ rot
            yield coords
    lows = np.full((len(groups), 3), np.inf)
    highs = -lows.copy()
    for coords in aligned_frames():
        for j, ids in enumerate(groups):
            lows[j] = np.minimum(lows[j], coords[ids].min(0))
            highs[j] = np.maximum(highs[j], coords[ids].max(0))
    buffers = [density_grid(lo, hi) for lo, hi in zip(lows, highs)]
    for coords in aligned_frames():
        for ids, (origin, counts) in zip(groups, buffers):
            accumulate_positions(counts, origin, coords[ids])
    labels = ["Selected atoms"] + ([f"Ref {target[0]+1}"] if target else [])
    grids = [(label, finish_density(origin, counts)) for label, (origin, counts) in zip(labels, buffers)]
    skeleton = OverlayGeometry(tuple(i+1 for i in keep), tuple(elements[i] for i in keep),
                               ref[keep], np.zeros(3))
    return StreamedDensity(skeleton, number or total, total, grids)
