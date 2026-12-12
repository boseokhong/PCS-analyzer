"""Indexed and sequential access to fixed orthogonal VASP Direct trajectories."""
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from logic.structure_frames import StructureFrame, _signature


def is_xdatcar(path):
    name = Path(path).name.lower()
    return name == "xdatcar" or name.startswith("xdatcar.") or name.endswith(".xdatcar")


def _header(stream):
    stream.readline()
    scale = float(stream.readline())
    cell = np.array([list(map(float, stream.readline().split())) for _ in range(3)]) * scale
    metric = cell @ cell.T
    if (cell.shape != (3, 3) or scale <= 0 or not np.isfinite(cell).all()
            or np.linalg.det(cell) == 0 or not np.allclose(metric, np.diag(metric.diagonal()))):
        raise ValueError("Expected fixed orthogonal XDATCAR cell with a positive scale.")
    symbols = stream.readline().decode().split()
    counts = list(map(int, stream.readline().split()))
    if not counts or len(counts) != len(symbols) or min(counts) < 1:
        raise ValueError("Invalid XDATCAR species or atom counts.")
    return tuple(np.repeat(symbols, counts)), cell


def _configuration(line):
    match = re.fullmatch(rb"\s*Direct\s+configuration\s*=\s*(\d+)\s*", line, re.I)
    if not match:
        raise ValueError("Expected a fixed-cell XDATCAR Direct configuration.")
    return match[1].decode()


def _positions(stream, count):
    positions = np.loadtxt([stream.readline() for _ in range(count)], ndmin=2, comments=None)
    if positions.shape != (count, 3) or not np.isfinite(positions).all():
        raise ValueError("Incomplete or invalid XDATCAR frame.")
    return positions


def xdatcar_frames(path, signature=None):
    with Path(path).open("rb") as stream:
        if signature is not None and _signature(stream) != signature:
            raise ValueError("XDATCAR changed. Reopen it before analysis.")
        elements, cell = _header(stream)
        for header in stream:
            if header.strip():
                _configuration(header)
                yield elements, _positions(stream, len(elements)), cell


@dataclass(frozen=True)
class XdatcarIndex:
    path: Path
    frames: tuple
    signature: tuple
    issue: str | None
    elements: tuple
    cell: np.ndarray

    def read_fractional(self, number):
        if not 1 <= number <= len(self.frames):
            raise IndexError("Frame is outside the XDATCAR trajectory.")
        with self.path.open("rb") as stream:
            if _signature(stream) != self.signature:
                raise ValueError("XDATCAR changed. Reopen the trajectory.")
            stream.seek(self.frames[number-1].offset)
            positions = _positions(stream, len(self.elements))
            if _signature(stream) != self.signature:
                raise ValueError("XDATCAR changed while reading a frame.")
        return positions

    def read_frame(self, number):
        cartesian = self.read_fractional(number) @ self.cell
        return [(str(el), *xyz) for el, xyz in zip(self.elements, cartesian)]


def index_xdatcar(path):
    frames = []
    with path.open("rb") as stream:
        signature = _signature(stream)
        elements, cell = _header(stream)
        line = 7
        for header in stream:
            line += 1
            if not header.strip():
                continue
            label = _configuration(header)
            start = stream.tell()
            for _ in elements:
                row = stream.readline()
                if not row.strip() or row.lstrip().lower().startswith(b"direct"):
                    raise ValueError(f"Incomplete XDATCAR configuration {label}.")
            frames.append(StructureFrame(len(frames)+1, line, f"Configuration {label}", len(elements),
                                         "Direct", start, stream.tell(), "xdatcar"))
            line += len(elements)
        if _signature(stream) != signature:
            raise ValueError("XDATCAR changed while indexing.")
    if not frames:
        raise ValueError("No configurations in the XDATCAR trajectory.")
    return XdatcarIndex(path, tuple(frames), signature, None, elements, cell)
