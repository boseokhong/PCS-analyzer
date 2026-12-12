"""Index XYZ frames and supported ORCA coordinate blocks without retaining their atoms."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import os
from pathlib import Path
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from logic.xdatcar import XdatcarIndex


Atom = tuple[str, float, float, float]
BOHR_TO_ANGSTROM = 0.529177210903
_ORCA_HEADER = re.compile(rb"CARTESIAN\s+COORDINATES\s*\(\s*(ANGSTROEM|BOHR)\s*\)", re.I)
_SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La "
    "Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po "
    "At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg "
    "Cn Nh Fl Mc Lv Ts Og"
).split()
_ATOMIC_NUMBER = {symbol: z for z, symbol in enumerate(_SYMBOLS, 1)}


@dataclass(frozen=True)
class StructureFrame:
    number: int
    header_line: int
    comment: str
    atom_count: int
    source_unit: str
    offset: int
    end: int
    layout: str | tuple[int, int, int]


def _signature(stream):
    stat = os.fstat(stream.fileno())
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _atom(line, layout):
    parts = line.decode("utf-8-sig", errors="replace").split()
    if isinstance(layout, tuple):
        species, position, width = layout
        if len(parts) != width:
            raise ValueError(f"Properties declares {width} columns, found {len(parts)}")
        return (parts[species], *(float(v) for v in parts[position:position + 3]))
    if layout != "orca" and parts and parts[0].lstrip("+-").isdigit():
        parts = parts[1:]
    if len(parts) < 4:
        raise ValueError("expected an element and three coordinates")
    element = parts[0]
    start = 1
    if (layout in ("xyz", "headerless") and len(parts) == 5 and parts[1].isdigit()
            and int(parts[1]) == _ATOMIC_NUMBER.get(element.capitalize())):
        # Documented El Z X Y Z form. An explicit Properties header takes precedence.
        try:
            float(parts[4])
        except ValueError:
            pass  # An extra text label after three coordinates is not a Z-column row.
        else:
            start = 2
    xyz = tuple(float(v) for v in parts[start:start + 3])
    return (element, *xyz)


@dataclass(frozen=True)
class StructureFrameIndex:
    path: Path
    frames: tuple[StructureFrame, ...]
    signature: tuple
    issue: str | None

    def read_property_rows(self, number: int) -> list[str]:
        """Retain the atom columns described by an extended XYZ comment."""
        frame = self.frames[number - 1]
        with self.path.open("rb") as stream:
            if _signature(stream) != self.signature:
                raise ValueError("Extended XYZ changed. Reopen it before exporting.")
            stream.seek(frame.offset)
            rows = stream.read(frame.end - frame.offset).decode("utf-8").splitlines()
            if len(rows) != frame.atom_count or _signature(stream) != self.signature:
                raise ValueError("Extended XYZ changed while reading its atom properties.")
        return rows

    def read_frame(self, number: int) -> list[Atom]:
        """Read a one-based source frame as absolute Cartesian coordinates in Å."""
        if not 1 <= number <= len(self.frames):
            raise IndexError(f"Geometry {number} is outside the indexed frames")
        frame = self.frames[number - 1]
        atoms = []
        with self.path.open("rb") as stream:
            if _signature(stream) != self.signature:
                raise ValueError("Structure file changed. Reopen it before selecting a frame.")
            stream.seek(frame.offset)
            while stream.tell() < frame.end:
                try:
                    atom = _atom(stream.readline(), frame.layout)
                except ValueError:
                    if frame.layout == "headerless":
                        continue
                    raise
                if frame.source_unit == "BOHR":
                    el, x, y, z = atom
                    atom = (el, x * BOHR_TO_ANGSTROM, y * BOHR_TO_ANGSTROM, z * BOHR_TO_ANGSTROM)
                atoms.append(atom)
            if len(atoms) != frame.atom_count or _signature(stream) != self.signature:
                raise ValueError("Structure file changed while reading a frame")
        return atoms


def _index_xyz(stream, frames):
    line_no = 0
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line:
            return
        line_no += 1
        field = line.decode("utf-8-sig", errors="replace").strip()
        if not field:
            continue
        number = len(frames) + 1
        if not frames and not re.fullmatch(r"[+-]?\d+", field):
            start = line_no
            count = 0
            while line:
                try:
                    atom = _atom(line, "headerless")
                    if not all(map(isfinite, atom[1:])):
                        return f"Geometry 1, line {line_no}: coordinates must be finite"
                    count += 1
                except ValueError:
                    pass  # Legacy headerless files allow non-coordinate lines.
                line = stream.readline()
                line_no += 1
            if count:
                frames.append(StructureFrame(1, start, "", count, "ANGSTROEM", offset, stream.tell(), "headerless"))
            return
        if not field.isdecimal() or int(field) < 1:
            return f"Geometry {number}, line {line_no}: expected a positive atom count"
        count = int(field)
        header_line = line_no
        raw_comment = stream.readline()
        if not raw_comment:
            return f"Geometry {number}, line {line_no + 1}: missing XYZ comment line"
        comment = raw_comment.decode("utf-8", errors="replace").rstrip("\r\n")
        properties = re.search(r'(?:^|\s)Properties=([^\s]+)', comment)
        layout = "xyz"
        if properties:
            fields = properties[1].strip('"').split(":")
            width = 0
            columns = {}
            for name, kind, size in zip(fields[::3], fields[1::3], fields[2::3]):
                if not size.isdecimal() or int(size) < 1 or name in columns:
                    break
                columns[name] = (kind, int(size), width)
                width += int(size)
            if (len(fields) != 3 * len(columns)
                    or columns.get("species", ())[:2] != ("S", 1)
                    or columns.get("pos", ())[:2] != ("R", 3)):
                return f"Geometry {number}, line {line_no + 1}: invalid species or pos in XYZ Properties"
            layout = (columns["species"][2], columns["pos"][2], width)
        offset = stream.tell()
        line_no += 1
        for i in range(count):
            line = stream.readline()
            line_no += 1
            try:
                atom = _atom(line, layout)
                if not all(map(isfinite, atom[1:])):
                    raise ValueError("coordinates must be finite")
            except ValueError as exc:
                return f"Geometry {number}, line {line_no}, atom {i + 1} of {count}: {exc}"
        frames.append(StructureFrame(number, header_line, comment, count, "ANGSTROEM", offset, stream.tell(), layout))


def _index_orca(stream, frames):
    header = None
    count = 0
    line_no = 0
    while True:
        offset = stream.tell()
        line = stream.readline()
        line_no += 1
        if header is not None:
            try:
                atom = _atom(line, "orca")
            except ValueError:
                parts = line.split()
                if parts and parts[0].decode(errors="replace").capitalize() in _ATOMIC_NUMBER:
                    return f"Geometry {len(frames) + 1}, line {line_no}: invalid ORCA coordinates"
                if count:
                    frames.append(StructureFrame(len(frames) + 1, header, "", count, unit, start, offset, "orca"))
                elif line and (not line.strip() or not line.strip().strip(b"-")):
                    continue
                header = None
            else:
                if not all(map(isfinite, atom[1:])):
                    return f"Geometry {len(frames) + 1}, line {line_no}: nonfinite ORCA coordinates"
                if not count:
                    start = offset
                count += 1
                continue
        if not line:
            return
        match = _ORCA_HEADER.fullmatch(line.strip())
        if match:
            header = line_no
            unit = match[1].decode().upper()
            count = 0


def index_structure_frames(file_path, *, format=None) -> StructureFrameIndex | XdatcarIndex:
    """Return complete frames before the first XYZ issue, with its source location."""
    path = Path(file_path).resolve()
    from logic.xdatcar import is_xdatcar, index_xdatcar
    if format == "xdatcar" or (format is None and is_xdatcar(path)):
        return index_xdatcar(path)
    kind = format or path.suffix.lower().lstrip(".")
    if kind not in ("xyz", "out", "log"):
        raise ValueError(f"Unsupported file type: {path.suffix}")
    frames = []
    with path.open("rb") as stream:
        signature = _signature(stream)
        issue = _index_xyz(stream, frames) if kind == "xyz" else _index_orca(stream, frames)
        if _signature(stream) != signature:
            raise ValueError("Structure file changed while indexing")
    return StructureFrameIndex(path, tuple(frames), signature, issue)
