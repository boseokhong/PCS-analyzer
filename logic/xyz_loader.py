# logic/xyz_loader.py

from __future__ import annotations

import os
import re
import numpy as np
from typing import List

from logic.structure_frames import Atom, BOHR_TO_ANGSTROM, index_structure_frames


def parse_xyz(file_path: str) -> List[Atom]:
    """Return the first geometry for existing single-structure consumers."""
    index = index_structure_frames(file_path, format="xyz")
    if index.issue:
        raise ValueError(index.issue)
    return index.read_frame(1) if index.frames else []


def parse_orca_out(file_path: str, *, which: str = "last") -> List[Atom]:
    index = index_structure_frames(file_path, format="out")
    if index.issue:
        raise ValueError(index.issue)
    if not index.frames:
        return []
    return index.read_frame(1 if which == "first" else len(index.frames))


def parse_orca_out_all(file_path: str) -> List[List[Atom]]:
    index = index_structure_frames(file_path, format="out")
    if index.issue:
        raise ValueError(index.issue)
    return [index.read_frame(frame.number) for frame in index.frames]


# orca cartesian, susceptibility, temperature parse
def _extract_orca_tensor_sections(text: str) -> list[dict]:
    """
    Extract temperature-dependent susceptibility tensors from ORCA output text.

    Expected pattern:
      TEMPERATURE/K: <value>
      ...
      Tensor in molecular frame
      a11 a12 a13
      a21 a22 a23
      a31 a32 a33
    """
    lines = text.splitlines()

    temp_re = re.compile(r"TEMPERATURE/K:\s*(\S+)")
    tensor_header_re = re.compile(r"Tensor in molecular frame", re.IGNORECASE)

    sections = []
    current = None
    section_title = "Susceptibility tensors"

    for i, line in enumerate(lines):
        if re.search(r"TEMPERATURE\s+DEPENDENT\s+(?:MOLAR\s+)?MAGNETIC\s+SUSCEPTIBILITY", line, re.I):
            current = None
            section_title = line.strip()
        m_temp = temp_re.search(line)
        if m_temp:
            try:
                current_temp = float(m_temp.group(1))
                if not np.isfinite(current_temp) or current_temp <= 0:
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"Invalid susceptibility temperature at line {i + 1}.") from exc
            if current is None or current_temp in current["tensors_by_temp"]:
                current = {"title": section_title, "line": i + 1, "tensors_by_temp": {}}
                sections.append(current)
            # Never read across the next temperature into a different tensor.
            following = lines[i + 1:i + 21]
            header = None
            rows = []
            for candidate in following:
                if temp_re.search(candidate):
                    break
                if tensor_header_re.search(candidate):
                    header = True
                    rows = []
                    continue
                if header:
                    tokens = candidate.split()
                    try:
                        row = [float(value.replace("D", "E").replace("d", "e")) for value in tokens]
                    except ValueError:
                        row = []
                    if len(row) == 3 and np.all(np.isfinite(row)):
                        rows.append(row)
                        if len(rows) == 3:
                            break
                    elif rows:
                        break
            if len(rows) != 3:
                raise ValueError(
                    f"Malformed susceptibility tensor at {current_temp:g} K near line {i + 1}. "
                    "Expected three consecutive rows of three finite numbers."
                )
            tensor = np.array(rows, dtype=float)
            if not np.allclose(tensor, tensor.T, rtol=1e-5, atol=1e-8):
                raise ValueError(f"Susceptibility tensor at {current_temp:g} K is not symmetric.")
            current["tensors_by_temp"][current_temp] = tensor
    return sections


def _extract_orca_susceptibility_tensors(text: str) -> dict[float, np.ndarray]:
    sections = _extract_orca_tensor_sections(text)
    return sections[-1]["tensors_by_temp"] if sections else {}

def load_orca_data(file_path: str) -> dict:
    """
    Load ORCA structure + susceptibility tensors from one output file.

    Returns:
        {
            "atoms": [(el,x,y,z), ...],
            "tensors_by_temp": {temp: np.ndarray(3,3), ...},
        }
    """
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    atoms = parse_orca_out(file_path)
    sections = _extract_orca_tensor_sections(text)
    tensors_by_temp = sections[-1]["tensors_by_temp"] if sections else {}

    return {
        "atoms": atoms,
        "tensors_by_temp": tensors_by_temp,
        "tensor_sections": sections,
        "selected_tensor_section": len(sections),
    }

def pick_orca_tensor_at_temperature(
    tensors_by_temp: dict[float, np.ndarray],
    temperature: float | None = None,
) -> tuple[float, np.ndarray]:
    """
    Pick exact/nearest tensor by temperature.
    If temperature is None, return the first available one.
    """
    if not tensors_by_temp:
        raise ValueError("No susceptibility tensors found in ORCA output.")

    temps = sorted(tensors_by_temp.keys())

    if temperature is None:
        t = temps[0]
        return t, tensors_by_temp[t]

    t = min(temps, key=lambda x: abs(x - float(temperature)))
    return t, tensors_by_temp[t]

# load structure
def load_structure(file_path: str) -> List[Atom]:
    """
    Unified structure loader.

    Supports:
      - .xyz
      - .out / .log (ORCA)

    Returns:
      atom list in Angstrom
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".xyz":
        return parse_xyz(file_path)
    if ext in (".out", ".log"):
        return parse_orca_out(file_path, which="last")
    raise ValueError(f"Unsupported file type: {ext}")
