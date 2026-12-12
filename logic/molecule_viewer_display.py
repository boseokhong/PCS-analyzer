"""Private display edits; shared numeric meaning, no scientific calculation."""

import math
import re


def validate_ui_theme(value):
    keys = {"surface", "text", "field", "edge", "hover", "pressed", "focus", "disabled", "disabled_text"}
    if (not isinstance(value, dict) or set(value) != keys
            or any(not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color)
                   for color in value.values())):
        raise ValueError("Invalid viewer UI theme")


def validate_display_change(key, value):
    if not isinstance(key, str):
        return False
    if key == "ensemble_frame":
        return type(value) is int and 0 <= value <= 2147483647
    if key == "atom_scope_mode":
        return value in ("Full frame", "Selected atoms", "Around metal center")
    if key == "atom_scope_radius":
        return type(value) in (float, int) and math.isfinite(value) and value > 0
    if key == "color_mode":
        return isinstance(value, str) and value in ("Element", "PCS")
    if key == "show_labels":
        return type(value) is bool
    limits = {"atom_scale": (.1, 10.), "bond_tolerance": (-.5, 2.)}
    if key in limits:
        return (type(value) in (int, float) and math.isfinite(value)
                and limits[key][0] <= value <= limits[key][1])
    return False


def validate_display_controls(value):
    required = {"color_mode", "show_labels", "atom_scale", "bond_tolerance", "ui_font"}
    if (not isinstance(value, dict)
            or ("atom_scope_mode" in value) != ("atom_scope_radius" in value)
            or ("atom_scope_count" in value and ("atom_scope_mode" not in value or
                type(value["atom_scope_count"]) is not int or value["atom_scope_count"] < 0))
            or (set(value) - {"atom_scope_mode", "atom_scope_radius", "atom_scope_count"}) not in (required, required | {"frame_count", "ensemble_frame"},
                                      required | {"frame_count", "ensemble_frame", "frame_numbers"})
            or any(not validate_display_change(key, value[key]) for key in value if key not in ("ui_font", "frame_count", "frame_numbers", "atom_scope_count"))):
        raise ValueError("Invalid display controls")
    numbers = value.get("frame_numbers")
    if "frame_numbers" in value and (not isinstance(numbers, list) or not numbers
            or len(numbers) != value["frame_count"]
            or any(type(n) is not int or not 1 <= n <= 2147483647 for n in numbers)
            or numbers != sorted(set(numbers))
            or value["ensemble_frame"] and value["ensemble_frame"] not in numbers):
        raise ValueError("Invalid source frame numbers")
    if "frame_count" in value and (type(value["frame_count"]) is not int
            or not 1 <= value["frame_count"] <= 2147483647 or (numbers is None and value["ensemble_frame"] > value["frame_count"])):
        raise ValueError("Invalid ensemble frame range")
    font = value["ui_font"]
    if (not isinstance(font, list) or len(font) != 2 or not isinstance(font[0], str)
            or not 1 <= len(font[0]) <= 256 or type(font[1]) is not int or not 1 <= font[1] <= 128):
        raise ValueError("Invalid display control font")
