"""Keep a panel's last painted frame visible during Windows reparenting."""

import ctypes
import logging
import struct
import tkinter as tk
from contextlib import contextmanager

from PIL import Image, ImageTk


def _client_image(widget):
    from ctypes import wintypes

    width, height = widget.winfo_width(), widget.winfo_height()
    if not widget.winfo_ismapped() or min(width, height) <= 1:
        return None

    # Print just this Tk client into a top-down 32-bit DIB. This also works
    # when another window obscures the panel and never reads the desktop.
    gdi = ctypes.WinDLL("gdi32")
    handle = wintypes.HANDLE
    gdi.CreateCompatibleDC.restype = handle
    gdi.CreateDIBSection.restype = handle
    gdi.SelectObject.restype = handle
    header = struct.pack("<IiiHHIIiiII", 40, width, -height, 1, 32, 0, 0, 0, 0, 0, 0)
    bits = ctypes.c_void_p()
    dc = handle(gdi.CreateCompatibleDC(None))
    if not dc:
        return None
    bitmap = handle()
    previous = handle()
    try:
        bitmap = handle(gdi.CreateDIBSection(dc, header, 0, ctypes.byref(bits), None, 0))
        if not bitmap or not bits:
            return None
        previous = handle(gdi.SelectObject(dc, bitmap))
        if not previous or not ctypes.windll.user32.PrintWindow(handle(widget.winfo_id()), dc, 2):
            return None
        gdi.GdiFlush()
        pixels = ctypes.string_at(bits, width * height * 4)
        return Image.frombytes("RGB", (width, height), pixels, "raw", "BGRX")
    finally:
        if previous:
            gdi.SelectObject(dc, previous)
        if bitmap:
            gdi.DeleteObject(bitmap)
        gdi.DeleteDC(dc)


@contextmanager
def panel_transition(host, parent, x, y, width, height):
    layer = None
    try:
        if host.tk.call("tk", "windowingsystem") == "win32" and min(width, height) > 1:
            photo = None
            try:
                image = _client_image(host)
                if image is not None:
                    if image.size != (width, height):
                        image = image.resize((width, height), Image.Resampling.BILINEAR)
                    photo = ImageTk.PhotoImage(image, master=parent)
            except (OSError, MemoryError, tk.TclError):
                logging.getLogger(__name__).debug("Panel preview unavailable", exc_info=True)
            if photo is not None:
                layer = tk.Label(parent, image=photo, borderwidth=0, highlightthickness=0,
                                 padx=0, pady=0, takefocus=False, anchor="nw")
                layer.place(x=x, y=y, width=width, height=height)
                layer.lift()
                layer.update_idletasks()
        yield
        if layer is not None:
            # Finish geometry and pending TkAgg draws beneath the retained frame.
            layer.update_idletasks()
    finally:
        if layer is not None:
            layer.destroy()
