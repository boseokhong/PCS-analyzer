"""Move intact panel widget trees between the workspace and floating windows."""

import re
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw, ImageTk

from ui.tooltips import ToolTip
from ui.theme_palette import presentation_palette, theme_id
from ui.ribbon.icon_service import tk_scale_factor
from ui.analysis_tab_strip import AnalysisTabStrip
from ui.docking_transition import panel_transition


def _header_icon(master, name, size, color, filled=False):
    # Draw on a shared 20-unit grid, then downsample for smooth diagonal strokes.
    unit = 8
    image = Image.new("RGBA", (20 * unit, 20 * unit))
    draw = ImageDraw.Draw(image)

    def stroke(points, fill=False):
        coords = [(x * unit, y * unit) for x, y in points]
        if fill:
            draw.polygon(coords, fill=color)
        draw.line(coords, fill=color, width=11, joint="curve")

    if name == "close":
        stroke([(5, 5), (15, 15)])
        stroke([(15, 5), (5, 15)])
    elif name in ("previous", "next"):
        outer, tip = (12, 7) if name == "previous" else (8, 13)
        stroke([(outer, 5), (tip, 10), (outer, 15)])
    elif name == "pin":
        stroke([(12, 3), (17, 8), (15, 8), (12, 11), (12, 14),
                (11, 15), (5, 9), (6, 8), (9, 8), (12, 5), (12, 3)], filled)
        stroke([(8, 12), (3.5, 16.5)])
    else:
        stroke([(9, 5), (3, 5), (3, 17), (15, 17), (15, 11)])
        if name == "float":
            stroke([(9, 11), (16, 4)])
            stroke([(11, 4), (16, 4), (16, 9)])
        else:
            stroke([(16, 4), (8.5, 11.5)])
            stroke([(8.5, 7), (8.5, 11.5), (13, 11.5)])
    # Keep the button geometry stable while insetting the glyph symmetrically.
    padding = round(unit * 2)
    padded = Image.new("RGBA", (image.width + 2 * padding, image.height + 2 * padding))
    padded.paste(image, (padding, padding))
    return ImageTk.PhotoImage(padded.resize((size, size), Image.Resampling.LANCZOS), master=master)


class DockHost(tk.Frame, tk.Wm):
    """A classic Tk frame can be promoted to a window by wm manage."""

    def windows_drag_origin(self):
        import ctypes
        from ctypes import wintypes

        hwnd = wintypes.HWND(int(self.frame(), 0))
        bounds = wintypes.RECT()
        if not ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(bounds)):
            raise ctypes.WinError()
        return hwnd, bounds.left, bounds.top

    def hide_windows_caption(self):
        """Remove the OS title bar while keeping the native resize border."""
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        hwnd = wintypes.HWND(int(self.frame(), 0))
        style_index = -16  # GWL_STYLE
        caption = 0x00C00000  # WS_CAPTION
        style = user32.GetWindowLongW(hwnd, style_index)
        if style & caption:
            # Preserve the client size when removing the caption. Keeping the
            # old outer rectangle adds the title-bar height to the panel.
            bounds = wintypes.RECT()
            if not user32.GetClientRect(hwnd, ctypes.byref(bounds)):
                raise ctypes.WinError()
            style &= ~caption
            extended = user32.GetWindowLongW(hwnd, -20)  # GWL_EXSTYLE
            if hasattr(user32, "AdjustWindowRectExForDpi"):
                ok = user32.AdjustWindowRectExForDpi(ctypes.byref(bounds), style, False,
                                                     extended, user32.GetDpiForWindow(hwnd))
            else:
                ok = user32.AdjustWindowRectEx(ctypes.byref(bounds), style, False, extended)
            if not ok:
                raise ctypes.WinError()
            user32.SetWindowLongW(hwnd, style_index, style)
            if not user32.SetWindowPos(hwnd, None, 0, 0, bounds.right - bounds.left,
                                       bounds.bottom - bounds.top, 0x0036):
                raise ctypes.WinError()


class _DockingWindow:
    def __init__(self, host, main, title, heading, visible):
        self.host = host
        self.main = main
        self.floating = False
        self.geometry = None
        self.visible = tk.BooleanVar(self.host, visible)
        self.pinned = tk.BooleanVar(self.host, False)
        self.start = None
        self.dragging = False
        self.move_timer = None
        self.pending_position = None
        self.target = None
        self.preview = None
        self.fade_callbacks = []
        self.close_command = self.host.register(self.hide)

        style = "ControlPanel.TitleUtility.TButton"
        self.close = ttk.Button(title, style=style, command=self.hide)
        self.close.pack(side="right")
        ToolTip(self.close, "Close")
        self.switch = ttk.Button(title, style=style, command=self.toggle)
        self.switch.pack(side="right")
        self.tip = ToolTip(self.switch, f"Float {self.name}")
        self.pin = ttk.Button(title, style=style, command=self.toggle_pin)
        ToolTip(self.pin, "Always on top")
        self.title = title
        for handle in (title, heading):
            if not isinstance(handle, ttk.Notebook):
                handle.configure(cursor="hand2")
            handle.bind("<ButtonPress-1>", self.press)
            handle.bind("<B1-Motion>", self.move)
            handle.bind("<ButtonRelease-1>", self.release)
            handle.bind("<Escape>", self.cancel)
        self.menu = tk.Menu(self.host, tearoff=False)
        self.main.winfo_toplevel().bind("<Button-3>", self.context_menu, add="+")
        self.host.bind("<Button-3>", self.context_menu, add="+")
        self.windows = self.host.tk.call("tk", "windowingsystem") == "win32"
        if self.windows:
            self.host.bind("<Map>", self._mapped, add="+")
        self.refresh()

    def _mapped(self, event):
        if event.widget is self.host and self.floating:
            self.host.after_idle(self._sync_caption)

    def _sync_caption(self):
        if self.floating and self.windows:
            self.host.hide_windows_caption()

    def refresh(self):
        colors = presentation_palette(theme_id(self.main))
        self.host.configure(background=colors["surface"])
        self.scale = tk_scale_factor(self.main.winfo_toplevel())
        size = round(18 * self.scale)
        for button, name in ((self.close, "close"), (self.switch, "dock" if self.floating else "float"),
                             (self.pin, "pin")):
            filled = name == "pin" and self.pinned.get()
            color = colors["accent" if filled else "muted"]
            button.image = _header_icon(self.host, name, size, color, filled)
            button.configure(image=button.image)
        self.tip.update_text(f"{'Dock' if self.floating else 'Float'} {self.name}")
        if self.floating:
            self.pin.pack(side="right", after=self.switch)
        else:
            self.pin.pack_forget()

    def hide(self):
        self.visible.set(False)
        self.apply_visibility()

    def toggle_pin(self):
        self.pinned.set(not self.pinned.get())
        self.apply_pin()

    def apply_pin(self):
        self.host.attributes("-topmost", self.pinned.get())
        self._sync_caption()
        self.refresh()

    def context_menu(self, event):
        if not (event.widget == self.host or str(event.widget).startswith(str(self.host) + ".")):
            return
        self.menu.delete(0, "end")
        if self.floating:
            self.menu.add_checkbutton(label="Always on top", variable=self.pinned, command=self.apply_pin)
            for side in self.sides:
                self.menu.add_command(label=f"Dock {side}", command=lambda s=side: self.dock(s))
        else:
            self.menu.add_command(label="Float", command=self.toggle)
        self.add_layout_commands()
        self.menu.add_command(label="Close", command=self.hide)
        self.menu.tk_popup(event.x_root, event.y_root)
        return "break"

    def toggle(self):
        if self.floating:
            self.dock(self.dock_side)
        else:
            self.float_window()

    def float_window(self, *, from_drag=False):
        h = self.host
        position = f"+{h.winfo_rootx()}+{h.winfo_rooty()}"
        geometry = self.geometry or f"{h.winfo_width()}x{h.winfo_height()}{position}"
        if from_drag and self.geometry:
            # Start at the grip, even if the last floating window was on another monitor.
            geometry = re.split("[+-]", self.geometry, maxsplit=1)[0] + position
        dimensions = re.split("[+-]", geometry, maxsplit=1)[0]
        width, height = map(int, dimensions.split("x"))
        with panel_transition(h, h, 0, 0, width, height):
            self.remove_from_workspace()
            h.tk.call("wm", "manage", h)
            self.floating = True
            h.title(f"{self.name} — PCS Analyzer")
            if self.windows:
                h.attributes("-toolwindow", True)
            h.geometry(geometry)
            h.tk.call("wm", "protocol", h, "WM_DELETE_WINDOW", self.close_command)
            h.attributes("-topmost", self.pinned.get())
            self._sync_caption()
            h.lift()
            self.refresh()

    def dock(self, side):
        self.geometry = self.host.geometry()
        x, y, width, height = self.preview_bounds(side)
        root = self.main.winfo_toplevel()
        with panel_transition(self.host, root, x - root.winfo_rootx(), y - root.winfo_rooty(),
                              width, height):
            self.host.tk.call("wm", "forget", self.host)
            self.floating = False
            self.attach(side)
            self.refresh()

    def press(self, event):
        self.start = (event.x_root, event.y_root)
        self.origin = (self.host.winfo_rootx(), self.host.winfo_rooty())
        self.previous_geometry = self.host.geometry() if self.floating else None
        self.dragging = False
        event.widget.focus_set()

    def move(self, event):
        if self.start is None:
            return
        dx, dy = event.x_root-self.start[0], event.y_root-self.start[1]
        if not self.dragging:
            if max(abs(dx), abs(dy)) < round(7*self.scale):
                return
            was_docked = not self.floating
            if was_docked:
                self.float_window(from_drag=True)
                self.host.update_idletasks()
            if self.windows:
                self.drag_hwnd, left, top = self.host.windows_drag_origin()
                if was_docked:
                    # Preserve the grip offset when the window acquires a border.
                    left += self.origin[0] - self.host.winfo_rootx()
                    top += self.origin[1] - self.host.winfo_rooty()
                self.origin = (left, top)
            event.widget.grab_set()
            self.dragging = True
        self.pending_position = (self.origin[0]+dx, self.origin[1]+dy)
        if self.move_timer is None:
            self.move_timer = self.host.after(12, self._move_to_latest_position)
        self.update_target(event)

    def _move_to_latest_position(self):
        self.move_timer = None
        x, y = self.pending_position
        self.pending_position = None
        if self.windows:
            import ctypes

            # Move the composited window without resizing, restacking or activating it.
            if not ctypes.windll.user32.SetWindowPos(self.drag_hwnd, None, x, y, 0, 0, 0x0015):
                raise ctypes.WinError()
        else:
            self.host.geometry(f"+{x}+{y}")

    def show_target(self, side):
        if side == self.target:
            return
        if self.preview is not None:
            for callback in self.fade_callbacks:
                self.preview.after_cancel(callback)
            self.fade_callbacks.clear()
            self.preview.destroy()
            self.preview = None
        self.target = side
        if side is None:
            return
        main = self.main
        x, y, width, height = self.preview_bounds(side)
        self.preview = preview = tk.Toplevel(main)
        preview.withdraw()
        preview.overrideredirect(True)
        preview.configure(background=presentation_palette(theme_id(main))["accent"])
        preview.geometry(f"{width}x{height}+{x}+{y}")
        preview.attributes("-topmost", True)
        preview.attributes("-alpha", 0.06)
        preview.deiconify()
        for delay, opacity in ((25, .12), (50, .18), (75, .24)):
            callback = preview.after(delay, lambda a=opacity: preview.attributes("-alpha", a))
            self.fade_callbacks.append(callback)

    def release(self, event):
        if self.dragging:
            self.move(event)
        side = self.target
        if self.move_timer is not None and side is None:
            self.host.after_cancel(self.move_timer)
            self._move_to_latest_position()
        self.end_drag(event)
        if side:
            self.dock(side)

    def end_drag(self, event):
        if self.move_timer is not None:
            self.host.after_cancel(self.move_timer)
            self.move_timer = None
        self.pending_position = None
        if self.dragging:
            event.widget.grab_release()
        self.show_target(None)
        self.start = None
        self.dragging = False

    def cancel(self, event):
        if self.dragging:
            if self.previous_geometry:
                self.host.geometry(self.previous_geometry)
            else:
                self.dock(self.dock_side)
        self.end_drag(event)


class PanelDocking(_DockingWindow):
    name = "Control Panel"
    sides = ("left", "right")

    def __init__(self, panel, title, heading):
        self.panel = panel
        super().__init__(panel.host, panel.main_container, title, heading, not panel.collapsed)

    @property
    def dock_side(self):
        return self.panel.dock_side

    def refresh(self):
        super().refresh()
        self.panel._position_boundary_gutter()

    def apply_visibility(self):
        self.panel._set_host_visible(self.visible.get())

    def add_layout_commands(self):
        if not self.floating:
            side = "left" if self.dock_side == "right" else "right"
            self.menu.add_command(label=f"Move {side}", command=self.panel.toggle_dock_side)
        self.menu.add_separator()
        self.menu.add_command(label="Reset layout", command=self.panel.reset_layout)

    def remove_from_workspace(self):
        self.host.pack_forget()

    def attach(self, side):
        self.panel.set_dock_side(side)
        self.panel._pack_host_for_dock_side()

    def update_target(self, event):
        main = self.main
        x, y = event.x_root-main.winfo_rootx(), event.y_root-main.winfo_rooty()
        width = main.winfo_width()
        edge = min(width//4, round(58*self.scale))
        side = None
        if 0 <= y < main.winfo_height():
            if 0 <= x < edge:
                side = "left"
            elif width-edge <= x < width:
                side = "right"
        self.show_target(side)

    def preview_bounds(self, side):
        main = self.main
        width = min(main.winfo_width(), max(self.host.winfo_reqwidth(), self.panel.metrics.panel_width))
        x = main.winfo_rootx() + (main.winfo_width()-width if side == "right" else 0)
        return x, main.winfo_rooty(), width, main.winfo_height()


class AnalysisDocking(_DockingWindow):
    name = "Analysis"
    sides = ("below",)
    dock_side = "below"

    def __init__(self, host, notebook, restore_split, split_ratio):
        self.restore_split = restore_split
        self.split_ratio = split_ratio
        self.notebook = notebook
        row = ttk.Frame(host, padding=0)
        row.pack(side="top", fill="x", before=notebook)
        tools = ttk.Frame(row, padding=(8, 0, 0, 0))
        tools.pack(side="right", fill="y")
        self.strip = AnalysisTabStrip(row, notebook, tools, self.bind_tab_drag)
        self.pointer_timer = None
        super().__init__(host, host.master, tools, self.strip.viewport, True)
        self.refresh_tab_styles()

    def refresh(self):
        super().refresh()
        # Leave the original gap below the workspace splitter when docked.
        self.strip.row.pack_configure(pady=(0 if self.floating else 3, 0))

    def refresh_tab_styles(self):
        # ttk style changes also repaint unrelated widgets in the main window.
        # The tab style only needs installing at startup and on appearance changes.
        self.strip.refresh()
        colors = presentation_palette(theme_id(self.main))
        style = ttk.Style(self.main)
        nav_style = "Scroll.ControlPanel.TitleUtility.TButton"
        style.configure(nav_style, padding=(1, 0), anchor="center", background=colors["surface"])
        style.map(nav_style, background=[("disabled", colors["surface"]), ("pressed", colors["pressed"]),
                                         ("active", colors["hover"])])
        for button, name in zip(self.strip.nav.winfo_children(), ("previous", "next")):
            size = round(14 * self.scale)
            normal = _header_icon(self.host, name, size, colors["muted"])
            disabled = _header_icon(self.host, name, size, colors["edge"])
            button.icons = normal, disabled
            button.configure(image=(normal, "disabled", disabled))

    def bind_tab_drag(self, button):
        button.bind("<ButtonPress-1>", self.press)
        button.bind("<B1-Motion>", self.move)
        button.bind("<ButtonRelease-1>", self.release)
        button.bind("<Escape>", self.cancel)

    def press(self, event):
        super().press(event)
        self.pressed_handle = event.widget
        if self.windows:
            import ctypes
            if ctypes.windll.user32.GetAsyncKeyState(1) & 0x8000 and self.pointer_timer is None:
                self.last_pointer = event.x_root, event.y_root
                self.pointer_timer = self.title.after(16, self._track_pointer)

    def move(self, event):
        starting = not self.dragging
        super().move(event)
        if starting and self.dragging:
            # A stable grab owner survives the dock-to-toplevel transition.
            self.title.grab_set_global()
            self.title.focus_set()

    def _track_pointer(self):
        import ctypes
        self.pointer_timer = None
        if self.start is None:
            return
        event = tk.Event()
        event.widget = self.title if self.dragging else self.pressed_handle
        event.x_root, event.y_root = self.title.winfo_pointerxy()
        if not ctypes.windll.user32.GetAsyncKeyState(1) & 0x8000:
            self.release(event)
            return
        if (event.x_root, event.y_root) != self.last_pointer:
            self.move(event)
        self.last_pointer = event.x_root, event.y_root
        self.pointer_timer = self.title.after(16, self._track_pointer)

    def release(self, event):
        # During wm manage, Tk can end the old widget's implicit grab even
        # though the physical button is still down. Keep following that drag.
        if self.pointer_timer is not None and self.windows:
            import ctypes
            if ctypes.windll.user32.GetAsyncKeyState(1) & 0x8000:
                return "break"
        super().release(event)

    def end_drag(self, event):
        if self.pointer_timer is not None:
            self.title.after_cancel(self.pointer_timer)
            self.pointer_timer = None
        if self.dragging:
            self.title.grab_release()
        super().end_drag(event)

    def apply_visibility(self):
        if self.floating:
            if self.visible.get():
                self.host.deiconify()
                self.host.lift()
            else:
                self.host.withdraw()
        elif self.visible.get():
            self.attach(self.dock_side)
        else:
            self.remove_from_workspace()

    def remove_from_workspace(self):
        self.main.forget(self.host)
        self.restore_split()

    def attach(self, side):
        self.main.add(self.host, minsize=0, stretch="always")
        self.restore_split()

    def add_layout_commands(self):
        self.menu.add_separator()

    def context_menu(self, event):
        # Tables and plots inside Analysis own their own context actions.
        row = self.strip.row
        if event.widget is row or str(event.widget).startswith(str(row) + "."):
            return super().context_menu(event)

    def update_target(self, event):
        main = self.main
        x = event.x_root - main.winfo_rootx()
        bottom_gap = main.winfo_rooty() + main.winfo_height() - event.y_root
        hit = 0 <= x < main.winfo_width() and 0 <= bottom_gap < round(58*self.scale)
        self.show_target("below" if hit else None)

    def preview_bounds(self, side):
        main = self.main
        height = main.winfo_height()
        top = round(height * self.split_ratio())
        return main.winfo_rootx(), main.winfo_rooty()+top, main.winfo_width(), max(1, height-top)
