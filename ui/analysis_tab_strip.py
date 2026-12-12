"""A clipped, natural-width tab row for the existing analysis notebook."""

import tkinter as tk
from tkinter import ttk


class AnalysisNotebook(ttk.Notebook):
    """Notify the strip when a page is added, removed, renamed or reordered."""

    def _tabs_changed(self):
        self.event_generate("<<AnalysisTabsChanged>>", when="tail")

    def add(self, child, **kw):
        super().add(child, **kw)
        self._tabs_changed()

    def insert(self, pos, child, **kw):
        super().insert(pos, child, **kw)
        self._tabs_changed()

    def forget(self, tab_id):
        super().forget(tab_id)
        self._tabs_changed()

    def hide(self, tab_id):
        super().hide(tab_id)
        self._tabs_changed()

    def tab(self, tab_id, option=None, **kw):
        result = super().tab(tab_id, option, **kw)
        if kw:
            self._tabs_changed()
        return result


class AnalysisTabStrip:
    def __init__(self, row, notebook, tools, bind_drag):
        self.row = row
        self.notebook = notebook
        self.tools = tools
        self.viewport = ttk.Frame(row, padding=0)
        self.viewport.pack(side="left", fill="both", expand=True)
        # Clip a standard notebook to its tab row. The real analysis pages
        # stay in their original notebook throughout dragging and resizing.
        self.tabs = ttk.Notebook(self.viewport, height=1)
        self.tabs.place(x=0, y=0)
        self.pages = {}
        self.nav = ttk.Frame(row, padding=0)
        self.offset = 0
        self.pending = None
        self.reveal = True
        self.starts = []
        self.geometry = None
        self.header_height = 1
        for direction in (-1, 1):
            button = ttk.Button(self.nav, width=0, style="Scroll.ControlPanel.TitleUtility.TButton",
                                command=lambda step=direction: self.scroll(step))
            button.pack(side="left", fill="y")
        bind_drag(self.tabs)
        self.tabs.bind("<<NotebookTabChanged>>", self.activate, add="+")
        self.tabs.bind("<Configure>", self.schedule, add="+")
        notebook.bind("<<AnalysisTabsChanged>>", self.sync, add="+")
        notebook.bind("<<NotebookTabChanged>>", self.selected, add="+")
        row.bind("<Configure>", self.reveal_selected, add="+")
        tools.bind("<Configure>", self.schedule, add="+")

    def refresh(self):
        style = ttk.Style(self.row)
        style.layout("Analysis.TNotebook.Tab", [("null", {"sticky": ""})])
        style.configure("Analysis.TNotebook.Tab", padding=0, expand=0)
        self.invalidate()

    def sync(self, _event=None):
        ids = self.notebook.tabs()
        for tab in self.pages.keys() - set(ids):
            self.pages.pop(tab).destroy()
        for index, tab in enumerate(ids):
            opts = self.notebook.tab(tab)
            options = {k: opts[k] for k in ("text", "image", "compound", "underline", "state")}
            if tab not in self.pages:
                self.pages[tab] = ttk.Frame(self.tabs, padding=0, takefocus=False)
                self.tabs.add(self.pages[tab], **options)
            else:
                self.tabs.tab(self.pages[tab], **options)
            if self.tabs.index(self.pages[tab]) != index:
                self.tabs.insert(index, self.pages[tab])
        self.selected()
        self.invalidate()

    def activate(self, _event=None):
        selected = self.tabs.select()
        for tab, page in self.pages.items():
            if str(page) == selected and tab != self.notebook.select():
                self.notebook.select(tab)
                break

    def selected(self, _event=None):
        page = self.pages.get(self.notebook.select())
        if page is not None and str(page) != self.tabs.select():
            self.tabs.select(page)
        self.reveal_selected()

    def reveal_selected(self, _event=None):
        self.reveal = True
        self.schedule()

    def invalidate(self, _event=None):
        self.geometry = None
        self.schedule()

    def schedule(self, _event=None):
        if self.pending is None:
            self.pending = self.row.after_idle(self.layout)

    def measure_tabs(self, width, height):
        # Use the notebook's hit regions, including theme padding and icon sizes.
        y = height // 2
        visible = [t for t in self.tabs.tabs() if self.tabs.tab(t, "state") != "hidden"]
        while y < height and self.tabs.identify(width // 2, y) not in ("", "client"):
            y += 1
        self.header_height = max(1, y)
        y = self.header_height // 2
        starts = []
        for tab in visible:
            lo, hi = starts[-1][1] if starts else 0, width
            index = self.tabs.index(tab)
            while lo < hi:
                x = (lo + hi) // 2
                try:
                    before = self.tabs.index(f"@{x},{y}") < index
                except tk.TclError:
                    before = x < width // 2
                if before:
                    lo = x + 1
                else:
                    hi = x
            starts.append((tab, lo if starts else 0))
        self.starts = starts

    def layout(self):
        self.pending = None
        total = self.tabs.winfo_reqwidth()
        geometry = self.tabs.winfo_width(), self.tabs.winfo_height()
        if self.geometry != geometry:
            self.geometry = geometry
            self.measure_tabs(*geometry)
            self.reveal = True
        self.viewport.configure(height=self.header_height)
        available = self.row.winfo_width() - self.tools.winfo_reqwidth()
        if total > available:
            self.nav.pack(side="right", before=self.viewport, fill="y")
            available -= self.nav.winfo_reqwidth()
        else:
            self.nav.pack_forget()
        available = max(1, available)
        if self.reveal:
            for index, (tab, start) in enumerate(self.starts):
                if tab == self.tabs.select():
                    end = self.starts[index + 1][1] if index + 1 < len(self.starts) else total
                    self.offset = min(start, max(self.offset, end - available))
                    break
        self.reveal = False
        self.offset = min(max(0, self.offset), max(0, total - available))
        self.tabs.place_configure(x=-self.offset)
        left, right = self.nav.winfo_children()
        left.state(["disabled"] if self.offset == 0 else ["!disabled"])
        right.state(["disabled"] if self.offset + available >= total else ["!disabled"])

    def scroll(self, direction):
        boundaries = [x for _, x in self.starts]
        if direction < 0:
            self.offset = max((x for x in boundaries if x < self.offset), default=0)
        else:
            self.offset = next((x for x in boundaries if x > self.offset), self.tabs.winfo_reqwidth())
        self.schedule()
