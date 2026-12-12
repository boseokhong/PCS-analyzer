"""Present changed Matplotlib artists over a reusable drag-time background."""


from matplotlib.backends.backend_agg import FigureCanvasAgg


class RotationArtists:
    def __init__(self, ax, artists):
        self.ax = ax
        self.artists = list(artists)
        self.overlay = []
        self.background = None
        self.geometry = None

    def _background_key(self):
        # Constrained layout can move a boundary by a fraction of a pixel on draw.
        figure = self.ax.figure
        return (tuple(round(v) for v in figure.bbox.extents),
                tuple(round(v) for v in self.ax.bbox.extents),
                self.ax.get_xlim(), self.ax.get_ylim(), figure.dpi)

    def paint(self):
        canvas = self.ax.figure.canvas
        bbox = self.ax.figure.bbox
        if self._background_key() != self.geometry:
            for artist in self.artists:
                artist.set_visible(False)
            try:
                FigureCanvasAgg.draw(canvas)
                self.background = canvas.copy_from_bbox(bbox)
            finally:
                for artist in self.artists:
                    artist.set_visible(True)
            self.geometry = self._background_key()
        canvas.restore_region(self.background)
        for artist in sorted(self.artists, key=lambda a: a.get_zorder()):
            self.ax.draw_artist(artist)
        canvas.blit(bbox)
