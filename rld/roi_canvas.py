"""
ROI drawing + time-series plotting widgets for the PRTL tab.

Two image canvases (lifetime, O2) share one list of ROIs (pixel-space
geometry). ROIs can be drawn as rectangles, ellipses or polygons on either
canvas and are then overlaid on both, since the lifetime and O2 images are
pixel-for-pixel the same shape (O2 is a per-pixel conversion of lifetime).

ROI overlays always use a black+white dashed "marching ants" outline plus a
black-stroked white label, since that combination stays visible regardless
of what colour a plasma/gray colormap happens to place underneath it -
matching a single fixed colour could disappear against part of the
colormap's own range.
"""

import itertools
import cv2
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.patches import Rectangle, Ellipse, PathPatch, Polygon as MplPolygon
from matplotlib.path import Path
import matplotlib.patheffects as pe
from matplotlib.ticker import MaxNLocator

from PySide6.QtCore import Signal, QSize, Qt, QPoint, QRectF
from PySide6.QtGui import QPainter, QPixmap, QIcon, QPen, QColor, QPainterPath, QPolygonF

# Qualitative palette used to tell ROI *time-series lines* apart from each
# other in the legend (separate concern from the overlay's contrast, which
# is handled by the fixed black/white outline instead of a colour).
ROI_LINE_COLORS = [
    "#e06c75", "#61afef", "#98c379", "#e5c07b", "#c678dd",
    "#56b6c2", "#d19a66", "#be5046", "#528bff", "#a3be8c",
]

# Abbreviations for the time-axis label ("t (s)", "t (min)", "t (h)"),
# matching the compact symbol style used on the Calibration tab's plot.
UNIT_ABBREV = {"seconds": "s", "minutes": "min", "hours": "h"}


def roi_color(index):
    return ROI_LINE_COLORS[index % len(ROI_LINE_COLORS)]


def make_roi_icon(shape, size=20, color="#d3c6aa"):
    """A small line-art QIcon in the ImageJ/FIJI style (simple outlined
    shape, no fill) for 'shape' in rect/ellipse/polygon/freehand/trash -
    drawn programmatically since no icon assets are bundled with the app."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(color), 1.6)
    pen.setJoinStyle(Qt.RoundJoin)
    pen.setCapStyle(Qt.RoundCap)
    painter.setPen(pen)
    m = size * 0.2  # margin
    if shape == "rect":
        painter.drawRect(QRectF(m, m, size - 2 * m, size - 2 * m))
    elif shape == "ellipse":
        painter.drawEllipse(QRectF(m, m, size - 2 * m, size - 2 * m))
    elif shape == "polygon":
        pts = [
            QPoint(round(size * 0.5), round(m)),
            QPoint(round(size - m), round(size * 0.4)),
            QPoint(round(size - m * 1.3), round(size - m)),
            QPoint(round(m * 1.3), round(size - m)),
            QPoint(round(m), round(size * 0.4)),
        ]
        painter.drawPolygon(QPolygonF([p for p in pts]))
    elif shape == "freehand":
        # an irregular, wavy closed blob - clearly distinct from the clean
        # geometric rect/ellipse/polygon, echoing ImageJ's freehand icon.
        # Many closely-spaced points along a sine-perturbed radius reads as
        # a smooth organic wobble rather than a faceted polygon.
        import math
        cx, cy = size / 2.0, size / 2.0
        base_r = size * 0.32
        n_pts = 48
        points = []
        for i in range(n_pts):
            t = 2 * math.pi * i / n_pts
            r = base_r * (1 + 0.22 * math.sin(3 * t) + 0.10 * math.sin(5 * t + 1.0))
            points.append((cx + r * math.cos(t), cy + r * math.sin(t)))
        path = QPainterPath()
        path.moveTo(*points[0])
        for p in points[1:]:
            path.lineTo(*p)
        path.closeSubpath()
        painter.drawPath(path)
    elif shape == "trash":
        body_top = size * 0.35
        painter.drawLine(QPoint(round(m * 0.6), round(body_top)), QPoint(round(size - m * 0.6), round(body_top)))
        painter.drawLine(QPoint(round(size * 0.4), round(m)), QPoint(round(size * 0.6), round(m)))
        painter.drawLine(QPoint(round(size * 0.4), round(m)), QPoint(round(m * 0.6), round(body_top)))
        painter.drawLine(QPoint(round(size * 0.6), round(m)), QPoint(round(size - m * 0.6), round(body_top)))
        body = QPainterPath()
        body.moveTo(m * 0.75, body_top)
        body.lineTo(m * 1.1, size - m * 0.6)
        body.lineTo(size - m * 1.1, size - m * 0.6)
        body.lineTo(size - m * 0.75, body_top)
        painter.drawPath(body)
    painter.end()
    return QIcon(pixmap)

# Shared hover/active look for toolbar buttons: a highlighted border on
# hover (matching the plain QPushButtons like 'Pop out' elsewhere in the
# tab), and a slightly darker fill while a tool (Pan/Zoom/Home) is toggled
# on, so it's visually obvious it's still active until pressed again.
NAV_TOOLBAR_STYLE = """
QToolButton {
    border: 1px solid transparent;
    border-radius: 4px;
}
QToolButton:hover {
    border: 1px solid #7fbbb3;
}
QToolButton:checked {
    background-color: rgba(0, 0, 0, 70);
    border: 1px solid #7fbbb3;
}
"""


class ROI:
    """One region of interest in image pixel coordinates.
    shape: 'rect' | 'ellipse' | 'polygon' | 'mask'
    geometry:
      rect/ellipse -> (x0, y0, x1, y1) bounding box corners
      polygon      -> list of (x, y) vertices
      mask         -> a 2D boolean array: the ROI is exactly its True pixels
                      (any number of separate regions, holes included) - what
                      an imported mask image (e.g. mask.tif, 1 = inside)
                      becomes. Not drawn by hand; only ever imported.
    """
    _next_id = 1
    _uid_counter = itertools.count(1)  # never reset or reused (unlike id, which previews briefly borrow) - a safe key for anything memoized per ROI, e.g. per-measurement ROI statistics

    def __init__(self, shape, geometry):
        self.id = ROI._next_id
        ROI._next_id += 1
        self.uid = next(ROI._uid_counter)
        self.shape = shape
        self.geometry = np.asarray(geometry, dtype=bool) if shape == "mask" else geometry
        self._outline_path = None  # mask shape only - see as_patch
        self._mask_cache = {}  # image_shape -> mask array; an ROI's own geometry never changes after it's drawn, so the same mask is valid for every measurement of that shape - recomputing it (rasterizing the polygon/ellipse/rect from scratch) for every single measurement in a backfill was pure waste

    @property
    def label(self):
        return f"ROI {self.id}"

    def centroid(self):
        if self.shape == "mask":
            ys, xs = np.nonzero(self.geometry)
            return (float(xs.mean()), float(ys.mean())) if xs.size else (0.0, 0.0)
        if self.shape in ("rect", "ellipse"):
            x0, y0, x1, y1 = self.geometry
            return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        pts = np.asarray(self.geometry)
        return (pts[:, 0].mean(), pts[:, 1].mean())

    def as_patch(self, **kwargs):
        if self.shape == "rect":
            x0, y0, x1, y1 = self.geometry
            return Rectangle((min(x0, x1), min(y0, y1)), abs(x1 - x0), abs(y1 - y0), fill=False, **kwargs)
        elif self.shape == "ellipse":
            x0, y0, x1, y1 = self.geometry
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            return Ellipse((cx, cy), abs(x1 - x0), abs(y1 - y0), fill=False, **kwargs)
        elif self.shape == "polygon":
            return MplPolygon(self.geometry, closed=True, fill=False, **kwargs)
        elif self.shape == "mask":
            return PathPatch(self._mask_outline(), fill=False, **kwargs)
        raise ValueError(f"Unknown ROI shape: {self.shape}")

    def _mask_contours(self, mode):
        contours, _ = cv2.findContours(self.geometry.astype(np.uint8), mode, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in contours:
            pts = c.reshape(-1, 2).astype(float)
            if len(pts) == 1:  # a single isolated pixel - outline it as a pixel-sized square rather than a zero-length path
                x, y = pts[0]
                pts = np.array([(x - .5, y - .5), (x + .5, y - .5), (x + .5, y + .5), (x - .5, y + .5)])
            out.append(pts)
        return out

    def _mask_outline(self):
        """One compound matplotlib Path with an outline for every separate
        region of the mask and every hole in it (cached - an ROI's pixels
        never change)."""
        if self._outline_path is None:
            verts, codes = [], []
            for pts in self._mask_contours(cv2.RETR_CCOMP):
                verts.extend(pts.tolist())
                verts.append(pts[0].tolist())  # closing vertex (ignored by CLOSEPOLY, but the path wants one)
                codes.extend([Path.MOVETO] + [Path.LINETO] * (len(pts) - 1) + [Path.CLOSEPOLY])
            if not verts:
                verts, codes = [(0.0, 0.0)], [Path.MOVETO]
            self._outline_path = Path(verts, codes)
        return self._outline_path

    def mask(self, image_shape):
        key = tuple(image_shape[:2])
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        h, w = key
        if self.shape == "mask":
            if self.geometry.shape == key:
                result = self.geometry
            else:
                # the imported mask was made for a different resolution than
                # this image - scale it over, pixel-replicating (nearest
                # neighbour) so it stays strictly a 0/1 mask
                result = cv2.resize(self.geometry.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            self._mask_cache[key] = result
            return result
        yy, xx = np.mgrid[0:h, 0:w]
        if self.shape == "rect":
            x0, y0, x1, y1 = self.geometry
            xmin, xmax = sorted((x0, x1))
            ymin, ymax = sorted((y0, y1))
            result = (xx >= xmin) & (xx <= xmax) & (yy >= ymin) & (yy <= ymax)
        elif self.shape == "ellipse":
            x0, y0, x1, y1 = self.geometry
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            rx, ry = max(abs(x1 - x0) / 2.0, 1e-6), max(abs(y1 - y0) / 2.0, 1e-6)
            result = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
        elif self.shape == "polygon":
            path = Path(self.geometry)
            points = np.column_stack((xx.ravel(), yy.ravel()))
            result = path.contains_points(points).reshape(h, w)
        else:
            raise ValueError(f"Unknown ROI shape: {self.shape}")
        self._mask_cache[key] = result
        return result

    def to_point_list(self, n_ellipse_points=72):
        """Vertex list usable for an ImageJ/FIJI-compatible .roi export
        (roifile.ImagejRoi.frompoints) - a rectangle's 4 corners, an
        ellipse traced as a many-sided polygon, or a polygon's own vertices
        as-is."""
        if self.shape == "rect":
            x0, y0, x1, y1 = self.geometry
            xmin, xmax = sorted((x0, x1))
            ymin, ymax = sorted((y0, y1))
            return [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
        elif self.shape == "ellipse":
            x0, y0, x1, y1 = self.geometry
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            rx, ry = abs(x1 - x0) / 2.0, abs(y1 - y0) / 2.0
            angles = np.linspace(0, 2 * np.pi, n_ellipse_points, endpoint=False)
            return [(cx + rx * np.cos(a), cy + ry * np.sin(a)) for a in angles]
        elif self.shape == "polygon":
            return list(self.geometry)
        elif self.shape == "mask":
            # an ImageJ .roi holds one outline, so this is just the largest
            # separate region's boundary - the exact pixels of the whole mask
            # are still written alongside it as roi_N_mask.tif
            contours = self._mask_contours(cv2.RETR_EXTERNAL)
            if not contours:
                return []
            largest = max(contours, key=lambda pts: cv2.contourArea(pts.astype(np.float32)))
            return [(float(x), float(y)) for x, y in largest]
        raise ValueError(f"Unknown ROI shape: {self.shape}")


# ---------------------------------------------------------------------------
# Image display + ROI drawing canvas
# ---------------------------------------------------------------------------
class ROIImageCanvas(FigureCanvasQTAgg):
    _BG = "#2b3339"
    _AX_BG = "#232a2e"
    _FG = "#d3c6aa"
    _BORDER = "#4c555b"

    roi_added = Signal()  # emitted after a new ROI is completed by the user

    def __init__(self, title, cmap="plasma", parent=None):
        self.fig = Figure(facecolor=self._BG)
        # Fixed-rect axes (not add_subplot's gridspec-managed kind) for both
        # the image and its colorbar. This is deliberate: fig.colorbar(...,
        # ax=self.axes) would normally auto-shrink self.axes to make room,
        # and undoing that shrink on the next redraw turned out to be
        # unreliable (it depends on the axes staying gridspec-associated,
        # which colorbar.remove() itself can silently break - the shrink
        # would then compound a little further on every redraw, e.g. every
        # time a contrast slider moved). Giving the colorbar its own
        # permanent axes via cax= sidesteps all of that: self.axes' size
        # never changes after construction, ever. This static fraction
        # (not recalculated per-pixel) is deliberate too: an earlier attempt
        # to dynamically resize the figure via fig.set_size_inches() to
        # target a constant pixel margin caused a real rendering glitch on
        # an actual (non-offscreen) display with DPI scaling - matplotlib's
        # own Qt-DPI-awareness doesn't expect the figure's inches size to be
        # driven manually like that. Not worth it for what was a minor
        # spacing nit-pick.
        self.axes = self.fig.add_axes([0.08, 0.085, 0.74, 0.89])
        self._cax = self.fig.add_axes([0.85, 0.085, 0.05, 0.89])
        super().__init__(self.fig)
        if parent is not None:
            self.setParent(parent)

        self.title = title
        self.cmap = cmap
        self.image = None
        self.rois = []  # shared list, injected by the controller (same list object as sibling canvas)
        self.draw_mode = None  # None | 'rect' | 'ellipse' | 'polygon' | 'freehand'
        self._drag_start = None
        self._temp_artist = None
        self._polygon_points = []
        self._freehand_points = []
        self._freehand_active = False
        self._im_artist = None
        self._colorbar = None
        self._title_artist = None  # the vertical title text artist drawn by style_axes() - tracked so the fast path in set_image() can update its text in place without a full axes rebuild
        self._roi_artists = []  # ROI overlay patches/labels only, tracked separately from any placeholder text
        self._redrawing_internally = False
        self._user_view_locked = False  # True once the user has panned/zoomed - a new image then keeps that view instead of resetting it
        self._blit_background = None  # cached bitmap of everything except the live drag preview - see _capture_blit_background/_blit_temp_artist

        # Coordinate/value readout: this canvas doesn't display it itself
        # (see prtl.py, which puts a small label just below each image and
        # wires this up) - just reports it here immediately on every
        # motion event, no hold/delay of any kind. on_hover_coords_changed,
        # if set, is called with a "(x, y): value" string while hovering
        # over the image, or None once the cursor leaves it - same
        # external-callback pattern as on_layout_changed elsewhere in this
        # file, so this canvas doesn't need to know anything about
        # whatever widget actually displays the text.
        self.on_hover_coords_changed = None

        self.style_axes()
        self._cax.set_visible(False)

        self.mpl_connect("button_press_event", self._on_press)
        self.mpl_connect("motion_notify_event", self._on_motion)
        self.mpl_connect("button_release_event", self._on_release)
        self.mpl_connect("button_press_event", self._on_double_click_finish_polygon)
        self.mpl_connect("figure_leave_event", self._on_figure_leave)

    def _on_view_changed(self, _ax):
        if not self._redrawing_internally:
            self._user_view_locked = True

    def unlock_and_reset_view(self):
        self._user_view_locked = False
        self._redrawing_internally = True
        self.axes.relim()
        self.axes.autoscale()
        self.draw()
        self._redrawing_internally = False

    def style_axes(self):
        ax = self.axes
        self.fig.patch.set_facecolor(self._BG)
        ax.set_facecolor(self._AX_BG)
        for spine in ax.spines.values():
            spine.set_color(self._BORDER)
        # was a title above the image - moved to the left side instead,
        # running vertically (bottom-to-top), which frees up the top
        # margin for the image itself rather than the text
        self._title_artist = ax.text(
            -0.035, 0.5, self.title, transform=ax.transAxes, rotation=90,
            ha="center", va="center", color=self._FG, fontsize=9, fontweight="bold",
        )
        # image pixel coordinates aren't meaningful to the user here (the
        # colorbar + contrast sliders convey the information that matters)
        ax.set_xticks([])
        ax.set_yticks([])
        # ax.clear() (called before every style_axes()) drops callback
        # connections along with everything else - reconnect every time
        ax.callbacks.connect("xlim_changed", self._on_view_changed)
        ax.callbacks.connect("ylim_changed", self._on_view_changed)

    def set_rois(self, roi_list):
        """Share one ROI list object with a sibling canvas."""
        self.rois = roi_list

    def set_image(self, array, vmin=None, vmax=None, placeholder_text=None):
        saved_xlim = self.axes.get_xlim() if self._user_view_locked else None
        saved_ylim = self.axes.get_ylim() if self._user_view_locked else None
        self._redrawing_internally = True

        # Fast path: updating an existing image with a new one of the same
        # shape - push the new pixel data into the existing imshow artist
        # and update the colorbar's range in place, instead of tearing
        # down and rebuilding the whole axes (ax.clear() + style_axes() +
        # a fresh imshow()/colorbar()). Profiling showed ax.clear() alone
        # costs ~15-30ms per call here (rebuilding the entire tick/spine/
        # axis machinery from scratch, even though none of it is ever
        # visible - both axes are tickless) - by far the dominant cost of
        # browsing measurements via the slider, not the O2/lifetime
        # computation itself (which didn't even show up in the profile).
        # This is the same principle behind ImageJ's fast stack-scrubbing:
        # update the displayed pixel buffer in place, don't rebuild the
        # rendering pipeline on every frame.
        can_fast_path = (
            array is not None
            and self._im_artist is not None
            and self.image is not None
            and self.image.shape == array.shape
            and (vmin is not None or vmax is not None)  # None/None would leave a stale clim in place rather than autoscaling like a fresh imshow() call would - falls through to the full rebuild instead, which is rare anyway (every real caller passes explicit contrast values)
        )
        if can_fast_path:
            self.image = array
            disp = np.nan_to_num(array, nan=(vmin if vmin is not None else np.nanmin(array)))
            self._im_artist.set_data(disp)
            self._im_artist.set_clim(vmin, vmax)
            if self._colorbar is not None:
                self._colorbar.update_normal(self._im_artist)
            if self._title_artist is not None and self._title_artist.get_text() != self.title:
                self._title_artist.set_text(self.title)
            self._redraw_rois()
            if saved_xlim is not None:
                self.axes.set_xlim(saved_xlim)
            if saved_ylim is not None:
                self.axes.set_ylim(saved_ylim)
            self.draw()
            self._redrawing_internally = False
            return

        self.axes.clear()
        self._roi_artists = []  # axes.clear() already removed them; drop stale references
        self.style_axes()
        if array is None:
            self.image = None
            self.axes.text(0.5, 0.5, placeholder_text or "No image", color=self._FG,
                            ha="center", va="center", transform=self.axes.transAxes, fontsize=9)
            self._im_artist = None
            self._cax.clear()
            self._cax.set_visible(False)
            self._colorbar = None
        else:
            self.image = array
            disp = np.nan_to_num(array, nan=(vmin if vmin is not None else np.nanmin(array)))
            # aspect='auto' makes the image fill the entire axes box (same
            # box the colorbar's cax uses) regardless of the source array's
            # own pixel aspect ratio - otherwise imshow's default 'equal'
            # aspect letterboxes the image inside its axes to preserve
            # square pixels, so the visible image would stop short of the
            # top/bottom of the axes box while the colorbar (which always
            # fills its own box) wouldn't - making the two look misaligned.
            self._im_artist = self.axes.imshow(disp, cmap=self.cmap, vmin=vmin, vmax=vmax, aspect="auto")  # explicitly reverted from interpolation="nearest" per request - the antialiased default is visually preferred, even though it costs more per redraw (slower slider browsing)
            # cax is a permanent, fixed-position axes (see __init__) - just
            # clear and redraw its content, never resize/remove/recreate it,
            # so self.axes never gets touched by the colorbar at all
            self._cax.clear()
            self._cax.set_visible(True)
            self._colorbar = self.fig.colorbar(self._im_artist, cax=self._cax)
            self._colorbar.ax.tick_params(colors=self._FG, labelsize=7)
        self._redraw_rois()
        if saved_xlim is not None:
            self.axes.set_xlim(saved_xlim)
        if saved_ylim is not None:
            self.axes.set_ylim(saved_ylim)
        self.draw()
        self._redrawing_internally = False

    def _redraw_rois(self):
        # remove only the ROI overlay artists we previously drew (never touch
        # the placeholder "no image" text or anything else on the axes)
        for artist in self._roi_artists:
            try:
                artist.remove()
            except Exception:
                pass
        self._roi_artists = []
        for i, roi in enumerate(self.rois):
            # black+white dashed "marching ants" outline: guaranteed visible
            # against any part of the underlying colormap
            patch_bg = roi.as_patch(edgecolor="black", linewidth=2.6, linestyle="-", zorder=5)
            patch_fg = roi.as_patch(edgecolor="white", linewidth=1.3, linestyle=(0, (4, 3)), zorder=6)
            self.axes.add_patch(patch_bg)
            self.axes.add_patch(patch_fg)
            cx, cy = roi.centroid()
            label_text = self.axes.text(cx, cy, roi.label, color="white", fontsize=8, fontweight="bold",
                            ha="center", va="center", zorder=7,
                            path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])
            self._roi_artists.extend([patch_bg, patch_fg, label_text])

    def refresh_overlay(self):
        """Redraw just the ROI overlay (e.g. after the shared ROI list changed
        from the sibling canvas) without recomputing the image itself."""
        self._redraw_rois()
        self.draw()

    # -- ROI drawing interaction -----------------------------------------
    def set_draw_mode(self, mode):
        self.draw_mode = mode
        self._polygon_points = []
        self._freehand_points = []
        self._freehand_active = False
        self._clear_temp_artist()
        self.draw()  # applies the correct cursor too - see the draw() override below

    def draw(self, *args, **kwargs):
        """Overridden (not just called after set_draw_mode) because
        set_draw_mode alone wasn't enough: matplotlib's own Qt backend
        re-applies its own internally-tracked cursor as part of every
        single draw() call, silently discarding whatever this canvas had
        just set. Setting draw_mode once and drawing right after it
        (the previous approach) only survived until the NEXT draw() from
        anywhere else - which happens constantly and unavoidably (e.g.
        every _commit_roi() at the end of actually finishing an ROI, via
        its own self.draw() call) - so the crosshair would silently
        revert to the plain arrow the moment a single ROI was drawn, even
        though draw_mode was still active and the tool still selected.
        Re-asserting the correct cursor after EVERY draw(), from
        whichever caller, is what actually keeps it correct continuously
        rather than just immediately after toggling the tool on."""
        super().draw(*args, **kwargs)
        self.setCursor(Qt.CrossCursor if self.draw_mode is not None else Qt.ArrowCursor)

    def _clear_temp_artist(self, redraw=True):
        if self._temp_artist is not None:
            try:
                self._temp_artist.remove()
            except Exception:
                pass
            self._temp_artist = None
            if redraw:
                self.draw()

    def _capture_blit_background(self):
        """Snapshots everything currently drawn (image, colorbar, committed
        ROIs, any already-placed polygon/freehand segments) as a bitmap,
        excluding the live drag preview itself - call this once whenever
        the "permanent" scene changes (drag start, each new polygon point
        committed), then reuse it for every subsequent preview-only redraw
        via _blit_temp_artist instead of a full self.draw()."""
        self.draw()  # ensure the canvas's own renderer is fully up to date before snapshotting it
        self._blit_background = self.copy_from_bbox(self.axes.bbox)

    def _blit_temp_artist(self, artist):
        """Redraws just the live drag-preview artist on top of the cached
        background (see _capture_blit_background), instead of a full
        self.draw() - a full redraw re-renders the entire image (resampling
        the whole array) plus the colorbar and every other artist on every
        single mouse-move event during a drag, which is where essentially
        all of the actual cost was (confirmed by profiling: ~30ms per
        motion event, mostly matplotlib's own image resampling - nothing
        to do with this application's own O2/lifetime computation). This
        is the same "blitting" technique behind fast interactive redraws
        in matplotlib generally, and the same principle ImageJ's own fast,
        seamless ROI dragging relies on: only the small moving piece gets
        re-rendered each frame, not the whole scene. Falls back to a full
        redraw if there's no cached background yet (e.g. the very first
        motion event before a background was ever captured)."""
        if self._blit_background is None:
            self.draw()
            return
        self.restore_region(self._blit_background)
        self.axes.draw_artist(artist)
        self.blit(self.axes.bbox)

    def _on_press(self, event):
        if event.inaxes != self.axes or self.image is None:
            return
        if self.draw_mode in ("rect", "ellipse"):
            if event.button != 1:
                return
            self._drag_start = (event.xdata, event.ydata)
            self._capture_blit_background()
        elif self.draw_mode == "polygon":
            if event.button == 1:
                self._polygon_points.append((event.xdata, event.ydata))
                self._draw_polygon_preview()
            elif event.button == 3 and len(self._polygon_points) >= 3:
                self._finish_polygon()
        elif self.draw_mode == "freehand":
            if event.button != 1:
                return
            self._freehand_active = True
            self._freehand_points = [(event.xdata, event.ydata)]
            self._capture_blit_background()

    def _on_double_click_finish_polygon(self, event):
        if self.draw_mode == "polygon" and event.dblclick and len(self._polygon_points) >= 3:
            self._finish_polygon()

    def _draw_polygon_preview(self):
        # each committed vertex changes the "permanent" scene (one more
        # solid segment), so the cached background needs recapturing here
        # too - the rubber-band preview in _on_motion then blits against
        # this fresh snapshot until the next vertex is placed
        self._clear_temp_artist(redraw=False)
        if len(self._polygon_points) >= 2:
            poly = MplPolygon(self._polygon_points, closed=False, fill=False,
                               edgecolor="white", linewidth=1.3, linestyle="--", zorder=8)
            self._temp_artist = self.axes.add_patch(poly)
        else:
            self._temp_artist = None
        self.draw()
        self._capture_blit_background()

    def _finish_polygon(self):
        if len(self._polygon_points) >= 3:
            self._commit_roi("polygon", list(self._polygon_points))
        self._polygon_points = []
        self._clear_temp_artist()
        self._blit_background = None

    def _on_motion(self, event):
        if self.draw_mode in ("rect", "ellipse") and self._drag_start is not None:
            if event.inaxes != self.axes or event.xdata is None:
                return
            self._clear_temp_artist(redraw=False)
            x0, y0 = self._drag_start
            geometry = (x0, y0, event.xdata, event.ydata)
            roi_preview = ROI(self.draw_mode, geometry)
            ROI._next_id -= 1  # previewing shouldn't consume a real ROI number
            patch = roi_preview.as_patch(edgecolor="white", linewidth=1.3, linestyle="--", zorder=8)
            self._temp_artist = self.axes.add_patch(patch)
            self._blit_temp_artist(patch)
        elif self.draw_mode == "polygon" and self._polygon_points:
            # a "rubber band" line from the last placed vertex to wherever
            # the cursor currently is, so the next segment is visible before
            # it's actually clicked - matching rect/ellipse's live preview
            if event.inaxes != self.axes or event.xdata is None:
                return
            self._clear_temp_artist(redraw=False)
            preview_points = self._polygon_points + [(event.xdata, event.ydata)]
            poly = MplPolygon(preview_points, closed=False, fill=False,
                               edgecolor="white", linewidth=1.3, linestyle="--", zorder=8)
            self._temp_artist = self.axes.add_patch(poly)
            self._blit_temp_artist(poly)
        elif self.draw_mode == "freehand" and self._freehand_active:
            if event.inaxes != self.axes or event.xdata is None:
                return
            self._freehand_points.append((event.xdata, event.ydata))
            self._clear_temp_artist(redraw=False)
            if len(self._freehand_points) >= 2:
                poly = MplPolygon(self._freehand_points, closed=False, fill=False,
                                   edgecolor="white", linewidth=1.3, linestyle="--", zorder=8)
                self._temp_artist = self.axes.add_patch(poly)
                self._blit_temp_artist(poly)
            else:
                self._temp_artist = None
        self._report_hover_coords(event)

    def _report_hover_coords(self, event):
        """Reports the pixel coordinates/value under the cursor via
        on_hover_coords_changed, immediately, on every motion event - no
        hold/delay - regardless of draw mode/drag state above, so it works
        the same whether or not an ROI is currently being drawn."""
        if self.on_hover_coords_changed is None:
            return
        if event.inaxes != self.axes or event.xdata is None or self.image is None:
            self.on_hover_coords_changed(None)
            return
        img_h, img_w = self.image.shape[:2]
        img_x = int(round(event.xdata))
        img_y = int(round(event.ydata))
        if not (0 <= img_x < img_w and 0 <= img_y < img_h):
            self.on_hover_coords_changed(None)
            return
        value = self.image[img_y, img_x]
        self.on_hover_coords_changed(f"({img_x}, {img_y}): {value:.4g}")

    def _on_figure_leave(self, event=None):
        if self.on_hover_coords_changed is not None:
            self.on_hover_coords_changed(None)

    def _on_release(self, event):
        if self.draw_mode == "freehand" and self._freehand_active:
            self._freehand_active = False
            self._clear_temp_artist()
            self._blit_background = None
            if len(self._freehand_points) >= 3:
                self._commit_roi("polygon", list(self._freehand_points))
            self._freehand_points = []
            return
        if self.draw_mode not in ("rect", "ellipse") or self._drag_start is None:
            return
        if event.inaxes != self.axes or event.xdata is None:
            self._drag_start = None
            self._clear_temp_artist()
            self._blit_background = None
            return
        x0, y0 = self._drag_start
        x1, y1 = event.xdata, event.ydata
        self._drag_start = None
        self._clear_temp_artist()
        self._blit_background = None
        if abs(x1 - x0) < 1 or abs(y1 - y0) < 1:
            return  # ignore accidental clicks/tiny drags
        self._commit_roi(self.draw_mode, (x0, y0, x1, y1))

    def _commit_roi(self, shape, geometry):
        roi = ROI(shape, geometry)
        self.rois.append(roi)
        self._redraw_rois()
        self.draw()
        self.roi_added.emit()


# ---------------------------------------------------------------------------
# Time-series canvas (ROI mean value vs. time, one line per ROI)
# ---------------------------------------------------------------------------
class TimeSeriesCanvas(FigureCanvasQTAgg):
    _BG = "#2b3339"
    _AX_BG = "#232a2e"
    _FG = "#d3c6aa"
    _BORDER = "#4c555b"

    def __init__(self, title, ylabel, parent=None, show_title=True, xlabel_override=None):
        self.fig = Figure(facecolor=self._BG)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        if parent is not None:
            self.setParent(parent)
        self.title = title
        self.ylabel = ylabel
        self.xlabel_override = xlabel_override  # e.g. "Measurement #" for a plot whose x-axis isn't time - None keeps the normal "t (unit)" label
        self.show_title = show_title
        self.on_layout_changed = None  # optional callback(axes_left_fraction), invoked whenever tight_layout() runs and could have moved the axes' own left edge - lets something outside this canvas (e.g. a dropdown meant to line up with x=0 of the plot) stay aligned as tick-label widths change
        self.time_unit = "seconds"
        self.series = {}  # roi_id -> {"t": [...], "y": [...]}
        self._plotted_lines = {}  # roi_id -> Line2D artist currently on the axes - lets _redraw()'s fast path update data in place instead of a full clear+replot; only populated for simple (non-errorbar) series
        self._mirrors = []  # other TimeSeriesCanvas instances (pop-out windows) mirroring this one's data
        self._redrawing_internally = False  # True while we're programmatically clearing/replotting
        self._user_view_locked = False  # True once the user has panned/zoomed - new data then no longer auto-rescales the view
        self._hover_annotation = None  # the "x=..., y=..." tooltip shown near the nearest point when hovering - created lazily on first use, then just shown/hidden/repositioned
        self._hover_roi_id = None  # which series the tooltip is currently anchored to, if any - lets _on_hover skip redundant redraws when the mouse moves within the same point's "close enough" radius
        self.show_std = True  # whether _redraw() draws error bars for series that have std data - toggled per-plot-pair from that plot's own Settings window (see _open_plot_settings); std itself is still always computed/stored either way, just not necessarily drawn - see set_show_std
        self.show_legend = True  # whether _redraw() shows the "ROI N" legend box - off for the Timelapse Analysis tab's plots (see PRTLAnalysisController), per explicit request; still on by default (unchanged) for the Timelapse Imaging tab's own plots
        self._last_redraw_used_errorbar = False  # True if the MOST RECENT _redraw() used ax.errorbar() for at least one series - see the fast-path guard in _redraw for why this matters
        self.style_axes()
        self.axes.callbacks.connect("xlim_changed", self._on_view_changed)
        self.axes.callbacks.connect("ylim_changed", self._on_view_changed)
        self.mpl_connect("motion_notify_event", self._on_hover)
        self.mpl_connect("figure_leave_event", self._hide_hover)

    def _on_hover(self, event):
        """Shows an "x=..., y=..." tooltip anchored to whichever plotted
        point is nearest the cursor, once within a fixed pixel radius of
        it (25px - a physical screen distance, not a data-coordinate one,
        so it feels equally "close enough" regardless of the current zoom
        level or each axis's own data range) - hidden again once the
        cursor moves further than that from every point. Nearest point is
        found in actual screen pixels (via each axis's own coordinate
        transform), not naively in raw data units, since a plot's x and y
        axes almost never share the same units or scale - comparing
        differences directly in data space would silently weight
        whichever axis happens to have the larger numeric range."""
        if event.inaxes != self.axes or not self.series:
            self._hide_hover()
            return
        best_dist2 = None
        best_point = None
        best_roi_id = None
        for roi_id, entry in self.series.items():
            ts = entry.get("t", [])
            ys = entry.get("y", [])
            if not ts:
                continue
            xy_pixels = self.axes.transData.transform(np.column_stack([ts, ys]))
            d2 = (xy_pixels[:, 0] - event.x) ** 2 + (xy_pixels[:, 1] - event.y) ** 2
            idx = int(np.argmin(d2))
            if best_dist2 is None or d2[idx] < best_dist2:
                best_dist2 = d2[idx]
                best_point = (ts[idx], ys[idx])
                best_roi_id = roi_id
        if best_dist2 is None or best_dist2 > 25 ** 2:
            self._hide_hover()
            return
        if self._hover_annotation is None:
            self._hover_annotation = self.axes.annotate(
                "", xy=(0, 0), xytext=(10, 10), textcoords="offset points",
                fontsize=8, color=self._FG,
                bbox=dict(boxstyle="round,pad=0.3", facecolor=self._AX_BG, edgecolor=self._BORDER, alpha=0.95),
                zorder=20,
            )
        x_val, y_val = best_point
        self._hover_annotation.xy = (x_val, y_val)
        self._hover_annotation.set_text(f"x={x_val:.3g}\ny={y_val:.3g}")
        self._hover_annotation.set_visible(True)
        self._hover_roi_id = best_roi_id
        self.draw_idle()

    def _hide_hover(self, event=None):
        if self._hover_annotation is not None and self._hover_annotation.get_visible():
            self._hover_annotation.set_visible(False)
            self.draw_idle()
        self._hover_roi_id = None

    def _on_view_changed(self, _ax):
        # xlim/ylim also change during our own autoscaling redraws - only a
        # change that happens *outside* of that (i.e. the user dragging/
        # scrolling via the navigation toolbar) should lock the view
        if not self._redrawing_internally:
            self._user_view_locked = True

    def add_mirror(self, other):
        """Register another TimeSeriesCanvas (a pop-out window's plot) to
        receive the same add_point/reset calls this one does, so it stays
        live-updated and independently respects its own zoom/pan."""
        if other not in self._mirrors:
            self._mirrors.append(other)

    def remove_mirror(self, other):
        if other in self._mirrors:
            self._mirrors.remove(other)

    def unlock_and_autoscale(self):
        """'Home': show every point currently plotted and resume
        auto-scaling as new points arrive, until the user zooms/pans again."""
        self._user_view_locked = False
        # an explicit axes.set_xlim()/set_ylim() call (e.g. from that
        # plot's own Settings window, see _open_plot_settings) disables
        # matplotlib's own autoscaling on that axis as a side effect, and
        # it stays disabled indefinitely - ax.relim()/autoscale_view()
        # below are then silent no-ops regardless of _user_view_locked,
        # since autoscaling itself is what's actually switched off. Only
        # visible when this redraw takes the FAST path (can_fast_path in
        # _redraw, which never calls ax.clear() - clear() is what resets
        # this back on, which is why the slow/errorbar path never showed
        # the bug): re-enabling it explicitly here, every time, is what
        # actually makes Home's "fit everything" promise true again after
        # Settings has set explicit limits.
        self.axes.set_autoscale_on(True)
        self._redraw(self.time_unit)

    def set_show_std(self, show):
        """Toggles whether error bars are drawn for series that have std
        data (see _open_plot_settings) - std values themselves are always
        computed and stored regardless, so toggling this back on shows
        whatever was already there, and the CSV export always includes
        std, independent of this display-only toggle."""
        if show == self.show_std:
            return
        self.show_std = show
        self._redraw(self.time_unit)

    def style_axes(self):
        ax = self.axes
        self.fig.patch.set_facecolor(self._BG)
        ax.set_facecolor(self._AX_BG)
        for spine in ax.spines.values():
            spine.set_color(self._BORDER)
        ax.tick_params(colors=self._FG, labelsize=7)
        ax.xaxis.label.set_color(self._FG)
        ax.yaxis.label.set_color(self._FG)
        ax.title.set_color(self._FG)
        if self.show_title:
            ax.set_title(self.title, fontsize=9)
        else:
            ax.set_title("")  # tight_layout (called after every redraw) reclaims the space this would have used
        ax.grid(True, color=self._BORDER, linewidth=0.5, alpha=0.5)
        # ax.clear() (called before every style_axes()) drops all callback
        # connections along with everything else it resets, so the
        # zoom/pan-lock detection has to be reconnected every time too
        ax.callbacks.connect("xlim_changed", self._on_view_changed)
        ax.callbacks.connect("ylim_changed", self._on_view_changed)
        # axis labels are set here (not just after the first data point)
        # so they're visible even on an empty/reset plot
        ax.set_xlabel(self.xlabel_override or f"t ({UNIT_ABBREV.get(self.time_unit, self.time_unit)})")
        ax.set_ylabel(self.ylabel)
        if getattr(self, "integer_x_ticks", False):
            # an x-axis of whole numbers (e.g. measurement #) shouldn't offer
            # a tick at 2.5 - ax.clear() resets the locator too, which is
            # why this lives here with the rest of what clear() undoes
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    def reset(self, time_unit=None):
        self.series = {}
        self._plotted_lines = {}  # axes.clear() below removes any existing line artists - drop the stale references
        self._user_view_locked = False
        self._hover_annotation = None  # axes.clear() below removes this artist too - drop the stale reference, it's recreated lazily on the next hover
        self._hover_roi_id = None
        self._last_redraw_used_errorbar = False  # axes.clear() below removes any of those too
        if time_unit is not None:
            self.time_unit = time_unit
        self._redrawing_internally = True
        self.axes.clear()
        self.style_axes()
        self._apply_tight_layout()
        self.draw()
        self._redrawing_internally = False
        for m in self._mirrors:
            m.reset(time_unit)

    def remove_series(self, roi_id):
        """Removes just one ROI's line from the plot (used when deleting a
        single ROI rather than clearing all of them) - leaves every other
        ROI's data and the plot's current view untouched."""
        if roi_id in self.series:
            del self.series[roi_id]
            self._redraw(self.time_unit)
        for m in self._mirrors:
            m.remove_series(roi_id)

    def add_point(self, roi_id, roi_index, t_value, y_value, time_unit, std_value=None, redraw=True):
        """Appends one point to roi_id's series. redraw=False skips the
        (expensive - a full matplotlib clear, re-plot of every point in
        every series, tight_layout recompute, and canvas repaint) redraw
        that would otherwise happen on every single call - pass this when
        adding many points in a loop (e.g. backfilling a plot across
        hundreds of imported measurements) and call redraw_now() once
        after the loop finishes instead. Without this, looping add_point()
        with its default redraw=True is O(n\u00b2) overall for n points (each
        of the n redraws re-plots all points accumulated so far) - this
        was the actual cause of applying an ROI to a lot of (especially
        imported) data being dramatically slower here than in ImageJ,
        which doesn't redraw per-frame at all while scanning through a
        stack for an ROI's mean values."""
        self.time_unit = time_unit
        entry = self.series.setdefault(roi_id, {"t": [], "y": [], "std": [], "index": roi_index})
        entry["t"].append(t_value)
        entry["y"].append(y_value)
        entry.setdefault("std", []).append(std_value)
        entry["index"] = roi_index
        if redraw:
            self._redraw(time_unit)
        for m in self._mirrors:
            m.add_point(roi_id, roi_index, t_value, y_value, time_unit, std_value, redraw=redraw)

    def redraw_now(self):
        """Draws whatever's currently in self.series - call this once
        after a batch of add_point(..., redraw=False) calls."""
        self._redraw(self.time_unit)
        for m in self._mirrors:
            m.redraw_now()

    def _redraw(self, time_unit):
        self.time_unit = time_unit
        ax = self.axes
        # a locked (user-zoomed/panned) view must survive new data arriving -
        # capture it before clearing, and restore it after redrawing instead
        # of letting the new plot() calls auto-rescale the axes
        saved_xlim = ax.get_xlim() if self._user_view_locked else None
        saved_ylim = ax.get_ylim() if self._user_view_locked else None
        self._redrawing_internally = True

        # Fast path: none of the current series need error bars (those use
        # a multi-artist errorbar structure this path doesn't handle - a
        # rare case in practice, so falling back to a full rebuild for it
        # is fine). Handles every other case - new ROI(s) appearing,
        # existing ones getting more data, ROI(s) removed - by adding,
        # updating, or removing just the individual Line2D artists
        # involved, and only touching the legend when the set of ROIs
        # being shown actually changed. This never calls ax.clear() at
        # all, which profiling showed was the single largest cost of
        # applying an ROI to a batch of imported measurements - larger
        # than the O2/lifetime computation itself, and dominant even for
        # the very first ROI drawn against a fresh, empty plot (not just
        # later redraws of an already-plotted one, which an earlier,
        # narrower version of this fast path could speed up but this one
        # is written to cover generally).
        has_std = self.show_std and any(
            data.get("std") and any(s is not None and not (isinstance(s, float) and np.isnan(s)) for s in data["std"])
            for data in self.series.values()
        )
        stale_lines = any(line not in ax.lines for line in self._plotted_lines.values())  # something else (e.g. reset()) may have cleared the axes without going through here
        # the errorbar() path below (series_has_std) creates artists that
        # are NOT tracked in self._plotted_lines at all (only the else
        # branch's plain ax.plot() lines are) - so if the most recent
        # redraw used errorbar() for anything, self._plotted_lines can be
        # empty/incomplete even though the axes still has those old
        # errorbar artists sitting on it. Without this check, toggling
        # show_std off would then see stale_lines=False (nothing tracked
        # to find stale) and wrongly take the fast path, which only adds
        # new plain-line artists and never removes the old errorbar
        # ones - both would render at once. Forcing the slow path (which
        # does ax.clear()) for one redraw after any errorbar use clears
        # that ambiguity, at the cost of one extra full rebuild.
        can_fast_path = not has_std and not stale_lines and not self._last_redraw_used_errorbar
        if can_fast_path:
            removed_ids = self._plotted_lines.keys() - self.series.keys()
            added_ids = self.series.keys() - self._plotted_lines.keys()
            for roi_id in removed_ids:
                self._plotted_lines.pop(roi_id).remove()
            for roi_id in added_ids:
                data = self.series[roi_id]
                color = roi_color(data["index"])
                line, = ax.plot(data["t"], data["y"], marker="o", markersize=3, linewidth=1.4,
                        color=color, label=f"ROI {roi_id}")
                self._plotted_lines[roi_id] = line
            for roi_id, line in self._plotted_lines.items():
                if roi_id in added_ids:
                    continue  # already has the current data, just plotted above
                data = self.series[roi_id]
                line.set_data(data["t"], data["y"])
            if removed_ids or added_ids:
                if self.series and self.show_legend:
                    legend = ax.legend(loc="best", facecolor=self._AX_BG, edgecolor=self._BORDER, fontsize=7)
                    for text in legend.get_texts():
                        text.set_color(self._FG)
                elif ax.get_legend() is not None:
                    ax.get_legend().remove()
            ax.relim()
            ax.autoscale_view()
            if saved_xlim is not None:
                ax.set_xlim(saved_xlim)
            if saved_ylim is not None:
                ax.set_ylim(saved_ylim)
            self._apply_tight_layout()  # still needed - new data can shift how much room y-axis tick labels need (e.g. gaining a minus sign), which the dropdown-alignment callback (on_layout_changed) depends on staying current
            self.draw()
            self._redrawing_internally = False
            self._last_redraw_used_errorbar = False
            return

        ax.clear()
        self.style_axes()
        self._plotted_lines = {}
        self._hover_annotation = None  # axes.clear() above removes this artist too - drop the stale reference, it's recreated lazily on the next hover
        self._hover_roi_id = None
        used_errorbar = False
        for roi_id, data in self.series.items():
            color = roi_color(data["index"])
            std_vals = data.get("std", [])
            series_has_std = self.show_std and bool(std_vals) and any(s is not None and not (isinstance(s, float) and np.isnan(s)) for s in std_vals)
            if series_has_std:
                yerr = [0.0 if (s is None or (isinstance(s, float) and np.isnan(s))) else s for s in std_vals]
                ax.errorbar(data["t"], data["y"], yerr=yerr, marker="o", markersize=3, linewidth=1.4,
                            color=color, ecolor=color, elinewidth=1, capsize=3, alpha=0.9, label=f"ROI {roi_id}")
                used_errorbar = True
            else:
                line, = ax.plot(data["t"], data["y"], marker="o", markersize=3, linewidth=1.4,
                        color=color, label=f"ROI {roi_id}")
                self._plotted_lines[roi_id] = line
        self._last_redraw_used_errorbar = used_errorbar
        if self.series and self.show_legend:
            legend = ax.legend(loc="best", facecolor=self._AX_BG, edgecolor=self._BORDER, fontsize=7)
            for text in legend.get_texts():
                text.set_color(self._FG)
        if saved_xlim is not None:
            ax.set_xlim(saved_xlim)
        if saved_ylim is not None:
            ax.set_ylim(saved_ylim)
        self._apply_tight_layout()
        self.draw()
        self._redrawing_internally = False

    def _apply_tight_layout(self):
        """Recompute margins from the axes' actual current size so the x/y
        axis labels always have room to show, however wide/narrow this
        canvas currently is (e.g. narrower when both lifetime and O2 plots
        are shown side by side, wider when only one is shown)."""
        try:
            self.fig.tight_layout(pad=1.2)
        except Exception:
            pass
        if self.on_layout_changed is not None:
            try:
                self.on_layout_changed(self.axes.get_position().x0)
            except Exception:
                pass

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # re-fit margins to the new size (e.g. after toggling the sibling
        # plot's visibility changes how much width this one gets), so a
        # label that used to have room doesn't end up clipped
        self._apply_tight_layout()
        self.draw()


# ---------------------------------------------------------------------------
# Compact zoom/pan/home toolbar for a TimeSeriesCanvas. 'Home' is overridden
# to mean "show all current data and resume auto-scaling", since the
# default NavigationToolbar behaviour (restore the very first view seen)
# wouldn't include points added after the user zoomed in.
# ---------------------------------------------------------------------------
class TimeSeriesToolbar(NavigationToolbar2QT):
    # only the tools relevant to a live-updating line plot - no hover
    # coordinate readout (coordinates=False below), so nothing to reserve
    # space for and the 'Pop out' button can sit right after it
    toolitems = [t for t in NavigationToolbar2QT.toolitems if t[0] in ("Home", "Pan", "Zoom")]

    def __init__(self, canvas, parent=None):
        super().__init__(canvas, parent, coordinates=False)
        self.setIconSize(QSize(16, 16))
        self.setStyleSheet(NAV_TOOLBAR_STYLE)
        self._ts_canvas = canvas
        self.on_home = None  # optional callback, fired after Home's own redraw - see home() below

    def home(self, *args):
        # deliberately does NOT call super().home() - the default just
        # restores the first snapshot in the toolbar's own view stack, which
        # would hide any data added after the user zoomed in. Instead, drop
        # the user's view lock and autoscale to everything currently plotted.
        self._ts_canvas.unlock_and_autoscale()
        # unlock_and_autoscale()'s own redraw can take the "slow" path
        # (ax.clear() + full replot - see its own docstring/comments), which
        # wipes out any artists a caller added directly to this canvas's
        # axes from outside (e.g. PRTLAnalysisController's analysis-window
        # overlays) - they're not part of what gets replotted there, so
        # they'd otherwise just vanish until some unrelated interaction
        # forced another redraw. on_home lets such a caller re-add its own
        # overlay right after, on top of the fresh plot.
        if self.on_home is not None:
            self.on_home()


# ---------------------------------------------------------------------------
# Vertical zoom/pan/home toolbar for an ROIImageCanvas. No coordinate
# readout (images don't need it, and it'd be awkward stacked vertically).
# Pan/Zoom and ROI-drawing both react to mouse drags, so they're kept
# mutually exclusive: activating either one here cancels ROI-draw mode.
# ---------------------------------------------------------------------------
class ImageNavToolbar(NavigationToolbar2QT):
    toolitems = [t for t in NavigationToolbar2QT.toolitems if t[0] in ("Home", "Pan", "Zoom")]

    def __init__(self, canvas, parent=None, on_pan_or_zoom_activated=None):
        super().__init__(canvas, parent, coordinates=False)
        self.setOrientation(Qt.Vertical)
        self.setIconSize(QSize(16, 16))
        self.setStyleSheet(NAV_TOOLBAR_STYLE)
        self._img_canvas = canvas
        self._on_pan_or_zoom_activated = on_pan_or_zoom_activated

    def pan(self, *args):
        super().pan(*args)
        if self.mode.name == "PAN" and self._on_pan_or_zoom_activated:
            self._on_pan_or_zoom_activated()

    def zoom(self, *args):
        super().zoom(*args)
        if self.mode.name == "ZOOM" and self._on_pan_or_zoom_activated:
            self._on_pan_or_zoom_activated()

    def home(self, *args):
        # like TimeSeriesToolbar: reset to fit everything and resume
        # following new data, rather than just the very first stored view
        self._img_canvas.unlock_and_reset_view()
