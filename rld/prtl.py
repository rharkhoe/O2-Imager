"""
'PRTL' tab: light/dark cycle acquisition automation.

Lets the user queue up one or more "measurement" configurations, each of
which describes an alternating light-cycle / dark-cycle acquisition
sequence (interval, number of acquisitions, actinic light intensity), then
runs them back-to-back (optionally repeating the whole queue), saving every
raw acquisition to disk under a folder-naming scheme that encodes the
measurement index, repeat pass, cycle type and cycle-repeat pass.

Also hosts:
  - live lifetime/O2 image display (most recent acquisition, from either
    the Single Acquisition tab or a running PRTL sequence) with
    multi-shape ROI drawing shared between the two images,
  - per-ROI mean-value-vs-time plots (lifetime and O2), updated on every
    new acquisition taken while a PRTL sequence is running,
  - manual actinic light on/off control.

Actinic light control is via a Schott KL2500 light source on its own
serial connection (separate from the RLD controller), using the same
'0BR{hex_intensity};\\n' protocol implemented/tested in
actinic_light_control.ipynb.

@author: Georg Schwendt
date: 2025-09
"""

import os
import re
import math
import time
import threading
import concurrent.futures
import queue
import collections
import dataclasses
import csv
from dataclasses import dataclass, field

import numpy as np
import serial
import serial.tools.list_ports
import cv2
import tifffile
try:
    import roifile
except ImportError:
    roifile = None

from PySide6.QtWidgets import (
    QDialog, QWidget, QLabel, QPushButton, QToolButton, QCheckBox, QComboBox,
    QSpinBox, QDoubleSpinBox, QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout, QGroupBox,
    QFileDialog, QMessageBox, QFrame, QSizePolicy, QSlider, QRadioButton, QButtonGroup,
    QScrollArea, QProgressDialog, QApplication
)
from PySide6.QtCore import Qt, QObject, Signal, QTimer, QSize, QPoint, QEvent
from PySide6.QtGui import QIcon, QPixmap, QPainter, QPen, QColor, QPolygon, QPainterPath

from roi_canvas import ROI, ROIImageCanvas, TimeSeriesCanvas, TimeSeriesToolbar, ImageNavToolbar, roi_color, UNIT_ABBREV


UNIT_TO_SECONDS = {"seconds": 1.0, "minutes": 60.0, "hours": 3600.0}


def interval_to_seconds(value, unit):
    return float(value) * UNIT_TO_SECONDS.get(unit, 1.0)


def seconds_to_unit(seconds, unit):
    return seconds / UNIT_TO_SECONDS.get(unit, 1.0)


UNIT_ABBREV = {"seconds": "s", "minutes": "min", "hours": "h"}


# ---------------------------------------------------------------------------
# Data model for a single queued measurement configuration
# ---------------------------------------------------------------------------
@dataclass
class MeasurementConfig:
    order: list = field(default_factory=lambda: ["dark", "light"])  # execution order of the two stages
    light_on: bool = True
    dark_on: bool = True
    actinic_intensity: int = 0  # permille, 0-1000
    light_interval_value: float = 60.0
    light_interval_unit: str = "seconds"
    light_num: int = 1
    dark_interval_value: float = 60.0
    dark_interval_unit: str = "seconds"
    dark_num: int = 1
    repeat: int = 0  # additional repeats of the full light<->dark cycle sequence (0 = run once)
    auto_save: bool = True  # PRTL sequences always save; kept as a field for save_measurement_prtl's call signature

    def label(self):
        parts = []
        if self.light_on:
            parts.append(f"Light: {self.light_num}@{self.light_interval_value:g}{self.light_interval_unit[0]}")
        if self.dark_on:
            parts.append(f"Dark: {self.dark_num}@{self.dark_interval_value:g}{self.dark_interval_unit[0]}")
        return ", ".join(parts) if parts else "(no stages enabled)"


# Shared hover/active look, matching NAV_TOOLBAR_STYLE in roi_canvas.py: a
# highlighted border on hover, and a slightly darker fill while a checkable
# button (ROI shape, Pan/Zoom) stays toggled on.
class _ClickAnywhereOpensPopup(QObject):
    """Event filter for an editable QComboBox's internal line edit. A
    normal (non-editable) combobox opens its popup on a click anywhere on
    it, but making one editable (done here so its text can be centered -
    see the Lifetime/O2 dropdowns) changes that: clicks on the text area
    just place a text cursor, as if it were a plain text field, and only
    the arrow button still opens the popup. This restores the "click
    anywhere" behavior clicking a normal combobox has.
    Triggered on MouseButtonRelease, not MouseButtonPress - by release
    time the mouse button is already physically up, so there's no pending
    release event left that could land on the freshly-opened popup and
    immediately dismiss it again. An earlier version handled the press
    instead (even deferring showPopup() with QTimer.singleShot(0, ...) to
    let the press/release pair finish first) but the popup still visibly
    flashed open and shut on every click - the deferred call could still
    run while the button was down, or ahead of the still-queued release
    event, depending on timing; there was no way to guarantee it ran
    strictly after release from the press handler alone. Filtering the
    release itself removes that timing dependency entirely: this handler
    cannot run until the button is already up."""
    def __init__(self, combo):
        super().__init__(combo)
        self.combo = combo

    def eventFilter(self, obj, event):
        if event.type() == QEvent.MouseButtonPress:
            return True  # still swallow the press - the line edit's default handling would otherwise place a text cursor
        if event.type() == QEvent.MouseButtonRelease:
            self.combo.showPopup()
            return True
        return False


def _make_dropdown_click_anywhere(combo):
    combo.lineEdit().installEventFilter(_ClickAnywhereOpensPopup(combo))


class _RunOnceShown(QObject):
    """Event filter that runs a callback the first time its watched widget
    receives a Show event - i.e. the first moment it's actually visible on
    screen, with its final size and its full ancestor chain in place.
    Used for one-time layout measurements (e.g. centering the plots'
    Zoom button) that need the real, settled geometry: a QTimer.singleShot
    scheduled from partway through construction can fire before the widget
    has even been parented into the rest of the window, giving a measurement
    against geometry that's about to change again."""
    def __init__(self, widget, callback):
        super().__init__(widget)
        self.callback = callback

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Show:
            self.callback()
        return False


def _run_once_shown(widget, callback):
    widget.installEventFilter(_RunOnceShown(widget, callback))


# Same RLD_TIMING_DEBUG environment variable RLD_manager.py checks - set it
# to 1 to also print the light-switch call's own timing right where it
# happens in _run_stage (below), so the two logs read as one continuous
# timeline of a transition: last image of the old stage finishing, the
# actinic light switch itself, then RLD_manager's own breakdown of the new
# stage's first acquisition. Safe to leave on indefinitely; it's just print
# statements, no behavior change.
_TIMING_DEBUG = os.environ.get("RLD_TIMING_DEBUG", "0") == "1"


def _log_timing(label, t0):
    if _TIMING_DEBUG:
        print(f"  [transition timing] {label}: {(time.perf_counter() - t0) * 1000:.1f} ms")


class _ListStackSink:
    """Collects images in memory and writes them as one multi-page TIFF on
    close() - what "Save from Import" always did for a dataset small enough
    to be fully loaded. enabled=False makes append() a no-op, so callers can
    append unconditionally and the Save settings checkbox decides whether a
    file results. Same interface as _StreamingStackSink (append/close), so
    one per-measurement save routine serves both."""
    def __init__(self, path, enabled=True):
        self.path = path
        self.enabled = enabled
        self.images = []

    def append(self, img):
        if self.enabled:
            self.images.append(img)

    def close(self):
        if self.images:
            tifffile.imwrite(self.path, np.stack(self.images))
        self.images = []


class _StreamingStackSink:
    """Writes each image to a multi-page TIFF as it arrives, so a stack of
    thousands of images never has to be held in memory at once (see the
    chunked "Save from Import" path). Reads back as the same (N, H, W) stack
    _ListStackSink would have produced. The file is created on the first
    append(), so a stack that never receives an image leaves no file.
    total_count (the number of images that may eventually be written) is
    only used to decide, from the first image's size, whether the finished
    file could exceed classic TIFF's 4 GB limit and so needs BigTIFF -
    classic is kept whenever it fits, since plain ImageJ can't open BigTIFF.
    An image whose shape or dtype differs from the first can't join the
    same stack and is skipped (with a message) rather than corrupting it."""
    def __init__(self, path, total_count, enabled=True):
        self.path = path
        self.total_count = total_count
        self.enabled = enabled
        self._writer = None
        self._shape = None
        self._dtype = None

    def append(self, img):
        if not self.enabled:
            return
        if self._writer is None:
            bigtiff = img.nbytes * max(1, self.total_count) > 3.5e9
            self._writer = tifffile.TiffWriter(self.path, bigtiff=bigtiff)
            self._shape, self._dtype = img.shape, img.dtype
        elif img.shape != self._shape or img.dtype != self._dtype:
            print(f"Skipping an image in {os.path.basename(self.path)}: {img.shape}/{img.dtype} doesn't match the stack's {self._shape}/{self._dtype}")
            return
        self._writer.write(img, contiguous=True)

    def close(self):
        if self._writer is not None:
            self._writer.close()
            self._writer = None


# What "100% air saturation" (dissolved O2 fully equilibrated with ambient
# air) corresponds to in each of the pO2 units this app supports - used to
# auto-range the O2 image's own contrast sliders to a sensible [0, 100%-
# equivalent] whenever the calibration changes, rather than leaving
# whatever arbitrary range was there before. "% Air Sat" is bounded [0, 100]
# by definition, so that one needs no lookup. The other two are standard
# reference values for air-saturated water at 25\u00b0C and 1 atm (20.95% O2 in
# air, standard atmospheric pressure) - an approximation, since the exact
# figure shifts a little with temperature and (for \u00b5mol/L specifically)
# salinity, but a reasonable, widely-used default absent any more specific
# information about the actual experimental conditions.
PO2_100_PERCENT_AIR_SAT = {
    "% Air Sat": 100.0,
    "hPa": 213.0,      # pO2 in air-saturated water, 25\u00b0C, 1 atm
    "\u00b5mol/L": 258.0,   # dissolved O2 concentration in air-saturated freshwater, 25\u00b0C, 1 atm
}


TOGGLE_BUTTON_STYLE = """
QPushButton:hover {
    border: 1px solid #7fbbb3;
}
QPushButton:checked {
    background-color: rgba(0, 0, 0, 70);
    border: 1px solid #7fbbb3;
}
"""


# ---------------------------------------------------------------------------
# Small pictogram icons for the ROI drawing tools (ImageJ/Fiji-style: plain
# outline shapes, no fill, no text) - drawn programmatically with QPainter
# rather than shipping image assets.
# ---------------------------------------------------------------------------
_ICON_COLOR = "#d3c6aa"  # matches the app's general foreground/text color


def _make_icon(draw_fn, size=20):
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(_ICON_COLOR))
    pen.setWidthF(1.6)
    painter.setPen(pen)
    draw_fn(painter, size)
    painter.end()
    return QIcon(pm)


def _draw_rect_icon(painter, size):
    m = size * 0.22
    painter.drawRect(int(m), int(m), int(size - 2 * m), int(size - 2 * m))


def _draw_ellipse_icon(painter, size):
    m = size * 0.16
    painter.drawEllipse(int(m), int(m), int(size - 2 * m), int(size - 2 * m))


def _draw_polygon_icon(painter, size):
    pts = [
        QPoint(int(size * 0.5), int(size * 0.08)),
        QPoint(int(size * 0.92), int(size * 0.38)),
        QPoint(int(size * 0.75), int(size * 0.92)),
        QPoint(int(size * 0.25), int(size * 0.92)),
        QPoint(int(size * 0.08), int(size * 0.38)),
    ]
    painter.drawPolygon(QPolygon(pts))


def _draw_freehand_icon(painter, size):
    # a visibly irregular, wavy closed blob (not a smooth oval, so it
    # doesn't read as a second ellipse icon) - the classic lasso/freehand
    # look, roughly matching ImageJ's own freehand tool icon
    path = QPainterPath()
    path.moveTo(size * 0.5, size * 0.1)
    path.cubicTo(size * 0.75, size * 0.08, size * 0.9, size * 0.28, size * 0.78, size * 0.42)
    path.cubicTo(size * 0.95, size * 0.5, size * 0.9, size * 0.72, size * 0.7, size * 0.7)
    path.cubicTo(size * 0.72, size * 0.9, size * 0.42, size * 0.95, size * 0.32, size * 0.78)
    path.cubicTo(size * 0.1, size * 0.82, size * 0.03, size * 0.55, size * 0.22, size * 0.48)
    path.cubicTo(size * 0.05, size * 0.35, size * 0.18, size * 0.1, size * 0.38, size * 0.2)
    path.cubicTo(size * 0.4, size * 0.08, size * 0.45, size * 0.08, size * 0.5, size * 0.1)
    painter.drawPath(path)


def _draw_trash_icon(painter, size):
    # lid
    painter.drawLine(int(size * 0.18), int(size * 0.28), int(size * 0.82), int(size * 0.28))
    painter.drawLine(int(size * 0.38), int(size * 0.28), int(size * 0.4), int(size * 0.14))
    painter.drawLine(int(size * 0.4), int(size * 0.14), int(size * 0.6), int(size * 0.14))
    painter.drawLine(int(size * 0.6), int(size * 0.14), int(size * 0.62), int(size * 0.28))
    # body
    painter.drawLine(int(size * 0.24), int(size * 0.3), int(size * 0.3), int(size * 0.88))
    painter.drawLine(int(size * 0.3), int(size * 0.88), int(size * 0.7), int(size * 0.88))
    painter.drawLine(int(size * 0.7), int(size * 0.88), int(size * 0.76), int(size * 0.3))
    # slots
    painter.drawLine(int(size * 0.42), int(size * 0.4), int(size * 0.43), int(size * 0.78))
    painter.drawLine(int(size * 0.5), int(size * 0.4), int(size * 0.5), int(size * 0.78))
    painter.drawLine(int(size * 0.58), int(size * 0.4), int(size * 0.57), int(size * 0.78))


# ---------------------------------------------------------------------------
# Small outlined arrow button used to flip Dark<->Light order
# ---------------------------------------------------------------------------
class OrderArrowButton(QToolButton):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setText("\u2192")  # RIGHTWARDS ARROW
        self.setToolTip("Click to swap the Light Cycle / Dark Cycle order")
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(30, 26)
        self.setStyleSheet(
            "QToolButton { border: 1px solid #7fbbb3; border-radius: 4px; "
            "font-weight: bold; } "
            "QToolButton:hover { background-color: rgba(127, 187, 179, 40); }"
        )


# ---------------------------------------------------------------------------
# Contrast (min/max) adjuster: a slider + spinbox pair, mirroring the
# min/max controls on the Single Acquisition and Calibration tabs.
# ---------------------------------------------------------------------------
class MinMaxControl(QWidget):
    valueChanged = Signal(float)

    def __init__(self, label, minimum, maximum, value, parent=None):
        super().__init__(parent)
        self._scale = 10.0
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel(label))
        self.spin = QDoubleSpinBox()
        self.spin.setRange(-1e6, 1e6)  # effectively unlimited - the user should be able to type anything, not just whatever the slider's own current range happens to be; _on_spin_changed below is what actually widens the slider (and this spinbox's displayed range) to match once they do
        self.spin.setDecimals(1)
        self.spin.setValue(value)
        self.spin.setMinimumWidth(105)  # -10% more from the previous width, per request
        self.spin.setMaximumWidth(118)
        layout.addWidget(self.spin)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(int(minimum * self._scale), int(maximum * self._scale))
        self.slider.setValue(int(value * self._scale))
        layout.addWidget(self.slider, stretch=1)  # gets whatever width the (now much narrower) spinbox gave up
        self.slider.valueChanged.connect(self._on_slider_changed)
        self.spin.valueChanged.connect(self._on_spin_changed)

    def _on_slider_changed(self, raw):
        v = raw / self._scale
        self.spin.blockSignals(True)
        self.spin.setValue(v)
        self.spin.blockSignals(False)
        self.valueChanged.emit(v)

    def _on_spin_changed(self, v):
        # typing a value outside the slider's current range widens the
        # slider's range to match, rather than the slider silently
        # clamping to whatever it already was - the same widening
        # set_value() already did for a programmatic change (e.g. Rate's
        # own auto-ranging), now also happening for the user directly
        # typing a number in, which previously didn't widen anything here
        slider_min = self.slider.minimum() / self._scale
        slider_max = self.slider.maximum() / self._scale
        if v < slider_min or v > slider_max:
            self.set_range(min(slider_min, v), max(slider_max, v))
        self.slider.blockSignals(True)
        self.slider.setValue(int(v * self._scale))
        self.slider.blockSignals(False)
        self.valueChanged.emit(v)

    def value(self):
        return self.spin.value()

    def set_value(self, value):
        # widen the range first if needed - otherwise a value outside the
        # current range (e.g. the user typing something further out than
        # wherever Rate's auto-range happened to land) would just get
        # silently clamped back by the spinbox instead of actually applying
        if value < self.spin.minimum() or value > self.spin.maximum():
            lo = min(self.spin.minimum(), value)
            hi = max(self.spin.maximum(), value)
            self.set_range(lo, hi)
        self.spin.setValue(value)  # triggers _on_spin_changed -> syncs the slider and emits valueChanged (unless signals are blocked)

    def set_range(self, minimum, maximum):
        self.spin.setRange(minimum, maximum)
        self.slider.setRange(int(minimum * self._scale), int(maximum * self._scale))


class MeasurementHistorySlider(QWidget):
    """A slider + typeable spinbox for scrubbing through this session's
    past measurements (from either tab) - selects a 1-based measurement
    index. Starts empty/disabled (range 1-1) until there's at least one
    measurement to browse. Compact, narrow-column layout: "#" + the
    current number sits above the slider, not beside it - a full
    "Measurement" label plus a side-by-side slider doesn't fit in this
    column's width without forcing the whole column wider (which is
    exactly what happened the first time this was tried: an internal
    stretch=1 on the slider made the surrounding column expand to fill
    available width, throwing off the fitted layout everywhere else)."""
    valueChanged = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(90)  # matches the dropdown's width - keeps the whole column's width fixed and consistent, same as every other element in it
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        num_row = QHBoxLayout()
        num_row.setSpacing(2)
        num_row.addStretch(1)
        num_row.addWidget(QLabel("#"))
        self.spin = QSpinBox()
        self.spin.setRange(1, 1)
        self.spin.setValue(1)
        self.spin.setMinimumWidth(60)  # was maximumWidth(50) - too narrow, the number itself wasn't fully visible
        self.spin.setMaximumWidth(65)
        num_row.addWidget(self.spin)
        num_row.addStretch(1)
        layout.addLayout(num_row)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(1, 1)
        self.slider.setValue(1)
        self.slider.setFixedWidth(90)
        layout.addWidget(self.slider)
        self.slider.valueChanged.connect(self._on_slider_changed)
        self.spin.valueChanged.connect(self._on_spin_changed)
        self.setEnabled(False)  # nothing to browse yet

    def _on_slider_changed(self, v):
        self.spin.blockSignals(True)
        self.spin.setValue(v)
        self.spin.blockSignals(False)
        self.valueChanged.emit(v)

    def _on_spin_changed(self, v):
        self.slider.blockSignals(True)
        self.slider.setValue(v)
        self.slider.blockSignals(False)
        self.valueChanged.emit(v)

    def value(self):
        return self.spin.value()

    def set_value(self, v, block_signal=False):
        if block_signal:
            self.spin.blockSignals(True)
            self.slider.blockSignals(True)
        self.spin.setValue(v)
        self.slider.setValue(v)
        if block_signal:
            self.spin.blockSignals(False)
            self.slider.blockSignals(False)

    def set_count(self, n, min_value=1):
        """Called whenever the number of available measurements changes.
        Keeps the current selection if it's still valid; otherwise (or if
        this was already showing the previous latest) jumps to the new
        latest measurement. min_value lets a slider require at least N
        measurements to exist before it can select anything (e.g. Rate's
        own measurement slider needs at least 2, since it always needs an
        earlier one to subtract)."""
        was_at_latest = self.value() >= self.slider.maximum()
        self.setEnabled(n >= min_value)
        if n < min_value:
            self.spin.setRange(min_value, min_value)
            self.slider.setRange(min_value, min_value)
            return
        self.spin.setRange(min_value, n)
        self.slider.setRange(min_value, n)
        if was_at_latest or self.value() > n or self.value() < min_value:
            self.set_value(n, block_signal=True)


# ---------------------------------------------------------------------------
# Measurement configuration dialog ("Add measurement" / edit)
# ---------------------------------------------------------------------------
class MeasurementConfigDialog(QDialog):
    def __init__(self, parent=None, config=None):
        super().__init__(parent)
        self.setWindowTitle("Configure measurement")
        self.setMinimumWidth(400)
        self.cfg = config if config is not None else MeasurementConfig()
        self._build_ui()
        self._apply_config(self.cfg)

    # -- UI construction ----------------------------------------------------
    def _build_ui(self):
        root = QVBoxLayout(self)

        # --- order header: [Dark Cycle] --arrow--> [Light Cycle] ----------
        self.dark_toggle = QCheckBox("Dark Cycle")
        self.light_toggle = QCheckBox("Light Cycle")
        self.dark_toggle.setChecked(True)
        self.light_toggle.setChecked(True)
        self.arrow_btn = OrderArrowButton()
        self.arrow_btn.clicked.connect(self._flip_order)

        # first stage flush left, arrow centered, second stage flush right
        self.order_layout = QHBoxLayout()
        self.order_layout.addWidget(self.dark_toggle)
        self.order_layout.addStretch(1)
        self.order_layout.addWidget(self.arrow_btn)
        self.order_layout.addStretch(1)
        self.order_layout.addWidget(self.light_toggle)
        root.addLayout(self.order_layout)
        self._order = ["dark", "light"]

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        root.addWidget(line)

        # --- Dark cycle group (now first, per request) ---------------------
        dark_gb = QGroupBox("Dark Cycle")
        dark_grid = QGridLayout(dark_gb)
        dark_grid.addWidget(QLabel("Interval:"), 0, 0)
        self.dark_interval_sb = QDoubleSpinBox()
        self.dark_interval_sb.setRange(0.001, 1e6)
        self.dark_interval_sb.setDecimals(2)
        dark_grid.addWidget(self.dark_interval_sb, 0, 1)
        self.dark_unit_cb = QComboBox()
        self.dark_unit_cb.addItems(["seconds", "minutes", "hours"])
        dark_grid.addWidget(self.dark_unit_cb, 0, 2)
        dark_grid.addWidget(QLabel("Number of measurements:"), 1, 0)
        self.dark_num_sb = QSpinBox()
        self.dark_num_sb.setRange(1, 100000)
        dark_grid.addWidget(self.dark_num_sb, 1, 1, 1, 2)
        root.addWidget(dark_gb)
        self.dark_gb = dark_gb

        # --- Light cycle group (now second) - actinic light intensity now
        # lives inside it, above Interval, per request ----------------------
        light_gb = QGroupBox("Light Cycle")
        light_grid = QGridLayout(light_gb)
        light_grid.addWidget(QLabel("Actinic light intensity (0-1000 \u2030):"), 0, 0)
        self.intensity_sb = QSpinBox()
        self.intensity_sb.setRange(0, 1000)
        light_grid.addWidget(self.intensity_sb, 0, 1, 1, 2)
        light_grid.addWidget(QLabel("Interval:"), 1, 0)
        self.light_interval_sb = QDoubleSpinBox()
        self.light_interval_sb.setRange(0.001, 1e6)
        self.light_interval_sb.setDecimals(2)
        light_grid.addWidget(self.light_interval_sb, 1, 1)
        self.light_unit_cb = QComboBox()
        self.light_unit_cb.addItems(["seconds", "minutes", "hours"])
        light_grid.addWidget(self.light_unit_cb, 1, 2)
        light_grid.addWidget(QLabel("Number of measurements:"), 2, 0)
        self.light_num_sb = QSpinBox()
        self.light_num_sb.setRange(1, 100000)
        light_grid.addWidget(self.light_num_sb, 2, 1, 1, 2)
        root.addWidget(light_gb)
        self.light_gb = light_gb

        self.light_toggle.toggled.connect(self.light_gb.setEnabled)
        self.dark_toggle.toggled.connect(self.dark_gb.setEnabled)

        # --- repeat ----------------------------------------------------
        repeat_row = QHBoxLayout()
        repeat_row.addWidget(QLabel("Repeat this sequence:"))
        self.repeat_sb = QSpinBox()
        self.repeat_sb.setRange(0, 100000)
        self.repeat_sb.setValue(0)
        repeat_row.addWidget(self.repeat_sb)
        root.addLayout(repeat_row)

        # --- Done ----------------------------------------------------------
        self.done_btn = QPushButton("Done")
        self.done_btn.clicked.connect(self._on_done)
        root.addWidget(self.done_btn)

    # -- order flip -----------------------------------------------------
    def _flip_order(self):
        self._order = list(reversed(self._order))
        # rebuild the row so the widgets visually swap sides, keeping their
        # own checked state attached to their own label. First stage stays
        # flush left, second stage flush right, arrow centered between them.
        first_widget = self.dark_toggle if self._order[0] == "dark" else self.light_toggle
        second_widget = self.light_toggle if self._order[0] == "dark" else self.dark_toggle
        for i in reversed(range(self.order_layout.count())):
            self.order_layout.takeAt(i)
        self.order_layout.addWidget(first_widget)
        self.order_layout.addStretch(1)
        self.order_layout.addWidget(self.arrow_btn)
        self.order_layout.addStretch(1)
        self.order_layout.addWidget(second_widget)

    # -- populate / extract config --------------------------------------
    def _apply_config(self, cfg):
        # self._order starts as ["dark", "light"] (matches the layout built in
        # _build_ui); flip once if the config wants the opposite order.
        if list(cfg.order) != self._order:
            self._flip_order()
        self.dark_toggle.setChecked(cfg.dark_on)
        self.light_toggle.setChecked(cfg.light_on)
        self.intensity_sb.setValue(cfg.actinic_intensity)
        self.light_interval_sb.setValue(cfg.light_interval_value)
        self.light_unit_cb.setCurrentText(cfg.light_interval_unit)
        self.light_num_sb.setValue(cfg.light_num)
        self.dark_interval_sb.setValue(cfg.dark_interval_value)
        self.dark_unit_cb.setCurrentText(cfg.dark_interval_unit)
        self.dark_num_sb.setValue(cfg.dark_num)
        self.repeat_sb.setValue(cfg.repeat)
        self.light_gb.setEnabled(cfg.light_on)
        self.dark_gb.setEnabled(cfg.dark_on)

    def _on_done(self):
        if not self.light_toggle.isChecked() and not self.dark_toggle.isChecked():
            QMessageBox.warning(self, "Invalid configuration",
                                 "At least one of Light Cycle / Dark Cycle must be enabled.")
            return
        self.cfg = MeasurementConfig(
            order=list(self._order),
            light_on=self.light_toggle.isChecked(),
            dark_on=self.dark_toggle.isChecked(),
            actinic_intensity=self.intensity_sb.value(),
            light_interval_value=self.light_interval_sb.value(),
            light_interval_unit=self.light_unit_cb.currentText(),
            light_num=self.light_num_sb.value(),
            dark_interval_value=self.dark_interval_sb.value(),
            dark_interval_unit=self.dark_unit_cb.currentText(),
            dark_num=self.dark_num_sb.value(),
            repeat=self.repeat_sb.value(),
            auto_save=True,
        )
        self.accept()

    def get_config(self):
        return self.cfg


# ---------------------------------------------------------------------------
# The Rate image's "\u00f7 N s" text - shows a strikethrough on hover, as a
# hint that it's clickable; clicking toggles a PERSISTENT strikethrough
# (clicking again reverses it) and switches the Rate image between a real
# rate (divided by elapsed time) and a plain differential (just the two
# images subtracted, no time division at all) - see _on_divisor_clicked.
# ---------------------------------------------------------------------------
class DivisorLabel(QLabel):
    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._toggled = False
        self.setCursor(Qt.PointingHandCursor)

    def set_toggled(self, toggled):
        self._toggled = toggled
        self._apply_strikeout(toggled or self.underMouse())

    def is_toggled(self):
        return self._toggled

    def _apply_strikeout(self, on):
        font = self.font()
        font.setStrikeOut(on)
        self.setFont(font)

    def enterEvent(self, event):
        self._apply_strikeout(True)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._apply_strikeout(self._toggled)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        self._toggled = not self._toggled
        self._apply_strikeout(True)  # mouse is still over it, since it was just clicked
        self.clicked.emit()
        super().mousePressEvent(event)


# ---------------------------------------------------------------------------
# "#N" button that swaps to a pencil/edit icon on hover; a click edits the
# measurement either way (no separate Edit button needed)
# ---------------------------------------------------------------------------
class MeasurementNumberButton(QPushButton):
    def __init__(self, index, on_click, parent=None):
        super().__init__(f"#{index}", parent)
        self.index = index
        self.clicked.connect(on_click)

    def set_index(self, index):
        self.index = index
        if not self.underMouse():
            self.setText(f"#{index}")

    def enterEvent(self, event):
        self.setText("\u270e")  # pencil
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.setText(f"#{self.index}")
        super().leaveEvent(event)


# ---------------------------------------------------------------------------
# One row in the queued-measurements list: "#N" (edit on click/hover) + delete
# ---------------------------------------------------------------------------
class MeasurementRowWidget(QWidget):
    def __init__(self, index, config, on_edit, on_delete, parent=None):
        super().__init__(parent)
        self.index = index
        self.config = config
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.name_btn = MeasurementNumberButton(index, lambda: on_edit(self))
        self.name_btn.setToolTip(f"Measurement {index}: {config.label()}")
        self.delete_btn = QPushButton("\U0001f5d1")  # trash can
        self.delete_btn.setMinimumWidth(36)
        self.delete_btn.setToolTip("Delete this measurement")
        self.delete_btn.clicked.connect(lambda: on_delete(self))
        layout.addWidget(self.name_btn, stretch=1)
        layout.addWidget(self.delete_btn)

    def set_index(self, index):
        self.index = index
        self.name_btn.set_index(index)
        self.name_btn.setToolTip(f"Measurement {index}: {self.config.label()}")

    def sizeHint(self):
        return super().sizeHint()


# ---------------------------------------------------------------------------
# QObject carrying signals emitted from the background acquisition thread,
# so all actual widget/plot updates happen back on the GUI thread (Qt
# queues cross-thread signal emissions automatically).
# ---------------------------------------------------------------------------
class PRTLSignals(QObject):
    measurement_acquired = Signal(object)  # payload dict, see PRTLController._run_stage
    status_update = Signal(str)
    sequence_finished = Signal(str)
    acquisition_error = Signal(str)
    light_state_changed = Signal(bool)  # True while a light-cycle stage is actively driving the actinic light on
    light_intensity_changed = Signal(int)  # the actual intensity (permille) just set by the sequence worker thread - used to keep manual_intensity_sb's displayed value in sync; emitted only from the worker thread, so the actual QSpinBox.setValue() call happens via this signal (GUI thread) rather than calling it directly cross-thread


# ---------------------------------------------------------------------------
# Main PRTL tab controller
# ---------------------------------------------------------------------------
class PRTLController:
    """Builds the PRTL tab UI and owns the acquisition-loop worker thread.
    `main_window` is the MainWindow instance (used for camera / RLD
    controller / RLD manager access, mirroring how a normal single
    acquisition is taken)."""

    IMPORT_READ_WORKERS = 6  # threads used to read an imported batch's files in parallel (see _read_imported_files) - reading is waiting on the disk/network, not computing, so several at once is much faster than one at a time, and cv2.imread releases the GIL
    IMPORT_CHUNK_SIZE = 30  # most measurements one import loads into memory at once; a bigger dataset is imported as just its first batch, then processed batch by batch on Save (see _on_import_clicked / _save_imported_in_chunks)

    def __init__(self, main_window):
        self.main = main_window
        self.measurements = []  # list of MeasurementConfig
        self.rows = []  # list of MeasurementRowWidget
        self.save_folder = None
        self.light_serial_connection = None

        self.rois = []  # shared ROI list (roi_canvas.ROI instances), pixel-space, applies to both images
        self._roi_mode_buttons = {"rect": [], "ellipse": [], "polygon": [], "freehand": []}  # mode -> every button (main inline + any pop-outs) that should stay in sync

        # left image/plot: Lifetime or O2, switchable - default Lifetime,
        # auto-switches to O2 the first time a calibration becomes
        # available (but never while a sequence is actively running - see
        # _on_left_image_type_changed and wherever calibration changes are
        # announced)
        self.left_image_mode = "lifetime"
        self._auto_switched_to_o2_once = False

        # rate image: independently switchable between a Lifetime-based and
        # an O2-based rate, same auto-switch-to-O2-on-calibration behavior
        # as the left image, but tracked separately - the user can have the
        # left image on O2 while Rate is still showing the Lifetime rate,
        # or vice versa
        self.rate_image_mode = "lifetime"
        self._auto_switched_rate_to_o2_once = False

        # same idea, mirrored for the two plots - tracked independently
        # from the image dropdowns above (a user could have the image on
        # O2 while still watching the Lifetime plot, for instance)
        self.left_plot_mode = "lifetime"
        self.left_plot_x_mode = "time"  # or "measurement" - toggled from the value-vs-time plot's own Settings window; changes what every add_point() call below computes as its x-value, not just the axis label, so a newly-arriving measurement after the toggle stays consistent with everything already plotted
        self._auto_switched_left_plot_to_o2_once = False
        self.rate_plot_mode = "lifetime"
        self._auto_switched_rate_plot_to_o2_once = False

        # Rate image: measurement #(rate_minuend_index) minus measurement
        # #(rate_subtrahend_index), pixel-by-pixel, divided by the elapsed
        # time between them - both indices are 1-based positions into
        # self.main.rld_list (shared with Single Acquisition, so a single
        # acquisition there still counts as a measurement Rate can use).
        # The subtrahend must always be strictly earlier than the minuend
        # (enforced by the subtract-slider's own range); the minuend
        # therefore can never be less than 2. On every new acquisition the
        # minuend auto-advances to the latest measurement, keeping
        # whatever *offset* the user last set between the two (e.g. if
        # they set it to "2 measurements back", new acquisitions keep
        # subtracting 2 measurements back) rather than snapping back to
        # "just the immediately previous one".
        self.rate_minuend_index = None  # None until there are >=2 measurements
        self.rate_subtrahend_index = None
        self._rate_offset = 1  # minuend - subtrahend; default matches the old "always the immediately previous one" behavior
        # (Rate's dt now comes directly from each measurement's own real
        # start_time_ns, already carried on every rld in rld_list - see
        # _compute_rate_image - so no separate timestamp tracking is
        # needed here)
        self._rate_colorbar_auto_ranged = False  # only the very first Rate image (in the CURRENTLY selected rate mode) should auto-set Min/Max - after that, only the user should change them; resets when rate_image_mode switches, since Lifetime-rate and O2-rate are on very different scales
        self._last_lifetime_img = None  # backing data for the left image dropdown - whichever isn't currently shown still needs to be kept around
        self.left_displayed_measurement_number = None  # the stable measurement_number of whichever rld is on screen - a plain int, same pattern as rate_minuend_index/rate_subtrahend_index, deliberately not an object reference (object-identity tracking kept finding new ways to drift; a bare number, only ever set explicitly, is what makes Rate's own title robust)
        self._last_o2_img = None
        self._last_lifetime_rate_img = None  # same idea, for the Rate image's own independent dropdown
        self._last_o2_rate_img = None
        self._last_rate_dt = None  # seconds between the two currently-selected rate measurements - what the "\u00f7 N s" label under the sliders reads
        self.rate_differential_mode = False  # toggled by clicking the "\u00f7 N s" label - True means Rate shows a plain differential (minuend - subtrahend, no /dt) instead of an actual rate
        self.time_unit = "seconds"
        self._sequence_start_monotonic = None
        self._stage_save_counter = 0
        self._rate_epoch_first_number = 0  # the rate plots only show measurements numbered from here on - raised when a new sequence starts with "Clear plots", so they start fresh like the value plots (they are rebuilt from the whole measurement history each time, so just emptying them wasn't enough)
        self._last_run_folder = None  # normalized save folder of the most recent sequence - see _start_sequence's "Continue"
        self._imported_mode = False  # True once "Import" has successfully loaded external data - lets _on_roi_added know to backfill the plots across all imported measurements instead of the normal live-sequence retroactive-ROI prompt
        self._imported_rlds = []  # the imported rld objects, in chronological (import) order - separate from self.main.rld_list (same objects) so backfilling doesn't depend on rld_list's own ordering/cap behavior
        self._import_partial = False  # True when the last import found more than IMPORT_CHUNK_SIZE measurements and so loaded only the first batch - Save then processes the whole dataset in batches (see _save_imported_in_chunks)
        self._import_all_folders = []  # every acquisition folder found by that import, in chronological order (only kept when _import_partial)
        self._import_counter_after_first_chunk = 0  # measurement numbers used by the first batch; later batches continue from here
        self._imported_from_folder = None  # the folder last imported from (normalized path) - if Save later targets this same folder, that's an overwrite of the very data being processed, and worth a specific warning
        self._sequence_history = collections.deque(maxlen=self.main.MAX_MEASUREMENTS_CACHE)
        # entries: {"rld": RLD, "elapsed_s": float} for every measurement
        # acquired during the *current* PRTL run, capped the same as the
        # global measurement cache - this is what lets a mid-sequence ROI
        # change offer to backfill onto measurements already taken

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        # The stage currently being run, as the status line and the + / -
        # buttons see it - shared between the acquisition thread (which
        # updates it) and the GUI thread (which reads it, and edits its
        # total), so every access goes through _live_lock. None between
        # sequences. See _live_begin_stage and the other _live_* methods.
        self._live_lock = threading.Lock()
        self._live = None
        self._live_timer = QTimer()  # ticks only while a sequence runs: redraws the countdown and the buttons' enabled state
        self._live_timer.setInterval(100)
        self._live_timer.timeout.connect(self._refresh_live_status)
        self._worker_thread = None
        self._save_queue = None  # queue.Queue set up fresh at each _start_sequence() - see _save_worker_loop
        self._save_worker_thread = None  # background thread draining _save_queue, so a slow save/rate-computation/disk-write never delays the NEXT acquisition's timing - see the docstring on _save_worker_loop for the full reasoning
        self._running = False
        self._popout_dialogs = []  # keeps pop-out plot windows alive (Qt would otherwise garbage-collect them)

        # --simulate mode only: drives the staged lifetime pattern described
        # in _sim_tau_for_stage() below (constant during a cycle that's
        # already at its target, ramping otherwise) - meaningless with real
        # hardware, where set_target_tau() simply won't exist to be called.
        self._sim_tau_state = 65.0
        self._sim_ramp_active = False

        # image accumulators for the optional "save as stack" toggles -
        # _sequence_* covers the whole run (written to the root save
        # folder). The per-STAGE equivalent (used to be self._stage_*
        # here too) is now a plain local dict (stage_acc) created fresh
        # inside _run_stage for each stage, not a shared/reset attribute -
        # see _run_stage and _save_worker_loop for why: a shared attribute
        # meant a new stage's own light transition (see _run_stage) had
        # to wait for the PREVIOUS stage's entire save queue to drain
        # first, purely so it was safe to reset these lists - sometimes a
        # multi-second, physically pointless delay, since switching the
        # light is instantaneous and doesn't depend on any of that saved
        # data at all.
        self._run_plot_csv_rows = []
        # The saved per-cycle plot-data CSVs are DERIVED data: they're rebuilt
        # from the numbers kept here for the whole run (a few floats per ROI
        # per acquisition - never images), so a calibration changed after
        # the fact, or a ROI back-filled onto earlier measurements, shows up
        # in the files as it does on the plots, and none of it depends on the
        # capped in-memory image history. _run_stage_registry: [(stage folder,
        # that stage's plot_rows list)]; _run_acq_index: start_time_ns ->
        # (folder, plot_rows, row_keys, acquisition number within its stage).
        self._run_stage_registry = []
        self._run_acq_index = {}
        self._csv_write_lock = threading.Lock()  # the save thread and the GUI thread can both rewrite these files
        self._run_measurement_numbers = {}  # start_time_ns -> measurement_number, filled on the GUI thread as each acquisition arrives (see _on_measurement_acquired_gui); the worker thread builds CSV rows before add_measurement() has assigned that acquisition's number, so rows carry start_time_ns and the number is looked up when the file is written
        self._sequence_lifetime_images = []
        self._sequence_o2_images = []
        self._sequence_lifetime_rate_images = []  # same idea, for the rate images - one shorter than the lifetime/O2 lists above, since a rate needs a previous measurement to compare against (nothing for the very first acquisition of a run)
        self._sequence_o2_rate_images = []
        self._previous_sequence_rld = None  # the rld just before whichever one _acquire_one() is currently handling, tracked locally on this worker thread rather than read back from self.main.rld_list (which is only updated asynchronously, on the GUI thread, via the measurement_acquired signal - reading it here could race)
        self._current_light_intensity = 0  # see _start_sequence's own comment on this and _light_transition_log below - initialized here too (not just re-initialized at each _start_sequence) so they safely exist even before any sequence has ever run
        self._light_transition_log = []

        self.signals = PRTLSignals()
        self.signals.measurement_acquired.connect(self._on_measurement_acquired_gui)
        self.signals.status_update.connect(self._on_status_update_gui)
        self.signals.sequence_finished.connect(self._on_sequence_finished_gui)
        self.signals.acquisition_error.connect(self._on_acquisition_error_gui)
        self.signals.light_state_changed.connect(self._on_light_state_changed_gui)
        self.signals.light_intensity_changed.connect(self._on_light_intensity_changed_gui)

        self.widget = self._build_tab()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_tab(self):
        tab = QWidget()
        outer = QHBoxLayout(tab)

        # ================= LEFT SIDE: images, ROI tools, time plots =====
        left = QVBoxLayout()
        left.setSpacing(4)

        # --- "Images" group: ROI toolbar + both images (each in its own
        # bordered sub-window, centered) + their contrast controls --------
        images_gb = QGroupBox("Images")
        images_gb_v = QVBoxLayout(images_gb)
        images_gb_v.setContentsMargins(6, 6, 6, 6)  # ROI drawing tools moved down into each image's own left-side column (see below) - no more toolbar row up here needing a tight top margin
        images_gb_v.setSpacing(0)

        # images row: lifetime (+ its own contrast controls) | O2 (+ its own),
        # each inside its own bordered "sub-window" frame within Images
        images_row = QHBoxLayout()

        self.lifetime_canvas = ROIImageCanvas("Lifetime (most recent)", cmap="plasma")
        self.rate_canvas = ROIImageCanvas("Lifetime Rate (\u00b5s/s)", cmap="plasma")
        # taller again: removing the ROI toolbar row that used to sit above
        # the images freed up real vertical space in the Images box, all of
        # which goes to the images themselves per request (274 -> 302)
        self.lifetime_canvas.setMinimumSize(399, 273)  # was 287 - reduced another 5%, top-anchored
        self.rate_canvas.setMinimumSize(399, 273)
        # fixed (not expanding) size, so the canvas doesn't just stretch to
        # fill its frame - that's what makes the centering below visible
        self.lifetime_canvas.setMaximumSize(399, 273)
        self.rate_canvas.setMaximumSize(399, 273)
        self.lifetime_canvas.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.rate_canvas.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.lifetime_canvas.set_rois(self.rois)
        self.rate_canvas.set_rois(self.rois)
        self.lifetime_canvas.roi_added.connect(self._on_roi_added)
        self.rate_canvas.roi_added.connect(self._on_roi_added)

        self._image_popouts = []  # list of {"kind", "canvas", "toolbar", "dialog"} for any open image pop-out windows

        lifetime_frame = QFrame()
        lifetime_frame.setFrameShape(QFrame.StyledPanel)
        lifetime_frame.setStyleSheet("QFrame { border: 1px solid #4c555b; border-radius: 4px; }")
        lifetime_col = QVBoxLayout(lifetime_frame)
        lifetime_col.setContentsMargins(4, 4, 4, 4)  # a little space between the image and its own sub-window border
        lifetime_col.setSpacing(28)  # was 8, then 14 - substantially increased again: the smaller bump apparently was not enough on the reporters real display
        # zoom/pan/home + pop-out, stacked vertically, centred (as one
        # group) on the image's own vertical centre, positioned right next
        # to the image's left edge
        lifetime_tools_col = self._build_image_tools_column("lifetime", self.lifetime_canvas, tab)
        lifetime_image_row = QHBoxLayout()
        lifetime_image_row.addStretch(1)
        lifetime_image_row.addWidget(lifetime_tools_col, alignment=Qt.AlignTop)
        lifetime_image_row.addSpacing(8)  # small, fixed - the toolbar sits right next to the image
        lifetime_image_row.addWidget(self.lifetime_canvas, alignment=Qt.AlignTop)  # was AlignVCenter - top edge needs to stay fixed when the canvas height shrinks, not move down by half the difference
        lifetime_image_row.addStretch(1)
        lifetime_col.addLayout(lifetime_image_row, stretch=1)
        # two separate contrast rows (lifetime's own range, O2's own range) -
        # only one visible at a time, matching whichever the dropdown has
        # currently selected for the left image
        lifetime_contrast_row = QHBoxLayout()
        self.lifetime_vmin_ctrl = MinMaxControl("Min", 0, 200, 10)
        self.lifetime_vmax_ctrl = MinMaxControl("Max", 0, 200, 65)
        self.lifetime_vmin_ctrl.valueChanged.connect(self._rerender_lifetime_contrast)
        self.lifetime_vmax_ctrl.valueChanged.connect(self._rerender_lifetime_contrast)
        lifetime_contrast_row.addWidget(self.lifetime_vmin_ctrl)
        lifetime_contrast_row.addWidget(self.lifetime_vmax_ctrl)
        self.lifetime_contrast_widget = QWidget()
        self.lifetime_contrast_widget.setLayout(lifetime_contrast_row)
        lifetime_col.addWidget(self.lifetime_contrast_widget)

        o2_contrast_row = QHBoxLayout()
        self.o2_vmin_ctrl = MinMaxControl("Min", 0, 2000, 0)
        self.o2_vmax_ctrl = MinMaxControl("Max", 0, 2000, 250)
        self.o2_vmin_ctrl.valueChanged.connect(self._rerender_lifetime_contrast)
        self.o2_vmax_ctrl.valueChanged.connect(self._rerender_lifetime_contrast)
        o2_contrast_row.addWidget(self.o2_vmin_ctrl)
        o2_contrast_row.addWidget(self.o2_vmax_ctrl)
        self.o2_contrast_widget = QWidget()
        self.o2_contrast_widget.setLayout(o2_contrast_row)
        self.o2_contrast_widget.setVisible(False)
        lifetime_col.addWidget(self.o2_contrast_widget)
        images_row.addWidget(lifetime_frame, stretch=1)
        # created only now, since it needs to reference lifetime_vmax_ctrl/
        # o2_vmax_ctrl (see _make_coords_label) for its own vertical
        # positioning, and neither exists yet any earlier in this method
        self.lifetime_coords_lbl = self._make_coords_label(
            self.lifetime_canvas, lifetime_frame, [self.lifetime_vmax_ctrl, self.o2_vmax_ctrl])

        rate_frame = QFrame()
        rate_frame.setFrameShape(QFrame.StyledPanel)
        rate_frame.setStyleSheet("QFrame { border: 1px solid #4c555b; border-radius: 4px; }")
        rate_col = QVBoxLayout(rate_frame)
        rate_col.setContentsMargins(4, 4, 4, 4)
        rate_col.setSpacing(28)
        rate_tools_col = self._build_image_tools_column("rate", self.rate_canvas, tab)
        rate_image_row = QHBoxLayout()
        rate_image_row.addStretch(1)
        rate_image_row.addWidget(rate_tools_col, alignment=Qt.AlignTop)
        rate_image_row.addSpacing(8)
        rate_image_row.addWidget(self.rate_canvas, alignment=Qt.AlignTop)
        rate_image_row.addStretch(1)
        rate_col.addLayout(rate_image_row, stretch=1)
        rate_contrast_row = QHBoxLayout()
        self.rate_vmin_ctrl = MinMaxControl("Min", 0, 2000, 0)
        self.rate_vmax_ctrl = MinMaxControl("Max", 0, 2000, 250)
        self.rate_vmin_ctrl.valueChanged.connect(self._rerender_rate_contrast)
        self.rate_vmax_ctrl.valueChanged.connect(self._rerender_rate_contrast)
        rate_contrast_row.addWidget(self.rate_vmin_ctrl)
        rate_contrast_row.addWidget(self.rate_vmax_ctrl)
        rate_col.addLayout(rate_contrast_row)
        self.rate_coords_lbl = self._make_coords_label(self.rate_canvas, rate_frame, [self.rate_vmax_ctrl])
        images_row.addWidget(rate_frame, stretch=1)

        images_gb_v.addLayout(images_row, stretch=1)
        left.addWidget(images_gb, stretch=1)

        # --- "Plots" group: both time-series plots, each with its own
        # Lifetime/O2 dropdown (left-aligned with the figure) plus a
        # zoom/pan/home toolbar + pop-out button, centered above the plot -
        plots_gb = QGroupBox("Plots")
        self.plots_gb = plots_gb  # referenced by PRTLAnalysisController to match its own plots' toolbar spacing to this tab's
        plots_gb_v = QVBoxLayout(plots_gb)
        plots_gb_v.setContentsMargins(6, 4, 6, 6)
        plots_gb_v.setSpacing(4)

        plots_row = QHBoxLayout()

        self.lifetime_ts_canvas = TimeSeriesCanvas("ROI mean lifetime vs. time", "\u03c4 (\u00b5s)")
        self.o2_ts_canvas = TimeSeriesCanvas("ROI mean pO2 vs. time", "pO2 (hPa)")
        self.lifetime_ts_canvas.setMinimumSize(320, 280)
        self.o2_ts_canvas.setMinimumSize(320, 280)
        self.lifetime_ts_canvas.reset(self.time_unit)
        self.o2_ts_canvas.reset(self.time_unit)
        self.lifetime_plot_widget = self._build_value_plot_column(tab)
        plots_row.addWidget(self.lifetime_plot_widget, stretch=1)

        self.lifetime_rate_ts_canvas = TimeSeriesCanvas(
            "ROI mean lifetime rate vs. measurement", "\u0394\u03c4/\u0394t (\u00b5s/s)", xlabel_override="Measurement #")
        self.o2_rate_ts_canvas = TimeSeriesCanvas(
            "ROI mean O2 rate vs. measurement", "\u0394pO2/\u0394t (hPa/s)", xlabel_override="Measurement #")
        self.lifetime_rate_ts_canvas.show_std = False  # off by default for rate (unlike the value-vs-time plots, which default to on) - toggle in that plot's own Settings window
        self.o2_rate_ts_canvas.show_std = False
        self.lifetime_rate_ts_canvas.setMinimumSize(320, 280)
        self.o2_rate_ts_canvas.setMinimumSize(320, 280)
        self.lifetime_rate_ts_canvas.reset()
        self.o2_rate_ts_canvas.reset()
        self.rate_plot_widget = self._build_rate_plot_column(tab)
        plots_row.addWidget(self.rate_plot_widget, stretch=1)

        plots_gb_v.addLayout(plots_row, stretch=1)
        # the images are now fixed-size (centered in their own frames rather
        # than stretching), so most of any extra vertical space should go to
        # the plots, which do benefit from growing
        left.addWidget(plots_gb, stretch=2)

        outer.addLayout(left, stretch=1)

        # ================= RIGHT SIDE: settings/controls =================
        panel = QWidget()
        panel.setMaximumWidth(380)  # was 360 - the merged 'Save all lifetime/O2 images...' checkbox needs a bit more room
        panel.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        col = QVBoxLayout(panel)

        # --- actinic light source connection -------------------------------
        light_conn_gb = QGroupBox("Actinic light source")
        light_conn_v = QVBoxLayout(light_conn_gb)

        light_conn_row = QHBoxLayout()
        self.light_port_cb = QComboBox()
        self.light_port_cb.setMaximumWidth(160)  # a bit narrower, so the refresh button (below) has room to show its symbol
        self._refresh_light_ports()
        light_conn_row.addWidget(self.light_port_cb, stretch=1)
        refresh_btn = QPushButton("\u21bb")
        refresh_btn.setFixedWidth(36)  # was 28 - too narrow to render the symbol without clipping
        refresh_btn.setToolTip("Refresh serial port list")
        refresh_btn.setStyleSheet(TOGGLE_BUTTON_STYLE)
        refresh_btn.clicked.connect(self._refresh_light_ports)
        light_conn_row.addWidget(refresh_btn)
        connect_btn = QPushButton("Connect")
        connect_btn.setStyleSheet(TOGGLE_BUTTON_STYLE)
        connect_btn.clicked.connect(self._connect_light_source)
        light_conn_row.addWidget(connect_btn)
        self.light_status_lbl = QLabel("\u274c")
        light_conn_row.addWidget(self.light_status_lbl)
        light_conn_v.addLayout(light_conn_row)

        # manual light level + bulb toggle: value display on the left, bulb on the right
        manual_light_row = QHBoxLayout()
        manual_light_row.addWidget(QLabel("Light level (\u2030):"))
        self.manual_intensity_sb = QSpinBox()
        self.manual_intensity_sb.setRange(0, 1000)
        # editingFinished (Enter, or losing focus), not valueChanged - the
        # latter fires on every single keystroke/spinner-arrow click while
        # typing a new value, sending it to the hardware immediately and
        # repeatedly rather than once the user has actually finished
        # entering the value they want
        self.manual_intensity_sb.editingFinished.connect(self._on_manual_intensity_changed)
        manual_light_row.addWidget(self.manual_intensity_sb, stretch=1)
        self.light_bulb_btn = QPushButton("\U0001f4a1")
        self.light_bulb_btn.setCheckable(True)
        self.light_bulb_btn.setFixedWidth(36)
        self.light_bulb_btn.setToolTip("Toggle the actinic light on/off at the level set to the left")
        self.light_bulb_btn.toggled.connect(self._on_bulb_toggled)
        self._update_bulb_style(False)
        manual_light_row.addWidget(self.light_bulb_btn)
        light_conn_v.addLayout(manual_light_row)

        col.addWidget(light_conn_gb)

        # --- queued measurements (list + how many times to repeat it) ------
        list_gb = QGroupBox("Measurements")
        list_v = QVBoxLayout(list_gb)
        list_v.setContentsMargins(9, 16, 9, 9)  # more room above the first row - it was sitting right against the box's own top edge
        self.measurements_layout = QGridLayout()  # 2 columns, per request - roughly doubles how many fit in the same height budget
        self.measurements_layout.setSpacing(6)
        self.measurements_layout.setContentsMargins(0, 0, 0, 0)  # no hidden padding for _resize_measurements_scroll_area's height math to account for
        measurements_container = QWidget()
        measurements_container.setLayout(self.measurements_layout)
        self.measurements_scroll = QScrollArea()
        self.measurements_scroll.setWidgetResizable(True)
        self.measurements_scroll.setWidget(measurements_container)
        self.measurements_scroll.setFrameShape(QFrame.NoFrame)
        self.measurements_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.measurements_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.measurements_scroll.setFixedHeight(0)  # grows with content - see _resize_measurements_scroll_area
        list_v.addWidget(self.measurements_scroll)
        self.add_measurement_btn = QPushButton("Add measurement")
        self.add_measurement_btn.clicked.connect(self._add_measurement)
        list_v.addWidget(self.add_measurement_btn)
        repeat_row = QHBoxLayout()
        repeat_row.addWidget(QLabel("Repeat full sequence:"))
        self.queue_repeat_sb = QSpinBox()
        self.queue_repeat_sb.setRange(0, 100000)
        self.queue_repeat_sb.setValue(0)
        repeat_row.addWidget(self.queue_repeat_sb)
        list_v.addLayout(repeat_row)
        col.addWidget(list_gb)

        # --- "Measurement sequence" group: Save folder + Start/Stop only
        # now - the save-option checkboxes have moved to their own "Save
        # settings" group below, and importing/saving previously-recorded
        # data lives in its own "Import for Processing" group below that.
        start_gb = QGroupBox("Measurement sequence")
        start_v = QVBoxLayout(start_gb)

        self.save_folder_btn = QPushButton("Save folder: (not set)")
        self.save_folder_btn.clicked.connect(self._choose_save_folder)
        start_v.addWidget(self.save_folder_btn)

        self.start_btn = QPushButton("Start Sequence")
        self.start_btn.clicked.connect(self._on_start_pause_clicked)
        start_v.addWidget(self.start_btn)
        self.stop_btn = QPushButton("Stop Sequence")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._on_stop_clicked)
        start_v.addWidget(self.stop_btn)

        col.addWidget(start_gb)

        # --- "Save settings" group: what to write to disk, for both a
        # live sequence (via Measurement sequence above) and imported data
        # (via the Save button in Import for Processing below) -----------
        save_settings_gb = QGroupBox("Save settings")
        save_settings_v = QVBoxLayout(save_settings_gb)

        self.save_o2_ckb = QCheckBox("Save O2 images")
        self.save_o2_ckb.setChecked(True)
        self.save_o2_ckb.setToolTip(
            "Also writes O2_image.tif alongside each acquisition, plus one "
            "calibration_info.json (fit parameters + calibration data used) "
            "at the start of the run."
        )
        self.save_roi_ckb = QCheckBox("Save ROI(s)")
        self.save_roi_ckb.setChecked(True)
        self.save_roi_ckb.setToolTip(
            "Writes each ROI applied during the sequence to the main save folder: a "
            "roi_N_mask.tif (same size as the lifetime/O2 images, 1 inside the ROI, 0 "
            "elsewhere) and, if the roifile package is available, a roi_N.roi "
            "(ImageJ/FIJI-compatible)."
        )
        save_settings_v.addWidget(self.save_o2_ckb)
        save_settings_v.addWidget(self.save_roi_ckb)

        self.save_plot_data_ckb = QCheckBox("Save lifetime/O2/rate plot data")
        self.save_plot_data_ckb.setChecked(True)
        self.save_plot_data_ckb.setToolTip(
            "Writes lifetime_vs_time_plot.png + lifetime_vs_time_data.csv (time, "
            "per-ROI mean, per-ROI std), updated after every acquisition, plus one "
            "lifetime_o2_rate_plot_data.csv in the main folder holding every plotted "
            "lifetime/O2/rate value side by side (one row per ROI and measurement). Also does "
            "the same for O2 (o2_vs_time_plot.png / .csv) once a calibration is "
            "active - if a calibration becomes active partway through a run, "
            "whatever's still available in the recent-measurements cache is "
            "backfilled retroactively."
        )
        save_settings_v.addWidget(self.save_plot_data_ckb)

        self.save_stack_ckb = QCheckBox("Save lifetime/O2/rate images as stacks")
        self.save_stack_ckb.setChecked(True)
        self.save_stack_ckb.setToolTip(
            "Writes multi-page lifetime_stack.tif (and o2_stack.tif once a "
            "calibration is active): one in the main save folder (every "
            "acquisition of the whole sequence) and one in each measurement "
            "subfolder (just that subfolder's acquisitions)."
        )
        save_settings_v.addWidget(self.save_stack_ckb)

        col.addWidget(save_settings_gb)

        # --- "Import for Processing" group: load a previously-saved PRTLS
        # sequence (or a folder of several) back in for browsing/ROI
        # analysis, and save the (re-)analyzed result back out -----------
        import_gb = QGroupBox("Import for Processing")
        import_v = QVBoxLayout(import_gb)
        self.import_btn = QPushButton("Import")
        self.import_btn.setToolTip(
            "Select either one sequence's save folder, or a folder containing "
            "several sequence folders. All lifetime/O2 images found are loaded, "
            "in acquisition order, for browsing and ROI analysis here."
        )
        self.import_btn.clicked.connect(self._on_import_clicked)
        import_v.addWidget(self.import_btn)
        self.save_imported_btn = QPushButton("Save")
        self.save_imported_btn.setToolTip("Saves the currently loaded/imported data according to the Save settings above.")
        self.save_imported_btn.clicked.connect(self._on_save_imported_clicked)
        import_v.addWidget(self.save_imported_btn)
        col.addWidget(import_gb)

        self.status_lbl = QLabel("")
        self.status_lbl.setWordWrap(True)
        # - and + for the number of acquisitions in the stage that's running,
        # right beside the status line that shows it (visible only while a
        # sequence runs - see _start_sequence / _on_sequence_finished_gui).
        # Plain ASCII characters rather than the unicode minus/plus, which
        # some systems' fonts draw as an empty box.
        self.acq_minus_btn = QPushButton("-")
        self.acq_plus_btn = QPushButton("+")
        for btn in (self.acq_minus_btn, self.acq_plus_btn):
            btn.setFixedSize(26, 26)
            btn.setStyleSheet("QPushButton { font-weight: bold; font-size: 14px; padding: 0px; }")
            btn.setVisible(False)
        self.acq_minus_btn.setToolTip("Remove an acquisition from the sequence")
        self.acq_plus_btn.setToolTip("Add additional acquisition to the sequence")
        self.acq_minus_btn.clicked.connect(lambda: self._on_adjust_acquisitions_clicked(-1))
        self.acq_plus_btn.clicked.connect(lambda: self._on_adjust_acquisitions_clicked(+1))
        # the buttons are centred on the status text vertically, however many
        # lines it runs to - the text is centred in its own box too, and the box
        # is always at least two lines tall while a sequence runs (see
        # _start_sequence), so one- and two-line messages sit in the same place
        self.status_lbl.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        status_row = QHBoxLayout()
        status_row.addWidget(self.status_lbl, stretch=1)
        status_row.addWidget(self.acq_minus_btn, alignment=Qt.AlignVCenter)
        status_row.addWidget(self.acq_plus_btn, alignment=Qt.AlignVCenter)
        col.addLayout(status_row)
        col.addStretch(1)

        outer.addWidget(panel)

        # show whatever the most recent measurement already is (e.g. one
        # taken on the Single Acquisition tab before this tab was ever opened)
        self.update_display(self.main.rld, contributes_to_timeseries=False, is_new_acquisition=False)
        return tab

    # ------------------------------------------------------------------
    # ROI toolbar
    # ------------------------------------------------------------------
    def _all_image_canvases(self):
        canvases = [self.lifetime_canvas, self.rate_canvas]
        canvases.extend(p["canvas"] for p in self._image_popouts)
        return canvases

    def _all_image_toolbars(self):
        toolbars = [self.lifetime_nav_toolbar, self.rate_nav_toolbar]
        toolbars.extend(p["toolbar"] for p in self._image_popouts)
        return toolbars

    def _cancel_roi_draw_mode(self):
        """Called when the user activates Pan or Zoom on any image's
        toolbar - dragging can't mean both 'draw an ROI' and 'pan the
        view' at the same time, so activating one cancels the other."""
        for btn_list in self._roi_mode_buttons.values():
            for btn in btn_list:
                btn.setChecked(False)
        for canvas in self._all_image_canvases():
            canvas.set_draw_mode(None)

    def _set_roi_mode(self, mode):
        # exclusive toggle: clicking the active mode again turns drawing off
        currently_active = self.lifetime_canvas.draw_mode
        new_mode = None if currently_active == mode else mode
        for name, btn_list in self._roi_mode_buttons.items():
            for btn in btn_list:
                btn.setChecked(name == new_mode)
        for canvas in self._all_image_canvases():
            canvas.set_draw_mode(new_mode)
        if new_mode is not None:
            # drawing an ROI can't coexist with an active pan/zoom drag -
            # cancel those on every image toolbar (main + any pop-outs)
            from matplotlib.backend_bases import _Mode
            for toolbar in self._all_image_toolbars():
                if toolbar.mode == _Mode.PAN:
                    toolbar.pan()
                elif toolbar.mode == _Mode.ZOOM:
                    toolbar.zoom()

    def _finish_polygon_from_button(self):
        for canvas in self._all_image_canvases():
            if canvas.draw_mode == "polygon":
                canvas._finish_polygon()

    def _clear_rois(self):
        self.rois.clear()
        for canvas in self._all_image_canvases():
            canvas.refresh_overlay()
        self.lifetime_ts_canvas.reset()
        self.o2_ts_canvas.reset()

    def _delete_latest_roi(self):
        """Removes just the most-recently-drawn ROI, not all of them -
        leaves every other ROI and its plotted data untouched."""
        if not self.rois:
            return
        removed = self.rois.pop()
        for canvas in self._all_image_canvases():
            canvas.refresh_overlay()
        self.lifetime_ts_canvas.remove_series(removed.id)
        self.o2_ts_canvas.remove_series(removed.id)
        self._backfill_rate_plot()
        if self._running and self.save_roi_ckb.isChecked():
            # keeps what's on disk matching what's actually applied right
            # now, the same reasoning as the immediate save on every
            # addition below - otherwise a removed ROI's now-stale mask
            # would be left behind, silently misrepresenting what was
            # really used for the rest of the run
            self._remove_saved_roi_files(removed.id)

    def _remove_saved_roi_files(self, roi_id):
        if not self.save_folder:
            return
        for fname in (f"roi_{roi_id}_mask.tif", f"roi_{roi_id}.roi"):
            path = os.path.join(self.save_folder, fname)
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError as e:
                print(f"Could not remove {path}: {e}")

    def _on_roi_added(self):
        # a new ROI was just committed on one canvas (in shared pixel-space);
        # every other canvas showing the same list (sibling image, and any
        # open pop-outs) needs to redraw to show it too
        for canvas in self._all_image_canvases():
            canvas.refresh_overlay()
        if self.rois and self._running and len(self._sequence_history) > 0:
            self._prompt_retroactive_roi(self.rois[-1])
        elif self.rois and self._imported_mode:
            # imported data has no "sequence in progress" to prompt about -
            # applying an ROI to it should just populate the plots
            # straight away, sequentially, for every imported measurement
            self._backfill_roi_imported(self.rois[-1])
        elif self.rois and self.main.rld_list:
            # neither of the above: not currently running a sequence (or
            # one hasn't produced any history yet), and not imported data -
            # e.g. just a measurement taken on Single Acquisition, or a
            # PRTLS measurement taken before this ROI existed, sitting on
            # screen with nothing plotted for it yet. Previously this case
            # fell through entirely: draw an ROI on an already-displayed
            # measurement with no sequence running and no import active,
            # and the plot stayed empty regardless of what was on screen -
            # this backfills from whatever measurements are still cached
            # in rld_list (the same cache the history slider browses),
            # same idea as the imported-data path just above.
            self._backfill_roi_from_rld_list(self.rois[-1])
        self._backfill_rate_plot()  # the rate-vs-measurement plot always recomputes from scratch on any ROI change, live sequence or not
        if self._running and self.save_roi_ckb.isChecked():
            # saved immediately, not deferred to the end of the run (see
            # _start_sequence) - a sequence that gets cut off partway
            # through still leaves its image data usable this way
            self._save_rois()

    def _backfill_roi_from_rld_list(self, roi):
        """Same idea as _backfill_roi_imported, but for measurements that
        are neither part of a running sequence's own history nor imported
        data - e.g. Single Acquisition measurements, or PRTLS measurements
        taken before this ROI existed. Reads directly from
        self.main.rld_list (the same cache the history slider browses),
        using each measurement's own real start_time_ns for the x-axis,
        the same as the imported-data path."""
        idx = self.rois.index(roi)
        calib = self.main.get_calib_params_snapshot()
        rld_list = self.main.plot_history()  # includes measurements already evicted from the cache - see MainWindow.plot_history
        first_ts = next((r.start_time_ns for r in rld_list if r.start_time_ns), None)
        for i, rld in enumerate(rld_list):
            lifetime_img = rld.average_lifetime
            if lifetime_img is None:
                continue
            if lifetime_img.ndim == 3 and lifetime_img.shape[2] == 3:
                lifetime_img = lifetime_img[:, :, 0]
            if first_ts is not None and rld.start_time_ns:
                elapsed_s = (rld.start_time_ns - first_ts) / 1e9
            else:
                elapsed_s = float(i)
            mask = roi.mask(lifetime_img.shape)
            t_val = self._value_plot_x(rld, elapsed_s)
            lt_mean = float(np.nanmean(lifetime_img[mask])) if mask.any() else float("nan")
            lt_std = float(np.nanstd(lifetime_img[mask])) if mask.any() else float("nan")
            self.lifetime_ts_canvas.add_point(roi.id, idx, t_val, lt_mean, self.time_unit, std_value=lt_std, redraw=False)
            if calib is not None:
                o2_mean, o2_std = self._roi_o2_mean_std(lifetime_img, mask, calib)
                self.o2_ts_canvas.add_point(roi.id, idx, t_val, o2_mean, self.time_unit, std_value=o2_std, redraw=False)
        self.lifetime_ts_canvas.redraw_now()
        self.o2_ts_canvas.redraw_now()

    def _rebuild_value_plots_after_x_mode_change(self):
        """Re-populates both value-vs-time plots from scratch after
        left_plot_x_mode is toggled (see _open_plot_settings) - the
        existing per-ROI backfill methods don't reset first (they're
        normally called once, for a single newly-added ROI, appending to
        whatever's already correctly there), so calling them again as-is
        here would duplicate every point already plotted. Explicitly
        resets first, then re-runs the same backfill logic appropriate to
        whatever the current data source actually is - live session
        history, imported data, or the plain rld_list fallback - exactly
        mirroring the same three-way branch _on_roi_added already uses to
        decide which one applies."""
        self.lifetime_ts_canvas.reset(self.time_unit)
        self.o2_ts_canvas.reset(self.time_unit)
        if not self.rois:
            return
        if self._running and len(self._sequence_history) > 0:
            for roi in self.rois:
                self._backfill_roi(roi)
        elif self._imported_mode:
            for roi in self.rois:
                self._backfill_roi_imported(roi)
        elif self.main.rld_list:
            for roi in self.rois:
                self._backfill_roi_from_rld_list(roi)

    def _open_plot_settings(self, is_rate):
        """The 'Settings' button above each plot pair - lets the user set
        explicit x/y axis limits (applied to both the Lifetime and O2
        versions of that plot together, whichever is currently hidden or
        shown), and, for the value-vs-time plot only, toggle its x-axis
        between elapsed time and measurement number."""
        if is_rate:
            canvases = (self.lifetime_rate_ts_canvas, self.o2_rate_ts_canvas)
        else:
            canvases = (self.lifetime_ts_canvas, self.o2_ts_canvas)
        active_canvas = canvases[0] if canvases[0].isVisible() else canvases[1]

        dialog = QDialog(self.widget)
        dialog.setWindowTitle("Plot settings")
        layout = QVBoxLayout(dialog)

        form = QFormLayout()
        cur_xlim = active_canvas.axes.get_xlim()
        cur_ylim = active_canvas.axes.get_ylim()
        spins = {}
        for key, label, value in (
            ("xmin", "X min:", cur_xlim[0]), ("xmax", "X max:", cur_xlim[1]),
            ("ymin", "Y min:", cur_ylim[0]), ("ymax", "Y max:", cur_ylim[1]),
        ):
            spin = QDoubleSpinBox()
            spin.setRange(-1e9, 1e9)
            spin.setDecimals(4)
            spin.setValue(value)
            form.addRow(label, spin)
            spins[key] = spin
        layout.addLayout(form)

        x_mode_ckb = None
        if not is_rate:
            x_mode_ckb = QCheckBox("Use measurement # instead of time for the x-axis")
            x_mode_ckb.setChecked(self.left_plot_x_mode == "measurement")
            layout.addWidget(x_mode_ckb)

        std_ckb = QCheckBox("Show error bars (std)")
        std_ckb.setChecked(active_canvas.show_std)
        layout.addWidget(std_ckb)

        btn_row = QHBoxLayout()
        apply_btn = QPushButton("Apply")
        cancel_btn = QPushButton("Cancel")
        btn_row.addStretch(1)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(apply_btn)
        layout.addLayout(btn_row)

        def on_apply():
            mode_changed = False
            if x_mode_ckb is not None:
                new_mode = "measurement" if x_mode_ckb.isChecked() else "time"
                mode_changed = new_mode != self.left_plot_x_mode
                if mode_changed:
                    self.left_plot_x_mode = new_mode
                    for c in canvases:
                        c.xlabel_override = "Measurement #" if new_mode == "measurement" else None
                    self._rebuild_value_plots_after_x_mode_change()
            for c in canvases:
                c.set_show_std(std_ckb.isChecked())
            if mode_changed:
                # the x/y limit fields above were populated from the
                # PREVIOUS x-axis scale (elapsed time or measurement
                # number, whichever this wasn't) - applying them now would
                # silently clip the plot to a range that made sense before
                # the toggle but not after it. Homing to fit the newly-
                # rebuilt data is the only choice that's actually correct
                # post-toggle, so it always wins over the (now-stale)
                # spinbox values, in either toggle direction.
                for c in canvases:
                    c.unlock_and_autoscale()
            else:
                for c in canvases:
                    c.axes.set_xlim(spins["xmin"].value(), spins["xmax"].value())
                    c.axes.set_ylim(spins["ymin"].value(), spins["ymax"].value())
                    c._user_view_locked = True  # an explicit limit set here should survive new data arriving too, same as a manual zoom/pan does
                    c._apply_tight_layout()
                    c.draw()
            dialog.accept()

        apply_btn.clicked.connect(on_apply)
        cancel_btn.clicked.connect(dialog.reject)
        dialog.exec()

    def _prompt_retroactive_roi(self, roi):
        """A sequence is running and already has data plotted when a new
        (or changed) ROI shows up - ask whether it should also be backfilled
        onto the measurements already taken this run, or only apply from now on."""
        n = len(self._sequence_history)
        box = QMessageBox(self.widget)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("Apply ROI to earlier measurements?")
        box.setText(
            f"{roi.label} was added while the sequence is running.\n\n"
            f"Apply it only to upcoming measurements, or also backfill it onto "
            f"the {n} measurement(s) already taken this run (limited to the "
            f"last {self.main.MAX_MEASUREMENTS_CACHE} kept in memory)?"
        )
        upcoming_btn = box.addButton("Upcoming only", QMessageBox.RejectRole)
        backfill_btn = box.addButton(f"Apply to previous {n} too", QMessageBox.AcceptRole)
        box.setDefaultButton(backfill_btn)
        box.exec()
        if box.clickedButton() is backfill_btn:
            self._backfill_roi(roi)

    def _value_plot_x(self, rld, elapsed_s):
        """The x-value for one point on the value-vs-time plots (lifetime_ts_canvas/o2_ts_canvas)
        - either the usual elapsed time, or that measurement's own stable
        measurement_number, depending on the toggle in that plot's own
        Settings window (see _open_plot_settings). Centralized here so
        every place that adds a point to these two plots computes it the
        same way - including a brand new measurement arriving after the
        toggle was flipped, not just the retroactive rebuild the toggle
        itself triggers."""
        if self.left_plot_x_mode == "measurement" and rld.measurement_number is not None:
            return float(rld.measurement_number)
        return seconds_to_unit(elapsed_s, self.time_unit)

    def _roi_o2_mean_std(self, lifetime_img, mask, calib):
        """The ROI's mean/std pO2, for the value-vs-time plot. Computed by
        converting the ROI's own MEAN lifetime to pO2 (transform-of-mean),
        not by averaging each pixel's own already-converted pO2 value
        (mean-of-transform) - these give genuinely different answers here,
        not just numerically-close approximations of each other, because
        the lifetime->pO2 model (two_site_pO2_from_tau) has a real
        asymptote at tau = tau0*(1-f). Camera noise routinely pushes a few
        individual pixels' own lifetime that close to the asymptote even
        when the ROI's true/mean lifetime isn't - and for those pixels the
        per-pixel pO2 swings enormously (into the thousands, or negative),
        which then dominates a simple average across the ROI even though
        only a handful of pixels are actually affected. Converting the
        mean lifetime once sidesteps this entirely, since the mean itself
        is a well-behaved quantity - this is also the more standard
        approach for ROI statistics on a derived, nonlinear quantity.
        The std is estimated by propagating the lifetime's own std through
        the same conversion (evaluated at mean+std and mean-std) rather
        than std of the per-pixel pO2 values, for the same reason - falls
        back to NaN if that lands outside the model's valid domain on
        either side.
        This propagated std being large or small precisely where the
        calibration curve is steep or shallow (i.e. large right near the
        tau0*(1-f) asymptote, small far from it) isn't an artifact of this
        particular method - it's the same behavior any error-propagation
        approach (this finite-difference one, an analytic derivative, or a
        full Monte-Carlo simulation) would show, because it reflects a
        genuine, physical property of luminescence-based O2 sensing: the
        same lifetime measurement precision translates to much worse O2
        precision wherever the sensor's own sensitivity (dO2/dtau) is
        low - which is exactly the high-O2/short-lifetime regime, near
        where the quenching response saturates. A small lifetime std at
        low lifetime is not the same underlying measurement quality as an
        equally small std at high lifetime.
        What IS a pragmatic (not physical) choice made here: the result is
        clamped to the calibration's own full-scale range (0-100% air sat,
        or that unit's equivalent - see PO2_100_PERCENT_AIR_SAT) before
        being returned. A std larger than the entire physiologically
        meaningful range of the quantity itself is not more informative
        for having an even bigger number attached - it already
        unambiguously says "this point's O2 value is not usable," and
        capping it there keeps the plot/table readable without silently
        rounding the underlying uncertainty down to something falsely
        reassuring. This DOES discard information (exactly how much larger
        the true propagated uncertainty is) for the sake of a readable
        number - see this method's callers/docs for the fuller discussion
        of that tradeoff."""
        if not mask.any():
            return float("nan"), float("nan")
        lt_mean = float(np.nanmean(lifetime_img[mask]))
        lt_std = float(np.nanstd(lifetime_img[mask]))
        return self._o2_from_lifetime_stats(lt_mean, lt_std, calib)

    def _o2_from_lifetime_stats(self, lt_mean, lt_std, calib):
        """The second half of _roi_o2_mean_std (see its docstring for the
        method and why): the ROI's pO2 mean/std from its already-known
        lifetime mean/std. Split off so a caller that has those two numbers
        (see _roi_stats_for_rld) doesn't re-read the ROI's pixels just to
        get the O2 ones."""
        if calib is None or np.isnan(lt_mean):
            return float("nan"), float("nan")
        o2_mean = float(self.main.two_site_pO2_from_tau(lt_mean, calib["tau0"], calib["Ksv1"], calib["f1"], calib["Ksv2"]))
        o2_plus = self.main.two_site_pO2_from_tau(lt_mean + lt_std, calib["tau0"], calib["Ksv1"], calib["f1"], calib["Ksv2"])
        o2_minus = self.main.two_site_pO2_from_tau(lt_mean - lt_std, calib["tau0"], calib["Ksv1"], calib["f1"], calib["Ksv2"])
        if np.isfinite(o2_plus) and np.isfinite(o2_minus):
            o2_std = float(abs(float(o2_plus) - float(o2_minus)) / 2)
            full_scale = PO2_100_PERCENT_AIR_SAT.get(self.main.po2_unit_label)
            if full_scale is not None and o2_std > full_scale:
                o2_std = full_scale
        else:
            o2_std = float("nan")
        return o2_mean, o2_std

    BLOCK_TARGET_COUNT = 64  # an ROI is split into about this many blocks of pixels for the error analysis (see _roi_block_stats)

    def _roi_block_layout(self, roi, shape):
        """How an ROI is divided into square blocks of pixels: (flat pixel
        indices, block number of each, number of blocks), or None if the ROI
        is too small to give at least 4 blocks. The block size is chosen
        once per ROI so that it makes about BLOCK_TARGET_COUNT blocks (never
        smaller than 2 px, so a block always averages a few pixels), and the
        same blocks are used at every time point - which is what lets a
        block be followed over time. Remembered per (ROI, image shape)."""
        cache = self.__dict__.setdefault("_block_layouts", {})
        key = (roi.uid, tuple(shape))
        if key in cache:
            return cache[key]
        layout = None
        mask = roi.mask(shape)
        ys, xs = np.nonzero(mask)
        if len(ys) >= 16:
            size = int(np.clip(round(np.sqrt(len(ys) / float(self.BLOCK_TARGET_COUNT))), 2, 64))
            per_row = -(-shape[1] // size)
            raw = (ys // size) * per_row + (xs // size)
            _, ids = np.unique(raw, return_inverse=True)
            n_blocks = int(ids.max()) + 1
            if n_blocks >= 4:
                layout = (ys * shape[1] + xs, ids, n_blocks)
        cache[key] = layout
        return layout

    def _roi_block_stats(self, lifetime_img, roi):
        """(mean lifetime of each block, number of valid pixels in each
        block) of an ROI on one lifetime image - two numpy arrays, or None
        if the ROI is too small to divide up. These are what the error
        analysis in the Timelapse Analysis tab is built on: the ROI's mean
        is the pixel-count-weighted mean of its blocks, and resampling the
        BLOCKS (not single pixels, whose neighbours are correlated)
        resamples the ROI the way a different choice of region would."""
        layout = self._roi_block_layout(roi, lifetime_img.shape)
        if layout is None:
            return None
        flat, ids, n_blocks = layout
        values = lifetime_img.ravel()[flat].astype(np.float64)
        valid = np.isfinite(values)
        counts = np.bincount(ids, weights=valid.astype(np.float64), minlength=n_blocks)
        sums = np.bincount(ids, weights=np.where(valid, values, 0.0), minlength=n_blocks)
        with np.errstate(divide="ignore", invalid="ignore"):
            means = np.where(counts > 0, sums / counts, np.nan)
        return means.astype(np.float32), counts.astype(np.int32)

    def _roi_stats_for_rld(self, rld, calib, rois=None):
        """{roi.id: (lt_mean, lt_std, o2_mean, o2_std) or None} for every ROI
        on this measurement's lifetime image (None = the ROI covers none of
        its pixels; o2_* are NaN with no calibration). Every consumer that
        needs an ROI's numbers for a measurement - its value-plot point, the
        rate points either side of it, its row in the plot-data CSV - used
        to read the ROI's pixels and compute them again on its own, so each
        measurement's were computed three times over; now they're computed
        once and remembered on the measurement itself. The memo is keyed on
        everything the numbers depend on (the image's shape, which ROIs
        exist - by their never-reused uid, since an ROI's pixels never
        change after it's created - the calibration, and the pO2 unit that
        scales the clamp on the O2 std), so changing any of them just
        recomputes. Plain tuples of floats in, plain tuples of floats out -
        the same expressions as before, so the numbers are identical."""
        lifetime_img = rld.average_lifetime
        if lifetime_img is None:
            return {}
        if lifetime_img.ndim == 3 and lifetime_img.shape[2] == 3:
            lifetime_img = lifetime_img[:, :, 0]
        rois = list(self.rois) if rois is None else rois
        key = (lifetime_img.shape, tuple(r.uid for r in rois),
               None if calib is None else tuple(sorted(calib.items())), self.main.po2_unit_label)
        cached = getattr(rld, "_roi_stats_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        stats = {}
        for roi in rois:
            mask = roi.mask(lifetime_img.shape)
            if not mask.any():
                stats[roi.id] = None
                continue
            values = lifetime_img[mask]
            lt_mean = float(np.nanmean(values))
            lt_std = float(np.nanstd(values))
            if calib is not None:
                o2_mean, o2_std = self._o2_from_lifetime_stats(lt_mean, lt_std, calib)
            else:
                o2_mean = o2_std = float("nan")
            stats[roi.id] = (lt_mean, lt_std, o2_mean, o2_std)
        try:
            rld._roi_stats_cache = (key, stats)
        except AttributeError:
            pass
        return stats

    def _backfill_roi(self, roi):
        """Retroactively compute and plot roi's mean value against every
        measurement already taken in the current sequence (up to the cache
        cap), using the calibration currently active for the O2 side."""
        idx = self.rois.index(roi)
        calib = self.main.get_calib_params_snapshot()
        prev_entry_lt = None  # this ROI's mean lifetime on the previous entry, and when - for the rate columns of the saved file
        prev_entry_ns = None
        for entry in self._sequence_history:
            rld = entry["rld"]
            elapsed_s = entry["elapsed_s"]
            lifetime_img = rld.average_lifetime
            if lifetime_img is None:
                continue
            if lifetime_img.ndim == 3 and lifetime_img.shape[2] == 3:
                lifetime_img = lifetime_img[:, :, 0]
            mask = roi.mask(lifetime_img.shape)
            t_val = self._value_plot_x(rld, elapsed_s)
            lt_mean = float(np.nanmean(lifetime_img[mask])) if mask.any() else float("nan")
            lt_std = float(np.nanstd(lifetime_img[mask])) if mask.any() else float("nan")
            self.lifetime_ts_canvas.add_point(roi.id, idx, t_val, lt_mean, self.time_unit, std_value=lt_std, redraw=False)
            if calib is not None:
                o2_mean, o2_std = self._roi_o2_mean_std(lifetime_img, mask, calib)
                self.o2_ts_canvas.add_point(roi.id, idx, t_val, o2_mean, self.time_unit, std_value=o2_std, redraw=False)
            # ...and the same numbers into the saved files, which would
            # otherwise show this ROI only from the moment it was drawn while
            # the plots show it from the start
            t_file = seconds_to_unit(elapsed_s, self.time_unit)  # the files' time is always time, whatever the plots' x-axis shows
            info = self._run_acq_index.get(rld.start_time_ns)
            if info is not None and (info[3], roi.id) not in info[2]:
                info[2].add((info[3], roi.id))
                info[1].append({"t": t_file, "acq": info[3], "roi_id": roi.id, "lifetime_mean": lt_mean, "lifetime_std": lt_std})
            pair_dt = None
            if prev_entry_ns and rld.start_time_ns and rld.start_time_ns > prev_entry_ns:
                pair_dt = (rld.start_time_ns - prev_entry_ns) / 1e9
            self._run_plot_csv_rows.append({
                "roi_id": roi.id, "measurement": rld.measurement_number, "start_ns": rld.start_time_ns, "t": t_file,
                "lifetime": lt_mean, "o2": None, "lifetime_rate": None, "o2_rate": None,
                "prev_lifetime": prev_entry_lt if pair_dt is not None else None, "dt": pair_dt,
                "blocks": self._roi_block_stats(lifetime_img, roi) if mask.any() else None})
            prev_entry_lt, prev_entry_ns = lt_mean, rld.start_time_ns
        self.lifetime_ts_canvas.redraw_now()
        self.o2_ts_canvas.redraw_now()
        self._rewrite_saved_plot_data()

    def _backfill_roi_imported(self, roi):
        """Same idea as _backfill_roi, but for imported data: plots roi's
        mean value against every imported measurement, in the same
        (already-chronological, since import sorts by folder path)
        sequence they were imported in. Uses each measurement's own real
        start_time_ns for the x-axis when available (elapsed time relative
        to the first imported measurement); falls back to a plain 0, 1, 2,
        ... index if a measurement's timestamp couldn't be recovered from
        its timestamps.txt (e.g. very old saves from before this existed)."""
        idx = self.rois.index(roi)
        calib = self.main.get_calib_params_snapshot()
        first_ts = next((r.start_time_ns for r in self._imported_rlds if r.start_time_ns), None)
        for i, rld in enumerate(self._imported_rlds):
            lifetime_img = rld.average_lifetime
            if lifetime_img is None:
                continue
            if lifetime_img.ndim == 3 and lifetime_img.shape[2] == 3:
                lifetime_img = lifetime_img[:, :, 0]
            if first_ts is not None and rld.start_time_ns:
                elapsed_s = (rld.start_time_ns - first_ts) / 1e9
            else:
                elapsed_s = float(i)
            mask = roi.mask(lifetime_img.shape)
            t_val = self._value_plot_x(rld, elapsed_s)
            lt_mean = float(np.nanmean(lifetime_img[mask])) if mask.any() else float("nan")
            lt_std = float(np.nanstd(lifetime_img[mask])) if mask.any() else float("nan")
            self.lifetime_ts_canvas.add_point(roi.id, idx, t_val, lt_mean, self.time_unit, std_value=lt_std, redraw=False)
            if calib is not None:
                o2_mean, o2_std = self._roi_o2_mean_std(lifetime_img, mask, calib)
                self.o2_ts_canvas.add_point(roi.id, idx, t_val, o2_mean, self.time_unit, std_value=o2_std, redraw=False)
        self.lifetime_ts_canvas.redraw_now()
        self.o2_ts_canvas.redraw_now()

    # ------------------------------------------------------------------
    # Pop-out image windows
    # ------------------------------------------------------------------
    def _build_image_tools_column(self, kind, canvas, parent):
        """Builds the vertical tools column to the left of one image ('lifetime'
        or 'rate'): Home/Pan/Zoom as a horizontal row at the top, Pop-out right
        below it, then immediately below that (small, fixed gaps throughout -
        no fractional/computed positioning, which proved fragile across
        machines/themes) a 2x2 grid of ROI drawing tool icons
        (Rectangle/Ellipse on top, Polygon/Freehand below), a trash-icon
        Clear-ROIs button, and a measurement-history slider (scrub through
        past measurements, or type a number directly). Everything
        top-aligned; no vertical centering. The ROI buttons here and their
        counterparts on the other image both register into
        self._roi_mode_buttons, so drawing on either canvas keeps both sets
        of icons in sync (they represent one shared mode, not two
        independent ones - ROIs themselves are already shared between the
        two images)."""
        col = QVBoxLayout()
        col.setSpacing(2)  # applies between every item uniformly
        col.setContentsMargins(0, 0, 0, 0)  # was never explicitly zeroed - Qt's default (~11px each side) was adding real, unaccounted-for width
        # x-direction ("in this column's own width") is untouched from
        # before - everything here stays centered within a fixed, narrow
        # column, same as it always was. Only the vertical stacking order
        # changed.

        # No offset - the dropdown's own top edge starts right at the
        # image's top edge, and everything below it uses explicit,
        # computed (not stretch-based) spacing - a running total (`used`)
        # is tracked by hand below as each item is added, so the final
        # spacer before the slider can be computed by direct subtraction,
        # not by guessing a single formula up front (which was error-prone
        # to keep updated whenever an individual gap changed).
        GAP = col.spacing()
        # minimumHeight() (not height()) - explicitly set via setMinimumSize
        # before this method ever runs, so it's reliable regardless of
        # whether Qt has actually laid this canvas out yet. height() looked
        # equivalent in isolated testing, but returned a stale/default
        # value (matplotlib's own 480px default, not 0) in at least one of
        # the two real construction call sites here, which is exactly the
        # kind of thing the "if canvas.height() > 0" fallback logic could
        # never detect - it silently accepted the wrong number instead of
        # falling back.
        image_h = canvas.minimumHeight()
        used = 0
        ROI_ROW_GAP = 8  # the gap between the ROI grid's own two rows on the lifetime column - reused below as a unit for a couple of rate-column gaps too, per an explicit request to size them relative to it

        image_type_cb = QComboBox()
        image_type_cb.addItems(["Lifetime", "O2"])
        # centers the displayed text - QComboBox has no direct text-align
        # property, but making it editable+read-only lets its internal
        # QLineEdit's own alignment be set instead, which is the standard
        # way to achieve this
        image_type_cb.setEditable(True)
        image_type_cb.lineEdit().setReadOnly(True)
        image_type_cb.lineEdit().setAlignment(Qt.AlignCenter)
        image_type_cb.setFixedWidth(90)  # was 76 - too narrow, clipped "Lifetime" (sizeHint needs ~84)
        image_type_cb.setFixedHeight(29)
        _make_dropdown_click_anywhere(image_type_cb)  # editable comboboxes otherwise only open on the arrow, not a click anywhere on them
        col.addWidget(image_type_cb, alignment=Qt.AlignHCenter)
        used += 29
        if kind == "lifetime":
            self.left_image_type_cb = image_type_cb
            image_type_cb.currentTextChanged.connect(self._on_left_image_type_changed)
        else:
            self.rate_image_type_cb = image_type_cb
            image_type_cb.currentTextChanged.connect(self._on_rate_image_type_changed)

        nav_toolbar = ImageNavToolbar(canvas, parent, on_pan_or_zoom_activated=self._cancel_roi_draw_mode)
        nav_toolbar.setOrientation(Qt.Horizontal)
        nav_row = QHBoxLayout()
        nav_row.setContentsMargins(0, 0, 0, 0)
        nav_row.addWidget(nav_toolbar)
        col.addLayout(nav_row)
        col.setAlignment(nav_row, Qt.AlignHCenter)  # NOT addStretch() on both sides - that makes the row itself greedy for width, which is what caused the whole column (and canvas position) to blow out
        used += GAP + 35

        popout_btn = QPushButton("Expand")
        popout_btn.setToolTip("Open this image in its own larger window")
        popout_btn.setFixedWidth(90)  # matches the dropdown/slider width - keeps this column's width fixed and consistent, not stretched by its own text
        popout_btn.setFixedHeight(29)
        popout_btn.clicked.connect(lambda: self._popout_image(kind))
        col.addWidget(popout_btn, alignment=Qt.AlignHCenter)
        used += GAP + 29

        if kind == "lifetime":
            self.lifetime_nav_toolbar = nav_toolbar
        else:
            self.rate_nav_toolbar = nav_toolbar

        if kind == "lifetime":
            # ROI drawing tools live only on the lifetime/O2 image - ROIs
            # are shared with the rate image automatically (drawing here
            # applies everywhere), so duplicate controls on the rate side
            # would be redundant.
            #
            # Per an explicit request: the grid's own row gap now matches
            # its column gap (was 8 vertically vs 3 horizontally), that
            # same distance is also used before the trash button, and the
            # whole ROI section (grid + trash) is enclosed in its own
            # bordered box with that same distance as padding on every
            # side. The gap before the box (from the pop-out button) and
            # the gap after it (to the measurement slider) are then made
            # equal to each other - not fixed to any particular value,
            # since the total column height isn't changing, so this is
            # computed as "whatever's left, split evenly between them".
            ROI_GRID_GAP = 3  # the grid's own row/column gap, and the grid-to-bin gap - unchanged
            BOX_PADDING = ROI_GRID_GAP * 3  # the box's own padding (top/left/right/bottom, between it and the buttons it encloses) - 3x the grid/bin gap, per an explicit request; kept as a separate constant from ROI_GRID_GAP so this change doesn't touch the (already correct, left alone) grid/bin spacing
            BTN = 28  # every ROI button (grid + trash) is this fixed size

            icon_specs = [
                ("rect", _draw_rect_icon, "Rectangle ROI"),
                ("ellipse", _draw_ellipse_icon, "Ellipse ROI"),
                ("polygon", _draw_polygon_icon, "Polygon ROI (click to add points, double-click/right-click to finish)"),
                ("freehand", _draw_freehand_icon, "Freehand ROI (click and drag)"),
            ]
            box = QWidget()
            box.setObjectName("roiButtonBox")
            box.setStyleSheet(f"QWidget#roiButtonBox {{ border: 1px solid {ROIImageCanvas._BORDER}; }}")
            box_layout = QVBoxLayout(box)
            box_layout.setContentsMargins(BOX_PADDING, BOX_PADDING, BOX_PADDING, BOX_PADDING)
            box_layout.setSpacing(ROI_GRID_GAP)

            roi_grid = QGridLayout()
            roi_grid.setHorizontalSpacing(ROI_GRID_GAP)
            roi_grid.setVerticalSpacing(ROI_GRID_GAP)
            roi_grid.setContentsMargins(0, 0, 0, 0)
            for i, (mode_name, draw_fn, tooltip) in enumerate(icon_specs):
                btn = QPushButton()
                btn.setIcon(_make_icon(draw_fn))
                btn.setIconSize(QSize(18, 18))
                btn.setFixedSize(BTN, BTN)
                btn.setCheckable(True)
                btn.setStyleSheet(TOGGLE_BUTTON_STYLE)
                btn.setToolTip(tooltip)
                btn.clicked.connect(lambda checked, m=mode_name: self._set_roi_mode(m))
                self._roi_mode_buttons[mode_name].append(btn)
                roi_grid.addWidget(btn, i // 2, i % 2)
            box_layout.addLayout(roi_grid)
            box_layout.setAlignment(roi_grid, Qt.AlignHCenter)

            clear_btn = QPushButton()
            clear_btn.setIcon(_make_icon(_draw_trash_icon))
            clear_btn.setIconSize(QSize(18, 18))
            clear_btn.setFixedSize(BTN, BTN)
            clear_btn.setToolTip("Delete latest ROI")
            clear_btn.clicked.connect(self._delete_latest_roi)
            box_layout.addWidget(clear_btn, alignment=Qt.AlignHCenter)

            GRID_H = BTN + ROI_GRID_GAP + BTN
            BOX_H = BOX_PADDING + GRID_H + ROI_GRID_GAP + BTN + BOX_PADDING
            box.setFixedHeight(BOX_H)  # without an explicit height, a plain QWidget here would stretch to fill leftover space instead of sitting at its own natural content size (same issue as the rate column's own bordered box)

            # the gap before the box and the gap after it (down to the
            # measurement slider - added further below) are made equal:
            # total fixed content is known (everything except these two
            # gaps), so whatever's left over is split evenly between them.
            # Only ONE of these two gaps actually picks up Qt's automatic
            # col.setSpacing() on top of its own addSpacing() value (the
            # first one, since it follows a regular widget - popout_btn;
            # the second doesn't, since it follows the box, and nothing
            # here gets an extra automatic gap right after a spacer - the
            # same rule used throughout this method) - confirmed by direct
            # measurement, not just reasoned about: with both spacers set
            # to the same raw value, the rendered gaps came out 2px (=GAP)
            # apart, not equal, and that 2px was also silently eating into
            # the overall budget, pushing the slider below its 5%-from-
            # bottom target too. Splitting evenly on the total *rendered*
            # gap (not the raw spacer values) and then subtracting GAP back
            # out of just the first one's raw value is what actually makes
            # the two rendered gaps equal.
            REMAINING_LIFETIME_FIXED = 29 + 35 + 29 + BOX_H + 38  # dropdown + nav + popout + box + measurement slider
            BOTTOM_MARGIN_PREVIEW = round(image_h * 0.05)
            rendered_gap = max(0, (image_h - BOTTOM_MARGIN_PREVIEW - REMAINING_LIFETIME_FIXED - GAP) // 2)
            first_spacer = max(0, rendered_gap - GAP)
            second_spacer = rendered_gap

            col.addSpacing(first_spacer)
            used += GAP + first_spacer  # box directly follows this spacer, so gets no extra automatic gap of its own; GAP+first_spacer = rendered_gap

            col.addWidget(box, alignment=Qt.AlignHCenter)
            used += BOX_H

            col.addSpacing(second_spacer)
            used += second_spacer  # no automatic gap here (see above), so this IS its own rendered size = rendered_gap
            # the measurement slider (added below, common to both columns)
            # directly follows this last spacer, so it gets no extra
            # automatic gap either - consistent with the same "no gap
            # after a spacer" pattern used throughout this method

        # explicit, computed spacer instead of addStretch() - a stretch
        # relies on Qt's own space-distribution math behaving the same way
        # across machines/themes, which repeatedly hasn't held up; this
        # instead works out on paper exactly how much space is left after
        # every fixed-height item and gap above, and inserts precisely
        # that many pixels, so the slider's own bottom edge lands exactly
        # on the image's bottom edge by direct arithmetic, not by hoping
        # a layout algorithm distributes space the way it's supposed to
        SLIDER_H = 38
        # the slider's own bottom edge (or, on the rate column, the
        # subtract-slider's bottom edge - whichever is the last element)
        # targets 5% of the image's height above the image's actual
        # bottom edge (not sitting flush against it) - the wrapper's own
        # total height is unchanged (still exactly image_h, so the
        # dropdown's top edge still lines up with the image's top edge);
        # the 5% is explicitly consumed by a trailing spacer at the very
        # end, not left as unclaimed leftover wrapper space (leaving it
        # unclaimed let Qt's own layout redistribute it in a way that
        # very slightly shifted everything above - confirmed by direct
        # measurement)
        BOTTOM_MARGIN = round(image_h * 0.05)

        if kind == "lifetime":
            # note: no separate "remaining" spacer inserted here before the
            # slider - the ROI section above already ends with one (see
            # split_gap), computed so the slider directly following it
            # lands correctly without a second spacer stacking on top
            TAIL_H = SLIDER_H  # just the measurement slider
            history_slider = MeasurementHistorySlider()
            history_slider.setFixedHeight(SLIDER_H)
            history_slider.valueChanged.connect(self._on_lifetime_history_slider_changed)
            col.addWidget(history_slider, alignment=Qt.AlignHCenter)
            self.lifetime_history_slider = history_slider

            col.addSpacing(max(0, BOTTOM_MARGIN - GAP))  # explicitly fills the rest of the wrapper's fixed height, rather than leaving it unclaimed
        else:
            # per an explicit request: the measurement sliders, "minus",
            # and the new "\u00f7 N s" label are enclosed in a single
            # bordered box - 10px padding on every side of the box
            # (matching the gap that was already between "minus" and the
            # sliders), the same 10px gap between each item inside it, and
            # the same 10px gap between the pop-out button and the box's
            # own top edge.
            UNIT_GAP = ROI_ROW_GAP + GAP  # 8+2=10 - the same distance "minus" already sat from the sliders around it, now used uniformly for every gap in this section
            MINUS_LABEL_H = 20
            DIVISOR_LABEL_H = 20

            box = QWidget()
            box.setObjectName("rateSliderBox")
            box.setStyleSheet(f"QWidget#rateSliderBox {{ border: 1px solid {ROIImageCanvas._BORDER}; }}")  # scoped to only this specific widget, not "QWidget {...}" generically - that cascaded down into the sliders' own spinboxes and broke their native up/down arrow buttons (invisible, and the up one stopped responding to clicks entirely)
            box_layout = QVBoxLayout(box)
            box_layout.setContentsMargins(UNIT_GAP, UNIT_GAP, UNIT_GAP, UNIT_GAP)
            box_layout.setSpacing(UNIT_GAP)

            history_slider = MeasurementHistorySlider()
            history_slider.setFixedHeight(SLIDER_H)
            history_slider.valueChanged.connect(self._on_rate_minuend_slider_changed)
            box_layout.addWidget(history_slider, alignment=Qt.AlignHCenter)
            self.rate_history_slider = history_slider

            minus_lbl = QLabel("minus")
            minus_lbl.setFixedHeight(MINUS_LABEL_H)
            minus_lbl.setAlignment(Qt.AlignCenter)
            minus_lbl.setStyleSheet("border: none; background: transparent;")  # its own bounding box (taller than the text needs, for consistent spacing) was visibly showing as a rectangle otherwise
            box_layout.addWidget(minus_lbl, alignment=Qt.AlignHCenter)

            subtract_slider = MeasurementHistorySlider()
            subtract_slider.setFixedHeight(SLIDER_H)
            subtract_slider.valueChanged.connect(self._on_rate_subtract_slider_changed)
            box_layout.addWidget(subtract_slider, alignment=Qt.AlignHCenter)
            self.rate_subtract_slider = subtract_slider

            divisor_lbl = DivisorLabel()
            divisor_lbl.setText("\u00f7 \u2013 s")  # set to the real elapsed time once a rate is computed - see _update_rate_divisor_label
            divisor_lbl.setToolTip("Click to toggle between rate (\u00f7 time) and a plain differential (just the two images subtracted)")
            divisor_lbl.setFixedHeight(DIVISOR_LABEL_H)
            divisor_lbl.setAlignment(Qt.AlignCenter)
            divisor_lbl.setStyleSheet("border: none; background: transparent;")
            divisor_lbl.clicked.connect(self._on_divisor_clicked)
            box_layout.addWidget(divisor_lbl, alignment=Qt.AlignHCenter)
            self.rate_divisor_lbl = divisor_lbl

            BOX_H = UNIT_GAP + SLIDER_H + UNIT_GAP + MINUS_LABEL_H + UNIT_GAP + SLIDER_H + UNIT_GAP + DIVISOR_LABEL_H + UNIT_GAP
            box.setFixedHeight(BOX_H)  # without an explicit height, this box (unlike every other fixed-size item in this column) was being stretched to fill whatever space the wrapper widget had left, rather than sitting at its own natural content size

            GAP_BEFORE_BOX = UNIT_GAP - GAP  # compensates for the automatic col.setSpacing() that also applies before this widget - same pattern used throughout this method
            col.addSpacing(GAP_BEFORE_BOX)
            used += GAP + GAP_BEFORE_BOX

            col.addWidget(box, alignment=Qt.AlignHCenter)
            used += BOX_H  # directly follows the addSpacing() above - no extra automatic gap on top of it (same rule as elsewhere in this method)

            # whatever's left, rather than a fixed BOTTOM_MARGIN - the gap
            # and box height above are now fixed in their own right (per
            # the request above), so this is what actually absorbs the
            # remaining space; clamped to never go negative if the fixed
            # content above ever exceeds the image's own height
            trailing = image_h - used
            col.addSpacing(max(0, trailing))

        # wrapped in its own widget with an explicitly fixed height - a
        # raw layout added directly to the image row (via addLayout) can
        # get stretched to fill whatever height the row ends up being,
        # which starts diverging between the two columns for reasons
        # outside this column's own arithmetic (confirmed: image_h itself
        # measured identical for both at construction time, yet the two
        # columns' rendered positions still diverged) - a fixed-height
        # widget can't be stretched by anything outside it, removing that
        # possibility entirely rather than continuing to chase its cause
        wrapper = QWidget()
        wrapper.setLayout(col)
        wrapper.setFixedHeight(image_h)
        return wrapper

    def _make_coords_label(self, canvas, frame, max_ctrl_candidates=None):
        """Creates the plain-text pixel coordinate/value readout for one
        image canvas: no box, no background, no border - just text,
        x-centered on the CANVAS's own horizontal center (not the
        frame's, which also includes the tools column off to the side).
        Vertically, its BOTTOM sits just above the top edge of the
        currently-visible "Max" contrast control below the image (the
        first of max_ctrl_candidates that's actually visible right now -
        the left image swaps between a Lifetime-mode and an O2-mode
        contrast row, only one shown at a time, so this picks out
        whichever one currently is) - not just below the canvas's own
        bottom edge, which (since the image row above stretches to fill
        whatever extra vertical space this frame has, leaving the
        canvas itself top-anchored within it) can leave a large,
        variable gap between the image and this text depending on the
        window's current size. Anchoring to the Max control's own top
        edge instead keeps the text closely, consistently tied to
        "just above the contrast controls" regardless of that gap.
        Falls back to the canvas's own bottom edge when no candidate is
        given (the pop-out windows, which have no contrast controls of
        their own to reference).
        Deliberately NOT added to any layout (frame's or otherwise) - a
        layout-managed widget here reserves its own row of space (at
        minimum the row's height plus that layout's own inter-item
        spacing on both sides of it), which visibly renders as an
        unwanted bar-like strip across the frame and pushes every widget
        below it (the contrast controls) further down - exactly what this
        replaces. A floating child of `frame`, positioned by explicit
        move() instead, takes no layout space at all."""
        lbl = QLabel(" ", frame)
        lbl.setStyleSheet(f"border: none; background: transparent; color: {ROIImageCanvas._FG}; font-size: 8pt;")
        lbl.adjustSize()

        def reposition():
            canvas_bottom_left = canvas.mapTo(frame, canvas.rect().bottomLeft())
            canvas_center_x = canvas_bottom_left.x() + canvas.width() // 2
            max_ctrl = next((c for c in (max_ctrl_candidates or []) if c.isVisible()), None)
            if max_ctrl is not None:
                bottom_y = max_ctrl.mapTo(frame, max_ctrl.rect().topLeft()).y()
            else:
                bottom_y = canvas_bottom_left.y() + lbl.height() + 4
            lbl.move(max(0, canvas_center_x - lbl.width() // 2), bottom_y - lbl.height())
            lbl.raise_()

        def set_text(text):
            lbl.setText(text or " ")
            lbl.adjustSize()
            reposition()

        canvas.on_hover_coords_changed = set_text

        original_resize_event = frame.resizeEvent
        def new_resize_event(event):
            original_resize_event(event)
            reposition()
        frame.resizeEvent = new_resize_event

        _run_once_shown(frame, reposition)
        # a second pass, deferred to the next event-loop tick, catches any
        # late-settling layout changes still in flight right when the
        # frame first becomes visible (the same "resettle" pattern used
        # elsewhere in this file for comparable initial-layout-timing
        # issues - e.g. the dropdown/zoom-button alignment on the plots)
        QTimer.singleShot(0, reposition)
        return lbl

    def _popout_image(self, kind):
        """kind: 'lifetime' or 'rate'. Opens a standalone, larger window
        mirroring that image live - same image data (pushed by
        update_display alongside the inline copy), same shared ROI list
        (drawing here is drawing everywhere - main images, other pop-outs,
        and the resulting mean gets applied to the plots exactly as if it
        had been drawn on the inline image), independent zoom/pan/home."""
        source_canvas = self.lifetime_canvas if kind == "lifetime" else self.rate_canvas
        vmin_ctrl = self.lifetime_vmin_ctrl if kind == "lifetime" else self.rate_vmin_ctrl
        vmax_ctrl = self.lifetime_vmax_ctrl if kind == "lifetime" else self.rate_vmax_ctrl
        title = source_canvas.title

        dialog = QDialog(self.widget)
        dialog.setWindowTitle(title)
        dialog.resize(760, 620)
        layout = QVBoxLayout(dialog)
        layout.setSpacing(2)  # tighter gap between the nav toolbar row and the image below it
        layout.setContentsMargins(8, 16, 8, 8)  # a bit more room above the button rows than right at the very top edge

        # No "Draw ROI:" row here (rect/ellipse/polygon/freehand/finish/
        # delete buttons) - drawing tools live only on the main window's
        # own image. This pop-out still fully participates in ROI drawing
        # though: it shares the same ROI list object (mirror_canvas.set_rois
        # below), and _set_roi_mode already loops over every canvas
        # _all_image_canvases() returns (which includes every open pop-out)
        # to keep them all in the same draw_mode - so if a drawing tool is
        # already active on the main window when this pop-out opens (or
        # gets activated on the main window afterwards), drawing here just
        # works, with no controls of its own needed. Only seeded explicitly
        # right below because a brand new ROIImageCanvas always starts with
        # draw_mode=None regardless of what the main window's is already at.

        mirror_canvas = ROIImageCanvas(source_canvas.title, cmap=source_canvas.cmap)
        mirror_canvas.set_rois(self.rois)  # the same list object - not a copy
        mirror_canvas.roi_added.connect(self._on_roi_added)
        mirror_canvas.set_draw_mode(source_canvas.draw_mode)  # match whatever tool (if any) is already active on the main window
        if source_canvas.image is not None:
            mirror_canvas.set_image(source_canvas.image, vmin=vmin_ctrl.value(), vmax=vmax_ctrl.value())

        nav_row = QHBoxLayout()
        nav_row.addStretch(1)
        toolbar = ImageNavToolbar(mirror_canvas, dialog, on_pan_or_zoom_activated=self._cancel_roi_draw_mode)
        toolbar.setOrientation(Qt.Horizontal)
        nav_row.addWidget(toolbar)
        nav_row.addStretch(1)
        layout.addLayout(nav_row)

        layout.addWidget(mirror_canvas, stretch=1)
        layout.addSpacing(20)  # mirror_canvas above stretches to fill all available space with nothing reserved below it - without this, the coords label (a floating child, positioned just below the canvas's bottom edge, not part of this layout - see _make_coords_label) would have nowhere left to render and end up clipped off the bottom of the dialog

        coords_lbl = self._make_coords_label(mirror_canvas, dialog)

        entry = {"kind": kind, "canvas": mirror_canvas, "toolbar": toolbar, "dialog": dialog}
        self._image_popouts.append(entry)

        def _on_close(event):
            if entry in self._image_popouts:
                self._image_popouts.remove(entry)
            event.accept()

        dialog.closeEvent = _on_close
        dialog.show()

    # ------------------------------------------------------------------
    # Plots: Lifetime/O2 dropdown + toolbar/pop-out row + stacked canvases
    # ------------------------------------------------------------------
    def _build_value_plot_column(self, tab):
        """Left plot: ROI mean value vs. time, switchable between Lifetime
        and O2 via a dropdown in the same row as the toolbar/pop-out
        (restoring the canvas's previous height - a separate row just for
        the dropdown ate into it), vertically centered with them. The
        dropdown's own left edge lines up with x=0 of whichever plot is
        currently showing (the axes' own left edge, not the canvas
        widget's - matplotlib's tight_layout keeps moving that edge
        slightly as tick-label widths change, so an explicit callback from
        the canvas keeps a leading spacer in sync with it live, rather
        than computing the offset once and letting it drift out of sync)."""
        widget = QWidget()
        col = QVBoxLayout(widget)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(2)

        controls_row = QHBoxLayout()
        controls_row.setContentsMargins(0, 0, 0, 0)
        controls_row.setSpacing(0)  # any default spacing here would add itself between the alignment spacer below and the dropdown, throwing off the exact pixel alignment with the axes' own left edge

        left_align_spacer = QWidget()
        left_align_spacer.setFixedWidth(0)
        controls_row.addWidget(left_align_spacer)

        self.left_plot_type_cb = QComboBox()
        self.left_plot_type_cb.addItems(["Lifetime", "O2"])
        self.left_plot_type_cb.setEditable(True)
        self.left_plot_type_cb.lineEdit().setReadOnly(True)
        self.left_plot_type_cb.lineEdit().setAlignment(Qt.AlignCenter)
        self.left_plot_type_cb.setFixedWidth(90)
        _make_dropdown_click_anywhere(self.left_plot_type_cb)
        self.left_plot_type_cb.currentTextChanged.connect(self._on_left_plot_type_changed)
        controls_row.addWidget(self.left_plot_type_cb)

        center_align_spacer = QWidget()  # shifts the toolbar+pop-out group left so the Zoom button (not the group as a whole) ends up x-centered on the figure - see _center_zoom_button below. No addStretch(1) here (unlike the trailing one after the group) - a stretch here was already pushing the group too far right on its own, before this spacer even got a chance to pull it back; a spacer can only ever push right (can't have negative width), so the stretch itself had to go, not just be supplemented
        center_align_spacer.setFixedWidth(0)
        controls_row.addWidget(center_align_spacer)

        self.lifetime_ts_toolbar = TimeSeriesToolbar(self.lifetime_ts_canvas, tab)
        controls_row.addWidget(self.lifetime_ts_toolbar)
        self.o2_ts_toolbar = TimeSeriesToolbar(self.o2_ts_canvas, tab)
        controls_row.addWidget(self.o2_ts_toolbar)
        self.o2_ts_toolbar.setVisible(False)
        controls_row.addSpacing(6)

        lifetime_popout_btn = QPushButton("Expand")
        lifetime_popout_btn.setToolTip("Open this plot in its own window")
        lifetime_popout_btn.clicked.connect(lambda: self._popout_plot(self.lifetime_ts_canvas, "Lifetime vs. time"))
        controls_row.addWidget(lifetime_popout_btn)
        o2_popout_btn = QPushButton("Expand")
        o2_popout_btn.setToolTip("Open this plot in its own window")
        o2_popout_btn.clicked.connect(lambda: self._popout_plot(self.o2_ts_canvas, "O2 vs. time"))
        controls_row.addWidget(o2_popout_btn)
        o2_popout_btn.setVisible(False)
        controls_row.addStretch(1)

        # NOT part of controls_row at all (tried that first: a spacer can
        # only ever push a widget further right, never pull it back left,
        # and the row's own content - especially center_align_spacer,
        # needed to center the Zoom button on the CANVAS's own middle,
        # which sits to the right of the figure's own axes-area middle -
        # already overflows past the figure's right edge on its own, so
        # there was never a spacer width that could land the button back
        # at that edge). A plain child of widget, positioned by explicit
        # move()/resize() instead of any layout, sidesteps that entirely -
        # see _align_settings_button below.
        settings_btn = QPushButton("Settings", widget)
        settings_btn.setToolTip("Set axis limits, or switch this plot's x-axis to measurement number")
        settings_btn.clicked.connect(lambda: self._open_plot_settings(is_rate=False))
        settings_btn.adjustSize()
        settings_btn.setFixedHeight(round(settings_btn.height() * 1.1 * 1.1))  # +10% over natural height, then +10% again over THAT (per two separate requests) = +21% overall - _align_settings_button keeps its y-center fixed regardless of this
        self.left_plot_settings_btn = settings_btn

        col.addLayout(controls_row)
        self._left_plot_mode_widgets = (self.lifetime_ts_toolbar, self.o2_ts_toolbar, lifetime_popout_btn, o2_popout_btn)

        col.addWidget(self.lifetime_ts_canvas, stretch=1)
        col.addWidget(self.o2_ts_canvas, stretch=1)
        self.o2_ts_canvas.setVisible(False)

        def _align_settings_button():
            # positioned directly, not via any layout spacer - see the
            # comment where settings_btn is created for why. Right edge at
            # the figure's own right edge (axes x1); vertical center
            # matches the Pop out button's own vertical center, measured
            # directly (it's centered within controls_row by that layout
            # itself, whatever the row's current height happens to be, so
            # there's no need to duplicate that computation here).
            axes_right_fraction = self.lifetime_ts_canvas.axes.get_position().x1
            target_right_x = round(axes_right_fraction * self.lifetime_ts_canvas.width())
            popout_center_y = lifetime_popout_btn.mapTo(widget, lifetime_popout_btn.rect().center()).y()
            settings_btn.move(max(0, target_right_x - settings_btn.width()), popout_center_y - settings_btn.height() // 2)
            settings_btn.raise_()

        def _center_zoom_button():
            # the toolbar+pop-out group's own internal layout (button
            # widths/order) is fixed once built, so the Zoom button's
            # position relative to the START OF THE TOOLBAR ITSELF never
            # changes - measuring it in the toolbar's own local coordinates
            # (not the row's) sidesteps center_align_spacer's current
            # width entirely, rather than trying to account for it. An
            # earlier version computed an incremental delta against the
            # spacer's current width instead - that's sensitive to the
            # spacer's last setFixedWidth() not having fully propagated to
            # the toolbar's actual on-screen position yet by the time the
            # next call measures it, and calling this repeatedly (e.g.
            # once per acquisition during a live sequence) made that error
            # compound rather than converge. Computing the absolute
            # target position directly, from there, is stable under
            # repeated calls no matter how stale the previous width was.
            zoom_widget = None
            for action in self.lifetime_ts_toolbar.actions():
                if action.text() == "Zoom":
                    zoom_widget = self.lifetime_ts_toolbar.widgetForAction(action)
                    break
            if zoom_widget is None or not zoom_widget.isVisible():
                return
            center_align_spacer.setFixedWidth(0)
            controls_row.activate()  # forces Qt to recompute the row's layout synchronously right now, rather than only reading the widget's on-screen position back once the event loop gets around to it - measuring right after setFixedWidth(0) without this was reading stale, pre-reset positions
            zoom_offset_in_toolbar = zoom_widget.mapTo(self.lifetime_ts_toolbar, zoom_widget.rect().center()).x()
            toolbar_left_x = self.lifetime_ts_toolbar.mapTo(widget, QPoint(0, 0)).x()
            canvas_middle_x = self.lifetime_ts_canvas.mapTo(widget, self.lifetime_ts_canvas.rect().center()).x()
            target_w = canvas_middle_x - toolbar_left_x - zoom_offset_in_toolbar
            center_align_spacer.setFixedWidth(max(0, target_w))

        def _sync_left_align(axes_left_fraction):
            left_align_spacer.setFixedWidth(round(axes_left_fraction * self.lifetime_ts_canvas.width()))
            _center_zoom_button()
            _align_settings_button()
            # tight_layout(), called during a burst of rapid data updates
            # (e.g. every acquisition in an active sequence), can settle to
            # a very slightly different position than it does once the
            # event loop has actually caught up - re-checking once more a
            # tick later catches that drift instead of leaving the
            # dropdown a few px off until the next redraw happens to fix it
            def _resettle():
                left_align_spacer.setFixedWidth(round(self.lifetime_ts_canvas.axes.get_position().x0 * self.lifetime_ts_canvas.width()))
                _center_zoom_button()
                _align_settings_button()
            QTimer.singleShot(0, _resettle)
        self.lifetime_ts_canvas.on_layout_changed = _sync_left_align
        self.o2_ts_canvas.on_layout_changed = _sync_left_align
        # exposed so PRTLAnalysisController can force these to run (in this
        # order - _align_settings_button reads _center_zoom_button's own
        # effect on the popout button's position) before measuring from
        # them, regardless of whether this tab has ever actually been
        # shown itself (see that controller's own _align_plot_toolbars)
        self._center_left_zoom_button = _center_zoom_button
        self._align_left_settings_button = _align_settings_button
        _run_once_shown(widget, _center_zoom_button)
        _run_once_shown(widget, _align_settings_button)
        self.lifetime_ts_canvas._apply_tight_layout()  # reset() (called before on_layout_changed above was even assigned) already fired _apply_tight_layout() once - that firing couldn't have called back here, so this repeats it now that the callback is actually wired up

        return widget

    def _build_rate_plot_column(self, tab):
        """Right plot: ROI mean rate vs. measurement (between every
        consecutive pair - 2-1, 3-2, 4-3, ... - regardless of whatever the
        Rate image's own minuend/subtrahend sliders are set to), switchable
        between Lifetime and O2 the same way as the left plot."""
        widget = QWidget()
        col = QVBoxLayout(widget)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(2)

        controls_row = QHBoxLayout()
        controls_row.setContentsMargins(0, 0, 0, 0)
        controls_row.setSpacing(0)  # any default spacing here would add itself between the alignment spacer below and the dropdown, throwing off the exact pixel alignment with the axes' own left edge

        left_align_spacer = QWidget()
        left_align_spacer.setFixedWidth(0)
        controls_row.addWidget(left_align_spacer)

        self.rate_plot_type_cb = QComboBox()
        self.rate_plot_type_cb.addItems(["Lifetime", "O2"])
        self.rate_plot_type_cb.setEditable(True)
        self.rate_plot_type_cb.lineEdit().setReadOnly(True)
        self.rate_plot_type_cb.lineEdit().setAlignment(Qt.AlignCenter)
        self.rate_plot_type_cb.setFixedWidth(90)
        _make_dropdown_click_anywhere(self.rate_plot_type_cb)
        self.rate_plot_type_cb.currentTextChanged.connect(self._on_rate_plot_type_changed)
        controls_row.addWidget(self.rate_plot_type_cb)

        rate_center_align_spacer = QWidget()  # shifts the toolbar+pop-out group left so the Zoom button (not the group as a whole) ends up x-centered on the figure - see _center_rate_zoom_button below. No addStretch(1) here, matching the left plot's own center_align_spacer - a stretch here pushes the group as far right as the trailing stretch after it, and a spacer can only ever add width (push further right), so if the stretch-centered position is already too far right of where the Zoom button needs to be, nothing here can pull it back
        rate_center_align_spacer.setFixedWidth(0)
        controls_row.addWidget(rate_center_align_spacer)

        self.lifetime_rate_ts_toolbar = TimeSeriesToolbar(self.lifetime_rate_ts_canvas, tab)
        controls_row.addWidget(self.lifetime_rate_ts_toolbar)
        self.o2_rate_ts_toolbar = TimeSeriesToolbar(self.o2_rate_ts_canvas, tab)
        controls_row.addWidget(self.o2_rate_ts_toolbar)
        self.o2_rate_ts_toolbar.setVisible(False)
        controls_row.addSpacing(6)

        lifetime_rate_popout_btn = QPushButton("Expand")
        lifetime_rate_popout_btn.setToolTip("Open this plot in its own window")
        lifetime_rate_popout_btn.clicked.connect(lambda: self._popout_plot(self.lifetime_rate_ts_canvas, "Lifetime rate vs. measurement"))
        controls_row.addWidget(lifetime_rate_popout_btn)
        o2_rate_popout_btn = QPushButton("Expand")
        o2_rate_popout_btn.setToolTip("Open this plot in its own window")
        o2_rate_popout_btn.clicked.connect(lambda: self._popout_plot(self.o2_rate_ts_canvas, "O2 rate vs. measurement"))
        controls_row.addWidget(o2_rate_popout_btn)
        o2_rate_popout_btn.setVisible(False)
        controls_row.addStretch(1)

        # positioned directly, not via controls_row - see the left plot's
        # own settings_btn for why (a layout spacer can only ever push a
        # widget further right, never pull it back left, and this row's
        # own content already overflows past the figure's right edge)
        rate_settings_btn = QPushButton("Settings", widget)
        rate_settings_btn.setToolTip("Set axis limits")
        rate_settings_btn.clicked.connect(lambda: self._open_plot_settings(is_rate=True))
        rate_settings_btn.adjustSize()
        rate_settings_btn.setFixedHeight(round(rate_settings_btn.height() * 1.1 * 1.1))  # see the left plot's own settings_btn for why this is x1.1 twice
        self.rate_plot_settings_btn = rate_settings_btn

        col.addLayout(controls_row)
        self._rate_plot_mode_widgets = (self.lifetime_rate_ts_toolbar, self.o2_rate_ts_toolbar, lifetime_rate_popout_btn, o2_rate_popout_btn)

        col.addWidget(self.lifetime_rate_ts_canvas, stretch=1)
        col.addWidget(self.o2_rate_ts_canvas, stretch=1)
        self.o2_rate_ts_canvas.setVisible(False)

        def _align_rate_settings_button():
            axes_right_fraction = self.lifetime_rate_ts_canvas.axes.get_position().x1
            target_right_x = round(axes_right_fraction * self.lifetime_rate_ts_canvas.width())
            popout_center_y = lifetime_rate_popout_btn.mapTo(widget, lifetime_rate_popout_btn.rect().center()).y()
            rate_settings_btn.move(max(0, target_right_x - rate_settings_btn.width()), popout_center_y - rate_settings_btn.height() // 2)
            rate_settings_btn.raise_()

        def _center_rate_zoom_button():
            # see _center_zoom_button (left plot) for why this computes an
            # absolute target rather than an incremental delta
            zoom_widget = None
            for action in self.lifetime_rate_ts_toolbar.actions():
                if action.text() == "Zoom":
                    zoom_widget = self.lifetime_rate_ts_toolbar.widgetForAction(action)
                    break
            if zoom_widget is None or not zoom_widget.isVisible():
                return
            rate_center_align_spacer.setFixedWidth(0)
            controls_row.activate()
            zoom_offset_in_toolbar = zoom_widget.mapTo(self.lifetime_rate_ts_toolbar, zoom_widget.rect().center()).x()
            toolbar_left_x = self.lifetime_rate_ts_toolbar.mapTo(widget, QPoint(0, 0)).x()
            canvas_middle_x = self.lifetime_rate_ts_canvas.mapTo(widget, self.lifetime_rate_ts_canvas.rect().center()).x()
            target_w = canvas_middle_x - toolbar_left_x - zoom_offset_in_toolbar
            rate_center_align_spacer.setFixedWidth(max(0, target_w))

        def _sync_rate_left_align(axes_left_fraction):
            left_align_spacer.setFixedWidth(round(axes_left_fraction * self.lifetime_rate_ts_canvas.width()))
            _center_rate_zoom_button()
            _align_rate_settings_button()
            def _resettle():
                left_align_spacer.setFixedWidth(round(self.lifetime_rate_ts_canvas.axes.get_position().x0 * self.lifetime_rate_ts_canvas.width()))
                _center_rate_zoom_button()
                _align_rate_settings_button()
            QTimer.singleShot(0, _resettle)
        self.lifetime_rate_ts_canvas.on_layout_changed = _sync_rate_left_align
        self.o2_rate_ts_canvas.on_layout_changed = _sync_rate_left_align
        _run_once_shown(widget, _center_rate_zoom_button)
        _run_once_shown(widget, _align_rate_settings_button)
        self.lifetime_rate_ts_canvas._apply_tight_layout()  # same reasoning as the left plot - the reset() call before on_layout_changed was assigned already consumed the first natural firing

        return widget

    def _on_left_plot_type_changed(self, text):
        self.left_plot_mode = "lifetime" if text == "Lifetime" else "o2"
        self._auto_switched_left_plot_to_o2_once = True
        is_lifetime = self.left_plot_mode == "lifetime"
        self.lifetime_ts_canvas.setVisible(is_lifetime)
        self.o2_ts_canvas.setVisible(not is_lifetime)
        lifetime_toolbar, o2_toolbar, lifetime_popout, o2_popout = self._left_plot_mode_widgets
        lifetime_toolbar.setVisible(is_lifetime)
        o2_toolbar.setVisible(not is_lifetime)
        lifetime_popout.setVisible(is_lifetime)
        o2_popout.setVisible(not is_lifetime)

    def _on_rate_plot_type_changed(self, text):
        self.rate_plot_mode = "lifetime" if text == "Lifetime" else "o2"
        self._auto_switched_rate_plot_to_o2_once = True
        is_lifetime = self.rate_plot_mode == "lifetime"
        self.lifetime_rate_ts_canvas.setVisible(is_lifetime)
        self.o2_rate_ts_canvas.setVisible(not is_lifetime)
        lifetime_toolbar, o2_toolbar, lifetime_popout, o2_popout = self._rate_plot_mode_widgets
        lifetime_toolbar.setVisible(is_lifetime)
        o2_toolbar.setVisible(not is_lifetime)
        lifetime_popout.setVisible(is_lifetime)
        o2_popout.setVisible(not is_lifetime)

    def _reset_rate_canvases(self):
        """Clears both rate-vs-measurement plots and sets their y-labels for
        the current unit and differential/rate mode."""
        self.lifetime_rate_ts_canvas.ylabel = "Lifetime Differential (\u00b5s)" if self.rate_differential_mode else "\u0394\u03c4/\u0394t (\u00b5s/s)"
        self.o2_rate_ts_canvas.ylabel = f"O2 Differential ({self.main.po2_unit_label})" if self.rate_differential_mode else f"\u0394pO2/\u0394t ({self.main.po2_unit_label}/s)"
        self.lifetime_rate_ts_canvas.reset()
        self.o2_rate_ts_canvas.reset()

    def _add_rate_points_for_pair(self, minuend_rld, subtrahend_rld, calib):
        """Adds, for every current ROI, one point per rate plot (lifetime and
        O2) for the pair minuend_rld minus subtrahend_rld - the per-pair core
        of _backfill_rate_plot, factored out so the chunked "Save from
        Import" path (which meets measurements a batch at a time, never as
        one list) computes every rate point with exactly the same code. Does
        not redraw - callers do that once after all their points are added.
        Each measurement's ROI numbers come from _roi_stats_for_rld, so
        across a run of consecutive pairs every measurement's are computed
        once, not once as a minuend and again as a subtrahend."""
        if minuend_rld.average_lifetime is None or subtrahend_rld.average_lifetime is None:
            return
        if not minuend_rld.start_time_ns or not subtrahend_rld.start_time_ns:
            return
        dt = (minuend_rld.start_time_ns - subtrahend_rld.start_time_ns) / 1e9
        if dt <= 0:
            return
        divisor = 1.0 if self.rate_differential_mode else dt
        minuend_lt = minuend_rld.average_lifetime
        subtrahend_lt = subtrahend_rld.average_lifetime
        if minuend_lt.ndim == 3 and minuend_lt.shape[2] == 3:
            minuend_lt = minuend_lt[:, :, 0]
        if subtrahend_lt.ndim == 3 and subtrahend_lt.shape[2] == 3:
            subtrahend_lt = subtrahend_lt[:, :, 0]
        if minuend_lt.shape != subtrahend_lt.shape:
            return

        x_val = minuend_rld.measurement_number  # the later measurement's own stable number
        rois = list(self.rois)
        minuend_stats = self._roi_stats_for_rld(minuend_rld, calib, rois)
        subtrahend_stats = self._roi_stats_for_rld(subtrahend_rld, calib, rois)
        for roi_idx, roi in enumerate(rois):
            m, sub = minuend_stats.get(roi.id), subtrahend_stats.get(roi.id)
            if m is None or sub is None:
                continue  # just this ROI has nothing in the image - the others still get their points
            minuend_lt_mean, minuend_lt_std, minuend_o2_mean, minuend_o2_std = m
            subtrahend_lt_mean, subtrahend_lt_std, subtrahend_o2_mean, subtrahend_o2_std = sub
            lt_rate = (minuend_lt_mean - subtrahend_lt_mean) / divisor
            # standard error propagation for a difference of two
            # independent quantities (the two measurements are
            # separate, independent acquisitions), then scaled by the
            # scalar divisor: sigma(A-B) = sqrt(sigmaA^2 + sigmaB^2),
            # sigma((A-B)/d) = sigma(A-B)/|d|
            lt_rate_std = float(np.hypot(minuend_lt_std, subtrahend_lt_std) / abs(divisor))
            self.lifetime_rate_ts_canvas.add_point(roi.id, roi_idx, x_val, lt_rate, "measurement", std_value=lt_rate_std, redraw=False)
            if calib is not None:
                o2_rate = (minuend_o2_mean - subtrahend_o2_mean) / divisor
                # same error-propagation principle as the lifetime
                # rate above, applied to each side's own already-
                # computed (and already asymptote-aware, see
                # _roi_o2_mean_std) pO2 std - clamped the same way
                # each side's mean/std already is, so a rate built
                # from two maximally-uncertain points doesn't exceed
                # what two maximally-uncertain points can honestly
                # support (sqrt(2) x the single-point clamp, not an
                # unbounded value)
                if not np.isnan(minuend_o2_std) and not np.isnan(subtrahend_o2_std):
                    o2_rate_std = float(np.hypot(minuend_o2_std, subtrahend_o2_std) / abs(divisor))
                else:
                    o2_rate_std = float("nan")
                self.o2_rate_ts_canvas.add_point(roi.id, roi_idx, x_val, o2_rate, "measurement", std_value=o2_rate_std, redraw=False)

    def _backfill_rate_plot(self):
        """Populates the 'ROI mean rate vs. measurement' plots with one
        point per consecutive measurement pair (2-1, 3-2, 4-3, ...) for
        every current ROI - independent of whatever the Rate image's own
        minuend/subtrahend sliders happen to be set to. Recomputed from
        scratch each time (ROIs or the measurement list can change, and
        so can rate_differential_mode - see _on_divisor_clicked), which is
        simple and correct rather than trying to update incrementally. It
        reads MainWindow.plot_history(): the capped live cache plus a
        lightweight record of each Single Acquisition measurement already
        evicted from it (timelapse acquisitions aren't archived, so a long
        run stays bounded).
        The O2 side of this converts each measurement's own ROI-mean
        LIFETIME to pO2 separately (transform-of-mean), then takes the
        difference of those two pO2 values - it does NOT convert a whole
        pO2 image for each measurement and then average/difference over
        the ROI's pixels (mean-of-transform). The two give genuinely
        different answers, not just close approximations of each other,
        because the lifetime->pO2 model has a real asymptote (see
        _roi_o2_mean_std's own docstring for the full reasoning) - a
        difference of two per-pixel pO2 images is, if anything, MORE prone
        to extreme, nonsensical values than a single one is, since either
        side of the subtraction can independently be thrown off by a
        handful of noisy pixels near the asymptote."""
        self._reset_rate_canvases()
        if not self.rois:
            return
        # includes measurements already evicted from the cache, so this keeps growing past MAX_MEASUREMENTS_CACHE - see MainWindow.plot_history.
        # Only from the current epoch on: a new sequence started with "Clear plots" begins its rate plots from
        # nothing, not paired with (or drawn alongside) whatever came before it
        rld_list = [r for r in self.main.plot_history() if r.measurement_number >= self._rate_epoch_first_number]
        calib = self.main.get_calib_params_snapshot()
        for i in range(1, len(rld_list)):
            self._add_rate_points_for_pair(rld_list[i], rld_list[i - 1], calib)
        self.lifetime_rate_ts_canvas.redraw_now()
        self.o2_rate_ts_canvas.redraw_now()

    # ------------------------------------------------------------------
    # Pop-out plot windows
    # ------------------------------------------------------------------
    def _popout_plot(self, source_canvas, title):
        """Open a standalone, larger window mirroring source_canvas: it
        gets every add_point/reset the original does (live updates) and has
        its own independent zoom/pan/home state, until closed."""
        dialog = QDialog(self.widget)
        dialog.setWindowTitle(title)
        dialog.resize(760, 520)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(8, 16, 8, 8)  # a bit more room above the toolbar than right at the very top edge

        mirror_canvas = TimeSeriesCanvas(source_canvas.title, source_canvas.ylabel, show_title=source_canvas.show_title,
                                          xlabel_override=source_canvas.xlabel_override)
        mirror_canvas.time_unit = source_canvas.time_unit
        mirror_canvas.show_std = source_canvas.show_std
        # start in sync with whatever's already plotted, std values
        # included (a plain copy previously dropped "std" entirely, so a
        # popped-out plot never showed error bars even when the source did)
        mirror_canvas.series = {
            roi_id: {"t": list(data["t"]), "y": list(data["y"]), "std": list(data.get("std", [])), "index": data["index"]}
            for roi_id, data in source_canvas.series.items()
        }
        mirror_canvas._redraw(source_canvas.time_unit)
        if source_canvas._user_view_locked:
            # an explicit x/ylim set on the source (via that plot's own
            # Settings window) previously never carried over to a newly
            # opened pop-out - it would auto-scale to fit all the data
            # instead, silently discarding the limits the user had just
            # set. Match the source's CURRENT view exactly, and mark it
            # locked the same way, so new data arriving here afterwards
            # doesn't auto-rescale it back open either.
            mirror_canvas._user_view_locked = True
            mirror_canvas.axes.set_xlim(source_canvas.axes.get_xlim())
            mirror_canvas.axes.set_ylim(source_canvas.axes.get_ylim())
            mirror_canvas.draw()

        toolbar_row = QHBoxLayout()
        toolbar_row.addStretch(1)
        toolbar = TimeSeriesToolbar(mirror_canvas, dialog)
        toolbar_row.addWidget(toolbar)
        toolbar_row.addStretch(1)
        layout.addLayout(toolbar_row)
        layout.addWidget(mirror_canvas, stretch=1)

        source_canvas.add_mirror(mirror_canvas)

        def _on_close(event):
            source_canvas.remove_mirror(mirror_canvas)
            if dialog in self._popout_dialogs:
                self._popout_dialogs.remove(dialog)
            event.accept()

        dialog.closeEvent = _on_close
        self._popout_dialogs.append(dialog)
        dialog.show()

    # ------------------------------------------------------------------
    # Contrast controls (own copies, independent of the Single Acquisition /
    # Calibration tabs' sliders - just re-render the already-cached array,
    # no recomputation needed)
    # ------------------------------------------------------------------
    def _rerender_lifetime_contrast(self, _value=None):
        if self.lifetime_canvas.image is None:
            return
        if self.left_image_mode == "lifetime":
            vmin, vmax = self.lifetime_vmin_ctrl.value(), self.lifetime_vmax_ctrl.value()
        else:
            vmin, vmax = self.o2_vmin_ctrl.value(), self.o2_vmax_ctrl.value()
        self.lifetime_canvas.set_image(self.lifetime_canvas.image, vmin=vmin, vmax=vmax)
        for p in self._image_popouts:
            if p["kind"] == "lifetime" and p["canvas"].image is not None:
                p["canvas"].set_image(p["canvas"].image, vmin=vmin, vmax=vmax)

    def _rerender_rate_contrast(self, _value=None):
        if self.rate_canvas.image is not None:
            vmin, vmax = self.rate_vmin_ctrl.value(), self.rate_vmax_ctrl.value()
            self.rate_canvas.set_image(self.rate_canvas.image, vmin=vmin, vmax=vmax)
            for p in self._image_popouts:
                if p["kind"] == "rate" and p["canvas"].image is not None:
                    p["canvas"].set_image(p["canvas"].image, vmin=vmin, vmax=vmax)

    def _sync_history_slider_count(self):
        n = len(self.main.rld_list)
        self.lifetime_history_slider.set_count(n)
        self.rate_history_slider.set_count(n, min_value=2)  # Rate always needs an earlier measurement to subtract, so it can never usefully select #1

    def clear_all(self):
        """Called from MainWindow.clear_measurements() (the Single
        Acquisition tab's own "Clear all" button) - that button already
        clears self.main.rld_list, but previously left this tab's own
        image displays, ROIs, and all four plots showing whatever they'd
        last had, now entirely disconnected from (and outliving) the
        measurements it just wiped. Resets this tab back to the same
        empty state it starts a session in: no ROIs, no plot data, no
        displayed image, no imported-data or sequence-history state, and
        Rate's own minuend/subtrahend selection cleared too."""
        self.rois.clear()  # clear in place - a fresh list here would break the shared reference every canvas holds to this same list (see set_rois)
        for canvas in self._all_image_canvases():
            canvas.refresh_overlay()
        self.lifetime_ts_canvas.reset(self.time_unit)
        self.o2_ts_canvas.reset(self.time_unit)
        self.lifetime_rate_ts_canvas.reset()
        self.o2_rate_ts_canvas.reset()
        self._imported_mode = False
        self._imported_rlds = []
        self._imported_from_folder = None
        self._import_partial = False
        self._import_all_folders = []
        self._import_counter_after_first_chunk = 0
        self._rate_epoch_first_number = 0  # measurement numbers start over from 1 after a clear
        self._sequence_history = []
        self.left_displayed_measurement_number = None
        self.rate_minuend_index = None
        self.rate_subtrahend_index = None
        self._rate_offset = 1  # back to the same default set in __init__ - "always the immediately previous one"
        self._rate_colorbar_auto_ranged = False
        self._last_lifetime_img = None
        self._last_o2_img = None
        self._last_lifetime_rate_img = None
        self._last_o2_rate_img = None
        self._last_rate_dt = None
        self._sync_history_slider_count()
        no_data_msg = "No image"
        self.lifetime_canvas.set_image(None, placeholder_text=no_data_msg)
        for p in self._image_popouts:
            if p["kind"] == "lifetime":
                p["canvas"].set_image(None, placeholder_text=no_data_msg)
        self.lifetime_canvas.title = self._left_image_title()
        self._recompute_and_display_rate()  # handles the Rate image's own title + "not enough data" placeholder together, using the now-cleared minuend/subtrahend indices
        self._update_rate_divisor_label()

    def _display_historical_measurement(self, rld):
        """Shows a past measurement's Lifetime/O2 image (whichever the left
        dropdown is currently set to) - this is browsing an old
        measurement on the lifetime/O2 image specifically, and does not
        touch Rate's own minuend/subtrahend selection (Rate has its own,
        independent measurement slider now)."""
        if rld is None or rld.average_lifetime is None:
            return
        self.left_displayed_measurement_number = rld.measurement_number  # plain int, matching how rate_minuend_index is tracked - see _left_image_title
        lifetime_img = rld.average_lifetime
        if lifetime_img.ndim == 3 and lifetime_img.shape[2] == 3:
            lifetime_img = lifetime_img[:, :, 0]
        self._last_lifetime_img = lifetime_img
        calib_params = self.main.get_calib_params_snapshot()
        o2_img = None
        if calib_params is not None:
            o2_img = self.main.two_site_pO2_from_tau(lifetime_img, calib_params["tau0"], calib_params["Ksv1"], calib_params["f1"], calib_params["Ksv2"])
        self._last_o2_img = o2_img
        self._redisplay_left_image()

    def _on_left_image_type_changed(self, text):
        """User manually picked Lifetime or O2 from the left image's own
        dropdown. Once the user has touched this themselves, the automatic
        switch-to-O2-on-first-calibration behavior (see update_display)
        should not fight them, so this also counts as having 'already
        auto-switched' even if it was a manual switch back to Lifetime."""
        self.left_image_mode = "lifetime" if text == "Lifetime" else "o2"
        self._auto_switched_to_o2_once = True
        self.lifetime_contrast_widget.setVisible(self.left_image_mode == "lifetime")
        self.o2_contrast_widget.setVisible(self.left_image_mode == "o2")
        self._redisplay_left_image()  # also sets the title from the new mode - no need to set it separately here
        self.lifetime_canvas.repaint()  # forces an immediate, synchronous repaint rather than waiting for Qt's own event queue to get around to it - the title (set together with the image inside _redisplay_left_image) was visibly not updating until some later, unrelated redraw (e.g. moving the measurement slider) happened to trigger one

    def _on_rate_image_type_changed(self, text):
        """Same idea as _on_left_image_type_changed, but for the Rate
        image's own independent Lifetime/O2 dropdown. Immediately
        re-shows whatever rate is already available for the newly-picked
        mode (re-ranging the colorbar for it) rather than waiting for
        another acquisition."""
        self.rate_image_mode = "lifetime" if text == "Lifetime" else "o2"
        self._auto_switched_rate_to_o2_once = True
        self._rate_colorbar_auto_ranged = False  # switching what rate means - the old auto-range doesn't apply to the new one
        rate_img = self._last_lifetime_rate_img if self.rate_image_mode == "lifetime" else self._last_o2_rate_img
        self._apply_rate_image(rate_img)  # also sets the title from the new mode - no need to set it separately here
        self.rate_canvas.repaint()  # same defensive fix as the left image's dropdown - forces an immediate repaint rather than waiting for some later, unrelated redraw

    def _redisplay_left_image(self):
        """Re-shows whatever the left canvas last computed for the
        currently-selected mode, without recomputing anything - used right
        after switching modes via the dropdown."""
        self.lifetime_canvas.title = self._left_image_title()  # set BEFORE set_image() below - set_image() draws the title text as part of its own redraw, so setting this after it had no visible effect until the *next* redraw happened to come along (e.g. moving the measurement slider)
        if self.left_image_mode == "lifetime":
            img = self._last_lifetime_img
            vmin, vmax = self.lifetime_vmin_ctrl.value(), self.lifetime_vmax_ctrl.value()
            placeholder = "No lifetime image"
        else:
            img = self._last_o2_img
            vmin, vmax = self.o2_vmin_ctrl.value(), self.o2_vmax_ctrl.value()
            placeholder = "No calibration parameters set" if self._last_lifetime_img is not None else "No lifetime image"
        if img is None:
            self.lifetime_canvas.set_image(None, placeholder_text=placeholder)
        else:
            self.lifetime_canvas.set_image(img, vmin=vmin, vmax=vmax)
        for p in self._image_popouts:
            if p["kind"] == "lifetime":
                if img is None:
                    p["canvas"].set_image(None, placeholder_text=placeholder)
                else:
                    p["canvas"].set_image(img, vmin=vmin, vmax=vmax)

    def _left_image_title(self):
        """Unit-bearing name of whichever type is showing - "Lifetime (\u00b5s)"
        or, since O2's own unit is whatever the Calibration tab currently
        has selected, e.g. "O2 (% Air Sat)". No measurement number in the
        title at all anymore (removed per explicit request) -
        left_displayed_measurement_number is still tracked internally
        (other things, like the calibration-refresh path, still need to
        know which measurement is on screen) but no longer rendered here."""
        return "Lifetime (\u00b5s)" if self.left_image_mode == "lifetime" else f"O2 ({self.main.po2_unit_label})"

    def _compute_rate_image_for_pair(self, minuend_rld, subtrahend_rld, minuend_o2=None, subtrahend_o2=None):
        """Core of _compute_rate_image(), factored out to take explicit
        rld objects rather than reading self.rate_minuend_index/
        rate_subtrahend_index - reused by that method (for the slider-
        driven Rate image display) and by the save paths (for every
        consecutive measurement pair when saving rate images/stacks - see
        _save_rate_images_for_sequence and _on_save_imported_clicked),
        so both compute a "rate" exactly the same way. Returns
        (lifetime_rate_img_or_None, o2_rate_img_or_None, dt_or_None).
        minuend_o2/subtrahend_o2: the two measurements' pO2 images if the
        caller already has them (converted with the same calibration) -
        each is otherwise converted here from scratch, which for a caller
        stepping through consecutive measurements means converting every
        image twice more than it needs to (once as a minuend, once as the
        next one's subtrahend), and the lifetime->pO2 conversion of a
        full-size image is the single most expensive step."""
        if minuend_rld is None or subtrahend_rld is None:
            return None, None, None
        if minuend_rld.average_lifetime is None or subtrahend_rld.average_lifetime is None:
            return None, None, None
        if not minuend_rld.start_time_ns or not subtrahend_rld.start_time_ns:
            return None, None, None

        minuend_lt = minuend_rld.average_lifetime
        subtrahend_lt = subtrahend_rld.average_lifetime
        if minuend_lt.ndim == 3 and minuend_lt.shape[2] == 3:
            minuend_lt = minuend_lt[:, :, 0]
        if subtrahend_lt.ndim == 3 and subtrahend_lt.shape[2] == 3:
            subtrahend_lt = subtrahend_lt[:, :, 0]

        dt = (minuend_rld.start_time_ns - subtrahend_rld.start_time_ns) / 1e9  # ns -> seconds
        if dt <= 0 or minuend_lt.shape != subtrahend_lt.shape:
            return None, None, None
        divisor = 1.0 if self.rate_differential_mode else dt

        lifetime_rate = (minuend_lt.astype(np.float64) - subtrahend_lt.astype(np.float64)) / divisor

        o2_rate = None
        calib_params = self.main.get_calib_params_snapshot()
        if calib_params is not None:
            if minuend_o2 is None:
                minuend_o2 = self.main.two_site_pO2_from_tau(minuend_lt, calib_params["tau0"], calib_params["Ksv1"], calib_params["f1"], calib_params["Ksv2"])
            if subtrahend_o2 is None:
                subtrahend_o2 = self.main.two_site_pO2_from_tau(subtrahend_lt, calib_params["tau0"], calib_params["Ksv1"], calib_params["f1"], calib_params["Ksv2"])
            o2_rate = (minuend_o2.astype(np.float64) - subtrahend_o2.astype(np.float64)) / divisor

        return lifetime_rate, o2_rate, dt

    def _compute_rate_image(self):
        """Computes Rate from the two explicitly-selected measurements
        (self.rate_minuend_index minus self.rate_subtrahend_index, both
        1-based positions into self.main.rld_list). Normally divided by
        the actual elapsed time between them (a real rate) - using each
        measurement's own real start_time_ns (the same wall-clock
        timestamp already written to that measurement's timestamps.txt on
        disk, in nanoseconds; this reads it directly off the in-memory rld
        object instead, since every rld in rld_list already carries it -
        no file access needed and it's exact, not an approximation of
        when this tab happened to get around to processing the
        acquisition). If self.rate_differential_mode is on (toggled by
        clicking the "\u00f7 N s" label), the /dt division is skipped
        entirely - just the plain difference between the two images, a
        "differential" rather than a rate. Falls back to None if either
        measurement doesn't have a timestamp (e.g. it was loaded from disk
        from an older save that predates timestamps.txt, or never got a
        real acquisition to begin with) - even in differential mode, since
        the two measurements still need to be validated as a real,
        compatible pair.
        Also sets self._last_rate_dt (seconds, or None on any failure) -
        what the "\u00f7 N s" label under the sliders reads, regardless of
        differential mode (it's still shown, just struck through).
        Returns (lifetime_rate_img_or_None, o2_rate_img_or_None) - O2 is
        None if either measurement doesn't have a calibration-derived O2
        image available. Returns (None, None) if the indices aren't both
        set and valid (e.g. fewer than 2 measurements exist yet)."""
        mi, si = self.rate_minuend_index, self.rate_subtrahend_index
        n = len(self.main.rld_list)
        if mi is None or si is None or not (1 <= si < mi <= n):
            self._last_rate_dt = None
            return None, None

        minuend_rld = self.main.rld_list[mi - 1]
        subtrahend_rld = self.main.rld_list[si - 1]
        lifetime_rate, o2_rate, dt = self._compute_rate_image_for_pair(minuend_rld, subtrahend_rld)
        self._last_rate_dt = dt
        return lifetime_rate, o2_rate

    def _recompute_and_display_rate(self):
        lifetime_rate_img, o2_rate_img = self._compute_rate_image()
        self._last_lifetime_rate_img = lifetime_rate_img
        self._last_o2_rate_img = o2_rate_img
        rate_img = lifetime_rate_img if self.rate_image_mode == "lifetime" else o2_rate_img
        self._apply_rate_image(rate_img)
        self._update_rate_divisor_label()

    def _update_rate_divisor_label(self):
        """Updates the "\u00f7 N s" text under the sliders to whatever the
        actual elapsed time between the two currently-selected measurements
        is - e.g. "\u00f7 30 s" if they're 30 seconds apart. This is the same
        dt the rate value itself was divided by (_compute_rate_image), so
        it always reflects the true interval for whichever pair is
        selected, not a fixed assumption about the sequence's own
        configured timing. Still shown (just struck through) in
        differential mode - the text itself never changes, only whether
        the Rate image/plot actually divides by it."""
        if not hasattr(self, "rate_divisor_lbl"):
            return
        dt = self._last_rate_dt
        if dt is None:
            self.rate_divisor_lbl.setText("\u00f7 \u2013 s")
        else:
            self.rate_divisor_lbl.setText(f"\u00f7 {dt:.0f} s")

    def _on_divisor_clicked(self):
        """The "\u00f7 N s" label was clicked - toggles between a real rate
        (divided by elapsed time) and a plain differential (just the two
        images subtracted, no time division), for both the Rate image
        itself and the "ROI mean rate vs. measurement" plots."""
        self.rate_differential_mode = self.rate_divisor_lbl.is_toggled()
        self._recompute_and_display_rate()
        self._backfill_rate_plot()

    def _on_lifetime_history_slider_changed(self, idx):
        if not (1 <= idx <= len(self.main.rld_list)):
            return
        self._display_historical_measurement(self.main.rld_list[idx - 1])

    def _on_rate_minuend_slider_changed(self, idx):
        self.rate_minuend_index = idx
        max_subtrahend = max(1, idx - 1)
        self.rate_subtract_slider.set_count(max_subtrahend)  # its range is always [1, minuend-1]
        new_subtrahend = max(1, min(max_subtrahend, idx - self._rate_offset))
        self.rate_subtract_slider.set_value(new_subtrahend, block_signal=True)
        self.rate_subtrahend_index = new_subtrahend
        self._recompute_and_display_rate()

    def _on_rate_subtract_slider_changed(self, idx):
        self.rate_subtrahend_index = idx
        if self.rate_minuend_index is not None:
            self._rate_offset = self.rate_minuend_index - idx  # remembered so future new acquisitions keep this same relative spacing
        self._recompute_and_display_rate()

    def set_po2_unit_label(self, unit_label):
        """Called from the Calibration tab when the pO2 unit is changed -
        keeps the O2 time-series plot's y-axis label (here and in any
        pop-out mirroring it) in sync."""
        new_ylabel = f"pO2 ({unit_label})"
        if self.o2_ts_canvas.ylabel == new_ylabel:
            return
        self.o2_ts_canvas.ylabel = new_ylabel
        self.o2_ts_canvas._redraw(self.o2_ts_canvas.time_unit)
        for m in self.o2_ts_canvas._mirrors:
            m.ylabel = new_ylabel
            m._redraw(m.time_unit)

    # ------------------------------------------------------------------
    # Actinic light source connection
    # ------------------------------------------------------------------
    def _refresh_light_ports(self):
        self.light_port_cb.clear()
        for port in serial.tools.list_ports.comports():
            self.light_port_cb.addItem(f"{port.device} ({port.description})", port.device)

    def _connect_light_source(self):
        if self.light_port_cb.count() == 0:
            QMessageBox.warning(self.widget, "No ports found", "No serial ports available. Connect the light source and click refresh.")
            return
        device = self.light_port_cb.currentData()
        try:
            if self.light_serial_connection and self.light_serial_connection.is_open:
                self.light_serial_connection.close()
            self.light_serial_connection = serial.Serial(device, baudrate=9600, timeout=1)
            self.set_actinic_light_int(0)  # match actinic_light_control.ipynb: start at 0 permille
            self.light_status_lbl.setText("\u2705")
        except serial.SerialException as e:
            self.light_serial_connection = None
            self.light_status_lbl.setText("\u274c")
            QMessageBox.warning(self.widget, "Connection failed", f"Could not open {device}: {e}")

    def set_actinic_light_int(self, intensity_permille):
        """Set actinic light source (Schott KL2500) intensity in permille
        (0-1000) via its dedicated serial connection - same protocol as
        actinic_light_control.ipynb's set_actinic_light_int().

        Fires the write and returns immediately, without waiting for the
        hardware's own reply - the light itself switches essentially
        instantly on receiving the write() below (confirmed directly:
        the manual bulb button, which calls this same method, reacts
        with no perceptible delay at all), and nothing in this codebase
        ever reads or uses that reply, so waiting for it before returning
        served no purpose here beyond needlessly delaying whatever runs
        next. reset_input_buffer() is a genuinely non-blocking call
        (unlike readline() with no data available yet) - it discards
        whatever the hardware does send back, so a stale, unread reply
        from THIS command can't be misread as the reply to some LATER
        one."""
        if self.light_serial_connection is None or not self.light_serial_connection.is_open:
            return None
        intensity = max(0, min(1000, int(round(intensity_permille))))
        hex_intensity = f"{intensity:04X}"
        command = f"0BR{hex_intensity};\n"
        self.light_serial_connection.write(command.encode())
        try:
            self.light_serial_connection.reset_input_buffer()
        except Exception:
            pass
        return None

    # -- manual bulb control --------------------------------------------
    def _update_bulb_style(self, on):
        if on:
            self.light_bulb_btn.setStyleSheet(
                "QPushButton { background-color: #e5c07b; border: 2px solid #f0d999; "
                "border-radius: 6px; font-size: 16px; } "
                "QPushButton:hover { background-color: #f0d999; border: 2px solid #ffffff; }"
            )
        else:
            self.light_bulb_btn.setStyleSheet(
                "QPushButton { background-color: transparent; border: 1px solid #4c555b; "
                "border-radius: 6px; font-size: 16px; } "
                "QPushButton:hover { background-color: #374247; border: 1px solid #a7c080; }"
            )

    def _on_bulb_toggled(self, checked):
        self._update_bulb_style(checked)
        if checked:
            self.set_actinic_light_int(self.manual_intensity_sb.value())
        else:
            self.set_actinic_light_int(0)

    def _on_light_state_changed_gui(self, is_on):
        # PRTL's own acquisition loop turning the actinic light on/off for
        # a light/dark stage - reuses the manual bulb's glow so it's
        # visually obvious the light is on, in both real and simulated runs
        self._update_bulb_style(is_on)

    def _on_light_intensity_changed_gui(self, intensity):
        # keeps the manual intensity spinbox showing the ACTUAL current
        # intensity while a sequence is driving the light itself (the
        # spinbox is disabled then, but still visible - see
        # _disable_manual_light_controls) - blocked signals so this
        # doesn't loop back into _on_manual_intensity_changed and try to
        # re-apply the very value it's just reflecting
        self.manual_intensity_sb.blockSignals(True)
        self.manual_intensity_sb.setValue(intensity)
        self.manual_intensity_sb.blockSignals(False)

    def _on_manual_intensity_changed(self):
        # keep the light continuously reflecting the spinbox while the bulb is on
        if self.light_bulb_btn.isChecked():
            self.set_actinic_light_int(self.manual_intensity_sb.value())

    def _disable_manual_light_controls(self, disabled):
        # PRTL's own acquisition loop drives the light during a run; avoid
        # letting the manual bulb fight it for control of the same device.
        if disabled and self.light_bulb_btn.isChecked():
            self.light_bulb_btn.setChecked(False)  # also turns the light off via _on_bulb_toggled
        self.light_bulb_btn.setEnabled(not disabled)
        self.manual_intensity_sb.setEnabled(not disabled)

    # ------------------------------------------------------------------
    # Save folder
    # ------------------------------------------------------------------
    def _choose_save_folder(self):
        folder = QFileDialog.getExistingDirectory(self.widget, "Select PRTL Save Folder", os.getcwd())
        if folder:
            self.save_folder = folder
            shown = folder if len(folder) < 40 else "..." + folder[-37:]
            self.save_folder_btn.setText(f"Save folder: {shown}")

    # ------------------------------------------------------------------
    # Import for Processing - load a previously-saved sequence (or a
    # folder of several) back in for browsing/ROI analysis
    # ------------------------------------------------------------------
    def _on_import_clicked(self):
        if self.main.rld_list:
            box = QMessageBox(self.widget)
            box.setIcon(QMessageBox.Warning)
            box.setWindowTitle("Import will replace current data")
            box.setText(
                "Importing will remove the measurements currently held in memory "
                "(anything already saved to disk is completely unaffected). Continue?"
            )
            import_btn = box.addButton("Import", QMessageBox.AcceptRole)
            box.addButton("Cancel", QMessageBox.RejectRole)
            box.setDefaultButton(import_btn)
            box.exec()
            if box.clickedButton() is not import_btn:
                return

        folder = QFileDialog.getExistingDirectory(self.widget, "Select a sequence folder, or a folder of several", os.getcwd())
        if not folder:
            return

        # recursively find every subfolder containing lifetime_image.tif.
        # Sorting these full paths lexicographically recovers chronological
        # order for both scenarios (one sequence's own save folder,
        # directly containing its stage folders; or a folder containing
        # several such sequence folders) - each level's own folder names
        # sort in creation order: the numbered acquisition subfolders
        # ("0001", "0002", ...) always have, and stage folders do too now
        # that they're saved with a leading, ever-increasing number.
        # ONE pass over the directory tree finds everything the import needs
        # to know about it - the acquisition folders, whether any has an O2
        # image, where the calibration file and the ROI mask(s) are. These
        # used to be separate walks (plus a stat per folder), each of which
        # lists every folder of the dataset again - slow on a big dataset,
        # especially on a network drive.
        acquisition_folders = []
        has_o2_images = False
        calib_json_path = None
        mask_files = []
        for root, dirs, files in os.walk(folder):
            if "lifetime_image.tif" in files:
                acquisition_folders.append(root)
                if "O2_image.tif" in files:
                    has_o2_images = True
            if calib_json_path is None and "calibration_info.json" in files:
                calib_json_path = os.path.join(root, "calibration_info.json")
            if not mask_files:
                found_here = sorted(f for f in files if self._is_roi_mask_name(f))
                if found_here:
                    mask_files = [os.path.join(root, f) for f in found_here]
        acquisition_folders = self._order_acquisition_folders(acquisition_folders)

        if not acquisition_folders:
            msg = QMessageBox(self.widget)
            msg.setIcon(QMessageBox.Warning)
            msg.setWindowTitle("Nothing found")
            msg.setText("No lifetime_image.tif files were found in that folder (checked it and every subfolder).")
            msg.exec()
            return

        # A dataset too big to hold in memory is imported as just its first
        # batch; Save then streams through the whole thing, a batch at a time
        # (see _save_imported_in_chunks). Asked BEFORE anything is touched, so
        # Cancel leaves the current session exactly as it was.
        chunk = self.IMPORT_CHUNK_SIZE
        total_found = len(acquisition_folders)
        partial = total_found > chunk
        if partial:
            box = QMessageBox(self.widget)
            box.setIcon(QMessageBox.Information)
            box.setWindowTitle("Dataset too large to import in full")
            box.setText(
                f"This dataset has {total_found} measurements - too many to hold in memory at once "
                f"without slowing the software down or crashing it. Only the first {chunk} can be imported."
            )
            box.setInformativeText(
                f"You can still process the whole dataset:\n\n"
                f"1.  Set up your processing on these {chunk}: O2 calibration, ROIs and the Save settings.\n\n"
                f"2.  Press Save and choose a folder. The software then works through all {total_found} "
                f"measurements, {chunk} at a time - it loads the next {chunk}, applies exactly the same "
                f"processing, saves the results, and repeats until every measurement is done.\n\n"
                f"The plots, stacks and tables you get contain all {total_found} measurements, "
                f"exactly as if the whole dataset had been loaded at once."
            )
            import_btn = box.addButton(f"Import first {chunk}", QMessageBox.AcceptRole)
            box.addButton("Cancel", QMessageBox.RejectRole)
            box.setDefaultButton(import_btn)
            box.exec()
            if box.clickedButton() is not import_btn:
                return

        # if the data being imported has its own O2 images (saved when
        # "Save O2 images" was on) AND a calibration is already active in
        # this session, the two calibrations could disagree - ask which
        # one should govern the imported lifetime data going forward.
        if has_o2_images and self.main.get_calib_params_snapshot() is not None:
            box = QMessageBox(self.widget)
            box.setIcon(QMessageBox.Question)
            box.setWindowTitle("O2 images found with a calibration already active")
            box.setText(
                "The imported data includes O2 images, and a calibration is already "
                "active in this session.\n\nImport the O2 images together with the "
                "calibration that produced them, or apply the calibration currently "
                "active in this session to the imported lifetime data instead?"
            )
            import_o2_btn = box.addButton("Import O2 + its calibration", QMessageBox.AcceptRole)
            apply_current_btn = box.addButton("Apply current calibration", QMessageBox.RejectRole)
            box.setDefaultButton(import_o2_btn)
            box.exec()
            if box.clickedButton() is import_o2_btn:
                if calib_json_path:
                    self._apply_imported_calibration(calib_json_path)
                else:
                    msg = QMessageBox(self.widget)
                    msg.setIcon(QMessageBox.Warning)
                    msg.setText(
                        "No calibration_info.json was found alongside the imported data - "
                        "keeping the currently active calibration instead."
                    )
                    msg.exec()
            # else (Apply current calibration): nothing to do - the active
            # calibration already governs O2 conversion for any lifetime
            # data shown, imported or not, via get_calib_params_snapshot()

        import RLD_manager
        self.main.rld_list.clear()
        self.main.evicted_measurements = []
        self.main.ui.select_measurement_cb.clear()
        self.main.ui.calib_measurement_cb.clear()
        self.main.measurement_counter = 0
        self._imported_rlds = []
        self.rois.clear()  # old ROIs are in a previous image's pixel space - not meaningful against newly-imported images, which may even be a different resolution
        self.lifetime_ts_canvas.reset(self.time_unit)
        self.o2_ts_canvas.reset(self.time_unit)

        self._import_partial = False
        self._import_all_folders = []
        for rld in self._load_imported_batch(
                acquisition_folders[:chunk] if partial else acquisition_folders, self.main.measurement_counter + 1):
            self.main.measurement_counter += 1
            self.main.rld_list.append(rld)  # deliberately bypasses add_measurement()'s cache-eviction path - imported lifetime/O2-only data is lightweight, and the cap doesn't apply to it
            self._imported_rlds.append(rld)
            label = f"{self.main.measurement_counter} (imported)"
            self.main.ui.select_measurement_cb.addItem(label)
            self.main.ui.calib_measurement_cb.addItem(label)

        if not self._imported_rlds:
            msg = QMessageBox(self.widget)
            msg.setIcon(QMessageBox.Warning)
            msg.setWindowTitle("Nothing imported")
            msg.setText("Found lifetime_image.tif file(s), but none of them could actually be read.")
            msg.exec()
            return

        self._imported_mode = True
        self._import_rois(folder, mask_files)
        self._backfill_rate_plot()

        self.main.ui.select_measurement_cb.setCurrentIndex(self.main.ui.select_measurement_cb.count() - 1)
        self.main.rld = self._imported_rlds[-1]
        self._sync_history_slider_count()
        self.update_display(self.main.rld, contributes_to_timeseries=False, is_new_acquisition=False)
        for canvas in self._all_image_canvases():
            canvas.refresh_overlay()

        # Rate doesn't get set up by update_display() above (is_new_acquisition
        # is False, so its auto-advance path is deliberately skipped - see
        # update_display's own docstring) - without this, Rate would sit at
        # its "not enough data" placeholder until the user happened to touch
        # its slider themselves, even with plenty of imported measurements
        # to compute it from.
        n = len(self._imported_rlds)
        if n >= 2:
            self.rate_minuend_index = n
            self.rate_subtrahend_index = n - 1
            self.rate_history_slider.set_value(n, block_signal=True)
            self.rate_subtract_slider.set_count(n - 1)
            self.rate_subtract_slider.set_value(n - 1, block_signal=True)
            if self.rate_image_mode == "o2" and self.main.get_calib_params_snapshot() is None:
                # Rate was left on O2 (e.g. by an earlier run that had a
                # calibration), but the imported data has none to convert
                # with - show the lifetime rate rather than an empty panel
                self.rate_image_mode = "lifetime"
                self.rate_image_type_cb.blockSignals(True)
                self.rate_image_type_cb.setCurrentText("Lifetime")
                self.rate_image_type_cb.blockSignals(False)
                self._rate_colorbar_auto_ranged = False
            self._recompute_and_display_rate()

        self._imported_from_folder = os.path.normpath(os.path.abspath(folder))
        if partial:
            self._import_partial = True
            self._import_all_folders = list(acquisition_folders)
            self._import_counter_after_first_chunk = self.main.measurement_counter
            self.status_lbl.setText(
                f"Imported the first {len(self._imported_rlds)} of {total_found} measurements from "
                f"{os.path.basename(folder) or folder} - Save will process all {total_found}.")
        else:
            self.status_lbl.setText(f"Imported {len(self._imported_rlds)} measurement(s) from {os.path.basename(folder) or folder}.")

    @staticmethod
    def _natural_key(path):
        """Sort key that puts 'meas_2' before 'meas_10' (plain string order
        doesn't) - digits compare as numbers, everything else as lower-case
        text."""
        return [(0, int(tok)) if tok.isdigit() else (1, tok.lower())
                for tok in re.split(r"(\d+)", path) if tok != ""]

    @staticmethod
    def _order_acquisition_folders(folders):
        """Imported acquisition folders in chronological order. Folder names
        alone can't be trusted for that (unpadded numbers, 'dark'/'light'
        stage names, folders renamed by hand), so each folder's own start
        timestamp - one tiny text file per folder, read on a few threads -
        is the primary key; folders without one, and ties, fall back to a
        natural (number-aware) path order. Rate subtracts the earlier
        measurement from the later one, so an out-of-order list shows up as
        a negative time difference, i.e. no Rate image at all."""
        folders = sorted(folders, key=PRTLController._natural_key)
        def start_of(folder):
            return PRTLController._parse_timestamps_file(os.path.join(folder, "timestamps.txt"))[0]
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=PRTLController.IMPORT_READ_WORKERS) as pool:
                starts = list(pool.map(start_of, folders))
        except Exception:
            return folders
        if all(t is None for t in starts):
            return folders
        known = [t for t in starts if t is not None]
        # a folder with no timestamp keeps its natural-order neighbourhood: it takes the timestamp of the closest earlier folder that has one
        filled, last = [], (min(known) if known else 0)
        for t in starts:
            last = t if t is not None else last
            filled.append(last)
        order = sorted(range(len(folders)), key=lambda i: (filled[i], i))
        return [folders[i] for i in order]

    @staticmethod
    def _read_imported_files(folder_path):
        """Pure file I/O for ONE saved acquisition folder - safe to run on a
        worker thread (touches no Qt object and no shared state): its
        lifetime_image.tif plus the start/end timestamps from timestamps.txt
        where there is one. Returns (image, start_ns, end_ns), or None if
        the image can't be read. A failure of any kind is just None - the
        measurement is skipped, same as an unreadable image always was."""
        try:
            img = cv2.imread(os.path.join(folder_path, "lifetime_image.tif"), cv2.IMREAD_UNCHANGED)
            if img is None:
                return None
            start_ns, end_ns = PRTLController._parse_timestamps_file(os.path.join(folder_path, "timestamps.txt"))
            return img, start_ns, end_ns
        except Exception:
            return None

    @staticmethod
    def _build_imported_rld(read_result, measurement_number, source_folder=None):
        """Turns _read_imported_files' result into the lightweight RLD an
        imported measurement is (done on the consuming thread, in order, so
        measurement numbers stay sequential however the reads were
        scheduled). source_folder - the acquisition folder it was read from
        - is kept on it as rld.source_folder: when a Save targets the import
        folder (see _save_is_in_place), that's where its O2/rate images go."""
        import RLD_manager
        img, start_ns, end_ns = read_result
        rld = RLD_manager.RLD()
        rld.average_lifetime = img
        if start_ns is not None:
            rld.start_time_ns = start_ns
        if end_ns is not None:
            rld.end_time_ns = end_ns
        rld.measurement_number = measurement_number
        rld.source_folder = source_folder
        return rld

    def _load_imported_measurement(self, folder_path, measurement_number):
        """Reads one saved acquisition folder into an RLD carrying the given
        measurement number - or None if the image can't be read."""
        result = self._read_imported_files(folder_path)
        return None if result is None else self._build_imported_rld(result, measurement_number, folder_path)

    def _load_imported_batch(self, folder_paths, first_number):
        """Reads several acquisition folders in parallel and returns their
        RLDs in the folders' own order, numbered consecutively from
        first_number (an unreadable folder is skipped without using up a
        number). Used for the first batch of an import; later batches are
        read ahead in the background instead (see _save_imported_in_chunks)."""
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.IMPORT_READ_WORKERS) as pool:
            results = list(pool.map(self._read_imported_files, folder_paths))
        rlds = []
        number = first_number
        for folder_path, result in zip(folder_paths, results):
            if result is None:
                continue
            rlds.append(self._build_imported_rld(result, number, folder_path))
            number += 1
        return rlds

    @staticmethod
    def _is_roi_mask_name(filename):
        """True for a mask image: mask.tif (what external tools tend to
        write), or this app's own roi_N_mask.tif (see _save_rois) - i.e. a
        .tif/.tiff whose name is 'mask', starts with 'mask_', or ends with
        '_mask'. Case-insensitive."""
        name = filename.lower()
        if not name.endswith((".tif", ".tiff")):
            return False
        stem = name.rsplit(".", 1)[0]
        return stem == "mask" or stem.startswith("mask_") or stem.endswith("_mask")

    @staticmethod
    def _read_mask_image(path):
        """A mask image as a 2D boolean array: True wherever the pixel is
        non-zero (so 0/1 and 0/255 masks both work). Falls back to tifffile
        for TIFF variants OpenCV can't open; a multi-channel mask counts a
        pixel if ANY channel is non-zero, a multi-page one uses its first
        page. None if the file can't be read."""
        mask = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if mask is None:
            try:
                mask = tifffile.imread(path)
            except Exception:
                return None
        if mask.ndim == 3:
            mask = mask.max(axis=2) if mask.shape[2] in (2, 3, 4) else mask[0]
        return mask > 0

    def _import_rois(self, folder, mask_files=None):
        """Imports ROIs from mask images found alongside a dataset: this
        app's own roi_N_mask.tif files (see _save_rois), or a mask.tif from
        elsewhere - 1 (any non-zero) marks the ROI. Each becomes one ROI
        that is EXACTLY those pixels (see ROI 'mask'), so separate regions
        and holes survive and the plot values match the original pixel for
        pixel. They're ROIs saved once per sequence in its own top-level
        folder, not per-measurement, so the first subfolder (including the
        chosen one itself) that has any is used - mask_files is that
        result, if the import's own directory scan has already found it
        (so a large dataset isn't walked a second time just for this).
        Immediately backfills the plots for each, exactly like drawing one
        by hand on imported data does."""
        if mask_files is None:
            mask_files = []
            for root, dirs, files in os.walk(folder):
                found_here = sorted(f for f in files if self._is_roi_mask_name(f))
                if found_here:
                    mask_files = [os.path.join(root, f) for f in found_here]
                    break
        for mask_path in mask_files:
            mask = self._read_mask_image(mask_path)
            if mask is None or not mask.any():
                continue
            roi = ROI("mask", mask)
            self.rois.append(roi)
            if self._imported_mode:
                self._backfill_roi_imported(roi)

    @staticmethod
    def _parse_timestamps_file(path):
        """Recovers (start_time_ns, end_time_ns) from a saved timestamps.txt,
        the same file/format written by save_measurement_prtl - so Rate's dt
        computation works on imported data exactly as it does on data
        acquired this session. Either is None if the file is missing,
        unreadable or doesn't have that line - e.g. a save made before
        timestamps.txt existed.
        Tolerant of how the file may have reached this machine: a UTF-8 BOM
        or UTF-16 text (a re-save from Notepad/Excel), Windows or Mac line
        endings, different capitalisation or spacing around the colon, and
        non-ASCII characters anywhere. If the "Start/End timestamp:" lines
        are missing, falls back to the human-readable "Start/End time:
        YYYY-MM-DD HH:MM:SS:ms" lines (millisecond precision is plenty for
        a rate's dt)."""
        start_ns = end_ns = None
        try:
            with open(path, "rb") as f:
                raw = f.read()
        except OSError:
            return None, None
        if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
            text = raw.decode("utf-16", errors="replace")
        else:
            text = raw.decode("utf-8-sig", errors="replace")
        wall_start = wall_end = None
        for line in text.splitlines():
            m = re.match(r"\s*(start|end)\s+timestamp\s*[:=]\s*(-?\d+)", line, re.IGNORECASE)
            if m:
                if m.group(1).lower() == "start":
                    start_ns = start_ns if start_ns is not None else int(m.group(2))
                else:
                    end_ns = end_ns if end_ns is not None else int(m.group(2))
                continue
            m = re.match(r"\s*(start|end)\s+time\s*[:=]\s*(\d{4})-(\d\d)-(\d\d)[ T](\d\d):(\d\d):(\d\d)(?::(\d+(?:\.\d+)?))?", line, re.IGNORECASE)
            if m:
                try:
                    secs = time.mktime((int(m.group(2)), int(m.group(3)), int(m.group(4)),
                                        int(m.group(5)), int(m.group(6)), int(m.group(7)), 0, 0, -1))
                    ms = float(m.group(8)) if m.group(8) else 0.0  # the app writes the sub-second part as milliseconds: "...:34:255.116"
                    ns = int(round(secs * 1e9 + ms * 1e6))
                except (ValueError, OverflowError):
                    continue
                if m.group(1).lower() == "start":
                    wall_start = wall_start if wall_start is not None else ns
                else:
                    wall_end = wall_end if wall_end is not None else ns
        if start_ns is None:
            start_ns = wall_start
        if end_ns is None:
            end_ns = wall_end
        return start_ns, end_ns

    @staticmethod
    def _read_timestamps_file(rld, path):
        """_parse_timestamps_file, applied to rld - leaves start_time_ns/
        end_time_ns at their defaults (already set by RLD.__init__) for
        whichever isn't found."""
        start_ns, end_ns = PRTLController._parse_timestamps_file(path)
        if start_ns is not None:
            rld.start_time_ns = start_ns
        if end_ns is not None:
            rld.end_time_ns = end_ns

    def _apply_imported_calibration(self, path):
        """Reads a calibration_info.json (written by export_calibration_info
        for a Save O2 images run) and makes its fit_parameters the active
        calibration - and, if the raw calibration_data is also present,
        loads that into the Calibration tab's own table too, so the
        imported O2 images' provenance is fully reflected there, not just
        applied silently behind the scenes."""
        import json
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            msg = QMessageBox(self.widget)
            msg.setIcon(QMessageBox.Warning)
            msg.setText(f"Could not read calibration_info.json: {e}")
            msg.exec()
            return
        fit_params = data.get("fit_parameters")
        if not fit_params:
            msg = QMessageBox(self.widget)
            msg.setIcon(QMessageBox.Warning)
            msg.setText("calibration_info.json didn't contain usable fit parameters.")
            msg.exec()
            return
        self.main.ui.tau0_sb.setValue(fit_params["tau0"])
        self.main.ui.ksv_sb.setValue(fit_params["Ksv"])
        self.main.ui.f_sb.setValue(fit_params["f"])
        calib_data = data.get("calibration_data")
        if calib_data:
            self.main.calibration_raw_cols = (np.array(calib_data["tau_us"]), np.array(calib_data["pO2"]))
            self.main.lifetime_col = 1
            self.main.o2_col = 2
            self.main._update_calibration_headers()
            self.main.populate_calibration_table()
        self.main.apply_calibration_params()

    def _save_is_in_place(self, folder):
        """True when `folder` is the folder the data was last imported from,
        or any folder inside it. A Save there doesn't make a new numbered
        subfolder per measurement with a copy of its lifetime image (they're
        already sitting in the folders they were imported from): it leaves
        the lifetime images alone and puts each measurement's O2 (and rate)
        images next to the lifetime image they belong to, in the folder that
        measurement was imported from - see _save_one_imported_measurement.
        A folder anywhere else - including one that merely CONTAINS the
        import folder - gets the numbered subfolders."""
        if not self._imported_mode or self._imported_from_folder is None:
            return False
        try:
            save = os.path.normcase(os.path.normpath(os.path.abspath(folder)))
            imported = os.path.normcase(self._imported_from_folder)
            return os.path.commonpath([save, imported]) == imported
        except ValueError:  # e.g. the two are on different drives
            return False

    def _on_save_imported_clicked(self):
        """Saves the currently loaded data (imported or otherwise) - each
        measurement's lifetime/O2 image, plus whatever the Save settings
        checkboxes above call for (ROIs, plot data, a combined stack) -
        to a folder the user picks now. If the last import was only the
        first batch of a larger dataset (see _on_import_clicked), this
        processes the WHOLE dataset instead, a batch at a time - see
        _save_imported_in_chunks."""
        if not self.main.rld_list:
            msg = QMessageBox(self.widget)
            msg.setIcon(QMessageBox.Warning)
            msg.setText("No data loaded to save.")
            msg.exec()
            return
        folder = QFileDialog.getExistingDirectory(self.widget, "Select folder to save into", os.getcwd())
        if not folder:
            return

        partial = self._import_partial and bool(self._import_all_folders) and self._imported_mode
        in_place = self._save_is_in_place(folder)
        if partial and not in_place and self._save_would_overwrite_unread_source(folder):
            msg = QMessageBox(self.widget)
            msg.setIcon(QMessageBox.Warning)
            msg.setWindowTitle("Choose a different folder")
            msg.setText(
                "Saving into this folder would overwrite measurement folders of the dataset "
                "that haven't been processed yet - the rest of the dataset is read back from "
                "the folder it was imported from while saving.\n\nPlease choose a different "
                "folder (an empty or new one is best)."
            )
            msg.exec()
            return

        if in_place:
            box = QMessageBox(self.widget)
            box.setIcon(QMessageBox.Warning)
            box.setWindowTitle("Saving into the imported data")
            box.setText(
                "This is the folder this data was imported from (or a folder inside it).\n\n"
                "The lifetime images are already there and are left untouched. O2 images "
                "and rate images (whichever are checked in the Save settings) are saved in "
                "the folder each measurement was imported from, replacing any that are "
                "already there. Everything else - plots, tables, stacks, ROIs, calibration "
                "files - is saved in the folder you chose.\n\nContinue?"
            )
            save_btn = box.addButton("Save", QMessageBox.AcceptRole)
            box.addButton("Cancel", QMessageBox.RejectRole)
            box.setDefaultButton(save_btn)
            box.exec()
            if box.clickedButton() is not save_btn:
                return

        calib = self.main.get_calib_params_snapshot()
        if self.save_o2_ckb.isChecked() and calib is not None:
            # same as _start_sequence's own calibration_info.json write -
            # this save path was missing it entirely, so a folder saved
            # from imported data had every O2 image but nothing recording
            # what calibration actually produced them
            try:
                self.main.export_calibration_info(os.path.join(folder, "calibration_info.json"))
            except Exception as e:
                print(f"Could not write calibration_info.json: {e}")
            try:
                self.main.export_calibration_data_csv(os.path.join(folder, "calibration_data.csv"))
            except Exception as e:
                print(f"Could not write calibration_data.csv: {e}")

        if partial:
            self._save_imported_in_chunks(folder, calib, in_place)
        else:
            self._save_loaded_measurements(folder, calib, in_place)

    def _stack_sinks(self, folder, make_sink, enabled):
        """The four whole-dataset stacks, as sinks (see _ListStackSink /
        _StreamingStackSink): "_all" - these combine every measurement into
        one stack at the root of the save folder, the same "whole run, not
        per-stage" meaning as _run_sequence's own "_all" stacks (imported
        data has no per-cycle stacks to distinguish them from, but the name
        stays consistent with the save path that does)."""
        return {
            "lifetime": make_sink(os.path.join(folder, "lifetime_stack_all.tif"), enabled),
            "o2": make_sink(os.path.join(folder, "o2_stack_all.tif"), enabled),
            "lifetime_rate": make_sink(os.path.join(folder, "lifetime_rate_stack_all.tif"), enabled),
            "o2_rate": make_sink(os.path.join(folder, "o2_rate_stack_all.tif"), enabled),
        }

    def _save_one_imported_measurement(self, rld, previous_rld, folder, calib, sinks, o2_cache=None, in_place=False):
        """Everything saved PER measurement: its lifetime image, its O2
        image (when Save O2 is on and a calibration is active), and its rate
        images against previous_rld (when stacks are on) - plus handing each
        image to the matching stack sink. The single implementation behind
        both Save paths (everything already in memory, or a huge dataset
        met a batch at a time), so they can't drift apart. Returns False if
        rld has no lifetime image to save (nothing done), else True.
        o2_cache: a dict the caller keeps across calls (one per save) -
        this measurement's pO2 image is converted ONCE and left in it, so
        the next call finds it there as its previous measurement's pO2
        image instead of converting that image all over again for the rate.
        in_place: the Save is into the import folder (see _save_is_in_place)
        - then a measurement that knows the folder it was imported from
        (rld.source_folder) gets its O2/rate images written THERE and its
        lifetime image isn't written at all (it is already there); any other
        measurement (e.g. one acquired after the import) still gets a
        numbered subfolder of `folder`, as in a normal save."""
        lifetime_img = rld.average_lifetime
        if lifetime_img is None:
            return False
        if lifetime_img.ndim == 3 and lifetime_img.shape[2] == 3:
            lifetime_img = lifetime_img[:, :, 0]
        source_folder = getattr(rld, "source_folder", None) if in_place else None
        if source_folder:
            sub_folder = source_folder  # its lifetime image is already in here - don't rewrite it
        else:
            sub_folder = os.path.join(folder, f"{rld.measurement_number:04d}")
            os.makedirs(sub_folder, exist_ok=True)
            cv2.imwrite(os.path.join(sub_folder, "lifetime_image.tif"), lifetime_img)
        sinks["lifetime"].append(lifetime_img)

        save_o2 = self.save_o2_ckb.isChecked() and calib is not None
        want_rate = self.save_stack_ckb.isChecked() and previous_rld is not None
        o2_img = None
        if calib is not None and (save_o2 or want_rate):
            o2_img = self.main.two_site_pO2_from_tau(lifetime_img, calib["tau0"], calib["Ksv1"], calib["f1"], calib["Ksv2"])
        if save_o2:
            cv2.imwrite(os.path.join(sub_folder, "O2_image.tif"), o2_img)
            sinks["o2"].append(o2_img)
        # rate, against the immediately preceding measurement (with an
        # actual lifetime image) - same pairing and computation
        # _save_rate_image/_maybe_accumulate_rate_stack_images use during a
        # live sequence, so every save path produces the same rate data for
        # the same underlying measurements
        if want_rate:
            previous_o2 = o2_cache.get("o2") if o2_cache is not None and o2_cache.get("rld") is previous_rld else None
            lifetime_rate, o2_rate, dt = self._compute_rate_image_for_pair(
                rld, previous_rld, minuend_o2=o2_img, subtrahend_o2=previous_o2)
            if lifetime_rate is not None:
                cv2.imwrite(os.path.join(sub_folder, "lifetime_rate_image.tif"), lifetime_rate.astype(np.float32))
                sinks["lifetime_rate"].append(lifetime_rate.astype(np.float32))
                if o2_rate is not None:
                    cv2.imwrite(os.path.join(sub_folder, "o2_rate_image.tif"), o2_rate.astype(np.float32))
                    sinks["o2_rate"].append(o2_rate.astype(np.float32))
        if o2_cache is not None:
            o2_cache["rld"], o2_cache["o2"] = rld, o2_img
        return True

    def _finalize_imported_save(self, folder, calib, combined_rows):
        """The once-per-save part, after every measurement has been handled:
        the ROIs, and (if Save plot data is on) the plot PNGs, the plot
        data tables, and the combined plot-data CSV (built from
        combined_rows). The plots/tables read the four plot canvases, so
        those must already hold the whole dataset."""
        if self.save_roi_ckb.isChecked() and self.rois:
            # _save_rois() always writes to self.save_folder - swap it to
            # the folder just chosen here, then restore it, rather than
            # duplicating its (already-tested) mask/roifile-writing logic
            previous_save_folder = self.save_folder
            self.save_folder = folder
            self._save_rois()
            self.save_folder = previous_save_folder

        if self.save_plot_data_ckb.isChecked():
            try:
                self.lifetime_ts_canvas.fig.savefig(
                    os.path.join(folder, "lifetime_vs_time_plot.png"),
                    facecolor=self.lifetime_ts_canvas.fig.get_facecolor())
            except Exception as e:
                print(f"Could not save lifetime plot: {e}")
            if calib is not None:
                try:
                    self.o2_ts_canvas.fig.savefig(
                        os.path.join(folder, "o2_vs_time_plot.png"),
                        facecolor=self.o2_ts_canvas.fig.get_facecolor())
                except Exception as e:
                    print(f"Could not save O2 plot: {e}")
            self._export_plot_data_tables(folder)
            self._write_combined_plot_csv(folder, combined_rows)

    def _save_loaded_measurements(self, folder, calib, in_place=False):
        """Save for data that's entirely in memory (self.main.rld_list):
        every measurement is processed, then the once-per-save part."""
        sinks = self._stack_sinks(folder, _ListStackSink, self.save_stack_ckb.isChecked())
        previous_rld = None
        o2_cache = {}
        for rld in self.main.rld_list:
            if self._save_one_imported_measurement(rld, previous_rld, folder, calib, sinks, o2_cache, in_place):
                previous_rld = rld

        combined_rows = []
        if self.save_plot_data_ckb.isChecked():
            first_ts = next((r.start_time_ns for r in self.main.rld_list if r.start_time_ns), None)
            previous = None
            for i, rld in enumerate(self.main.rld_list):
                if first_ts is not None and rld.start_time_ns:
                    elapsed_s = (rld.start_time_ns - first_ts) / 1e9
                else:
                    elapsed_s = float(i)
                combined_rows.extend(self._csv_rows_for_acquisition(rld, previous, seconds_to_unit(elapsed_s, self.time_unit)))
                previous = rld
        self._finalize_imported_save(folder, calib, combined_rows)
        for sink in sinks.values():
            sink.close()
        self.status_lbl.setText(f"Saved {len(self.main.rld_list)} measurement(s) to {os.path.basename(folder) or folder}.")

    def _save_would_overwrite_unread_source(self, folder):
        """True if saving into `folder` would write a measurement's output
        into one of the imported dataset's own source folders - the chunked
        Save reads later batches back from those folders while it runs, so
        overwriting one first would corrupt data it hasn't processed yet.
        Output goes to <folder>/<measurement number, 4 digits>/."""
        sources = {os.path.normcase(os.path.abspath(f)) for f in self._import_all_folders}
        for n in range(1, len(self._import_all_folders) + 1):
            if os.path.normcase(os.path.abspath(os.path.join(folder, f"{n:04d}"))) in sources:
                return True
        return False

    def _add_value_points_for_rld(self, rld, elapsed_s, calib):
        """Adds this measurement's ROI mean lifetime (and O2, with a
        calibration) to the two value-vs-time plots, for every ROI - the
        per-measurement counterpart of _backfill_roi_imported, used by the
        chunked Save, which sees measurements one at a time rather than as
        a whole list. Does not redraw."""
        if rld.average_lifetime is None:
            return
        t_val = self._value_plot_x(rld, elapsed_s)
        rois = list(self.rois)
        stats = self._roi_stats_for_rld(rld, calib, rois)
        nan = float("nan")
        for roi_idx, roi in enumerate(rois):
            st = stats.get(roi.id)
            lt_mean, lt_std, o2_mean, o2_std = st if st is not None else (nan, nan, nan, nan)
            self.lifetime_ts_canvas.add_point(roi.id, roi_idx, t_val, lt_mean, self.time_unit, std_value=lt_std, redraw=False)
            if calib is not None:
                self.o2_ts_canvas.add_point(roi.id, roi_idx, t_val, o2_mean, self.time_unit, std_value=o2_std, redraw=False)

    def _rebuild_plots_from_loaded(self):
        """Puts the four plots back to showing just what's in memory (the
        imported batch) - used if a chunked Save is cancelled or fails
        partway, after it had already started refilling them."""
        self.lifetime_ts_canvas.reset(self.time_unit)
        self.o2_ts_canvas.reset(self.time_unit)
        for roi in self.rois:
            self._backfill_roi_imported(roi)
        self._backfill_rate_plot()

    def _save_imported_in_chunks(self, folder, calib, in_place=False):
        """Save for a dataset too big to have been imported in full: the
        same processing as _save_loaded_measurements, applied to EVERY
        measurement of the dataset, loading IMPORT_CHUNK_SIZE of them at a
        time (the first batch is already in memory from the import; each
        later one is read ahead in the background while the one before it
        is processed) and letting each batch go once it's done - so memory
        stays bounded however large the dataset is.

        It's one pass over the whole dataset in order, with state carried
        across batch boundaries (the previous measurement, for the rate
        between a batch's last and the next one's first; the running
        measurement number; the t=0 reference of the plots' time axis;
        the stacks, which are written to disk image by image instead of
        being assembled in memory) - so the result is what processing the
        whole dataset at once would have produced: the plots, tables, CSV
        and stacks hold every measurement. Each measurement goes through
        _save_one_imported_measurement, the same routine the in-memory
        save uses. The four plots on screen are refilled along the way
        (they're what the PNGs/tables are written from) and are left
        showing the whole dataset."""
        folders = self._import_all_folders
        total = len(folders)
        chunk = self.IMPORT_CHUNK_SIZE
        n_batches = (total + chunk - 1) // chunk
        plot_data = self.save_plot_data_ckb.isChecked()

        sinks = self._stack_sinks(
            folder, lambda path, enabled: _StreamingStackSink(path, total, enabled), self.save_stack_ckb.isChecked())

        # the plots are about to be refilled with the whole dataset
        self.lifetime_ts_canvas.reset(self.time_unit)
        self.o2_ts_canvas.reset(self.time_unit)
        self._reset_rate_canvases()

        first_ts = next((r.start_time_ns for r in self._imported_rlds if r.start_time_ns), None)
        progress = QProgressDialog(f"Processing {total} measurements...", "Cancel", 0, total, self.widget)
        progress.setWindowTitle("Saving imported dataset")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setValue(0)

        previous_rld = None
        o2_cache = {}
        combined_rows = []
        counter = self._import_counter_after_first_chunk
        processed = 0
        index = 0  # position in the whole dataset - the plots' x fallback when a timestamp is missing
        cancelled = False
        error = None

        # Read-ahead: while one batch is being processed, the NEXT batch's
        # files are already being read on background threads, so by the time
        # it's needed it is (nearly always) sitting in memory instead of the
        # whole save stalling at every batch boundary while the disk - or
        # network share - catches up. Only one batch ahead, to keep memory
        # bounded: at any moment that's the imported first batch + the batch
        # being processed + the batch being read ahead.
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.IMPORT_READ_WORKERS)
        pending = {}  # batch start index -> its files' futures, in order

        def read_ahead(batch_start):
            if batch_start < total and batch_start not in pending:
                pending[batch_start] = [(fp, pool.submit(self._read_imported_files, fp))
                                        for fp in folders[batch_start:batch_start + chunk]]

        try:
            for batch_no, start in enumerate(range(0, total, chunk), start=1):
                progress.setLabelText(
                    f"Processing {total} measurements, {chunk} at a time...\n"
                    f"Batch {batch_no} of {n_batches}")
                QApplication.processEvents()
                if start > 0:
                    read_ahead(start)  # normally a no-op: the previous iteration already started it
                read_ahead(start + chunk)  # the next batch starts loading now, while this one is processed
                if start == 0:
                    rlds = list(self._imported_rlds)  # the first batch is already in memory
                else:
                    rlds = []
                    for folder_path, fut in pending.pop(start):
                        while not fut.done():  # only ever waits if the read-ahead hasn't finished
                            QApplication.processEvents()  # keep the window - and its Cancel button - alive while waiting on a slow disk
                            if progress.wasCanceled():
                                cancelled = True
                                break
                            time.sleep(0.005)
                        if cancelled:
                            break
                        read_result = fut.result()
                        if read_result is None:
                            continue
                        counter += 1
                        rlds.append(self._build_imported_rld(read_result, counter, folder_path))
                    if cancelled:
                        break
                for rld in rlds:
                    if progress.wasCanceled():
                        cancelled = True
                        break
                    if self._save_one_imported_measurement(rld, previous_rld, folder, calib, sinks, o2_cache, in_place):
                        if first_ts is not None and rld.start_time_ns:
                            elapsed_s = (rld.start_time_ns - first_ts) / 1e9
                        else:
                            elapsed_s = float(index)
                        if self.rois:
                            self._add_value_points_for_rld(rld, elapsed_s, calib)
                            if previous_rld is not None:
                                self._add_rate_points_for_pair(rld, previous_rld, calib)
                        if plot_data:
                            combined_rows.extend(self._csv_rows_for_acquisition(
                                rld, previous_rld, seconds_to_unit(elapsed_s, self.time_unit)))
                        previous_rld = rld
                    index += 1
                    processed += 1
                    progress.setValue(min(processed, total))
                if cancelled:
                    break
                rlds = None  # this batch can be freed before the next one is read (previous_rld keeps just the one image the next batch's first rate needs)
        except Exception as e:
            error = e
        finally:
            try:
                pool.shutdown(wait=False, cancel_futures=True)  # stop any read-ahead still queued (cancel_futures needs Python 3.9+)
            except TypeError:
                pool.shutdown(wait=False)
            for sink in sinks.values():
                sink.close()
            progress.close()

        if cancelled or error is not None:
            self._rebuild_plots_from_loaded()
            msg = QMessageBox(self.widget)
            msg.setIcon(QMessageBox.Warning)
            if error is not None:
                msg.setWindowTitle("Save failed")
                msg.setText(f"Saving stopped after {processed} of {total} measurements:\n{error}\n\n"
                            "Files written up to that point were kept.")
            else:
                msg.setWindowTitle("Save cancelled")
                msg.setText(f"Saving was cancelled after {processed} of {total} measurements. "
                            "Files written up to that point were kept; the plot data, tables and ROIs "
                            "are only written when a save completes.")
            msg.exec()
            self.status_lbl.setText(f"Save stopped after {processed} of {total} measurements.")
            return

        self.lifetime_ts_canvas.redraw_now()
        self.o2_ts_canvas.redraw_now()
        self.lifetime_rate_ts_canvas.redraw_now()
        self.o2_rate_ts_canvas.redraw_now()
        self._finalize_imported_save(folder, calib, combined_rows)
        self.status_lbl.setText(
            f"Saved all {processed} measurements ({n_batches} batches of up to {chunk}) to "
            f"{os.path.basename(folder) or folder}. The plots now show the whole dataset.")

    def _export_plot_data_tables(self, folder):
        """Writes two plain CSV tables alongside the plot PNGs - one for
        the value-vs-time plots, one for the rate-vs-measurement plots -
        each with mean AND std for both Lifetime and O2, regardless of
        whether that plot's own "Show error bars" toggle currently has
        them drawn on-screen (see TimeSeriesCanvas.show_std / that std
        is display-only) - the export is a complete record of the
        underlying data either way. Tab-delimited, not comma - a comma-
        delimited file opens as a single column in Excel under some
        regional settings (where Excel expects semicolons and treats
        comma as the decimal separator instead); tab is read correctly
        regardless of locale. One row per (ROI, timepoint) pair, all ROIs
        in the same file (an "ROI" column identifies which is which)
        rather than a separate file per ROI, so the whole dataset stays
        in one place and is easy to filter/pivot on in Excel."""
        if not self.rois:
            return
        time_col = f"t ({UNIT_ABBREV.get(self.time_unit, self.time_unit)})"
        lifetime_path = os.path.join(folder, "lifetime_o2_vs_time.csv")
        try:
            with open(lifetime_path, "w", newline="") as f:
                writer = csv.writer(f, delimiter="\t")
                writer.writerow(["ROI", time_col, "Lifetime mean (\u00b5s)", "Lifetime std (\u00b5s)",
                                  f"O2 mean ({self.main.po2_unit_label})", f"O2 std ({self.main.po2_unit_label})"])
                for roi in self.rois:
                    lt_series = self.lifetime_ts_canvas.series.get(roi.id)
                    o2_series = self.o2_ts_canvas.series.get(roi.id)
                    if lt_series is None:
                        continue
                    n = len(lt_series["t"])
                    for i in range(n):
                        o2_mean = o2_series["y"][i] if o2_series and i < len(o2_series["y"]) else ""
                        o2_std = o2_series["std"][i] if o2_series and i < len(o2_series["std"]) else ""
                        writer.writerow([f"ROI {roi.id}", lt_series["t"][i], lt_series["y"][i],
                                          lt_series["std"][i], o2_mean, o2_std])
        except Exception as e:
            print(f"Could not save lifetime/O2 vs. time table: {e}")

        rate_path = os.path.join(folder, "lifetime_o2_rate_vs_measurement.csv")
        try:
            with open(rate_path, "w", newline="") as f:
                writer = csv.writer(f, delimiter="\t")
                lt_rate_label = "Lifetime Differential (\u00b5s)" if self.rate_differential_mode else "Lifetime rate (\u00b5s/s)"
                o2_rate_label = f"O2 Differential ({self.main.po2_unit_label})" if self.rate_differential_mode else f"O2 rate ({self.main.po2_unit_label}/s)"
                writer.writerow(["ROI", "Measurement #", lt_rate_label, f"{lt_rate_label} std", o2_rate_label, f"{o2_rate_label} std"])
                for roi in self.rois:
                    lt_series = self.lifetime_rate_ts_canvas.series.get(roi.id)
                    o2_series = self.o2_rate_ts_canvas.series.get(roi.id)
                    if lt_series is None:
                        continue
                    n = len(lt_series["t"])
                    for i in range(n):
                        lt_std = lt_series["std"][i] if lt_series.get("std") and i < len(lt_series["std"]) else ""
                        o2_val = o2_series["y"][i] if o2_series and i < len(o2_series["y"]) else ""
                        o2_std = o2_series["std"][i] if o2_series and o2_series.get("std") and i < len(o2_series["std"]) else ""
                        writer.writerow([f"ROI {roi.id}", lt_series["t"][i], lt_series["y"][i], lt_std, o2_val, o2_std])
        except Exception as e:
            print(f"Could not save lifetime/O2 rate vs. measurement table: {e}")

    # ------------------------------------------------------------------
    # Measurement list management - 2 columns, no hard cap (the groupbox's
    # scroll area - see _build_tab - takes over once there are more than 2);
    # deleting one renumbers and repacks the rest
    # ------------------------------------------------------------------
    MEASUREMENT_COLUMNS = 3  # was 2 - the number button (stretch=1, flexible) shrinks to fit; the bin button (fixed minimum width) stays the same size either way
    MEASUREMENT_ROW_HEIGHT = 29  # a MeasurementRowWidget's real, settled height (see _resize_measurements_scroll_area)

    def _relayout_measurements(self):
        """Detach every row from the grid and re-add them in list order with
        fresh #N numbering - used after adding or deleting, so a delete in
        the middle closes the gap and everything (including Add measurement
        below it) shifts up/left instead of leaving a hole."""
        for i in reversed(range(self.measurements_layout.count())):
            self.measurements_layout.takeAt(i)
        for i, row in enumerate(self.rows):
            row.set_index(i + 1)
            self.measurements_layout.addWidget(row, i // self.MEASUREMENT_COLUMNS, i % self.MEASUREMENT_COLUMNS)
        # deferred, not called directly here: right after addWidget(), Qt
        # hasn't actually laid the new row out yet, and forcing that layout
        # pass to happen early (tried it) just made the row itself render
        # squashed instead - waiting for Qt's own next event-loop pass to
        # do it naturally is what actually gets a correctly-sized row AND
        # a correctly-repositioned 'Add measurement' below it
        QTimer.singleShot(0, self._resize_measurements_scroll_area)

    def _resize_measurements_scroll_area(self):
        """The scroll area's own height needs to actually grow with the
        number of rows (1 row, then 2, then 3...) rather than sitting at a
        fixed size from the start - a scrollbar should only appear once
        there are more than 1 row (2 measurements) to show. Relying on
        QScrollArea's automatic sizeHint-from-content wasn't doing this
        reliably, so this computes and sets the height directly instead.
        Uses a fixed, known row height rather than querying the newest
        row's sizeHint() - that returns stale data (e.g. 22px instead of
        the real 29px) when read immediately after addWidget(), before Qt
        has actually laid the new widget out, which was causing the first
        row to visibly overlap 'Add measurement' below it and the
        scrollbar's appearance to be off by one measurement."""
        max_visible_rows = 1  # was 4 (8 measurements) - a scrollbar should now appear once there are more than 2 measurements (1 row) to show
        n_rows = -(-len(self.rows) // self.MEASUREMENT_COLUMNS) if self.rows else 0  # ceil division
        row_height = self.MEASUREMENT_ROW_HEIGHT
        spacing = self.measurements_layout.spacing()
        visible_rows = min(n_rows, max_visible_rows)
        content_h = visible_rows * row_height + max(0, visible_rows - 1) * spacing
        self.measurements_scroll.setFixedHeight(content_h)
        self.measurements_scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarAsNeeded if n_rows > max_visible_rows else Qt.ScrollBarAlwaysOff)
        # QGridLayout doesn't seem to register a row's height contribution
        # to its own sizeHint until *both* columns in that row are filled -
        # left to its own devices, that made the scroll area's scrollable
        # range lag a full measurement behind whenever a new row had just
        # been started with only its first (odd-numbered) item so far.
        # Setting the content widget's real full height explicitly (not
        # capped at 4 rows, unlike the scroll area itself above) sidesteps
        # that lag entirely.
        full_h = n_rows * row_height + max(0, n_rows - 1) * spacing
        self.measurements_scroll.widget().setMinimumHeight(full_h)

    def _scroll_measurements_to_bottom(self):
        # the scroll area's scrollbar range doesn't update until after the
        # layout pass this row-add triggers, so this has to run one event
        # loop turn later, not immediately
        QTimer.singleShot(0, lambda: self.measurements_scroll.verticalScrollBar().setValue(
            self.measurements_scroll.verticalScrollBar().maximum()))

    def _add_measurement(self):
        dialog = MeasurementConfigDialog(self.widget)
        if dialog.exec() != QDialog.Accepted:
            return
        cfg = dialog.get_config()
        self.measurements.append(cfg)
        row = MeasurementRowWidget(len(self.measurements), cfg, self._edit_measurement, self._delete_measurement)
        self.rows.append(row)
        self._relayout_measurements()
        self._scroll_measurements_to_bottom()

    def _delete_measurement(self, row_widget):
        idx = self.rows.index(row_widget)
        del self.measurements[idx]
        del self.rows[idx]
        row_widget.setParent(None)
        row_widget.deleteLater()
        self._relayout_measurements()

    def _edit_measurement(self, row_widget):
        idx = self.rows.index(row_widget)
        dialog = MeasurementConfigDialog(self.widget, config=self.measurements[idx])
        if dialog.exec() != QDialog.Accepted:
            return
        cfg = dialog.get_config()
        self.measurements[idx] = cfg
        row_widget.config = cfg
        row_widget.name_btn.setToolTip(f"Measurement {row_widget.index}: {cfg.label()}")

    # ------------------------------------------------------------------
    # Start / pause / stop
    # ------------------------------------------------------------------
    def _on_start_pause_clicked(self):
        if not self._running:
            self._start_sequence()
        else:
            # toggle pause / resume
            if self._pause_event.is_set():
                self._pause_event.clear()
                self.start_btn.setText("Pause Sequence")
            else:
                self._pause_event.set()
                self.start_btn.setText("Resume Sequence")

    def _start_sequence(self):
        if not self.save_folder:
            QMessageBox.warning(self.widget, "No save folder", "Please set a save folder before starting.")
            return
        if not self.measurements:
            QMessageBox.warning(self.widget, "No measurements", "Add at least one measurement before starting.")
            return
        if not self.rois:
            box = QMessageBox(self.widget)
            box.setIcon(QMessageBox.Question)
            box.setWindowTitle("No ROI set")
            box.setText(
                "No ROI has been drawn yet, so there will be no mean-value plot.\n\n"
                "You can quit and draw one first (e.g. from a single acquisition), "
                "or continue and draw one once the sequence is running."
            )
            quit_btn = box.addButton("Quit", QMessageBox.RejectRole)
            continue_btn = box.addButton("Continue", QMessageBox.AcceptRole)
            box.setDefaultButton(continue_btn)
            box.exec()
            if box.clickedButton() is quit_btn:
                return

        plot_mode = self._choose_plot_handling()
        if plot_mode is None:  # cancelled - nothing has been touched yet
            return
        continuing = plot_mode == "continue"
        folder_key = os.path.normcase(os.path.normpath(os.path.abspath(self.save_folder)))
        # Continuing, and saving where the previous sequence saved: the new
        # one's FILES carry on from the old one's too (stage-folder numbering,
        # the whole-run stacks and tables) - otherwise it would start over at
        # 0000 and overwrite the first sequence's own folders. Saving
        # somewhere else, the new files simply start fresh there.
        keep_files = continuing and folder_key == self._last_run_folder
        # a timeline to continue only exists if the value plots actually hold
        # one - rate points from single acquisitions alone don't
        keep_timeline = continuing and self._sequence_start_monotonic is not None and self._value_plots_have_data()
        self._last_run_folder = folder_key

        self._stop_event.clear()
        self._pause_event.clear()
        self._running = True
        self._disable_manual_light_controls(True)
        self.start_btn.setText("Pause Sequence")
        self.stop_btn.setEnabled(True)
        self.add_measurement_btn.setEnabled(False)

        if keep_timeline:
            # the same time axis (and unit) as before: elapsed time keeps
            # counting from the FIRST sequence's start, so the new points
            # follow on from the last ones - the time in between simply shows
            # as the gap it was, like a long pause within one sequence
            pass
        else:
            # fresh timeline for the ROI vs. time plots (the ROI shapes themselves stay)
            self.time_unit = self._determine_time_unit()
            self.lifetime_ts_canvas.reset(self.time_unit)
            self.o2_ts_canvas.reset(self.time_unit)
            self._sequence_start_monotonic = time.monotonic()
            self._sequence_history.clear()
        if not continuing:
            # the rate plots too - they were left showing the previous run
            # while the value plots above were emptied
            self._reset_rate_canvases()
            self._rate_epoch_first_number = self.main.measurement_counter + 1
        if not keep_files:
            self._stage_save_counter = 0  # global, ever-increasing prefix for each stage's save folder name (see _run_stage) - light/dark cycle folder names alone don't sort into true chronological order (e.g. "DarkCycle" < "LightCycle" alphabetically regardless of which actually ran first), so a plain numeric prefix is what makes importing this sequence back in later able to recover the real order
        self._sim_tau_state = 65.0  # --simulate mode: fresh run starts fully "dark"/unquenched
        self._sim_ramp_active = False
        if not keep_files:
            self._sequence_lifetime_images = []
            self._sequence_o2_images = []
            self._sequence_lifetime_rate_images = []
            self._sequence_o2_rate_images = []
            self._run_measurement_numbers = {}
            self._run_stage_registry = []
            self._run_acq_index = {}
            self._run_plot_csv_rows = []  # one row per (ROI, acquisition) of THIS run, for the combined plot-data CSV - see _csv_rows_for_acquisition
            self._previous_sequence_rld = None
        self._current_light_intensity = 0  # actual, physical actinic intensity right now (permille) - starts off/dark by default; _run_stage compares each stage's own required target (off, or on at a specific intensity) against this to decide whether a real transition is needed. Tracks the specific intensity, not just on/off, so two consecutive light stages at different intensities (no intervening dark stage) still trigger a real transition between them.
        if not keep_files:
            self._light_transition_log = []  # every actual light transition this sequence: {"is_on", "intensity", "elapsed_s" (matching the plots' own time reference, t=0 at sequence start), "time_ns" (absolute, matching timestamps.txt)} - written to light_transitions.txt at the end of the run (see _run_stage and _run_sequence)
        self._save_queue = queue.Queue()
        self._save_worker_thread = threading.Thread(target=self._save_worker_loop, daemon=True)
        self._save_worker_thread.start()

        if self.save_o2_ckb.isChecked():
            calib = self.main.get_calib_params_snapshot()
            if calib is not None:
                try:
                    self.main.export_calibration_info(os.path.join(self.save_folder, "calibration_info.json"))
                except Exception as e:
                    print(f"Could not write calibration_info.json: {e}")

        if self.save_roi_ckb.isChecked():
            # saved immediately, not just at the end (see the finally: block
            # in _run_sequence) - a long sequence that gets cut off partway
            # through (stopped, crashed, power lost) still leaves its image
            # data readable this way, rather than leaving it stranded
            # without the ROI(s) needed to make sense of it. _on_roi_added
            # and _delete_latest_roi re-save on every subsequent change
            # while running, for the same reason.
            self._save_rois()

        self._live = None
        self.status_lbl.setMinimumHeight(2 * self.status_lbl.fontMetrics().lineSpacing() + 4)  # room for the usual two lines, so the line and the buttons beside it don't jump about
        self.acq_minus_btn.setVisible(True)
        self.acq_plus_btn.setVisible(True)
        self._refresh_live_status()
        self._live_timer.start()

        self._worker_thread = threading.Thread(target=self._run_sequence, daemon=True)
        self._worker_thread.start()

    def _determine_time_unit(self):
        """Use the interval unit of the first enabled stage of the first
        queued measurement for the whole run's time axis, converting every
        other elapsed time into that unit."""
        cfg = self.measurements[0]
        first_stage = cfg.order[0]
        if first_stage == "light" and not cfg.light_on:
            first_stage = "dark"
        elif first_stage == "dark" and not cfg.dark_on:
            first_stage = "light"
        return cfg.light_interval_unit if first_stage == "light" else cfg.dark_interval_unit

    # ------------------------------------------------------------------
    # The running stage, live: status line with countdown, and the + / -
    # buttons that change how many acquisitions it has
    # ------------------------------------------------------------------
    MAX_ACQUISITIONS_PER_STAGE = 100000  # the same ceiling the Number-of-acquisitions boxes in the measurement setup have

    def _live_begin_stage(self, label, total):
        """The acquisition thread: a new stage starts - `total` acquisitions
        planned, none done yet."""
        with self._live_lock:
            self._live = {"label": label, "total": int(total), "done": 0, "due": None,
                          "acquiring": False, "closing": False}

    def _live_update(self, **fields):
        """The acquisition thread: record progress (done, due = the
        time.monotonic() moment of the next acquisition, acquiring, closing)."""
        with self._live_lock:
            if self._live is not None:
                self._live.update(fields)

    def _live_continue(self, number):
        """The acquisition thread, before each acquisition: is there still an
        acquisition number `number` to take in this stage? Looks at the CURRENT
        total, which the + / - buttons may have changed. When the answer is
        no, the stage is marked closed in the same step, so a button press
        can't slip in between the decision to stop and the stage actually
        ending - and be accepted, but ignored."""
        with self._live_lock:
            live = self._live
            if live is None:
                return False
            if number <= live["total"]:
                return True
            live["closing"] = True
            live["due"] = None
            live["acquiring"] = False
            return False

    def _live_adjust_total(self, delta):
        """The GUI thread: add (delta=+1) or remove (-1) an acquisition in the
        stage that's running. Returns True if it was done. Adding is always
        possible while the stage is open (up to MAX_ACQUISITIONS_PER_STAGE).
        Removing is not possible once the acquisition that would go has
        started: acquisition done+1 is the one counting down (or being
        taken) right now, so the total can't drop below that. E.g. with 5
        planned and the 4th done, the 5th's countdown is running - removing
        is refused; with the 3rd done it's allowed (the 4th is the one
        counting down, and stays)."""
        with self._live_lock:
            live = self._live
            if live is None or live["closing"]:
                return False
            new_total = live["total"] + delta
            if new_total < live["done"] + 1 or new_total > self.MAX_ACQUISITIONS_PER_STAGE:
                return False
            live["total"] = new_total
            return True

    def _on_adjust_acquisitions_clicked(self, delta):
        self._live_adjust_total(delta)
        self._refresh_live_status()

    @staticmethod
    def _format_countdown(seconds):
        """A countdown for the status line, in whole units, rounded UP (so it
        reads 1 s, never 0, until the acquisition actually starts): seconds
        while 60 s or less remain, minutes while up to 60 min remain, hours
        beyond that - e.g. 45 s, 2 min (anywhere from 60 s to 2 min away),
        60 min, then 2 h. It switches down a unit the moment the time left
        fits in it."""
        whole = int(math.ceil(max(0.0, seconds)))
        if whole <= 60:
            return f"{whole} s"
        if whole <= 3600:
            return f"{int(math.ceil(whole / 60.0))} min"
        return f"{int(math.ceil(whole / 3600.0))} h"

    def _live_status_text(self, live):
        """The status line for a snapshot of the live stage."""
        label, done, total = live["label"], live["done"], live["total"]
        noun = "acquisition" if total == 1 else "acquisitions"
        if live["closing"]:
            return f"{label}: all {total} {noun} done"
        if live["acquiring"]:
            return f"{label}: acquiring {done + 1}/{total}..."
        text = f"{label}: {done}/{total} {noun} done"
        if self._pause_event.is_set():
            return text + " - paused"
        if live["due"] is not None:
            text += f" - next in {self._format_countdown(live['due'] - time.monotonic())}"
        return text

    def _refresh_live_status(self):
        """The GUI thread (every 100 ms while a sequence runs, and straight
        after a button press): the status line with its live countdown, and
        which of - / + can be used right now."""
        with self._live_lock:
            live = dict(self._live) if self._live is not None else None
        can_add = can_remove = False
        if live is not None:
            text = self._live_status_text(live)
            if text != self.status_lbl.text():
                self.status_lbl.setText(text)
            if not live["closing"]:
                can_add = live["total"] < self.MAX_ACQUISITIONS_PER_STAGE
                can_remove = live["total"] >= live["done"] + 2
        self.acq_plus_btn.setEnabled(can_add)
        self.acq_minus_btn.setEnabled(can_remove)
        self.acq_minus_btn.setToolTip(
            "Remove an acquisition from the sequence" if can_remove or live is None
            else "Can't remove one: the next acquisition's countdown has already started")

    def _value_plots_have_data(self):
        """Whether the two value-vs-time plots hold any points."""
        return any(len(v["t"]) > 0 for c in (self.lifetime_ts_canvas, self.o2_ts_canvas) for v in c.series.values())

    def _plots_have_data(self):
        """Whether any of the four plots (lifetime/O2, and their rates) holds any points."""
        canvases = (self.lifetime_ts_canvas, self.o2_ts_canvas, self.lifetime_rate_ts_canvas, self.o2_rate_ts_canvas)
        return any(len(v["t"]) > 0 for c in canvases for v in c.series.values())

    def _choose_plot_handling(self):
        """Asked when a sequence is started while the plots already show
        data. Returns "clear" (start the plots fresh - all four of them),
        "continue" (the new points follow on from the last ones, on the
        same axes, as if it were the same sequence) or None (the user
        cancelled - don't start). With nothing on the plots there is
        nothing to ask: "clear". Imported data on the plots can't be
        continued by a live sequence, so that's "clear" too."""
        if not self._plots_have_data() or self._imported_mode:
            return "clear"
        box = QMessageBox(self.widget)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("Plots from before")
        box.setText("The plots still show data from before.\n\nClear them for this sequence, or continue where they left off?")
        box.setInformativeText(
            "Clear plots: start fresh - all the plots are emptied and time starts at 0.\n\n"
            "Continue: the new points join the last ones on the same time axis, as if this were "
            "a continuation of the same sequence. If you save into the same folder as before, the "
            "files continue too (stage numbering, whole-run stacks and tables) instead of replacing "
            "the earlier ones."
        )
        clear_btn = box.addButton("Clear plots", QMessageBox.DestructiveRole)
        continue_btn = box.addButton("Continue", QMessageBox.AcceptRole)
        cancel_btn = box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(continue_btn)  # the one that can't lose anything
        box.setEscapeButton(cancel_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is clear_btn:
            return "clear"
        if clicked is continue_btn:
            return "continue"
        return None

    def _on_stop_clicked(self):
        self._stop_event.set()
        self._pause_event.clear()

    # ------------------------------------------------------------------
    # Signal handlers (run on the GUI thread)
    # ------------------------------------------------------------------
    def _on_status_update_gui(self, message):
        self.status_lbl.setText(message)

    def _on_acquisition_error_gui(self, message):
        QMessageBox.warning(self.widget, "Acquisition error", message)

    def _on_sequence_finished_gui(self, message):
        self._running = False
        self._live_timer.stop()
        with self._live_lock:
            self._live = None
        self.acq_minus_btn.setVisible(False)
        self.acq_plus_btn.setVisible(False)
        self.status_lbl.setMinimumHeight(0)
        self.start_btn.setText("Start Sequence")
        self.stop_btn.setEnabled(False)
        self._disable_manual_light_controls(False)
        self.add_measurement_btn.setEnabled(True)
        self.status_lbl.setText(message)
        # definitive write of the combined plot-data CSV: every acquisition's
        # measurement_acquired signal was queued ahead of this one, so by
        # now each has been through add_measurement() and has its number
        self._write_combined_plot_csv(self.save_folder, self._run_plot_csv_rows)

    def _on_measurement_acquired_gui(self, payload):
        rld = payload["rld"]
        elapsed_s = payload["elapsed_s"]
        folder = payload["folder"]
        # every PRTL acquisition becomes a selectable measurement on the
        # Single Acquisition / Calibration tabs too - no copy, the same RLD
        # instance is just referenced there as well. jump=False so a
        # background PRTL run never yanks the combo boxes away from
        # whatever the user is currently browsing on those tabs.
        self.main.add_measurement(rld, "PRTL", jump=False)
        self._run_measurement_numbers[rld.start_time_ns] = rld.measurement_number
        # folder comes from the signal payload (captured synchronously on
        # the worker thread at the moment of this acquisition), not read
        # from self._current_stage_folder here - by the time this GUI-thread
        # slot runs (queued), the worker thread could already have moved on
        # to the next stage and overwritten that shared attribute, silently
        # mis-filing this acquisition under the wrong subfolder.
        self._sequence_history.append({"rld": rld, "elapsed_s": elapsed_s, "folder": folder})
        self.update_display(rld, contributes_to_timeseries=True, elapsed_s=elapsed_s)
        self._add_missing_file_rows(rld, elapsed_s)
        self._maybe_save_plots()

    def _add_missing_file_rows(self, rld, elapsed_s):
        """update_display() has just plotted this acquisition for every ROI
        that exists NOW. The save thread, though, works through its queue a
        little behind and may already have done this very acquisition - back
        when a ROI drawn since didn't exist yet. Then the plots have a point
        for that ROI and the saved files would not. This adds the rows the
        files are missing for it (every ROI that has no row yet for this
        acquisition) and rewrites them. If the save thread simply hasn't
        reached this acquisition yet there's nothing to do: it will see every
        ROI that exists by then."""
        if not self.save_plot_data_ckb.isChecked() or not self.rois or rld.average_lifetime is None:
            return
        info = self._run_acq_index.get(rld.start_time_ns)
        if info is None:
            return
        _, plot_rows, row_keys, acq = info
        lifetime_img = rld.average_lifetime
        if lifetime_img.ndim == 3 and lifetime_img.shape[2] == 3:
            lifetime_img = lifetime_img[:, :, 0]
        t_file = seconds_to_unit(elapsed_s, self.time_unit)
        missing = [roi for roi in list(self.rois) if (acq, roi.id) not in row_keys]
        if not missing:
            return
        for roi in missing:
            mask = roi.mask(lifetime_img.shape)
            row_keys.add((acq, roi.id))
            plot_rows.append({"t": t_file, "acq": acq, "roi_id": roi.id,
                              "lifetime_mean": float(np.nanmean(lifetime_img[mask])) if mask.any() else float("nan"),
                              "lifetime_std": float(np.nanstd(lifetime_img[mask])) if mask.any() else float("nan")})
        # the combined file's rows for this acquisition: whichever ROIs it lacks one for
        have = {r["roi_id"] for r in list(self._run_plot_csv_rows) if r.get("start_ns") == rld.start_time_ns}
        previous = self._sequence_history[-2]["rld"] if len(self._sequence_history) >= 2 else None
        self._run_plot_csv_rows.extend(r for r in self._csv_rows_for_acquisition(rld, previous, t_file) if r["roi_id"] not in have)
        self._rewrite_saved_plot_data()

    def backfill_o2_from_new_calibration(self):
        """Called whenever the active calibration changes (see
        MainWindow.apply_calibration_params). Always refreshes both O2
        plots' own y-axis labels to the calibration's current unit first
        (e.g. "pO2 (% Air Sat)") - previously hardcoded to "pO2 (hPa)"
        regardless of what unit the calibration was actually done in, so
        switching a plot to O2 could show a unit that had nothing to do
        with the calibration on screen.
        If there's at least one ROI, retroactively recomputes O2 mean/std
        for every still-available measurement and rebuilds both O2 plots
        from that - covering BOTH the live session's cached history
        (self._sequence_history, capped at MAX_MEASUREMENTS_CACHE) AND any
        imported data (self._imported_rlds), previously only the former:
        importing lifetime files and only setting up (or changing) a
        calibration afterwards left the O2 plots' data stale (or entirely
        unpopulated), even once the labels themselves were correct.
        This only ever touches the GUI thread - it never reaches into the
        acquisition worker thread, so it can't delay or interfere with a
        sequence that's still actively running; acquisition timing stays
        untouched."""
        self.o2_ts_canvas.ylabel = f"pO2 ({self.main.po2_unit_label})"
        self.o2_rate_ts_canvas.ylabel = f"\u0394pO2/\u0394t ({self.main.po2_unit_label}/s)"
        # auto-ranges the O2 image's own contrast sliders to [0, 100%-air-
        # sat-equivalent] for whatever unit the calibration is currently
        # in, rather than leaving them at some arbitrary previous range
        # (or the fixed 0-250 default) that may have nothing to do with
        # the data this calibration actually produces
        full_scale = PO2_100_PERCENT_AIR_SAT.get(self.main.po2_unit_label)
        if full_scale is not None:
            self.o2_vmin_ctrl.set_value(0.0)
            self.o2_vmax_ctrl.set_value(full_scale)
        calib = self.main.get_calib_params_snapshot()
        if calib is None or not self.rois:
            self.o2_ts_canvas._apply_tight_layout()
            self.o2_ts_canvas.draw()
            return
        if self._imported_mode:
            history = None  # imported data doesn't have a "sequence" folder/elapsed_s structure - handled via _backfill_roi_imported below instead
        else:
            history = self._sequence_history
        # neither a running/finished sequence's own history nor imported
        # data - e.g. Single Acquisition measurements, or PRTLS
        # measurements taken before any ROI/calibration existed. Falls
        # back to self.main.rld_list directly (same cache the history
        # slider browses) rather than leaving the O2 plots - and the
        # _backfill_rate_plot() call at the very end of this method, which
        # an early return here used to skip entirely - stale or empty.
        # Same idea as _backfill_roi_from_rld_list, just for every current
        # ROI at once instead of a single newly-added one.
        use_rld_list_fallback = not history and not self._imported_mode and bool(self.main.plot_history())
        if not history and not self._imported_mode and not use_rld_list_fallback:
            self.o2_ts_canvas._apply_tight_layout()
            self.o2_ts_canvas.draw()
            return
        self.o2_ts_canvas.reset(self.time_unit)
        if history:
            for entry in history:
                rld = entry["rld"]
                elapsed_s = entry["elapsed_s"]
                folder = entry.get("folder")
                lifetime_img = rld.average_lifetime
                if lifetime_img is None:
                    continue
                if lifetime_img.ndim == 3 and lifetime_img.shape[2] == 3:
                    lifetime_img = lifetime_img[:, :, 0]
                t_val = self._value_plot_x(rld, elapsed_s)
                for i, roi in enumerate(self.rois):
                    mask = roi.mask(lifetime_img.shape)
                    o2_mean, o2_std = self._roi_o2_mean_std(lifetime_img, mask, calib)
                    self.o2_ts_canvas.add_point(roi.id, i, t_val, o2_mean, self.time_unit, std_value=o2_std, redraw=False)
        if self._imported_mode:
            first_ts = next((r.start_time_ns for r in self._imported_rlds if r.start_time_ns), None)
            for i, rld in enumerate(self._imported_rlds):
                lifetime_img = rld.average_lifetime
                if lifetime_img is None:
                    continue
                if lifetime_img.ndim == 3 and lifetime_img.shape[2] == 3:
                    lifetime_img = lifetime_img[:, :, 0]
                if first_ts is not None and rld.start_time_ns:
                    elapsed_s = (rld.start_time_ns - first_ts) / 1e9
                else:
                    elapsed_s = float(i)
                t_val = self._value_plot_x(rld, elapsed_s)
                for roi_idx, roi in enumerate(self.rois):
                    mask = roi.mask(lifetime_img.shape)
                    o2_mean, o2_std = self._roi_o2_mean_std(lifetime_img, mask, calib)
                    self.o2_ts_canvas.add_point(roi.id, roi_idx, t_val, o2_mean, self.time_unit, std_value=o2_std, redraw=False)
        if use_rld_list_fallback:
            rld_list = self.main.plot_history()  # includes measurements already evicted from the cache - see MainWindow.plot_history
            first_ts = next((r.start_time_ns for r in rld_list if r.start_time_ns), None)
            for i, rld in enumerate(rld_list):
                lifetime_img = rld.average_lifetime
                if lifetime_img is None:
                    continue
                if lifetime_img.ndim == 3 and lifetime_img.shape[2] == 3:
                    lifetime_img = lifetime_img[:, :, 0]
                if first_ts is not None and rld.start_time_ns:
                    elapsed_s = (rld.start_time_ns - first_ts) / 1e9
                else:
                    elapsed_s = float(i)
                t_val = self._value_plot_x(rld, elapsed_s)
                for roi_idx, roi in enumerate(self.rois):
                    mask = roi.mask(lifetime_img.shape)
                    o2_mean, o2_std = self._roi_o2_mean_std(lifetime_img, mask, calib)
                    self.o2_ts_canvas.add_point(roi.id, roi_idx, t_val, o2_mean, self.time_unit, std_value=o2_std, redraw=False)
        self.o2_ts_canvas.redraw_now()
        if self.save_plot_data_ckb.isChecked():
            self._maybe_save_plots()  # PNG overview only - see its own docstring
            # The saved CSVs are rewritten from the numbers kept for the WHOLE
            # run (see _run_stage_registry), not rebuilt from the history above:
            # that is capped at MAX_MEASUREMENTS_CACHE, and rewriting a file
            # from it replaced a long cycle's file with only its last 30 rows.
            self._rewrite_saved_plot_data()
        self._backfill_rate_plot()  # the rate-vs-measurement O2 plot's own data depends on calibration too

    def _maybe_save_plots(self):
        """PNG overview plots only (the whole cumulative sequence so far) -
        written to the root save folder after every acquisition. The actual
        data (CSV) is written per-subfolder instead - see
        _write_stage_plot_data, called once each stage/subfolder finishes."""
        if not self.save_folder or not self.save_plot_data_ckb.isChecked():
            return
        try:
            self.lifetime_ts_canvas.fig.savefig(
                os.path.join(self.save_folder, "lifetime_vs_time_plot.png"),
                facecolor=self.lifetime_ts_canvas.fig.get_facecolor())
        except Exception as e:
            print(f"Could not save lifetime plot: {e}")
        # O2 only once a calibration is active - without one there's no O2 data to save
        if self.main.get_calib_params_snapshot() is not None:
            try:
                self.o2_ts_canvas.fig.savefig(
                    os.path.join(self.save_folder, "o2_vs_time_plot.png"),
                    facecolor=self.o2_ts_canvas.fig.get_facecolor())
            except Exception as e:
                print(f"Could not save O2 plot: {e}")

    def _row_with_current_o2(self, row, calib):
        """A copy of one plot row with its O2 mean/std worked out from its own
        lifetime mean/std and `calib` (see _write_stage_plot_data)."""
        if "lifetime_mean" not in row:
            return row
        out = dict(row)
        out["o2_mean"], out["o2_std"] = self._o2_from_lifetime_stats(row["lifetime_mean"], row["lifetime_std"], calib)
        return out

    def _rewrite_saved_plot_data(self):
        """Writes every saved plot-data file of the run again - each stage's
        own CSVs and the combined one - from the numbers kept for the whole
        run. Called when something that changes them happens after rows were
        made: a calibration change or a ROI back-filled onto earlier
        measurements."""
        if not self.save_plot_data_ckb.isChecked():
            return
        for stage_folder, plot_rows in list(self._run_stage_registry):
            self._write_stage_plot_data(stage_folder, rows=list(plot_rows))
        self._write_combined_plot_csv(self.save_folder, self._run_plot_csv_rows)

    def _write_stage_plot_data(self, folder, rows):
        """Writes the (time, per-ROI mean, per-ROI std) data measured
        during ONE stage/subfolder - lifetime_vs_time_data.csv always, plus
        o2_vs_time_data.csv too if any row has O2 data - into that
        subfolder specifically (not the root), so each measurement's data
        lives alongside its own images. `rows` is the stage's own
        stage_acc["plot_rows"] (see _run_stage) for the normal case; the
        retroactive O2 backfill passes a different (regrouped-by-folder)
        list instead."""
        if not self.save_plot_data_ckb.isChecked():
            return
        if not rows:
            return
        try:
            os.makedirs(folder, exist_ok=True)
        except Exception:
            pass
        # O2 is DERIVED from each row's stored ROI mean/std lifetime, with the
        # calibration that is current now - never taken from whatever it was
        # when the row was made. (A calibration set or changed part-way
        # through, or after, the run therefore gives every row its O2, and
        # the file never depends on how many measurements are still in
        # memory.) Without a calibration the rows are left as they are.
        calib = self.main.get_calib_params_snapshot()
        if calib is not None:
            rows = [self._row_with_current_o2(r, calib) for r in rows]
        roi_ids = sorted(set(r["roi_id"] for r in rows))
        n_rois = len(roi_ids)
        # Group by acquisition - by each row's own acquisition id when they
        # have one (the live path always does: see _accumulate_stage_plot_row),
        # NOT by matching the t-value (two acquisitions close together can
        # round to the exact same displayed t, especially in a coarse time
        # unit like hours, and would collide) and NOT by counting rows (that
        # assumes every acquisition has one row per ROI, which stops being
        # true the moment a ROI is drawn or deleted mid-stage - rows of
        # different acquisitions were then merged, silently dropping values).
        # Rows without an id (the retroactive O2 backfill's, which always
        # has every current ROI for every acquisition) are grouped the old
        # way: every n_rois consecutive rows = one timepoint.
        if rows and all("acq" in r for r in rows):
            by_acq = {}
            for r in rows:
                by_acq.setdefault(r["acq"], []).append(r)
            acquisitions = [by_acq[k] for k in sorted(by_acq)]
        else:
            acquisitions = [rows[i:i + n_rois] for i in range(0, len(rows), n_rois)] if n_rois else []

        def _write_one(filename, mean_key, std_key, value_label):
            if not any(mean_key in r for r in rows):
                return
            header = [f"t_{self.time_unit}"]
            for roi_id in roi_ids:
                header += [f"ROI{roi_id}_mean_{value_label}", f"ROI{roi_id}_std_{value_label}"]
            # Tab-delimited, not comma - a comma-delimited file opens as a
            # single column in Excel under some regional settings (where
            # Excel expects semicolons and treats comma as the decimal
            # separator instead); tab is read correctly regardless of
            # locale. prtl_analysis.py's own reader for this exact format
            # (_parse_csv) expects the same delimiter - both were updated together.
            lines = ["\t".join(header)]
            for acq_rows in acquisitions:
                by_roi = {r["roi_id"]: r for r in acq_rows}
                t = acq_rows[0]["t"] if acq_rows else 0.0
                row_out = [f"{t:g}"]
                for roi_id in roi_ids:
                    entry = by_roi.get(roi_id, {})
                    mean_v = entry.get(mean_key)
                    std_v = entry.get(std_key)
                    row_out.append(f"{mean_v:g}" if mean_v is not None else "")
                    row_out.append(f"{std_v:g}" if std_v is not None else "")
                lines.append("\t".join(row_out))
            with self._csv_write_lock:
                try:
                    with open(os.path.join(folder, filename), "w") as f:
                        f.write("\n".join(lines) + "\n")
                except Exception as e:
                    print(f"Could not write {filename} in {folder}: {e}")

        _write_one("lifetime_vs_time_data.csv", "lifetime_mean", "lifetime_std", "lifetime")
        _write_one("o2_vs_time_data.csv", "o2_mean", "o2_std", "pO2")

    # ------------------------------------------------------------------
    # Image display (lifetime + O2) - callable from either the Single
    # Acquisition tab (GUI thread, contributes_to_timeseries=False) or via
    # the measurement_acquired signal (also GUI thread by the time this runs).
    # ------------------------------------------------------------------
    def update_display(self, rld, contributes_to_timeseries=False, elapsed_s=None, is_new_acquisition=True):
        """is_new_acquisition distinguishes an actual new measurement
        (Single Acquisition's button, PRTL's own loop - these should count
        toward Rate's previous-image tracking) from every other reason this
        gets called: showing whatever was already there at construction
        time, a calibration change re-rendering the same image, loading a
        file from disk, or browsing to a past measurement via the "Select
        measurement" dropdown. None of those are a real new acquisition,
        and letting any of them feed Rate's tracking was making Rate appear
        after what looked to the user like only a single acquisition."""
        self._sync_history_slider_count()
        if rld is None or rld.average_lifetime is None:
            self.lifetime_canvas.set_image(None, placeholder_text="No lifetime image")
            self.rate_canvas.set_image(None, placeholder_text="No lifetime image")
            for p in self._image_popouts:
                p["canvas"].set_image(None, placeholder_text="No lifetime image")
            return

        # the slider still jumps to reflect whichever rld actually ends up
        # on screen (so scrubbing continues to make sense positionally),
        # but the image title itself no longer depends on this - see
        # left_displayed_measurement_number below and _left_image_title.
        try:
            actual_index = self.main.rld_list.index(rld) + 1
            if self.lifetime_history_slider.value() != actual_index:
                self.lifetime_history_slider.set_value(actual_index, block_signal=True)
        except ValueError:
            pass  # this rld isn't (or isn't yet) in rld_list - nothing to sync to

        # the title reads this rld's own stable measurement_number
        # directly (see _left_image_title) - not a slider position or list
        # index, both of which shift every time the memory cache evicts an
        # old entry from the front. That drift was the actual root cause
        # of the title's number going stale/wrong over a long session.
        self.left_displayed_measurement_number = rld.measurement_number

        lifetime_img = rld.average_lifetime
        if lifetime_img.ndim == 3 and lifetime_img.shape[2] == 3:
            lifetime_img = lifetime_img[:, :, 0]
        self._last_lifetime_img = lifetime_img

        calib_params = self.main.get_calib_params_snapshot()
        o2_img = None
        if calib_params is not None:
            o2_img = self.main.two_site_pO2_from_tau(lifetime_img, calib_params["tau0"], calib_params["Ksv1"], calib_params["f1"], calib_params["Ksv2"])
        self._last_o2_img = o2_img

        # auto-switch the left image to O2 the first time a calibration
        # becomes available - but never while a sequence is actively
        # running (a mid-run switch could be confusing/disruptive), never
        # once the user has touched the dropdown themselves, and never for
        # a call that isn't a genuine new acquisition. That last one
        # matters: a calibration change re-renders whatever's currently on
        # screen (see MainWindow.apply_calibration_params) purely to
        # refresh its O2 values - if the user was deliberately browsing an
        # older measurement in Lifetime mode at that moment, this auto-
        # switch firing here would silently flip them into O2 mode without
        # them having touched anything on this tab at all.
        if o2_img is not None and not self._auto_switched_to_o2_once and not self._running and is_new_acquisition:
            self.left_image_mode = "o2"
            self._auto_switched_to_o2_once = True
            self.left_image_type_cb.blockSignals(True)
            self.left_image_type_cb.setCurrentText("O2")
            self.left_image_type_cb.blockSignals(False)
            self.lifetime_contrast_widget.setVisible(False)
            self.o2_contrast_widget.setVisible(True)

        self._redisplay_left_image()

        if not is_new_acquisition:
            # not a real acquisition - leave the Rate image and its
            # previous-image tracking completely untouched, whatever they
            # currently show/hold
            return

        # rate: auto-switch to O2 the first time calibration exists, same
        # rule as the left image (never mid-sequence, never once the user
        # has picked a mode themselves)
        if o2_img is not None and not self._auto_switched_rate_to_o2_once and not self._running:
            self.rate_image_mode = "o2"
            self._auto_switched_rate_to_o2_once = True
            self.rate_image_type_cb.blockSignals(True)
            self.rate_image_type_cb.setCurrentText("O2")
            self.rate_image_type_cb.blockSignals(False)
            self._rate_colorbar_auto_ranged = False  # switching what rate means - the old auto-range doesn't apply to the new one

        # Rate's minuend auto-advances to this newest measurement, keeping
        # whatever offset the user last set for the subtrahend (e.g. if
        # they set Rate to always subtract "2 measurements back", new
        # acquisitions keep doing that rather than snapping back to "just
        # the immediately previous one").
        n = len(self.main.rld_list)
        if n >= 2:
            new_minuend = n
            new_subtrahend = max(1, min(new_minuend - 1, new_minuend - self._rate_offset))
            self.rate_minuend_index = new_minuend
            self.rate_subtrahend_index = new_subtrahend
            self.rate_history_slider.set_value(new_minuend, block_signal=True)
            self.rate_subtract_slider.set_count(max(1, new_minuend - 1))
            self.rate_subtract_slider.set_value(new_subtrahend, block_signal=True)
        self._recompute_and_display_rate()
        self._backfill_rate_plot()  # a new acquisition means a new consecutive pair to add to the rate-vs-measurement plot

        if contributes_to_timeseries and self.rois:
            t_val = self._value_plot_x(rld, elapsed_s if elapsed_s is not None else 0.0)
            for i, roi in enumerate(self.rois):
                mask = roi.mask(lifetime_img.shape)
                lt_mean = float(np.nanmean(lifetime_img[mask])) if mask.any() else float("nan")
                lt_std = float(np.nanstd(lifetime_img[mask])) if mask.any() else float("nan")
                self.lifetime_ts_canvas.add_point(roi.id, i, t_val, lt_mean, self.time_unit, std_value=lt_std)
                if o2_img is not None:
                    o2_mean, o2_std = self._roi_o2_mean_std(lifetime_img, mask, calib_params)
                    self.o2_ts_canvas.add_point(roi.id, i, t_val, o2_mean, self.time_unit, std_value=o2_std)

    def _rate_unavailable_reason(self):
        """Why there's no Rate image to show right now, in words - the text
        of the Rate panel's placeholder. "Minimally 2 image acquisitions
        necessary" only when that's really the reason; every other way a
        Rate can fail (no O2 calibration while the O2 rate is selected,
        missing timestamps, measurements out of order or of different
        sizes) says so instead, since with imported data those are far
        likelier than there being too few images."""
        default = "Minimally 2 image acquisitions necessary"
        mi, si = self.rate_minuend_index, self.rate_subtrahend_index
        n = len(self.main.rld_list)
        if n < 2 or mi is None or si is None or not (1 <= si < mi <= n):
            return default
        a, b = self.main.rld_list[mi - 1], self.main.rld_list[si - 1]
        if a.average_lifetime is None or b.average_lifetime is None:
            return default
        na, nb = a.measurement_number or mi, b.measurement_number or si
        missing = [num for r, num in ((a, na), (b, nb)) if not r.start_time_ns]
        if missing:
            return ("Rate needs each measurement's start time, but none was found\n"
                    f"for measurement {' and '.join(str(m) for m in missing)} (timestamps.txt missing or unreadable)")
        if (a.start_time_ns - b.start_time_ns) <= 0:
            return (f"Measurement {na} did not start after measurement {nb}\n"
                    "(check the timestamps.txt files)")
        def _hw(img):
            return img.shape[:2]
        if _hw(a.average_lifetime) != _hw(b.average_lifetime):
            return f"Measurements {na} and {nb} have different image sizes"
        if self.rate_image_mode == "o2" and self.main.get_calib_params_snapshot() is None:
            return "No O2 calibration is active - load one in the\nCalibration tab, or switch this image to Lifetime"
        return default

    def _apply_rate_image(self, rate_img):
        """Displays a rate image (or the appropriate placeholder if None),
        auto-ranging the colorbar from this image's own values the first
        time it's shown in the current rate mode. Shared by update_display
        (a fresh acquisition) and _on_rate_image_type_changed (switching
        which rate is shown, immediately re-showing whatever's already
        available for the new mode without waiting for another
        acquisition)."""
        # units are Lifetime's own (\u00b5s) or O2's current calibration
        # unit, each per second for a real rate - or, in differential
        # mode (toggled by clicking the "\u00f7 N s" label), just the bare
        # unit with no "/s", since nothing's being divided by time at all
        # anymore. No measurement numbers in the title at all anymore
        # (removed per explicit request; which two measurements are being
        # compared is shown by the "\u00f7 N s" text under the sliders
        # instead - see _build_image_tools_column)
        if self.rate_differential_mode:
            if self.rate_image_mode == "lifetime":
                self.rate_canvas.title = "Lifetime Differential (\u00b5s)"
            else:
                self.rate_canvas.title = f"O2 Differential ({self.main.po2_unit_label})"
        else:
            if self.rate_image_mode == "lifetime":
                self.rate_canvas.title = f"Lifetime Rate (\u00b5s/s)"
            else:
                self.rate_canvas.title = f"O2 Rate ({self.main.po2_unit_label}/s)"
        if rate_img is None:
            msg = self._rate_unavailable_reason()
            self.rate_canvas.set_image(None, placeholder_text=msg)
            for p in self._image_popouts:
                if p["kind"] == "rate":
                    p["canvas"].set_image(None, placeholder_text=msg)
            return
        if not self._rate_colorbar_auto_ranged:
            # first Rate image in this mode - previously seeded from this
            # image's own min/max, but a fixed [-1, 1] is now the
            # standard default per request, regardless of what this
            # particular image's values happen to be. Every image after
            # this keeps using whatever's in the Min/Max boxes, including
            # any adjustment the user's made since (until the mode
            # switches again).
            r_min, r_max = -1.0, 1.0
            self.rate_vmin_ctrl.blockSignals(True)
            self.rate_vmax_ctrl.blockSignals(True)
            # widen the allowed range to comfortably contain this image's
            # actual values too, not just the fixed default - the
            # spinbox/slider's range defaults to a fixed guess from
            # construction time (0-2000, meant for O2 concentration)
            # which would otherwise silently clamp a negative or
            # out-of-range Rate value right back to useless
            actual_min = float(np.nanmin(rate_img))
            actual_max = float(np.nanmax(rate_img))
            range_min = min(r_min, actual_min)
            range_max = max(r_max, actual_max)
            range_pad = max(1.0, (range_max - range_min) * 0.1)
            self.rate_vmin_ctrl.set_range(range_min - range_pad, range_max + range_pad)
            self.rate_vmax_ctrl.set_range(range_min - range_pad, range_max + range_pad)
            self.rate_vmin_ctrl.set_value(r_min)
            self.rate_vmax_ctrl.set_value(r_max)
            self.rate_vmin_ctrl.blockSignals(False)
            self.rate_vmax_ctrl.blockSignals(False)
            self._rate_colorbar_auto_ranged = True
        r_vmin, r_vmax = self.rate_vmin_ctrl.value(), self.rate_vmax_ctrl.value()
        self.rate_canvas.set_image(rate_img, vmin=r_vmin, vmax=r_vmax)
        for p in self._image_popouts:
            if p["kind"] == "rate":
                p["canvas"].set_image(rate_img, vmin=r_vmin, vmax=r_vmax)

    # ------------------------------------------------------------------
    # Acquisition loop (runs on a background thread)
    # ------------------------------------------------------------------
    def _wait_or_stop(self, duration_s, update_live_due=False):
        """Sleeps for duration_s seconds in small increments, honoring
        pause/stop. Returns False if a stop was requested during the wait.
        update_live_due: this wait is the one counted down in the status
        line - keep that countdown's target in step when pausing pushes the
        end back, so what's shown on resume is the time actually left."""
        end_time = time.monotonic() + max(0.0, duration_s)
        while time.monotonic() < end_time:
            if self._stop_event.is_set():
                return False
            if self._pause_event.is_set():
                # don't burn down the interval while paused
                end_time += 0.2
                if update_live_due:
                    self._live_update(due=end_time)
                time.sleep(0.2)
                continue
            time.sleep(min(0.2, end_time - time.monotonic()))
        return not self._stop_event.is_set()

    def _save_rate_image(self, sub_folder, minuend_rld, subtrahend_rld):
        """Saves lifetime_rate_image.tif (and o2_rate_image.tif, if a
        calibration is active) into sub_folder, computed between
        minuend_rld and the immediately preceding measurement
        (subtrahend_rld) - the same pairing, and the same
        _compute_rate_image_for_pair() computation, the live Rate image
        display uses. No-op (nothing saved) if subtrahend_rld is None
        (there's no previous measurement yet, e.g. the very first
        acquisition of a run) or the pair doesn't yield a valid rate for
        any other reason (mismatched shapes, missing timestamps, etc.)."""
        if subtrahend_rld is None:
            return
        lifetime_rate, o2_rate, dt = self._compute_rate_image_for_pair(minuend_rld, subtrahend_rld)
        if lifetime_rate is None:
            return
        os.makedirs(sub_folder, exist_ok=True)
        cv2.imwrite(os.path.join(sub_folder, "lifetime_rate_image.tif"), lifetime_rate.astype(np.float32))
        if o2_rate is not None:
            cv2.imwrite(os.path.join(sub_folder, "o2_rate_image.tif"), o2_rate.astype(np.float32))

    def _acquire_one(self, folder, index, auto_save):
        """Acquisition ONLY - no saving, no stack accumulation, no plot-row
        computation. Those all used to happen here, synchronously, before
        control returned to _run_stage()'s interval-timing loop - meaning
        a slow disk write or an expensive rate-image computation directly
        ate into (and could exceed) the time budget for the NEXT
        acquisition, since everything ran on this one thread in sequence.
        Acquisition itself needs to happen right on the set interval
        (that's what the sequence timing means), but nothing else in that
        list does - a save landing on disk a few hundred ms later than
        the acquisition it came from doesn't affect the scientific
        validity of the images or their timestamps at all. See
        _run_stage for where the post-acquisition work now goes instead
        (onto _save_queue, processed by _save_worker_loop on its own
        thread) and _save_worker_loop's own docstring for the fuller
        reasoning."""
        import RLD_manager
        rld = RLD_manager.RLD()
        rld.attach_hardware(self.main.camera, self.main.serial_connection)
        # safety net: snapshot the imaging parameters under a lock rather than
        # keeping a live reference, so a settings change made on the GUI
        # thread mid-acquisition can't be read half-updated, and this
        # acquisition always uses one consistent, complete parameter set
        # even if the GUI applies a new one immediately afterwards.
        with self.main.settings_lock:
            params_snapshot = dataclasses.replace(self.main.rld.params)
        rld.params = params_snapshot
        status = rld.run()
        if status == -1:
            self.signals.acquisition_error.emit("Acquisition failed (camera/controller not connected). Sequence stopped.")
            self._stop_event.set()
            return None
        return rld

    def _save_worker_loop(self):
        """Runs on its own thread (self._save_worker_thread, started in
        _start_sequence) for the whole sequence, draining _save_queue -
        the disk-write, rate-image-computation, stack-accumulation and
        plot-row work for each acquisition, done here instead of inline
        in the acquisition loop, so that work can never delay the START
        of the next acquisition: _run_stage's loop only ever waits on
        _acquire_one (the actual hardware acquisition) before deciding
        when the next one starts, never on this.

        Two kinds of job, tagged by their own first element:
        - ("image", rld, previous_rld, sub_folder, elapsed_s, stage_acc):
          one acquisition's disk write, rate image, and accumulation into
          its OWN stage's stage_acc dict (not a shared self.* attribute -
          see _run_stage, where stage_acc is created fresh, local to that
          one call, specifically so a NEW stage starting - and, in
          particular, ITS OWN transition of the actinic light - never has
          to wait for the previous stage's own queued image jobs, still
          possibly in flight here, to finish first).
        - ("finalize", folder, stage_acc): a stage's own stack file
          writes + CSV write, once every one of that stage's own image
          jobs above has been processed - queued as the very last item
          for that stage (see _run_stage's own finally block), so FIFO
          ordering alone guarantees every image job ahead of it in the
          queue is already done by the time this runs, with no separate
          synchronization needed.

        One item at a time, in the order acquisitions/finalizes were
        queued (queue.Queue is FIFO) - not multiple overlapping save
        threads - so there's no need for locking around a job's own
        stage_acc dict either: only this one thread ever touches it, and
        each stage's own dict is never touched by any other stage's jobs.
        Stops when it dequeues None (the shutdown sentinel _run_sequence's
        finally block puts once the acquisition loop itself is done)."""
        while True:
            job = self._save_queue.get()
            try:
                if job is None:
                    return
                kind = job[0]
                if kind == "finalize":
                    _, folder, stage_acc = job
                    if self.save_stack_ckb.isChecked():
                        self._write_stack_file(folder, "lifetime_stack.tif", stage_acc["lifetime_images"])
                        self._write_stack_file(folder, "o2_stack.tif", stage_acc["o2_images"])
                        self._write_stack_file(folder, "lifetime_rate_stack.tif", stage_acc["lifetime_rate_images"])
                        self._write_stack_file(folder, "o2_rate_stack.tif", stage_acc["o2_rate_images"])
                    self._write_stage_plot_data(folder, rows=stage_acc["plot_rows"])
                    self._write_combined_plot_csv(self.save_folder, self._run_plot_csv_rows)  # root-level, whole run so far - rewritten per stage so a run that dies partway still keeps it
                    continue
                _, rld, previous_rld, sub_folder, elapsed_s, stage_acc = job
                if sub_folder is not None:
                    self.main.save_measurement_prtl(rld, sub_folder, save_o2=self.save_o2_ckb.isChecked())
                    self._save_rate_image(sub_folder, rld, previous_rld)
                self._maybe_accumulate_stack_images(rld, stage_acc)
                self._maybe_accumulate_rate_stack_images(rld, previous_rld, stage_acc)
                if self.save_plot_data_ckb.isChecked():
                    t_val = seconds_to_unit(elapsed_s, self.time_unit)
                    self._accumulate_stage_plot_row(rld, t_val, stage_acc)
                    self._run_plot_csv_rows.extend(self._csv_rows_for_acquisition(rld, previous_rld, t_val))
            finally:
                self._save_queue.task_done()

    # entries of this class attribute-scoped table describe the staged
    # simulated-lifetime pattern: a light cycle ramps the (simulated) sample
    # down from wherever it is towards a fully-quenched 10us over its first
    # 5 acquisitions then holds there; a dark cycle ramps it back up towards
    # a fully-recovered 65us the same way. A cycle that's *already* at its
    # own target (e.g. the very first dark cycle of a run) just holds
    # constant instead of dipping/bumping first.
    _SIM_RAMP_DOWN = [45.0, 30.0, 20.0, 15.0, 10.0]  # light cycle
    _SIM_RAMP_UP = [15.0, 20.0, 30.0, 45.0, 65.0]  # dark cycle

    def _sim_tau_for_stage(self, stage, index_in_stage):
        """--simulate mode only: returns the target lifetime for
        acquisition `index_in_stage` (0-based) of this light/dark stage
        instance, advancing self._sim_tau_state. Real hardware never calls
        this (set_target_tau simply won't exist on the real xiapi module)."""
        target_end = 10.0 if stage == "light" else 65.0
        ramp = self._SIM_RAMP_DOWN if stage == "light" else self._SIM_RAMP_UP
        if index_in_stage == 0:
            # decided once, at the start of this stage instance: does it
            # need to ramp at all, or is it already sitting at its target?
            self._sim_ramp_active = abs(self._sim_tau_state - target_end) > 1e-6
        if self._sim_ramp_active and index_in_stage < len(ramp):
            value = ramp[index_in_stage]
        else:
            value = target_end
        self._sim_tau_state = value
        return value

    def _maybe_accumulate_stack_images(self, rld, stage_acc):
        if not self.save_stack_ckb.isChecked():
            return
        lifetime_img = rld.average_lifetime
        if lifetime_img is None:
            return
        if lifetime_img.ndim == 3 and lifetime_img.shape[2] == 3:
            lifetime_img = lifetime_img[:, :, 0]
        frame = lifetime_img.astype(np.float32)
        stage_acc["lifetime_images"].append(frame)
        self._sequence_lifetime_images.append(frame)
        # O2 only once a calibration is active - without one there's no O2 data to save
        calib_params = self.main.get_calib_params_snapshot()
        if calib_params is not None:
            o2_img = self.main.two_site_pO2_from_tau(lifetime_img, calib_params["tau0"], calib_params["Ksv1"], calib_params["f1"], calib_params["Ksv2"]).astype(np.float32)
            stage_acc["o2_images"].append(o2_img)
            self._sequence_o2_images.append(o2_img)

    def _maybe_accumulate_rate_stack_images(self, minuend_rld, subtrahend_rld, stage_acc):
        """Same idea as _maybe_accumulate_stack_images, for the rate
        stacks - one frame shorter than the lifetime/O2 stacks, since the
        very first acquisition of a run has no previous measurement to
        pair with (see _save_rate_image)."""
        if not self.save_stack_ckb.isChecked() or subtrahend_rld is None:
            return
        lifetime_rate, o2_rate, dt = self._compute_rate_image_for_pair(minuend_rld, subtrahend_rld)
        if lifetime_rate is None:
            return
        lt_frame = lifetime_rate.astype(np.float32)
        stage_acc["lifetime_rate_images"].append(lt_frame)
        self._sequence_lifetime_rate_images.append(lt_frame)
        if o2_rate is not None:
            o2_frame = o2_rate.astype(np.float32)
            stage_acc["o2_rate_images"].append(o2_frame)
            self._sequence_o2_rate_images.append(o2_frame)

    def _accumulate_stage_plot_row(self, rld, t_val, stage_acc):
        """Synchronous, worker-thread-safe computation of this acquisition's
        ROI mean/std, appended straight to stage_acc["plot_rows"] (this
        one stage's own accumulator - see _run_stage). Deliberately NOT
        reusing update_display()'s version of this same computation -
        that one only runs via the queued measurement_acquired signal on the
        GUI thread, which can still be catching up on earlier acquisitions
        by the time a fast-interval stage's _run_stage() loop finishes and
        queues that stage's own finalize job, silently under-counting rows.
        Doing it here (called directly from the save-worker loop, right
        where the stack images are accumulated the same way) guarantees
        it's complete and correct by the time that finalize job runs."""
        lifetime_img = rld.average_lifetime
        if lifetime_img is None:
            return
        # every acquisition gets its number in the stage - even one taken
        # before any ROI existed, so a ROI drawn later can be back-filled
        # onto it (see _backfill_roi) and land in the right place
        acq = stage_acc.get("n_acquisitions", 0)
        stage_acc["n_acquisitions"] = acq + 1
        self._run_acq_index[rld.start_time_ns] = (stage_acc.get("folder"), stage_acc["plot_rows"], stage_acc["row_keys"], acq)
        if not self.rois:
            return
        if lifetime_img.ndim == 3 and lifetime_img.shape[2] == 3:
            lifetime_img = lifetime_img[:, :, 0]
        calib = self.main.get_calib_params_snapshot()
        o2_img = None
        if calib is not None:
            o2_img = self.main.two_site_pO2_from_tau(lifetime_img, calib["tau0"], calib["Ksv1"], calib["f1"], calib["Ksv2"])
        # which acquisition of this stage these rows belong to - each row
        # carries it so _write_stage_plot_data can put a stage's rows back
        # together by acquisition. Counting rows instead breaks as soon as
        # the NUMBER OF ROIs changes during a stage (a ROI drawn or deleted
        # while the sequence runs): earlier acquisitions then have fewer
        # rows than later ones, and rows of different acquisitions were
        # being merged - losing values and pairing times with the wrong ones.
        for roi in self.rois:
            mask = roi.mask(lifetime_img.shape)
            lt_mean = float(np.nanmean(lifetime_img[mask])) if mask.any() else float("nan")
            lt_std = float(np.nanstd(lifetime_img[mask])) if mask.any() else float("nan")
            row = {"t": t_val, "acq": acq, "roi_id": roi.id, "lifetime_mean": lt_mean, "lifetime_std": lt_std}
            if o2_img is not None:
                o2_mean, o2_std = self._roi_o2_mean_std(lifetime_img, mask, calib)
                row["o2_mean"] = o2_mean
                row["o2_std"] = o2_std
            stage_acc["plot_rows"].append(row)
            stage_acc["row_keys"].add((acq, roi.id))

    def _csv_rows_for_acquisition(self, rld, previous_rld, t_val):
        """One dict per ROI for the combined plot-data CSV (see
        _write_combined_plot_csv): this acquisition's own measurement number
        and time, plus the same four plotted quantities as the plots - ROI
        mean lifetime, ROI mean O2 (None without a calibration), and the
        lifetime/O2 rate against previous_rld (None for the first
        acquisition, or whenever there's no valid previous one). Computed
        exactly the way the plots compute them - O2 by converting the ROI's
        own MEAN lifetime (transform-of-mean, see _roi_o2_mean_std), and rate
        as the difference of those two means divided by the elapsed seconds
        between the two acquisitions (or by 1 in differential mode, same as
        _backfill_rate_plot) - so the file matches what's on screen.
        Computed from the acquisition itself, at the time it arrives,
        rather than read back from the plot canvases afterwards: the
        rate-vs-measurement plot only ever holds what's still in the capped
        measurement cache, and the value plots can be switched to plot
        against measurement number instead of time, either of which would
        silently drop or garble rows in a long run."""
        if not self.rois or rld.average_lifetime is None:
            return []
        lifetime_img = rld.average_lifetime
        if lifetime_img.ndim == 3 and lifetime_img.shape[2] == 3:
            lifetime_img = lifetime_img[:, :, 0]
        calib = self.main.get_calib_params_snapshot()

        divisor = None
        pair_dt = None  # seconds between this acquisition and the previous one - kept on the row, see below
        if previous_rld is not None and previous_rld.average_lifetime is not None \
                and rld.start_time_ns and previous_rld.start_time_ns:
            dt = (rld.start_time_ns - previous_rld.start_time_ns) / 1e9
            candidate = previous_rld.average_lifetime
            if candidate.ndim == 3 and candidate.shape[2] == 3:
                candidate = candidate[:, :, 0]
            if dt > 0 and candidate.shape == lifetime_img.shape:
                divisor = 1.0 if self.rate_differential_mode else dt
                pair_dt = dt

        rois = list(self.rois)
        stats = self._roi_stats_for_rld(rld, calib, rois)
        prev_stats = self._roi_stats_for_rld(previous_rld, calib, rois) if divisor is not None else None
        nan = float("nan")
        rows = []
        for roi in rois:
            st = stats.get(roi.id)
            lt_rate = o2_rate = None
            prev = None
            if st is None:  # the ROI covers none of this image
                lt_mean, o2_mean = nan, (nan if calib is not None else None)
            else:
                lt_mean = st[0]
                o2_mean = st[2] if calib is not None else None
                prev = prev_stats.get(roi.id) if prev_stats is not None else None
                if prev is not None:
                    lt_rate = (lt_mean - prev[0]) / divisor
                    if calib is not None:
                        o2_rate = (o2_mean - prev[2]) / divisor
            # prev_lifetime + dt are what _write_combined_plot_csv re-derives the
            # O2, O2 rate and lifetime rate columns from, with whatever
            # calibration and rate mode are current WHEN THE FILE IS WRITTEN -
            # the O2/rate values stored here are just what they were at this moment
            prev_lt = prev[0] if prev is not None else None
            rows.append({"roi_id": roi.id, "measurement": rld.measurement_number, "start_ns": rld.start_time_ns, "t": t_val,
                         "lifetime": lt_mean, "o2": o2_mean, "lifetime_rate": lt_rate, "o2_rate": o2_rate,
                         "prev_lifetime": prev_lt, "dt": pair_dt if prev_lt is not None else None,
                         "blocks": self._roi_block_stats(lifetime_img, roi) if st is not None else None})
        return rows

    def _write_combined_plot_csv(self, folder, rows):
        """lifetime_o2_rate_plot_data.csv: every value on the lifetime, O2
        and rate plots in ONE table - a row per (ROI, measurement), columns
        ROI / Measurement # / time / lifetime / O2 / lifetime rate / O2 rate.
        A column is simply left empty where there's nothing to show (no
        calibration -> O2 and O2 rate; first measurement -> both rates).
        Tab-delimited so Excel opens it already split into columns - see
        _export_plot_data_tables' own comment on why not comma."""
        if not folder or not rows or not self.save_plot_data_ckb.isChecked():
            return
        po2 = self.main.po2_unit_label
        time_col = f"t ({UNIT_ABBREV.get(self.time_unit, self.time_unit)})"
        if self.rate_differential_mode:
            lt_rate_label = "Lifetime Differential (\u00b5s)"
            o2_rate_label = f"O2 Differential ({po2})"
        else:
            lt_rate_label = "Lifetime rate (\u00b5s/s)"
            o2_rate_label = f"O2 rate ({po2}/s)"

        def cell(v):
            return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:g}"

        def number_of(r):
            if r["measurement"] is not None:
                return r["measurement"]
            return self._run_measurement_numbers.get(r.get("start_ns"))  # None (blank) only if the GUI hasn't caught up yet - the definitive write after the run (see _on_sequence_finished_gui) always has it

        # One row per (ROI, acquisition): a back-filled ROI (see _backfill_roi)
        # can land on an acquisition the save thread has also just done.
        seen, unique = set(), []
        for r in list(rows):
            key = (r["roi_id"], r.get("start_ns"))
            if key not in seen:
                seen.add(key)
                unique.append(r)
        calib = self.main.get_calib_params_snapshot()

        def o2_of(lifetime):
            return self._o2_from_lifetime_stats(lifetime, 0.0, calib)[0]

        def derived(r):
            """(O2, lifetime rate, O2 rate) for one row, worked out NOW from
            the row's own numbers with the calibration and rate mode that are
            current - so the whole file is consistent with itself and with
            the header above, however the calibration or rate mode changed
            during or after the run. The same arithmetic the plots use:
            O2 from the ROI's mean lifetime, rates as the difference to the
            previous acquisition over the time between them (or over 1 in
            differential mode)."""
            if "prev_lifetime" not in r:  # a row from before this existed: take it as it was stored
                return r["o2"], r["lifetime_rate"], r["o2_rate"]
            lt, prev, dt = r["lifetime"], r["prev_lifetime"], r["dt"]
            o2 = o2_of(lt) if calib is not None and lt is not None else None
            divisor = None if dt is None else (1.0 if self.rate_differential_mode else dt)
            if prev is None or divisor is None or lt is None:
                return o2, None, None
            o2_rate = (o2 - o2_of(prev)) / divisor if o2 is not None else None
            return o2, (lt - prev) / divisor, o2_rate

        with self._csv_write_lock:
            try:
                os.makedirs(folder, exist_ok=True)
                with open(os.path.join(folder, "lifetime_o2_rate_plot_data.csv"), "w", newline="") as f:
                    w = csv.writer(f, delimiter="\t")
                    w.writerow(["ROI", "Measurement #", time_col, "Lifetime (\u00b5s)", f"O2 ({po2})", lt_rate_label, o2_rate_label])
                    for r in sorted(unique, key=lambda r: (r["roi_id"], r["start_ns"] or 0)):
                        n = number_of(r)
                        o2, lt_rate, o2_rate = derived(r)
                        w.writerow([f"ROI {r['roi_id']}", n if n is not None else "",
                                    cell(r["t"]), cell(r["lifetime"]), cell(o2),
                                    cell(lt_rate), cell(o2_rate)])
            except Exception as e:
                print(f"Could not save lifetime_o2_rate_plot_data.csv: {e}")
            self._write_blocks_csv(folder, unique, number_of, time_col, o2_of, calib, po2)

    def _write_blocks_csv(self, folder, rows, number_of, time_col, o2_of, calib, po2):
        """lifetime_o2_blocks.csv: the ROI's mean lifetime (and O2) in each
        block of pixels (see _roi_block_stats), for every ROI and
        measurement - one row per (ROI, measurement, block). This is what
        lets the Timelapse Analysis tab put an honest error on a slope,
        integral or mean (see its _block_bootstrap_std): the per-block values
        keep the link between a block at one time point and the SAME block
        at another, which the ROI mean and its pixel spread (lifetime_o2_vs_time.csv)
        have lost. Called with the lock held by _write_combined_plot_csv, so
        it is written together with, and from the same rows as, that file."""
        try:
            with open(os.path.join(folder, "lifetime_o2_blocks.csv"), "w", newline="") as f:
                w = csv.writer(f, delimiter="\t")
                w.writerow(["ROI", "Measurement #", time_col, "Block", "Pixels", "Lifetime mean (\u00b5s)", f"O2 mean ({po2})"])
                for r in sorted(rows, key=lambda r: (r["roi_id"], r["start_ns"] or 0)):
                    blocks = r.get("blocks")
                    if blocks is None:
                        continue
                    means, counts = blocks
                    n = number_of(r)
                    for b in range(len(means)):
                        if counts[b] <= 0 or not np.isfinite(means[b]):
                            continue
                        o2 = o2_of(float(means[b])) if calib is not None else None
                        w.writerow([f"ROI {r['roi_id']}", n if n is not None else "", f"{r['t']:g}", b + 1, int(counts[b]),
                                    f"{float(means[b]):.7g}", "" if o2 is None or not np.isfinite(o2) else f"{o2:.7g}"])
        except Exception as e:
            print(f"Could not save lifetime_o2_blocks.csv: {e}")

    def _write_stack_file(self, folder, filename, images):
        if not images:
            return
        try:
            os.makedirs(folder, exist_ok=True)
            stack = np.stack(images, axis=0)
            tifffile.imwrite(os.path.join(folder, filename), stack)
        except Exception as e:
            print(f"Could not write {filename} in {folder}: {e}")

    def _write_light_transitions_file(self):
        """Writes light_transitions.txt to the main save folder: every
        actual actinic light on/off transition of this sequence, with
        both an absolute timestamp (matching timestamps.txt's own "Start
        time" format, plus the same raw nanosecond value it uses) and a
        relative one in the same time unit and t=0 reference (sequence
        start) as the lifetime/O2/rate plots' own x-axis, so a line here
        lines up directly with a point on those plots."""
        if not self.save_folder or not self._light_transition_log:
            return
        try:
            os.makedirs(self.save_folder, exist_ok=True)
            unit = self.time_unit
            abbrev = UNIT_ABBREV.get(unit, unit)
            with open(os.path.join(self.save_folder, "light_transitions.txt"), "w") as f:
                f.write("Actinic light on/off transitions for this sequence.\n")
                f.write(f"Relative time (t) is in {unit} ({abbrev}), t=0 at sequence start - same reference as the lifetime/O2/rate plots' own x-axis.\n\n")
                for entry in self._light_transition_log:
                    event = "ON" if entry["is_on"] else "OFF"
                    t_rel = seconds_to_unit(entry["elapsed_s"], unit)
                    lt = time.localtime(entry["time_ns"] / 1e9)
                    ms = (entry["time_ns"] % 1_000_000_000) / 1e6
                    abs_time_str = f"{time.strftime('%Y-%m-%d %H:%M:%S', lt)}:{ms:.3f}"
                    intensity_str = f", intensity {entry['intensity']} permille" if entry["is_on"] else ""
                    f.write(
                        f"Light {event}{intensity_str} - t = {t_rel:g} {abbrev}  "
                        f"(absolute time: {abs_time_str}, timestamp: {entry['time_ns']})\n"
                    )
        except Exception as e:
            print(f"Could not write light_transitions.txt: {e}")

    def _save_rois(self):
        """Writes each currently-applied ROI to the main save folder: a
        roi_N_mask.tif (binary 0/1, same size as the lifetime/O2 images -
        1 inside the ROI, 0 elsewhere) and, if the roifile package is
        available, an ImageJ/FIJI-compatible roi_N.roi too."""
        if not self.rois or not self.save_folder:
            return
        shape = None
        if self.lifetime_canvas.image is not None:
            shape = self.lifetime_canvas.image.shape[:2]
        elif self._sequence_lifetime_images:
            shape = self._sequence_lifetime_images[0].shape[:2]
        if shape is None:
            return
        try:
            os.makedirs(self.save_folder, exist_ok=True)
        except Exception:
            pass
        for roi in self.rois:
            mask = roi.mask(shape).astype(np.uint8)
            try:
                tifffile.imwrite(os.path.join(self.save_folder, f"roi_{roi.id}_mask.tif"), mask)
            except Exception as e:
                print(f"Could not write roi_{roi.id}_mask.tif: {e}")
            if roifile is not None:
                try:
                    points = roi.to_point_list()
                    imagej_roi = roifile.ImagejRoi.frompoints(points, name=f"ROI_{roi.id}")
                    imagej_roi.tofile(os.path.join(self.save_folder, f"roi_{roi.id}.roi"))
                except Exception as e:
                    print(f"Could not write roi_{roi.id}.roi: {e}")

    def _run_stage(self, meas_index, overall_pass, cycle_pass, stage, cfg):
        needs_light = (stage == "light")
        if stage == "light":
            num = cfg.light_num
            interval_s = interval_to_seconds(cfg.light_interval_value, cfg.light_interval_unit)
            cycle_name = "LightCycle"
        else:
            num = cfg.dark_num
            interval_s = interval_to_seconds(cfg.dark_interval_value, cfg.dark_interval_unit)
            cycle_name = "DarkCycle"

        folder = os.path.join(
            self.save_folder,
            f"{self._stage_save_counter:04d}_measurement{meas_index:02d}_{overall_pass:02d}_{cycle_name}_{cycle_pass:02d}"
        )
        self._stage_save_counter += 1
        os.makedirs(folder, exist_ok=True)
        # local to this one call, NOT a shared/reset self.* attribute -
        # see _save_worker_loop's own docstring and the finally block
        # below for why this matters: it's what lets a new stage's own
        # light transition happen immediately, without waiting for the
        # PREVIOUS stage's own save/finalize work (which reads and writes
        # using ITS OWN stage_acc, never this one) to finish first.
        stage_acc = {
            "lifetime_images": [],
            "o2_images": [],
            "lifetime_rate_images": [],
            "o2_rate_images": [],
            "plot_rows": [],
            "row_keys": set(),  # (acquisition, roi id) of every row in plot_rows, so a back-fill never adds one twice
        }
        stage_acc["folder"] = folder
        self._run_stage_registry.append((folder, stage_acc["plot_rows"]))
        self._live_begin_stage(f"Measurement {meas_index}, pass {overall_pass}, {cycle_name} rep {cycle_pass}", num)

        try:
            _t_stage_entry = time.perf_counter()
            if _TIMING_DEBUG:
                print(f"[transition timing] _run_stage entered for '{cycle_name}' at {time.strftime('%H:%M:%S')}")
            # Every stage's first image is taken one full interval after the
            # stage's own start: after the light switch when this stage needs
            # a different light condition than the one before it, or - for a
            # recording's very first stage, which starts in the default dark
            # condition and so needs no switch - after the recording's start.
            # (There is NO extra image taken at the very start: a stage takes
            # exactly the number of images it was configured with.)
            clock_anchor = time.monotonic()  # the stage's start; a light transition below restarts it from the moment the light is actually switched
            # The sample needs to actually EXPERIENCE the target light
            # condition for a full interval before a measurement in that
            # condition means anything - so whenever this stage's own
            # light requirement (off, or on at a specific intensity)
            # differs from what's physically set right now, the light
            # gets switched, and the interval clock for THIS stage's own
            # images (clock_anchor) restarts from that moment - rather
            # than an image being taken immediately the way the very
            # first stage of a recording used to, before this feature
            # existed. Compared by the actual target INTENSITY, not just
            # an on/off boolean - two consecutive light stages (e.g. two
            # measurements queued back to back, both starting with
            # "light", no intervening dark stage) can each want a
            # different actinic_intensity; comparing only on/off would
            # see both as already "on" and never actually apply the
            # second one's own intensity at all.
            #
            # set_actinic_light_int() fires the hardware command and
            # returns immediately, without waiting for anything back from
            # the hardware - confirmed directly, not assumed: the manual
            # bulb button (Timelapse Imaging tab) calls this exact same
            # method, and switches with no perceptible delay at all, so
            # there's no meaningful "confirmation" to wait for here
            # either - waiting for one was tried and reverted; it only
            # ever reintroduced the delay it was meant to explain, not
            # eliminate it. clock_anchor is set immediately after this
            # call returns, so the "wait a full interval, then take the
            # first image of the new condition" timer starts right when
            # the light is switched, with nothing in between.
            target_intensity = cfg.actinic_intensity if needs_light else 0
            transitioning = target_intensity != self._current_light_intensity
            if transitioning:
                _log_timing(f"gap since _run_stage entry -> about to call set_actinic_light_int({target_intensity})", _t_stage_entry)
                _t_light = time.perf_counter()
                self.set_actinic_light_int(target_intensity)
                _log_timing(f"set_actinic_light_int({target_intensity}) call itself", _t_light)
                self._current_light_intensity = target_intensity
                transition_entry = {
                    "is_on": needs_light,
                    "intensity": target_intensity,
                    "elapsed_s": time.monotonic() - self._sequence_start_monotonic,
                    "time_ns": time.time_ns(),
                }
                self._light_transition_log.append(transition_entry)  # used only for light_transitions.txt - see _write_light_transitions_file
                # the manual intensity control is disabled during a
                # sequence (see _disable_manual_light_controls) but still
                # displayed - keep it showing the actual, currently-set
                # intensity rather than whatever was last typed in there
                # manually, so it's an accurate readout of what's
                # physically happening, not just a manual-entry field.
                # This is the worker thread - the actual setValue() call
                # has to happen on the GUI thread, so it's routed through
                # a signal (see light_intensity_changed's own connection)
                # rather than calling the QSpinBox method directly here.
                self.signals.light_intensity_changed.emit(target_intensity)
                clock_anchor = time.monotonic()  # the first image's wait-interval below is measured from the moment the light was just switched
                _log_timing("gap from set_actinic_light_int() call returning -> clock_anchor set", _t_light)
            self.signals.light_state_changed.emit(needs_light)  # unconditional, same as before - keeps anything listening (e.g. the bulb icon) accurate even on a repeat of the same condition, not only on an actual transition

            # The number of acquisitions in this stage can be changed while
            # it runs (the + / - buttons by the status line), so the loop
            # asks, before each one, whether there still is one to take -
            # rather than iterating over a fixed range - see _live_continue.
            # i is the number of the acquisition about to be taken.
            self._live_update(done=0, due=clock_anchor + interval_s, acquiring=False)
            i = 1
            while self._live_continue(i):
                if self._stop_event.is_set():
                    return False
                while self._pause_event.is_set() and not self._stop_event.is_set():
                    time.sleep(0.2)
                if self._stop_event.is_set():
                    return False
                # every image in this loop is preceded by a full
                # interval's wait, measured from clock_anchor (the
                # light transition, the stage's own start, or the previous
                # iteration's own acquisition start) - this is what
                # actually ensures the sample has experienced the
                # CURRENT light condition for the full configured
                # interval before each measurement in it, not just the
                # first one after a transition
                remaining = interval_s - (time.monotonic() - clock_anchor)
                if remaining > 0:
                    if not self._wait_or_stop(remaining, update_live_due=True):
                        return False
                elif self._stop_event.is_set():
                    return False
                self._live_update(acquiring=True, due=None)  # the status line stops counting down and says it's acquiring
                elapsed_s = time.monotonic() - self._sequence_start_monotonic
                # the interval clock for the NEXT iteration starts *here*
                # (right before triggering this acquisition), not after
                # it - so a save that happens to take longer on one
                # iteration doesn't push every later acquisition later
                # too. Whatever time acquisition+save actually took gets
                # subtracted from the next iteration's wait above,
                # keeping the cadence between acquisition starts anchored
                # to interval_s regardless of save duration, and
                # self-correcting rather than drifting.
                acquisition_start = time.monotonic()
                if _TIMING_DEBUG and i == 1:
                    print(f"[transition timing] first acquisition of '{cycle_name}' starting, "
                          f"{(acquisition_start - clock_anchor) * 1000:.1f} ms after clock_anchor "
                          f"(interval_s configured = {interval_s * 1000:.1f} ms)")
                try:
                    from ximea import xiapi as _xiapi
                    if hasattr(_xiapi, "set_target_tau"):
                        _xiapi.set_target_tau(self._sim_tau_for_stage(stage, i - 1))
                except ImportError:
                    pass
                rld_before_this_one = self._previous_sequence_rld  # captured before this iteration updates it, for pairing in the rate save/stack below
                rld = self._acquire_one(folder, i, cfg.auto_save)
                if rld is None:
                    return False
                self._previous_sequence_rld = rld
                # GUI-facing state (rld_list, the plots, the displayed
                # image) still updates immediately, right here on this
                # thread - only the disk write, rate computation, stack
                # accumulation and plot-row work for this measurement are
                # deferred to _save_worker_loop, via the queue, so THOSE
                # can never delay the next acquisition's start time
                self.signals.measurement_acquired.emit({"rld": rld, "elapsed_s": elapsed_s, "folder": folder})
                sub_folder = os.path.join(folder, f"{i:04d}") if cfg.auto_save else None
                self._save_queue.put(("image", rld, rld_before_this_one, sub_folder, elapsed_s, stage_acc))
                clock_anchor = acquisition_start
                # the next acquisition's countdown starts now - and from here
                # on, acquisition i can no longer be removed (see _live_adjust_total)
                self._live_update(done=i, acquiring=False, due=clock_anchor + interval_s)
                i += 1
            return True
        finally:
            self._live_update(closing=True, due=None, acquiring=False)  # however this stage ends, nothing is left to add to or remove from it
            # Queues this stage's own finalize work (stack file writes +
            # CSV write, reading stage_acc) onto the SAME save queue,
            # rather than draining the queue and doing that work directly
            # here, synchronously, on THIS (the acquisition) thread. That
            # used to mean every stage - including, critically, the very
            # next one's own light transition, which happens at the top
            # of the NEXT _run_stage() call, only reachable once THIS
            # call has fully returned - had to wait for every one of this
            # stage's own images to be written to disk and have their
            # rate image computed first: often several real seconds for
            # nothing physically necessary, since switching the light
            # doesn't depend on any of that saved data at all. Queuing
            # the finalize job instead lets this call return, and the
            # next stage's transition happen, immediately - the finalize
            # job itself still runs, on the save-worker thread, and FIFO
            # queue ordering alone guarantees it only runs after every
            # image job queued ahead of it (i.e. every image of THIS
            # stage) is done, with no extra synchronization needed. However this
            # stage ends (completed or stopped mid-way), this still runs -
            # a partial stack/CSV from a stopped run is still useful, not
            # thrown away.
            self._save_queue.put(("finalize", folder, stage_acc))

    def _run_sequence(self):
        try:
            queue_passes = self.queue_repeat_sb.value() + 1  # 0 (default) = run once
            for overall_pass in range(1, queue_passes + 1):
                for meas_index, cfg in enumerate(self.measurements, start=1):
                    if self._stop_event.is_set():
                        return
                    cycle_total_passes = cfg.repeat + 1
                    for cycle_pass in range(1, cycle_total_passes + 1):
                        if self._stop_event.is_set():
                            return
                        for stage in cfg.order:
                            if stage == "light" and not cfg.light_on:
                                continue
                            if stage == "dark" and not cfg.dark_on:
                                continue
                            ok = self._run_stage(meas_index, overall_pass, cycle_pass, stage, cfg)
                            if not ok:
                                return
        finally:
            if self._current_light_intensity != 0:  # sequence ending while the light was still on IS a real transition worth recording - not just unconditional cleanup
                transition_entry = {
                    "is_on": False,
                    "intensity": 0,
                    "elapsed_s": time.monotonic() - self._sequence_start_monotonic,
                    "time_ns": time.time_ns(),
                }
                self._light_transition_log.append(transition_entry)
            self.set_actinic_light_int(0)  # leave the light off when the sequence ends, however it ends
            self._current_light_intensity = 0
            self.signals.light_state_changed.emit(False)
            self.signals.light_intensity_changed.emit(0)
            try:
                from ximea import xiapi as _xiapi
                if hasattr(_xiapi, "set_target_tau"):
                    _xiapi.set_target_tau(None)  # back to the normal spatial sample for any single acquisitions afterwards
            except ImportError:
                pass
            # every _run_stage() call already drains _save_queue itself
            # before returning (its own finally block), so this is
            # normally a no-op by the time we get here - still done
            # again defensively (e.g. the run was stopped before any
            # stage ever started) before reading the whole-run
            # accumulator lists below. Then the worker thread itself is
            # signaled to stop (the None sentinel) and joined - a fresh
            # one is started for each new sequence run, so leaving this
            # one running would leak a thread per run rather than reuse it
            if self._save_queue is not None:
                self._save_queue.join()
                self._save_queue.put(None)
            if self._save_worker_thread is not None:
                self._save_worker_thread.join(timeout=5.0)
            # whole-run stacks (every acquisition of the sequence, in the
            # root save folder) - written however the run ends, same as the
            # per-stage stacks, so a stopped run still keeps what it has.
            # "_all" distinguishes these from the per-stage/per-cycle
            # stacks of the same base name saved in each stage's own
            # subfolder (see _write_stack_file's other call sites) - this
            # one covers every cycle of the whole run, not just one.
            if self.save_stack_ckb.isChecked():
                self._write_stack_file(self.save_folder, "lifetime_stack_all.tif", self._sequence_lifetime_images)
                self._write_stack_file(self.save_folder, "o2_stack_all.tif", self._sequence_o2_images)
                self._write_stack_file(self.save_folder, "lifetime_rate_stack_all.tif", self._sequence_lifetime_rate_images)
                self._write_stack_file(self.save_folder, "o2_rate_stack_all.tif", self._sequence_o2_rate_images)
            self._write_combined_plot_csv(self.save_folder, self._run_plot_csv_rows)
            if self.save_o2_ckb.isChecked() and self.main.get_calib_params_snapshot() is not None:
                # a CSV companion to calibration_info.json (already written
                # at the start of this run - see _start_sequence), written
                # again here at the end so it reflects whatever calibration
                # is actually current by the time the run finishes - only
                # produces a file at all when that calibration came from an
                # actual data fit (see export_calibration_data_csv's own docstring)
                try:
                    self.main.export_calibration_data_csv(os.path.join(self.save_folder, "calibration_data.csv"))
                except Exception as e:
                    print(f"Could not write calibration_data.csv: {e}")
            if self.save_roi_ckb.isChecked():
                self._save_rois()
            self._write_light_transitions_file()
            if self._stop_event.is_set():
                self.signals.sequence_finished.emit("Measurement sequence stopped.")
            else:
                self.signals.sequence_finished.emit("Measurement sequence finished.")
