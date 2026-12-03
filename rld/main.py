"""
Graphical user interface for time-gated lifetime imaging.

@author: Georg Schwendt
date: 2025-09
"""

import os
import sys

# ---------------------------------------------------------------------------
# Simulation / "no hardware" mode
# ---------------------------------------------------------------------------
# Run with:   python main.py --simulate
# or set the environment variable RLD_SIMULATE=1 before running main.py as
# usual, to try out the full GUI and analysis pipeline without a real XIMEA
# camera, Arduino RLD controller, or their drivers/SDKs installed.
#
# This works by putting sim_stubs/ at the front of sys.path *before* the
# ximea / serial / usbmonitor packages are imported below (directly here,
# and inside usb_watcher.py / RLD_manager.py). Python then loads the small
# fake implementations in sim_stubs/ instead of the real packages - no other
# code (RLD_manager.py, usb_watcher.py) needs to change or know it's running
# in simulation mode. See sim_stubs/ximea/xiapi.py for how synthetic
# window1/window2/dark images are generated.
SIMULATE = "--simulate" in sys.argv or os.environ.get("RLD_SIMULATE") == "1"
if SIMULATE:
    _sim_stubs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_stubs")
    sys.path.insert(0, _sim_stubs_path)
    print("=" * 70)
    print("Running in SIMULATION mode (--simulate / RLD_SIMULATE=1).")
    print("No real camera or controller hardware is required or used.")
    print("=" * 70)

from PySide6.QtWidgets import (QApplication, QMainWindow, QLabel, QFileDialog, QMessageBox,
                                QTableWidgetItem, QAbstractItemView, QHeaderView,
                                QScrollArea, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QFrame,
                                QMenu, QToolButton, QStyle, QStyleOptionSpinBox, QGroupBox)
from PySide6.QtUiTools import QUiLoader
from PySide6.QtGui import QPixmap, QImage, QColor, QBrush, QCursor, QKeySequence
from PySide6.QtCore import QFile, QSize, Qt, QEvent, QTimer, QPoint
from usb_watcher import USBWatcher
import threading
import serial
import RLD_manager
from RLD_manager import ImagingParameters  # Import the ImagingParameters class
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
import numpy as np
import cv2
import configparser
import csv
import time
import types
from scipy.optimize import curve_fit
from ximea import xiapi
from prtl import PRTLController
from prtl_analysis import PRTLAnalysisController

# Change cwd to file directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# Two-site Stern-Volmer O2 quenching model
# ---------------------------------------------------------------------------
# tau / tau0 = f1 / (1 + Ksv1 * pO2) + f2 / (1 + Ksv2 * pO2), with f2 = 1 - f1
# - the full, general two-site (heterogeneous quenching) model, with TWO
# independent quenching constants, one per site. See Demas, DeGraff & Xu,
# Anal. Chem. 1995, 67, 1377-1380 (eqn 3) and eqn (3) of Schwendt & Kuhl,
# Analyst 2026, https://doi.org/10.1039/D6AN00122J. (A single-Ksv special
# case, where the second site is assumed completely non-quenchable
# (Ksv2=0), was used here previously - this is the full model, not that
# restricted special case.)
def two_site_tau(pO2, tau0, Ksv1, f1, Ksv2):
    """Forward model: lifetime (us) as a function of pO2 (hPa), used for fitting
    calibration data (tau vs pO2). f2 = 1 - f1 (the two sites' fractional
    contributions to the unquenched emission sum to 1)."""
    f2 = 1.0 - f1
    return tau0 * (f1 / (1.0 + Ksv1 * pO2) + f2 / (1.0 + Ksv2 * pO2))


def two_site_pO2_from_tau(tau, tau0, Ksv1, f1, Ksv2):
    """Inverse model: pO2 (hPa) as a function of measured lifetime (us), used to
    convert a lifetime image into a pO2 image.

    Unlike the single-Ksv special case this replaces, the full two-site model
    (two independent quenching constants) has no linear inverse - clearing
    denominators in tau/tau0 = f1/(1+Ksv1*C) + f2/(1+Ksv2*C) gives a
    QUADRATIC in C (pO2): a*C^2 + b*C + c = 0, with
        a = y*Ksv1*Ksv2
        b = y*(Ksv1+Ksv2) - (f1*Ksv2 + f2*Ksv1)
        c = y - 1
    where y = tau/tau0. Solved directly here (not numerically). Of the two
    roots, the physically meaningful one is whichever is non-negative - when
    y<1 (some quenching has genuinely occurred), a>0 and c<0, so by Vieta's
    formulas the two roots always have opposite signs, making that choice
    unambiguous.

    This is evaluated directly from the fitted equation everywhere - lifetimes
    outside the range spanned by the calibration data are still converted by
    extrapolating the fitted two-site curve, not clipped or restricted to the
    calibration range. Values with no physically meaningful (non-negative,
    real) solution - e.g. a measured tau at or above tau0, which noise alone
    can produce - come out as NaN."""
    f2 = 1.0 - f1
    tau = np.asarray(tau, dtype=np.float64)
    y = tau / tau0

    a = y * Ksv1 * Ksv2
    b = y * (Ksv1 + Ksv2) - (f1 * Ksv2 + f2 * Ksv1)
    c = y - 1.0

    with np.errstate(divide='ignore', invalid='ignore'):
        disc = b * b - 4.0 * a * c
        sqrt_disc = np.sqrt(np.where(disc >= 0, disc, np.nan))
        root_plus = (-b + sqrt_disc) / (2.0 * a)
        root_minus = (-b - sqrt_disc) / (2.0 * a)
        pO2 = np.where(root_plus >= 0, root_plus, root_minus)
        # a~0 (Ksv1 or Ksv2 fitted to ~0, or y~0) - the quadratic degenerates
        # to linear; fall back to that rather than dividing by ~0 above
        near_zero_a = np.abs(a) < 1e-12
        with np.errstate(divide='ignore', invalid='ignore'):
            linear_fallback = -c / b
        pO2 = np.where(near_zero_a, linear_fallback, pO2)
    # only mask genuine non-solutions (no non-negative real root); extrapolated
    # values beyond the calibration data's own range are intentionally kept
    pO2 = np.where(np.isfinite(pO2) & (pO2 >= 0), pO2, np.nan)
    return pO2


class ImageLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.image_array = None  # Store original image data
        self.vmin = None
        self.vmax = None
        self.cmap = 'gray'
        self._last_pixmap = None
        self._full_pixmap = None  # unscaled - resizeEvent rescales from this instead of the stale, previously-scaled one
        self.setAlignment(Qt.AlignCenter)

    def sizeHint(self):
        return QSize(257, 188) 

    def set_image(self, array, vmin=None, vmax=None, cmap='gray'):
        self.image_array = array
        self.vmin = vmin if vmin is not None else np.min(array)
        self.vmax = vmax if vmax is not None else np.max(array)
        self.cmap = cmap
        # Normalize and apply colormap
        array = array.astype(np.float32)  # Prevent overflow
        norm = np.clip((array - self.vmin) / (self.vmax - self.vmin), 0, 1)
        if cmap == 'gray':
            img_8bit = (norm * 255).astype(np.uint8)
            qimg = QImage(img_8bit.data, img_8bit.shape[1], img_8bit.shape[0], img_8bit.strides[0], QImage.Format_Grayscale8)
        else:
            cmapped = plt.get_cmap(cmap)(norm)
            img_8bit = (cmapped[:, :, :3] * 255).astype(np.uint8)
            qimg = QImage(img_8bit.data, img_8bit.shape[1], img_8bit.shape[0], img_8bit.strides[0], QImage.Format_RGB888)
        self._full_pixmap = QPixmap.fromImage(qimg)
        self._rescale_pixmap()

    def _rescale_pixmap(self):
        if self._full_pixmap is None:
            return
        scaled_pixmap = self._full_pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(scaled_pixmap)
        self.setScaledContents(False)
        self._last_pixmap = scaled_pixmap
        self.setAlignment(Qt.AlignCenter)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # without this, the pixmap stays sized for whatever this label's
        # dimensions were the last time set_image() was called - if the
        # window is then resized (e.g. down to fit a smaller screen), that
        # now-stale, oversized pixmap can visually spill past this label's
        # new (smaller) bounds into whatever sits below/beside it
        self._rescale_pixmap()

    def mouseMoveEvent(self, event):
        if self.image_array is not None and self._last_pixmap is not None:
            # Qt6: position() returns QPointF
            pt = event.position().toPoint()
            x, y = pt.x(), pt.y()
            lbl_w = self.width()
            lbl_h = self.height()
            pix_w = self._last_pixmap.width()
            pix_h = self._last_pixmap.height()
            x_offset = (lbl_w - pix_w) // 2
            y_offset = (lbl_h - pix_h) // 2
            if x_offset <= x < x_offset + pix_w and y_offset <= y < y_offset + pix_h:
                img_x = (x - x_offset) * self.image_array.shape[1] // pix_w
                img_y = (y - y_offset) * self.image_array.shape[0] // pix_h
                img_x = max(0, min(self.image_array.shape[1] - 1, img_x))
                img_y = max(0, min(self.image_array.shape[0] - 1, img_y))
                value = self.image_array[img_y, img_x]
                self.setToolTip(f"({img_x}, {img_y}): {value}")
            else:
                self.setToolTip("")
        else:
            self.setToolTip("")
        super().mouseMoveEvent(event)

# ---------------------------------------------------------------------------
# Matplotlib canvas widget (used for the Stern-Volmer calibration plot).
# Promoted/custom widget, loaded the same way ImageLabel is (see
# loader.registerCustomWidget in MainWindow.__init__ and the <customwidgets>
# section of rld-gui.ui).
# ---------------------------------------------------------------------------
class MplCanvas(FigureCanvasQTAgg):
    _BG = "#2b3339"
    _AX_BG = "#232a2e"
    _FG = "#d3c6aa"
    _BORDER = "#4c555b"
    _ACCENT = "#a7c080"
    _ACCENT2 = "#7fbbb3"

    def __init__(self, parent=None):
        self.fig = Figure(facecolor=self._BG)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        if parent is not None:
            self.setParent(parent)
        self.style_axes()

    def style_axes(self):
        """(Re)apply the app's dark theme to the axes. Needs to be called again
        after axes.clear(), since clear() resets per-axes styling."""
        ax = self.axes
        self.fig.patch.set_facecolor(self._BG)
        ax.set_facecolor(self._AX_BG)
        for spine in ax.spines.values():
            spine.set_color(self._BORDER)
        ax.tick_params(colors=self._FG, labelsize=8)
        ax.xaxis.label.set_color(self._FG)
        ax.yaxis.label.set_color(self._FG)
        ax.title.set_color(self._FG)
        ax.grid(True, color=self._BORDER, linewidth=0.5, alpha=0.5)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # re-fit margins to the new size, so the title/labels don't end up
        # positioned for a stale (pre-resize) canvas size and get clipped
        try:
            self.fig.tight_layout(pad=0.6)
        except Exception:
            pass
        self.draw()


def debug_sizes(ui):
    print(f"Main window size: {ui.size()}")
    print(f"Central widget size: {ui.centralwidget.size()}")
    print(f"Preview group size: {ui.preview_gb.size()}")
    print(f"Window1 label size: {ui.window1_lbl.size()}")
    print(f"Window1 size policy: {ui.window1_lbl.sizePolicy().horizontalPolicy()}")

def debug_image_label(label, name):
    print(f"\n=== {name} Debug ===")
    print(f"Size: {label.size()}")
    print(f"SizeHint: {label.sizeHint()}")
    print(f"MinimumSizeHint: {label.minimumSizeHint()}")
    print(f"MinimumSize: {label.minimumSize()}")
    print(f"MaximumSize: {label.maximumSize()}")
    print(f"BaseSize: {label.baseSize()}")
    print(f"SizePolicy: {label.sizePolicy().horizontalPolicy()}, {label.sizePolicy().verticalPolicy()}")
    print(f"Parent: {label.parent()}")
    print(f"Parent size: {label.parent().size() if label.parent() else 'None'}")


class MainWindow(QMainWindow):
    def _wrap_in_scroll_area(self, groupbox):
        """Move a QGroupBox's existing layout (and every widget in it) into
        a scroll area, preserving each widget's original grid position/span.
        Used so a fixed-minimum-size widget (like a 420x320 image) scrolls
        instead of visually overlapping its neighbours on a screen too small
        to fit everything at once."""
        old_layout = groupbox.layout()
        if old_layout is None:
            return
        items = []
        for i in range(old_layout.count()):
            row, col, rowspan, colspan = old_layout.getItemPosition(i)
            w = old_layout.itemAt(i).widget()
            items.append((w, row, col, rowspan, colspan))
        while old_layout.count():
            old_layout.takeAt(0)
        # `old_layout` is still installed on `groupbox` at this point (now
        # empty) - handing it to a throwaway widget detaches it cleanly so
        # groupbox can be given a new layout below
        QWidget().setLayout(old_layout)

        inner = QWidget()
        inner_grid = QGridLayout(inner)
        for w, row, col, rowspan, colspan in items:
            if w is not None:
                inner_grid.addWidget(w, row, col, rowspan, colspan)

        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        outer = QVBoxLayout()
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        groupbox.setLayout(outer)

    def __init__(self):
        super(MainWindow, self).__init__()

        # Load the .ui file using QUiLoader
        loader = QUiLoader()
        loader.registerCustomWidget(ImageLabel)
        loader.registerCustomWidget(MplCanvas)
        ui_file = QFile("rld-gui.ui")  
        ui_file.open(QFile.ReadOnly)
        self.ui = loader.load(ui_file, None)
        ui_file.close()

        if SIMULATE:
            self.ui.setWindowTitle("MainWindow [SIMULATION MODE - no real hardware]")

        # a floor on window size - below this, some tabs' content (esp. the
        # Calibration and PRTLS image/plot panels) no longer fits and would
        # get silently clipped at the bottom/side with no scrollbar to
        # reveal it. PRTLS needs the most width (two 420px-wide images, each
        # with its own toolbar column beside it, plus the settings panel).
        self.ui.setMinimumSize(1470, 1000)

        # rows 0-1's height is dictated by whatever's in the *right column*
        # there - if Fitting Parameters stays in that same row-pair as
        # Import Calibration Data, their combined height forces the plot's
        # row to be at least that tall too, which starves the O2 image on
        # anything but a very tall window. Import Calibration Data alone is
        # fine to share with the plot (~300px, reasonable); Fitting
        # Parameters and Measurement are moved into the row-pair the O2
        # image spans instead (rows 2-3, which have plenty of room to
        # spare) - same column, so visually they still appear directly
        # under Import Calibration Data with no gap, just no longer
        # fighting the plot for space.
        calib_grid = self.ui.calibration_tab.layout()
        calib_grid.setContentsMargins(11, 4, 11, 8)  # less dead space above the SV plot specifically
        # the old spacer that used to sit at row 3, col 1 needs to go first -
        # otherwise it collides with the wrapper (below) being moved into
        # that slot
        for i in reversed(range(calib_grid.count())):
            item = calib_grid.itemAt(i)
            if item.spacerItem() is not None and calib_grid.getItemPosition(i)[:2] == (3, 1):
                calib_grid.takeAt(i)
        # Fitting Parameters and Measurement both move into the row-pair the
        # O2 image spans (rows 2-3, which have plenty of room to spare), so
        # neither competes with the plot for space. But that row-pair is
        # now *much* taller than either box needs - if they're placed in
        # separate rows there, Qt splits the extra height between the rows
        # and top-aligning each independently just leaves a big gap between
        # them instead of after them. Wrapping them in one tightly-packed
        # container and placing *that* as a single item avoids it: only the
        # wrapper's own (small) total height needs to fit, and all the
        # leftover space collects below Measurement, not between the boxes.
        fit_idx = calib_grid.indexOf(self.ui.calib_fit_gb)
        calib_grid.takeAt(fit_idx)
        meas_idx = calib_grid.indexOf(self.ui.calib_measurement_gb)
        calib_grid.takeAt(meas_idx)
        right_stack_wrapper = QWidget()
        self._calib_right_stack_wrapper = right_stack_wrapper  # watched below (eventFilter) to re-correct its position - see _match_calib_group_gaps
        right_stack_v = QVBoxLayout(right_stack_wrapper)
        right_stack_v.setContentsMargins(0, 0, 0, 0)
        right_stack_v.setSpacing(6)
        right_stack_v.addWidget(self.ui.calib_fit_gb)
        right_stack_v.addWidget(self.ui.calib_measurement_gb)
        calib_grid.addWidget(right_stack_wrapper, 2, 1, 2, 1)
        calib_grid.setAlignment(right_stack_wrapper, Qt.AlignTop)
        right_stack_wrapper.installEventFilter(self)

        # Stern-Volmer Ratio Plot: a new plot (tau0/tau vs pO2, to show the
        # calibration's own linearity) placed directly to the left of the
        # O2 Concentration Image, sharing its row-span (2-3) rather than
        # the Stern-Volmer plot's own (0-1) - a widget occupying only part
        # of a shared grid column can't independently be "half the width
        # of its own cell" while a DIFFERENT widget (sv_plot_gb) shares
        # that same column above it, so both are wrapped together in one
        # QHBoxLayout, placed as a single item at O2 Concentration Image's
        # old grid position - each getting equal (stretch=1) width makes
        # the image exactly half its old width, its own right edge
        # unmoved (still the grid cell's own right edge) and its new left
        # edge landing exactly in the middle, i.e. dragged inward by half.
        o2_idx = calib_grid.indexOf(self.ui.o2_image_gb)
        o2_row, o2_col, o2_rowspan, o2_colspan = calib_grid.getItemPosition(o2_idx)
        calib_grid.takeAt(o2_idx)
        self.ui.sv_ratio_canvas = MplCanvas()
        sv_ratio_gb = QGroupBox("Stern-Volmer Ratio Plot")
        self.ui.sv_ratio_gb = sv_ratio_gb
        sv_ratio_v = QVBoxLayout(sv_ratio_gb)
        sv_ratio_v.addWidget(self.ui.sv_ratio_canvas)
        o2_and_ratio_wrapper = QWidget()
        o2_and_ratio_h = QHBoxLayout(o2_and_ratio_wrapper)
        o2_and_ratio_h.setContentsMargins(0, 0, 0, 0)
        o2_and_ratio_h.addWidget(sv_ratio_gb, stretch=1)
        o2_and_ratio_h.addWidget(self.ui.o2_image_gb, stretch=1)
        calib_grid.addWidget(o2_and_ratio_wrapper, o2_row, o2_col, o2_rowspan, o2_colspan)

        # 330 was already its own natural size (content sizeHint 331,
        # just barely capped) - setFixedHeight forces the real 10%-taller
        # target (330 * 1.1 = 363) instead of just raising the cap, which
        # wouldn't grow it on its own since nothing else demands the
        # extra height. Its own top/left/right stay put (it's placed at
        # row 0 of calibTabGridLayout, so nothing above it shifts), and
        # right_stack_wrapper (Fitting Parameters + Measurement, right
        # below it) moves down by the same amount automatically - see
        # _match_calib_group_gaps, which measures imp.height() fresh
        # every time it re-positions that wrapper.
        self.ui.calib_import_gb.setFixedHeight(round(330 * 1.1))
        # setMaximumHeight alone doesn't force a specific size - Fitting
        # Parameters' own natural content height (226px, with all 7 rows:
        # R2/tau0/Ksv1/Ksv2/f1/f2/buttons) is already below that cap, so it
        # was rendering at 226, not actually growing to fill it.
        # setFixedHeight forces the real 10%-taller target instead (226 * 1.1
        # = 248.6, rounded) - its own top/left/right stay put (it's the
        # first widget in right_stack_v, at no top margin, so it only grows
        # downward), and calib_measurement_gb (right after it in that same
        # layout) shifts down by the same amount automatically.
        self.ui.calib_fit_gb.setFixedHeight(round(226 * 1.1))
        self.ui.calib_measurement_gb.setMaximumHeight(120)
        self.ui.calibration_table_widget.setMaximumHeight(210)  # comfortably fits 6 rows
        self._calib_button_row_natural_y = None  # captured once by _match_calib_add_row_gap, the first time it runs against a genuinely laid-out (but not yet shrunk) Import Calibration Data
        self._calib_add_row_watched = self.ui.calib_add_row_btn  # watched below (eventFilter) to re-correct its position - see _match_calib_add_row_gap
        self.ui.calib_add_row_btn.installEventFilter(self)
        self._calib_remove_row_watched = self.ui.calib_remove_row_btn  # same as above, for '- Remove Row' (both buttons share one row, so both need pinning)
        self.ui.calib_remove_row_btn.installEventFilter(self)
        self.ui.installEventFilter(self)
        self.ui.calibration_table_widget.installEventFilter(self)  # so Ctrl+V paste is caught (see eventFilter)
        # a tab switch doesn't fire a resize event, but a not-yet-visible
        # tab page can report a stale/wrong height when queried - so the
        # split also needs recomputing whenever the Calibration tab
        # actually becomes the active one (this is what was going wrong:
        # maximizing on a different tab computed the split from a height
        # that wasn't real yet, and nothing ever recalculated it afterwards)
        self.ui.main_tab_widget.currentChanged.connect(self._on_tab_changed_resize_calibration)
        QTimer.singleShot(0, self._resize_calibration_split)
        # disable measurement button until camera and controller are connected
        self.ui.image_tau_btn.setEnabled(False)

        self.usb_watcher = USBWatcher()
        self.usb_watcher.usb_event.connect(self.on_usb_event)
        self.usb_watcher.start()
        self.rld = RLD_manager.RLD()  # Initialize RLD manager.
        self.rld_list = []  #for recalling previous measurements in the session if needed. We only add to this list if we measure a new image set or load a previous one.
        self.evicted_measurements = []  # lightweight stand-ins (lifetime image reference + timestamp + number, NO raw frames) for Single Acquisition / loaded measurements that have aged out of rld_list - see _evict_old_measurements and plot_history
        self._cache_cap_warning_shown = False  # the 'older images are being discarded' notice (see image_tau) is shown at most once per session
        self.measurement_counter = 0  # ever-increasing count of measurements taken this session, used for combo labels (independent of MAX_MEASUREMENTS_CACHE eviction, so labels don't get reused after an old entry is evicted)
        self.settings_lock = threading.Lock()  # guards self.rld.params / self.calib_params against races with the PRTL background acquisition thread

        # --- calibration tab state --------------------------------------
        self.calibration_raw_cols = None  # (col1, col2) numpy arrays as read from the imported file, unassigned
        self.calibration_fit_result = None  # (popt, pcov) from the last curve_fit, if any
        self.calib_params = None  # dict(tau0=, Ksv=, f=) currently ACTIVE for O2 conversion (set via Fit button)
        self.calib_r_squared = None  # goodness of fit from the last 'Fit Data' run; None if never fit / cleared by 'Fit Parameters'
        self._last_o2_image = None  # cached pO2 image (with NaNs) for the currently selected measurement/params


        config_file_status = self.rld.load_settings_from_file()  # Load settings from config file
        if config_file_status == 0:
            self.apply_settings_to_gui()  # Apply settings to GUI

        # the camera and serial connection are opened/closed in the main window class
        # other classes only get a reference to the camera/serial connection to use them
        self.camera = xiapi.Camera()
        if self.camera.get_number_devices() > 0:
            # no multi-camera support for now - open the first camera found
            threading.Thread(target=lambda: (self.camera.open_device(), self.update_camera_status_lbl(), self.update_imaging_btn_status())).start() # executed in thread to avoid blocking rest of program while camera opens
        self.serial_connection = None  # Placeholder for serial connection
        if self.usb_watcher.number_of_controllers > 0:
            first_controller_info = next(iter(self.usb_watcher.controllers.values())) # NOTE: code only supports single controller use for now, so if multiple are connected on startup one is basically chosen randomly
            threading.Thread(target=lambda: (self.connect_serial(first_controller_info["serial_port"]), self.update_controller_status_lbl(), self.update_imaging_btn_status())).start()

        #print(dir(self.ui))  # This will list all the attributes (widgets) in the loaded UI

        self.update_camera_status_lbl()
        self.extract_gui_inputs()  # Extract initial GUI inputs
        self.connect_buttons()
        self.connect_combo_boxes()
        self.connect_sliders_and_spinboxes()
        self.plot_preview_images()
        self.connect_preview_signals()
        self.connect_calibration_tab_signals()
        self.plot_o2_preview()
        self.update_sv_plot()
        self.update_sv_ratio_plot()

        # a little extra horizontal padding per tab - "Single Acquisition"
        # was reportedly getting its last character or two clipped on some
        # systems/font-rendering setups (not reproducible in this dev
        # environment's own font metrics, but harmless/safe to add margin
        # for regardless)
        self.ui.main_tab_widget.setStyleSheet("QTabBar::tab { padding: 6px 24px; }")

        # --- PRTL tab (light/dark cycle acquisition automation) ------------
        self.prtl = PRTLController(self)
        self.ui.main_tab_widget.addTab(self.prtl.widget, "Timelapse Imaging")

        # --- PRTLS Analysis tab (post-run data review/analysis) ------------
        self.prtl_analysis = PRTLAnalysisController(self)
        self.ui.main_tab_widget.addTab(self.prtl_analysis.widget, "Timelapse Analysis")

        if self.camera.CAM_OPEN and self.serial_connection and self.serial_connection.is_open:
            self.ui.image_tau_btn.setEnabled(True)
        else:
            self.ui.image_tau_btn.setEnabled(False)

    def apply_settings_to_gui(self):
        self.ui.exposure_sb.setValue(self.rld.params.exposure_time_us)
        self.ui.delay1_sb.setValue(self.rld.params.delay_window1_us) 
        self.ui.delay2_sb.setValue(self.rld.params.delay_window2_us)
        self.ui.end_delay_sb.setValue(self.rld.params.end_delay_us)
        self.ui.pulse_width_sb.setValue(self.rld.params.pulse_width_us)
        self.ui.light_intensity_sb.setValue(self.rld.params.light_intensity)
        self.ui.sets_to_acquire_sb.setValue(self.rld.params.sets_to_acquire)
        self.ui.exposures_per_frame_sb.setValue(self.rld.params.exposures_per_frame)

    def two_site_pO2_from_tau(self, tau, tau0, Ksv1, f1, Ksv2):
        """Bound-method wrapper around the module-level two_site_pO2_from_tau,
        so the PRTL tab can convert a lifetime image to O2 via self.main.* like
        it does everything else, without importing main.py's internals directly."""
        return two_site_pO2_from_tau(tau, tau0, Ksv1, f1, Ksv2)


# region device management

    def update_controller_status_lbl(self):
        if self.serial_connection and self.serial_connection.is_open:
            self.ui.controller_status_lbl.setText("✅") 
        elif self.usb_watcher.number_of_controllers > 0:
            self.ui.controller_status_lbl.setText("🔌")
        else:
            self.ui.controller_status_lbl.setText("❌")

    def update_camera_status_lbl(self):
        if self.camera.CAM_OPEN: 
            self.ui.camera_status_lbl.setText("✅")
            #print("set label to check")
        elif self.usb_watcher.number_of_cameras > 0:
            self.ui.camera_status_lbl.setText("🔌") # at the moment, this is never displayed because camera.open_device() blocks repaint of the widget (also freezes everything else)
            #could be fixed by threading the camera opening, but not a high priority at the moment
            #print("set label to plug")
        else:
            self.ui.camera_status_lbl.setText("❌")
            #print("set label to cross")

    def update_imaging_btn_status(self):
        # Enable or disable measurement button based on both devices being connected
        if self.camera.CAM_OPEN and self.serial_connection and self.serial_connection.is_open:
            self.ui.image_tau_btn.setEnabled(True)
        else:
            self.ui.image_tau_btn.setEnabled(False)

    def connect_serial(self, serial_port):
        #print("connect_serial: nr of controllers", self.usb_watcher.number_of_controllers)
        if (self.usb_watcher.number_of_controllers > 0) and (self.serial_connection is None):
            try:
                #print(f"connecting to serial port: {serial_port")
                self.serial_connection = serial.Serial(serial_port, baudrate=115200, timeout=1)
                # TODO: send serial command ("ID") and read response to confirm a compatible controller (with right firmware version) is connected 
            except serial.SerialException as e:
                print(f"Error opening serial port {serial_port}: {e}")
            self.update_controller_status_lbl()

    def on_usb_event(self, action, type_of_device, info):
        #a bit redundant, but ensures the status labels are always correct
        self.update_camera_status_lbl()
        self.update_controller_status_lbl()
        
        if action == "added":
            #print(f"USB event: {action} - {type_of_device}")
            #print("type of device: ", type_of_device)
            #print("number of controllers: on_usb_event", self.usb_watcher.number_of_controllers)
            if "controller" in type_of_device:
                threading.Thread(target=lambda: (self.connect_serial(info["serial_port"]), self.update_controller_status_lbl(), self.update_imaging_btn_status())).start()

            if "camera" in type_of_device:
                if not self.camera.CAM_OPEN and self.camera.get_number_devices() > 0:
                    threading.Thread(target=lambda: (self.camera.open_device(), self.update_camera_status_lbl(), self.update_imaging_btn_status())).start()  # NOTE: for multi-camera implementation get serial number from info and use function self.camera.open_device_by_SN() instead. Depending on OS the SN must be clipped
            

        if action == "removed":
            #print(f"USB event: {action} - {type_of_device}")
            if "controller" in type_of_device:
                #not a super clean solution, but it works for now
                #problem: user could connect multiple controllers
                if self.serial_connection and self.serial_connection.is_open:
                    self.serial_connection.close()
                self.serial_connection = None    
                self.update_controller_status_lbl()        
            if "camera" in type_of_device:
                if self.camera.CAM_OPEN:
                    # Close camera safely. camera.is_isexist() throws an error if the camera is already removed but CAM_OPEN is still True 
                    # is_isexist() seems completely useless
                    self.camera.close_device()
                    self.update_camera_status_lbl()

            self.update_imaging_btn_status()


#endregion

#region GUI connections
    def connect_combo_boxes(self):
        self.ui.select_measurement_cb.currentIndexChanged.connect(self.change_measurement_selection)
    
    def connect_buttons(self):
        """Connect button signals to their respective slots."""
        self.ui.load_image_sets_btn.clicked.connect(self.load_measurement)
        self.ui.save_lifetime_image_btn.clicked.connect(self.save_lifetime_image)
        self.ui.image_tau_btn.clicked.connect(self.image_tau)
        self.ui.save_images_btn.clicked.connect(self.save_measurement_folder_dialog)
        self.ui.load_settings_btn.clicked.connect(self.load_settings)
        self.ui.save_settings_btn.clicked.connect(self.save_settings)
        self.ui.clear_measurements_btn.clicked.connect(self.clear_measurements)
        self.ui.clear_selected_measurement_btn.clicked.connect(self.clear_selected_measurement)
        self.ui.save_o2_image_ckb.toggled.connect(self.on_save_o2_image_ckb_toggled)

    def on_save_o2_image_ckb_toggled(self, checked):
        """The 'Save O2 image' toggle requires an active calibration (set via
        the Fit button on the Calibration tab) since there would otherwise
        be nothing to convert lifetimes with. Block turning it on without one."""
        if checked and self.calib_params is None:
            self.ui.save_o2_image_ckb.blockSignals(True)
            self.ui.save_o2_image_ckb.setChecked(False)
            self.ui.save_o2_image_ckb.blockSignals(False)
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Warning)
            msg.setText("No calibration loaded.")
            msg.setWindowTitle("Warning")
            msg.exec()

    def connect_sliders_and_spinboxes(self):
        """Synchronize sliders and spinboxes."""
        # Window 1
        self.ui.window1_min_hs.valueChanged.connect(self.ui.window1_min_sb.setValue)
        self.ui.window1_min_sb.valueChanged.connect(self.ui.window1_min_hs.setValue)
        self.ui.window1_max_hs.valueChanged.connect(self.ui.window1_max_sb.setValue)
        self.ui.window1_max_sb.valueChanged.connect(self.ui.window1_max_hs.setValue)

        # Window 2
        self.ui.window2_min_hs.valueChanged.connect(self.ui.window2_min_sb.setValue)
        self.ui.window2_min_sb.valueChanged.connect(self.ui.window2_min_hs.setValue)
        self.ui.window2_max_hs.valueChanged.connect(self.ui.window2_max_sb.setValue)
        self.ui.window2_max_sb.valueChanged.connect(self.ui.window2_max_hs.setValue)

        # Dark Frame
        self.ui.dark_min_hs.valueChanged.connect(self.ui.dark_min_sb.setValue)
        self.ui.dark_min_sb.valueChanged.connect(self.ui.dark_min_hs.setValue)
        self.ui.dark_max_hs.valueChanged.connect(self.ui.dark_max_sb.setValue)
        self.ui.dark_max_sb.valueChanged.connect(self.ui.dark_max_hs.setValue)

        # Decay Time
        self.ui.lifetime_min_hs.valueChanged.connect(self.ui.lifetime_min_sb.setValue)
        self.ui.lifetime_min_sb.valueChanged.connect(self.ui.lifetime_min_hs.setValue)
        self.ui.lifetime_max_hs.valueChanged.connect(self.ui.lifetime_max_sb.setValue)
        self.ui.lifetime_max_sb.valueChanged.connect(self.ui.lifetime_max_hs.setValue)

        #delay spinboxes
        self.ui.delay1_sb.editingFinished.connect(self.validate_delay1_sb)
        self.ui.delay2_sb.editingFinished.connect(self.validate_delay2_sb)
        self.ui.pulse_width_sb.editingFinished.connect(self.validate_pulse_width_sb)

    def connect_preview_signals(self):
        # Window 1
        self.ui.window1_min_sb.valueChanged.connect(self.plot_window1_preview)
        self.ui.window1_max_sb.valueChanged.connect(self.plot_window1_preview)
        self.ui.window1_min_hs.valueChanged.connect(self.plot_window1_preview)
        self.ui.window1_max_hs.valueChanged.connect(self.plot_window1_preview)
        # Window 2
        self.ui.window2_min_sb.valueChanged.connect(self.plot_window2_preview)
        self.ui.window2_max_sb.valueChanged.connect(self.plot_window2_preview)
        self.ui.window2_min_hs.valueChanged.connect(self.plot_window2_preview)
        self.ui.window2_max_hs.valueChanged.connect(self.plot_window2_preview)
        # Dark Frame
        self.ui.dark_min_sb.valueChanged.connect(self.plot_dark_preview)
        self.ui.dark_max_sb.valueChanged.connect(self.plot_dark_preview)
        self.ui.dark_min_hs.valueChanged.connect(self.plot_dark_preview)
        self.ui.dark_max_hs.valueChanged.connect(self.plot_dark_preview)
        # Lifetime
        self.ui.lifetime_min_sb.valueChanged.connect(self.plot_lifetime_preview)
        self.ui.lifetime_max_sb.valueChanged.connect(self.plot_lifetime_preview)
        self.ui.lifetime_min_hs.valueChanged.connect(self.plot_lifetime_preview)
        self.ui.lifetime_max_hs.valueChanged.connect(self.plot_lifetime_preview)

#endregion

#region plotting

    def plot_window1_preview(self):
        if self.rld and self.rld.image_dict and len(self.rld.image_dict["window1"]) > 0:
            # for RGB images, preview only the first channel
            if self.rld.image_dict["window1"][0].ndim == 3 and self.rld.image_dict["window1"][0].shape[2] == 3:
                window1_img = self.rld.image_dict["window1"][0][:, :, 0]
            else:
                window1_img = self.rld.image_dict["window1"][0]
            window1_min = self.ui.window1_min_sb.value()
            window1_max = self.ui.window1_max_sb.value()
            self.ui.window1_lbl.set_image(window1_img, vmin=window1_min, vmax=window1_max, cmap='gray')
        else:
            # Clear the label if no window1 image is available
            self.ui.window1_lbl.clear()
            self.ui.window1_lbl.setText("No window 1 image")
            self.ui.window1_lbl.setAlignment(Qt.AlignCenter)

    def plot_window2_preview(self):
        if self.rld and self.rld.image_dict and len(self.rld.image_dict["window2"]) > 0:
            if self.rld.image_dict["window2"][0].ndim == 3 and self.rld.image_dict["window2"][0].shape[2] == 3:
                window2_img = self.rld.image_dict["window2"][0][:, :, 0]
            else:
                window2_img = self.rld.image_dict["window2"][0]
            window2_min = self.ui.window2_min_sb.value()
            window2_max = self.ui.window2_max_sb.value()
            self.ui.window2_lbl.set_image(window2_img, vmin=window2_min, vmax=window2_max, cmap='gray')
        else:
            # Clear the label if no window2 image is available
            self.ui.window2_lbl.clear()
            self.ui.window2_lbl.setText("No window 2 image")
            self.ui.window2_lbl.setAlignment(Qt.AlignCenter)

    def plot_dark_preview(self):
        if self.rld and self.rld.image_dict and len(self.rld.image_dict["dark"]) > 0:
            if self.rld.image_dict["dark"][0].ndim == 3 and self.rld.image_dict["dark"][0].shape[2] == 3:
                dark_img = self.rld.image_dict["dark"][0][:, :, 0]
            else:
                dark_img = self.rld.image_dict["dark"][0]
            dark_min = self.ui.dark_min_sb.value()
            dark_max = self.ui.dark_max_sb.value()
            self.ui.dark_lbl.set_image(dark_img, vmin=dark_min, vmax=dark_max, cmap='gray')
        else:
            # Clear the label if no dark image is available
            self.ui.dark_lbl.clear()
            self.ui.dark_lbl.setText("No dark image")
            self.ui.dark_lbl.setAlignment(Qt.AlignCenter)

    def plot_lifetime_preview(self):
        if self.rld and self.rld.average_lifetime is not None:
            if self.rld.average_lifetime.ndim == 3 and self.rld.average_lifetime.shape[2] == 3:
                lifetime_img = self.rld.average_lifetime[:, :, 0]
            else:
                lifetime_img = self.rld.average_lifetime
            lifetime_min = self.ui.lifetime_min_sb.value()
            lifetime_max = self.ui.lifetime_max_sb.value()
            self.ui.lifetime_lbl.set_image(lifetime_img, vmin=lifetime_min, vmax=lifetime_max, cmap='plasma')
        else:
            # Clear the label if no lifetime image is available
            self.ui.lifetime_lbl.clear()
            self.ui.lifetime_lbl.setText("No lifetime image")
            self.ui.lifetime_lbl.setAlignment(Qt.AlignCenter)

    def plot_preview_images(self):
        self.plot_window1_preview()
        self.plot_window2_preview()  
        self.plot_dark_preview()
        self.plot_lifetime_preview()

#endregion

#region Calibration tab

    def connect_calibration_tab_signals(self):
        """Wire up all widgets on the Calibration tab."""
        # editable now - the user can either import a file or type values in
        # directly; edits are validated when Fit Data is pressed
        self.ui.calibration_table_widget.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.ui.import_calibration_btn.clicked.connect(self.import_calibration_file)
        self.ui.calib_clear_all_btn.clicked.connect(self.clear_calibration_data)
        self.ui.calib_add_row_btn.clicked.connect(self.add_calibration_table_row)
        self.ui.calib_remove_row_btn.clicked.connect(self.remove_calibration_table_row)
        self._setup_calibration_column_header()
        self.ui.calibration_table_widget.itemChanged.connect(self._center_calibration_cell)
        # a handful of blank rows to start with, so typing data in by hand
        # doesn't require clicking '+' first
        if self.ui.calibration_table_widget.rowCount() == 0:
            self.ui.calibration_table_widget.setRowCount(6)
        self.ui.fit_data_btn.clicked.connect(self.auto_fit_calibration)
        self.ui.fit_parameters_btn.clicked.connect(self.fit_parameters_clicked)
        self._align_r_squared_label()
        self.ui.f_sb.valueChanged.connect(self._update_f2_label)
        self._update_f2_label()  # initialize with whatever f1 starts at

        self.ui.calib_measurement_cb.currentIndexChanged.connect(self.refresh_o2_image)
        self.ui.save_o2_image_btn.clicked.connect(self.save_o2_image)

        # O2 image min/max slider <-> spinbox sync + live re-render (reuses cached image, no recompute)
        self.ui.o2_min_hs.valueChanged.connect(self.ui.o2_min_sb.setValue)
        self.ui.o2_min_sb.valueChanged.connect(self.ui.o2_min_hs.setValue)
        self.ui.o2_max_hs.valueChanged.connect(self.ui.o2_max_sb.setValue)
        self.ui.o2_max_sb.valueChanged.connect(self.ui.o2_max_hs.setValue)
        self.ui.o2_min_sb.valueChanged.connect(self.plot_o2_preview)
        self.ui.o2_max_sb.valueChanged.connect(self.plot_o2_preview)

    def add_calibration_table_row(self):
        table = self.ui.calibration_table_widget
        table.insertRow(table.rowCount())

    def remove_calibration_table_row(self):
        table = self.ui.calibration_table_widget
        if table.rowCount() > 0:
            table.removeRow(table.rowCount() - 1)

    def _read_and_validate_calibration_table(self, show_errors=True):
        """Reads every row of the calibration table (populated by either
        Import File... or typed in directly), validates it, and highlights
        any problem cells in red. A row must have BOTH cells filled with a
        number, or both left blank (ignored) - one filled and one blank (the
        '10 points in one column, 9 in the other' case) or a non-numeric
        entry are both reported as errors. Returns (col1, col2) numpy arrays
        of the valid pairs and updates self.calibration_raw_cols, or None if
        there were problems or fewer than 2 complete valid rows."""
        table = self.ui.calibration_table_widget
        problems = []
        col1_vals, col2_vals = [], []
        for row in range(table.rowCount()):
            item1 = table.item(row, 0)
            item2 = table.item(row, 1)
            text1 = item1.text().strip() if item1 else ""
            text2 = item2.text().strip() if item2 else ""
            for it in (item1, item2):
                if it is not None:
                    it.setBackground(QBrush())  # clear any stale error highlight first
            if text1 == "" and text2 == "":
                continue  # blank row, ignore
            ok1 = text1 != "" and self._is_number(text1)
            ok2 = text2 != "" and self._is_number(text2)
            if not ok1:
                if not item1:
                    item1 = QTableWidgetItem("")
                    table.setItem(row, 0, item1)
                item1.setBackground(QColor("#e06c75"))
                reason1 = "missing a value" if text1 == "" else f"'{text1}' is not a number"
                problems.append(f"Row {row + 1}, column 1: {reason1}.")
            if not ok2:
                if not item2:
                    item2 = QTableWidgetItem("")
                    table.setItem(row, 1, item2)
                item2.setBackground(QColor("#e06c75"))
                reason2 = "missing a value" if text2 == "" else f"'{text2}' is not a number"
                problems.append(f"Row {row + 1}, column 2: {reason2}.")
            if ok1 and ok2:
                col1_vals.append(float(text1))
                col2_vals.append(float(text2))

        if problems:
            if show_errors:
                preview = "\n".join(problems[:8])
                if len(problems) > 8:
                    preview += f"\n...and {len(problems) - 8} more."
                msg = QMessageBox()
                msg.setIcon(QMessageBox.Warning)
                msg.setText(f"The calibration data has {len(problems)} problem(s) "
                            f"(highlighted in red):\n\n{preview}")
                msg.setWindowTitle("Invalid calibration data")
                msg.exec()
            return None

        if len(col1_vals) < 2:
            if show_errors:
                msg = QMessageBox()
                msg.setIcon(QMessageBox.Warning)
                msg.setText("At least 2 complete data points (both columns filled) are needed to fit.")
                msg.setWindowTitle("Not enough data")
                msg.exec()
            return None

        result = (np.array(col1_vals), np.array(col2_vals))
        self.calibration_raw_cols = result
        return result

    # --- importing calibration data --------------------------------------

    @staticmethod
    def _is_number(s):
        try:
            float(s)
            return True
        except (TypeError, ValueError):
            return False

    @classmethod
    def _parse_calibration_file(cls, file_path):
        """Parse a tab-, comma-, semicolon- or whitespace-delimited text file
        containing two numeric columns. An optional single header row is
        detected and skipped automatically. Returns (col1, col2) as numpy
        arrays, or None if no valid numeric data could be found."""
        with open(file_path, "r", encoding="utf-8-sig", errors="replace") as fh:
            text = fh.read()
        lines = [ln for ln in text.splitlines() if ln.strip() != ""]
        if not lines:
            return None

        # detect delimiter: try the standard csv sniffer first (handles comma/
        # tab/semicolon robustly), then fall back to simple heuristics/whitespace
        sample = "\n".join(lines[:10])
        delimiter = None
        try:
            delimiter = csv.Sniffer().sniff(sample, delimiters=",\t;").delimiter
        except csv.Error:
            for candidate in ("\t", ",", ";"):
                if candidate in lines[0]:
                    delimiter = candidate
                    break
            # otherwise leave delimiter=None -> split on whitespace below

        rows = []
        for ln in lines:
            parts = [p.strip() for p in ln.split(delimiter)] if delimiter else ln.split()
            rows.append(parts)

        start_idx = 0
        if len(rows[0]) >= 2 and not (cls._is_number(rows[0][0]) and cls._is_number(rows[0][1])):
            start_idx = 1  # first row looks like a header, skip it

        col1, col2 = [], []
        for r in rows[start_idx:]:
            if len(r) < 2 or not (cls._is_number(r[0]) and cls._is_number(r[1])):
                continue
            col1.append(float(r[0]))
            col2.append(float(r[1]))

        if len(col1) < 2:
            return None
        return np.array(col1), np.array(col2)

    def import_calibration_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Import Calibration Data", os.getcwd(),
            "Data files (*.csv *.txt *.tsv *.dat);;All files (*)")
        if not file_path:
            return

        parsed = self._parse_calibration_file(file_path)
        if parsed is None:
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Warning)
            msg.setText("Could not find two numeric columns in the selected file.")
            msg.setWindowTitle("Import failed")
            msg.exec()
            return

        self.calibration_raw_cols = parsed  # (col1, col2)

        # reset column assignment to the default: lifetime = column 1, O2 = column 2
        self.lifetime_col = 1
        self.o2_col = 2
        self._update_calibration_headers()

        self.populate_calibration_table()
        self.auto_fit_calibration()

    def clear_calibration_data(self):
        """'Clear All': empties the calibration table back to its own
        starting state (6 blank rows) and clears whatever's currently
        active for O2 conversion (self.calib_params) - whether that came
        from data that was ever imported/typed in and fit, or from
        parameters entered directly via 'Fit Parameters' with no
        calibration data involved at all - so the Stern-Volmer
        Calibration plot goes back to empty either way, not just when
        there happened to be raw data behind what it was showing."""
        self.calibration_raw_cols = None
        table = self.ui.calibration_table_widget
        table.blockSignals(True)
        table.setRowCount(0)
        table.setRowCount(6)
        table.blockSignals(False)

        with self.settings_lock:
            self.calib_params = None
        self.calib_r_squared = None
        self._update_r_squared_label()
        self.update_sv_plot()
        self.update_sv_ratio_plot()
        self.refresh_o2_image()

    def populate_calibration_table(self):
        table = self.ui.calibration_table_widget
        if self.calibration_raw_cols is None:
            table.setRowCount(0)
            return
        col1, col2 = self.calibration_raw_cols
        table.setRowCount(len(col1))
        table.blockSignals(True)
        for i in range(len(col1)):
            item1 = QTableWidgetItem(f"{col1[i]:g}")
            item2 = QTableWidgetItem(f"{col2[i]:g}")
            item1.setTextAlignment(Qt.AlignCenter)
            item2.setTextAlignment(Qt.AlignCenter)
            table.setItem(i, 0, item1)
            table.setItem(i, 1, item2)
        table.blockSignals(False)

    def get_calibration_tau_pO2(self):
        """Returns (tau_data, pO2_data) according to the current column
        assignment, or None if no calibration data has been imported."""
        if self.calibration_raw_cols is None:
            return None
        col1, col2 = self.calibration_raw_cols
        if self.lifetime_col == 1:
            return col1, col2  # tau, pO2
        else:
            return col2, col1  # tau, pO2

    def _center_calibration_cell(self, item):
        if item.textAlignment() != Qt.AlignCenter:
            table = self.ui.calibration_table_widget
            table.blockSignals(True)
            item.setTextAlignment(Qt.AlignCenter)
            table.blockSignals(False)

    def _paste_into_calibration_table(self):
        """Ctrl+V into the calibration table: accepts tab-separated (Excel/
        Sheets copy) or comma-separated text, pasting starting at the
        currently selected cell and adding rows automatically if the pasted
        block has more rows than the table currently does."""
        text = QApplication.clipboard().text()
        if not text.strip():
            return
        rows = [r for r in text.replace("\r\n", "\n").replace("\r", "\n").split("\n") if r.strip() != ""]
        if not rows:
            return

        table = self.ui.calibration_table_widget
        start_row = table.currentRow()
        start_col = table.currentColumn()
        if start_row < 0:
            start_row = 0
        if start_col < 0:
            start_col = 0

        needed_rows = start_row + len(rows)
        if needed_rows > table.rowCount():
            table.setRowCount(needed_rows)

        table.blockSignals(True)
        for i, line in enumerate(rows):
            cells = line.split("\t") if "\t" in line else line.split(",")
            for j, raw_value in enumerate(cells):
                col = start_col + j
                if col >= table.columnCount():
                    break
                value = raw_value.strip()
                item = table.item(start_row + i, col)
                if item is None:
                    item = QTableWidgetItem()
                    table.setItem(start_row + i, col, item)
                item.setText(value)
                item.setTextAlignment(Qt.AlignCenter)
        table.blockSignals(False)

    def _on_tab_changed_resize_calibration(self, index):
        if self.ui.main_tab_widget.widget(index) is self.ui.calibration_tab:
            # the newly-active page isn't fully laid out yet at the exact
            # moment this signal fires (querying its height here can still
            # return the previous tab's stale size) - defer one event loop
            # turn so Qt has actually finished showing/sizing it first
            QTimer.singleShot(0, self._resize_calibration_split)

    def _resize_calibration_split(self):
        """Deterministically splits the Calibration tab's left column
        between the Stern-Volmer plot and the O2 image, recalculated on
        every resize (and every time this tab becomes active - see the
        note where this is connected for why that's also needed)."""
        tab = self.ui.calibration_tab
        total_h = tab.height()
        if total_h <= 150:
            return  # not laid out yet
        # Import Calibration Data still shares a row-pair with the plot;
        # Fitting Parameters + Measurement (stacked in the O2 image's own
        # row-pair - see __init__) set a similar floor under the O2 image.
        sv_floor = self.ui.calib_import_gb.maximumHeight() + 10
        o2_floor = self.ui.calib_fit_gb.maximumHeight() + self.ui.calib_measurement_gb.maximumHeight() + 20
        available = total_h - 30  # tab margins
        # O2 image matches how big the Single Acquisition tab's own images
        # currently render at (queried directly, so it tracks that tab's
        # actual size rather than an independent guess) - the Stern-Volmer
        # plot gets whatever's left, which is now the majority of the space.
        sa_image_h = self.ui.window1_lbl.height()
        if sa_image_h < 100:
            sa_image_h = 340  # Single Acquisition hasn't been laid out yet - a reasonable fallback
        o2_h = max(o2_floor, sa_image_h + 100)  # +100 for O2's own title/contrast-slider rows
        sv_h = available - o2_h
        if sv_h < sv_floor:
            sv_h = sv_floor
            o2_h = max(available - sv_h, o2_floor)
        # 10% shorter than this split would otherwise give it, per
        # explicit request - applied last, after the floor/available-
        # space split above, so it's a flat 10% off whatever height this
        # tab's own current size would otherwise produce, not a one-time
        # fixed pixel value. Its own top/left/right stay put (row 0 of
        # calibTabGridLayout, so nothing above or beside it shifts) - only
        # the bottom edge moves up, into the (already unused) row 1 gap
        # below it; o2_image_gb's own height is set separately below and
        # is unaffected by this.
        sv_h *= 0.9
        self.ui.sv_plot_gb.setFixedHeight(int(sv_h))
        # leaves room for the groupbox's own title + top/bottom margins so
        # the canvas can't overflow past the bottom of its own box (which
        # was cutting the box's border off at the bottom edge)
        self.ui.sv_plot_canvas.setFixedHeight(int(max(sv_h - 45, 150)))
        self.ui.o2_image_gb.setFixedHeight(int(o2_h))
        self._match_calib_group_gaps()
        # setFixedHeight above can take one more event-loop turn to
        # actually reposition calib_fit_gb/calib_measurement_gb (they're
        # siblings of o2_image_gb, whose own height just changed) before
        # a fresh geometry query here would reflect it
        QTimer.singleShot(0, self._match_calib_group_gaps)

    def _match_calib_group_gaps(self):
        """Matches the gap between Import Calibration Data's own bottom
        edge and Fitting Parameters' own top edge to the (separately
        fixed, 6px - see __init__'s right_stack_v.setSpacing) gap already
        between Fitting Parameters' bottom edge and Measurement's top
        edge. calib_fit_gb and calib_measurement_gb are both reparented
        at runtime into one wrapper widget (see __init__), grid-placed
        starting at row 2 so as not to compete with the plot/O2 image for
        space - which leaves an empty row 1 between it and Import
        Calibration Data at row 0, and that empty row's own height (partly
        driven by what the Stern-Volmer plot needs from the SAME row in
        the other column - see the grid's own row-sharing) is what was
        producing a much bigger gap there than the one below Fitting
        Parameters. Adjusting the grid's own margins/row-heights to fix
        this would risk also disturbing that plot/O2-image sizing, which
        _resize_calibration_split (called right before this) already
        computes deliberately - so instead, this repositions the wrapper
        directly (fit_gb sits flush at its own top, so moving the wrapper
        moves fit_gb identically), leaving the grid's own row sizing, and
        everything it's balancing, untouched."""
        imp = self.ui.calib_import_gb
        fit = self.ui.calib_fit_gb
        meas = self.ui.calib_measurement_gb
        tab = self.ui.calibration_tab
        wrapper = fit.parentWidget()
        imp_pos = imp.mapTo(tab, QPoint(0, 0))
        fit_pos = fit.mapTo(tab, QPoint(0, 0))
        meas_pos = meas.mapTo(tab, QPoint(0, 0))
        if imp_pos.y() <= 0 and fit_pos.y() <= 0:
            return  # not genuinely laid out yet - see _align_plot_toolbars in prtl_analysis.py for the same reasoning

        reference_gap = meas_pos.y() - (fit_pos.y() + fit.height())
        # wrapper's parent is calibration_tab directly, so wrapper.y() is
        # already in that same coordinate frame - no mapTo needed for it
        target_wrapper_y = imp_pos.y() + imp.height() + reference_gap
        if wrapper.y() != target_wrapper_y:
            wrapper.move(wrapper.x(), target_wrapper_y)

        self._match_calib_add_row_gap()

    def _match_calib_add_row_gap(self):
        """Matches the gap between '+ Add Row'/'- Remove Row''s own
        (shared) row and Import Calibration Data's own bottom edge to the
        gap already between 'Fit Data''s own bottom edge and Fitting
        Parameters' own bottom edge - not by moving the buttons (their
        own upper/left/right positions stay exactly where the row already
        naturally places them), but by shrinking Import Calibration
        Data's own height so its bottom edge comes to meet them instead,
        as if its bottom edge were being dragged inward. Both buttons
        need pinning, not just adjusting the groupbox's height alone:
        calib_import_gb's internal grid reflows its OWN row positions
        whenever its overall height changes (confirmed directly - a
        naive setFixedHeight() on its own visibly dragged both buttons
        up with it, not just closing the gap below them), so without
        this the buttons would drift along with every shrink instead of
        staying put."""
        fit_btn = self.ui.fit_data_btn
        fit_gb = self.ui.calib_fit_gb
        add_row_btn = self.ui.calib_add_row_btn
        remove_row_btn = self.ui.calib_remove_row_btn
        import_gb = self.ui.calib_import_gb
        tab = self.ui.calibration_tab
        fit_btn_pos = fit_btn.mapTo(tab, QPoint(0, 0))
        fit_gb_pos = fit_gb.mapTo(tab, QPoint(0, 0))
        if fit_btn_pos.y() <= 0 and fit_gb_pos.y() <= 0:
            return  # not genuinely laid out yet - see _align_plot_toolbars in prtl_analysis.py for the same reasoning
        reference_gap = (fit_gb_pos.y() + fit_gb.height()) - (fit_btn_pos.y() + fit_btn.height())

        # Captured exactly once, the first time this runs - both buttons'
        # own natural row position, at whatever fixed height __init__
        # gave Import Calibration Data (363px), before this method has
        # ever shrunk it. Re-measuring on every call instead would
        # capture an already-shrunk layout's row position on the second
        # call onward, compounding the shrink further each time rather
        # than converging on a stable target.
        if self._calib_button_row_natural_y is None:
            self._calib_button_row_natural_y = add_row_btn.y()
        target_y = self._calib_button_row_natural_y

        # add_row_btn/remove_row_btn's parent is calib_import_gb
        # directly, so their own .y()/.x() are already in that same
        # coordinate frame
        if add_row_btn.y() != target_y:
            add_row_btn.move(add_row_btn.x(), target_y)
        if remove_row_btn.y() != target_y:
            remove_row_btn.move(remove_row_btn.x(), target_y)

        target_height = target_y + add_row_btn.height() + reference_gap
        if import_gb.height() != target_height:
            import_gb.setFixedHeight(target_height)

    def eventFilter(self, obj, event):
        if getattr(self, "_shutting_down", False):
            return False
        try:
            if obj is self.ui and event.type() == QEvent.Close:
                # stop touching any Qt objects once teardown has started -
                # self.ui is the actual displayed window, so its Close
                # event (not a closeEvent override on self) is what fires
                self._shutting_down = True
                return False
            if obj is self.ui and event.type() == QEvent.Resize:
                self._resize_calibration_split()
            elif obj is getattr(self, "_calib_right_stack_wrapper", None) and event.type() in (QEvent.Move, QEvent.Resize):
                # The grid layout re-asserts its own computed position for
                # this widget on essentially any layout recompute, not just
                # explicit resize/tab-switch (a one-shot correction from
                # _resize_calibration_split alone kept getting silently
                # overwritten a moment later) - watching its own Move/
                # Resize events and re-correcting each time is what
                # actually keeps it in place. Safe from recursion: once
                # positioned correctly, _match_calib_group_gaps's own
                # `if wrapper.y() != target` guard stops it from calling
                # move() again, so this converges rather than looping.
                self._match_calib_group_gaps()
            elif obj in (getattr(self, "_calib_add_row_watched", None), getattr(self, "_calib_remove_row_watched", None)) \
                    and event.type() in (QEvent.Move, QEvent.Resize):
                # same reasoning as the wrapper branch just above, for
                # calib_add_row_btn/calib_remove_row_btn specifically (see _match_calib_add_row_gap)
                self._match_calib_add_row_gap()
            elif obj is self.ui.calibration_table_widget and event.type() == QEvent.KeyPress:
                if event.matches(QKeySequence.Paste):
                    self._paste_into_calibration_table()
                    return True
            return super().eventFilter(obj, event)
        except Exception:
            # underlying Qt objects can already be torn down during
            # interpreter shutdown - nothing meaningful to do with the
            # event at that point, so just let it pass through
            return False

    def _setup_calibration_column_header(self):
        """Replaces the table's native header with a custom one: a label per
        column plus a double-headed arrow exactly between them that swaps
        which column is lifetime vs pO2 (replacing the old 'Lifetime
        column'/'O2 concentration column' spin boxes). The pO2 side is
        outlined and clickable to change its unit."""
        self.lifetime_col = 1
        self.o2_col = 2
        self.po2_unit_label = "% Air Sat"

        table = self.ui.calibration_table_widget
        table.horizontalHeader().hide()

        layout = self.ui.calib_import_gb.layout()
        idx = layout.indexOf(table)
        row, col, rowspan, colspan = layout.getItemPosition(idx)
        layout.takeAt(idx)

        wrapper = QWidget()
        wrapper_v = QVBoxLayout(wrapper)
        wrapper_v.setContentsMargins(0, 0, 0, 0)
        wrapper_v.setSpacing(2)

        header_row = QHBoxLayout()
        self.calib_col1_hdr_lbl = QLabel()
        self.calib_col1_hdr_lbl.setAlignment(Qt.AlignCenter)
        self.calib_col2_hdr_lbl = QLabel()
        self.calib_col2_hdr_lbl.setAlignment(Qt.AlignCenter)
        self.calib_swap_btn = QToolButton()
        self.calib_swap_btn.setText("\u2194")  # LEFT RIGHT ARROW - double-headed
        self.calib_swap_btn.setToolTip("Swap which column is lifetime vs pO2")
        self.calib_swap_btn.setCursor(Qt.PointingHandCursor)
        self.calib_swap_btn.setFixedSize(26, 22)
        self.calib_swap_btn.setStyleSheet(
            "QToolButton { border: 1px solid #7fbbb3; border-radius: 4px; font-weight: bold; } "
            "QToolButton:hover { background-color: rgba(127, 187, 179, 40); }"
        )
        self.calib_swap_btn.clicked.connect(self._swap_calibration_columns)
        header_row.addWidget(self.calib_col1_hdr_lbl, stretch=1)
        header_row.addWidget(self.calib_swap_btn)
        header_row.addWidget(self.calib_col2_hdr_lbl, stretch=1)
        wrapper_v.addLayout(header_row)
        wrapper_v.addWidget(table)

        layout.addWidget(wrapper, row, col, rowspan, colspan)
        self._update_calibration_headers()

    def _update_calibration_headers(self):
        lifetime_is_col1 = self.lifetime_col == 1
        tau_text = "\u03c4 (\u00b5s)"
        po2_text = f"pO2 ({self.po2_unit_label})"
        col1_text = tau_text if lifetime_is_col1 else po2_text
        col2_text = po2_text if lifetime_is_col1 else tau_text
        self.calib_col1_hdr_lbl.setText(col1_text)
        self.calib_col2_hdr_lbl.setText(col2_text)

        po2_lbl = self.calib_col2_hdr_lbl if lifetime_is_col1 else self.calib_col1_hdr_lbl
        tau_lbl = self.calib_col1_hdr_lbl if lifetime_is_col1 else self.calib_col2_hdr_lbl
        # clickable to change the pO2 unit - no border at rest, only on
        # hover (border + background together), matching the other buttons
        po2_lbl.setStyleSheet(
            "QLabel { font-weight: bold; border: 1px solid transparent; border-radius: 3px; padding: 2px; } "
            "QLabel:hover { border: 1px solid #7fbbb3; background-color: rgba(127, 187, 179, 30); }"
        )
        po2_lbl.setToolTip("Click to change the pO2 unit")
        po2_lbl.setCursor(Qt.PointingHandCursor)
        po2_lbl.mousePressEvent = lambda event: self._show_po2_unit_menu()
        tau_lbl.setStyleSheet("QLabel { font-weight: bold; padding: 2px; }")
        tau_lbl.setToolTip("")
        tau_lbl.setCursor(Qt.ArrowCursor)
        tau_lbl.mousePressEvent = lambda event: None

        # keep the Stern-Volmer plot / Ksv1 label / PRTLS O2 display in sync
        self.ui.ksv_lbl.setText(f"Ksv1 ({self.po2_unit_label}\u207b\u00b9)")
        self.update_sv_plot()
        self.update_sv_ratio_plot()
        self.refresh_o2_image()
        if hasattr(self, "prtl"):
            self.prtl.set_po2_unit_label(self.po2_unit_label)

    def _show_po2_unit_menu(self):
        menu = QMenu(self.ui)
        for unit in ("% Air Sat", "\u00b5mol/L", "hPa"):
            action = menu.addAction(unit)
            action.setCheckable(True)
            action.setChecked(unit == self.po2_unit_label)
        chosen = menu.exec(QCursor.pos())
        if chosen is not None and chosen.text() != self.po2_unit_label:
            self.po2_unit_label = chosen.text()
            self._update_calibration_headers()

    def _swap_calibration_columns(self):
        self.lifetime_col = 2 if self.lifetime_col == 1 else 1
        self.o2_col = 1 if self.lifetime_col == 2 else 2
        self._update_calibration_headers()
        if self.calibration_raw_cols is not None:
            self.auto_fit_calibration()

    # --- fitting -----------------------------------------------------------

    def auto_fit_calibration(self):
        """'Fit Data': validates whatever's currently in the calibration
        table (typed in by hand and/or imported - either way), then fits
        the two-site Stern-Volmer model to it, populates the
        fitting-parameter spin boxes with the result, and makes that the
        active calibration."""
        validated = self._read_and_validate_calibration_table(show_errors=True)
        if validated is None:
            return  # a specific, actionable error was already shown above
        tau_pO2 = self.get_calibration_tau_pO2()
        if tau_pO2 is None:
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Warning)
            msg.setText("No calibration data has been entered. Type it into the table (use the "
                        "+ button for more rows) or use 'Import File...' first, or enter "
                        "parameters directly and use 'Fit Parameters' instead.")
            msg.setWindowTitle("Fit Data failed")
            msg.exec()
            return
        tau_data, pO2_data = tau_pO2
        if len(tau_data) < 4:
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Warning)
            msg.setText("Need at least 4 calibration points to fit the two-site model "
                        "(tau0, Ksv1, f1, and Ksv2 - four free parameters).")
            msg.setWindowTitle("Fit failed")
            msg.exec()
            return

        tau0_guess = float(np.max(tau_data))
        # Ksv1/Ksv2 given DIFFERENT starting guesses (not the same value
        # twice) - gives the optimizer a head start toward distinguishing
        # the two sites, rather than converging on a degenerate solution
        # where both end up identical (equivalent to a single-site fit)
        p0 = [tau0_guess, 0.01, 0.85, 0.1]
        bounds = ([1e-6, 1e-8, 1e-6, 1e-8], [np.inf, np.inf, 1.0, np.inf])
        try:
            popt, pcov = curve_fit(two_site_tau, pO2_data, tau_data, p0=p0, bounds=bounds, maxfev=20000)
        except (RuntimeError, ValueError) as e:
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Warning)
            msg.setText(f"Two-site model fit did not converge: {e}")
            msg.setWindowTitle("Fit failed")
            msg.exec()
            return

        self.calibration_fit_result = (popt, pcov)
        tau0, Ksv1, f1, Ksv2 = popt

        # R² of the fit - only meaningful for an actual data fit, so it's
        # computed here (not in fit_parameters_clicked) and cleared whenever
        # the active calibration isn't the result of fitting data
        residuals = tau_data - two_site_tau(pO2_data, tau0, Ksv1, f1, Ksv2)
        ss_res = float(np.sum(residuals ** 2))
        ss_tot = float(np.sum((tau_data - np.mean(tau_data)) ** 2))
        self.calib_r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
        self._update_r_squared_label()

        self.ui.tau0_sb.setValue(tau0)
        self.ui.ksv_sb.setValue(Ksv1)
        self.ui.f_sb.setValue(f1)
        self.ui.ksv2_sb.setValue(Ksv2)

        # automatically make the freshly fitted parameters the active calibration
        self.apply_calibration_params()

    def _update_r_squared_label(self):
        if self.calib_r_squared is not None:
            self.ui.r_squared_value_lbl.setText(f"{self.calib_r_squared:.4f}")
        else:
            self.ui.r_squared_value_lbl.setText("\u2013")

    def _update_f2_label(self):
        # f2 = 1 - f1 is not an independently fitted/entered parameter (the
        # two sites' fractional contributions to the unquenched emission
        # sum to 1 by construction - see two_site_tau's own docstring), so
        # there's no f2 spin box - this just keeps its read-only display in
        # sync with f1, whether f1 changed by typing, by the spinner
        # arrows, or by a fresh fit (f_sb.setValue in auto_fit_calibration
        # triggers this via f_sb's own valueChanged, already connected).
        f1 = self.ui.f_sb.value()
        self.ui.f2_value_lbl.setText(f"{1.0 - f1:.3f}")

    def _align_r_squared_label(self):
        """The fitting-parameter VALUES (tau0, Ksv, f) are shown in
        QDoubleSpinBox widgets, which have their own built-in left inset
        before the actual digits start (a few px - the exact amount
        depends on the current style/theme, so it isn't a fixed, portable
        constant). R\u00b2's own value is a plain QLabel, with no such inset,
        so even with both columns' widgets lined up on the same left
        edge, R\u00b2's text was starting a few px further left than tau0/
        Ksv/f's own digits do - close, but not exactly aligned. Measuring
        one spinbox's actual edit-field sub-control rect via QStyle (the
        correct, always-accurate way to get this, rather than guessing a
        pixel constant that would only happen to be right for one
        particular style) and applying that same inset as a left margin
        on the R\u00b2 label's own contents makes both columns' text start at
        precisely the same x position."""
        spinbox = self.ui.tau0_sb
        opt = QStyleOptionSpinBox()
        opt.initFrom(spinbox)
        edit_rect = spinbox.style().subControlRect(QStyle.CC_SpinBox, opt, QStyle.SC_SpinBoxEditField, spinbox)
        # a handful of minimal/fallback style engines (seen in headless
        # test environments, and possibly some minimal-style setups) report
        # a 0px inset here, which isn't a real style's actual value - in
        # that degenerate case, fall back to a small, typical default
        # rather than leaving the two columns visibly unaligned again
        left_inset = edit_rect.left() if edit_rect.left() > 0 else 3
        self.ui.r_squared_value_lbl.setContentsMargins(left_inset, 0, 0, 0)
        self.ui.f2_value_lbl.setContentsMargins(left_inset, 0, 0, 0)  # same plain-QLabel-vs-spinbox inset mismatch as r_squared_value_lbl above

    def fit_parameters_clicked(self):
        """'Fit Parameters': use tau0/Ksv/f exactly as entered (no fitting
        against imported data). Errors out if they look unset/invalid -
        tau0 <= 0 is physically meaningless for the Stern-Volmer model and
        is what the spin box sits at before anything has ever been entered."""
        tau0 = self.ui.tau0_sb.value()
        Ksv1 = self.ui.ksv_sb.value()
        f1 = self.ui.f_sb.value()
        Ksv2 = self.ui.ksv2_sb.value()
        if tau0 <= 0 or Ksv1 <= 0 or f1 <= 0 or Ksv2 < 0:
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Warning)
            msg.setText("Please enter valid fitting parameters first (\u03c40, Ksv1 and f1 must be greater "
                        "than 0; Ksv2 must be 0 or greater).")
            msg.setWindowTitle("Fit Parameters failed")
            msg.exec()
            return
        self.calib_r_squared = None  # not applicable - these parameters weren't fit to data
        self._update_r_squared_label()
        self.apply_calibration_params()

    def apply_calibration_params(self):
        """Read tau0/Ksv1/f1/Ksv2 from the spin boxes (whether they came from
        auto_fit_calibration or were typed in by hand) and make them the
        active calibration used for the O2 conversion image."""
        tau0 = self.ui.tau0_sb.value()
        Ksv1 = self.ui.ksv_sb.value()
        f1 = self.ui.f_sb.value()
        Ksv2 = self.ui.ksv2_sb.value()
        with self.settings_lock:
            self.calib_params = {"tau0": tau0, "Ksv1": Ksv1, "f1": f1, "Ksv2": Ksv2}
        self.update_sv_plot()
        self.update_sv_ratio_plot()
        self.refresh_o2_image()
        if hasattr(self, "prtl"):
            # a calibration change should also be reflected on the PRTL tab's
            # own lifetime/O2 display (subsequent PRTL acquisitions already
            # pick it up fresh via get_calib_params_snapshot()) - but it
            # must re-render whatever THAT tab is actually showing, not
            # self.rld (Single Acquisition's own "current" measurement).
            # Using self.rld here was silently overwriting the PRTLS tab's
            # own history-slider selection with whatever Single Acquisition
            # happened to be on - e.g. a user browsing to an older
            # measurement there, then setting up a calibration for the
            # first time, would find the PRTLS view had jumped to "most
            # recent" and to O2 mode without them touching that tab at all.
            displayed_n = self.prtl.left_displayed_measurement_number
            rld_to_refresh = next((r for r in self.rld_list if r.measurement_number == displayed_n), None) or self.rld
            self.prtl.update_display(rld_to_refresh, contributes_to_timeseries=False, is_new_acquisition=False)
            self.prtl.backfill_o2_from_new_calibration()

            if self.prtl._running and self.prtl.save_o2_ckb.isChecked() and self.prtl.save_folder:
                # kept current on every change during an active run, not
                # just written once at the start - the same reasoning as
                # ROIs (_save_rois, called from _on_roi_added/_start_sequence):
                # a sequence stopped or interrupted partway through should
                # still leave an accurate record of whatever calibration
                # actually produced its O2 images, not a stale one from
                # before this adjustment.
                try:
                    self.export_calibration_info(os.path.join(self.prtl.save_folder, "calibration_info.json"))
                except Exception as e:
                    print(f"Could not update calibration_info.json: {e}")

    def get_calib_params_snapshot(self):
        """Thread-safe read of the active calibration parameters, used by
        the PRTL tab so it never sees a calibration dict mid-update."""
        with self.settings_lock:
            return dict(self.calib_params) if self.calib_params is not None else None

    def export_calibration_info(self, file_path):
        """Write everything about the currently active calibration - the
        two-site Stern-Volmer formula itself, the raw lifetime/O2
        calibration data if one was imported, plus the fitted/entered
        parameters actually used for O2 conversion - to one JSON file. Used
        by PRTL's 'Save O2 images' option, so a PRTL run's O2 images always
        come with a record of exactly what calibration produced them."""
        import json
        data = {
            "model": {
                "description": "Two-site Stern-Volmer quenching model (Demas, DeGraff & Xu, "
                                "Anal. Chem. 1995, 67, 1377-1380; eqn (3) of Schwendt & Kuhl, "
                                "Analyst 2026, https://doi.org/10.1039/D6AN00122J)",
                "formula": "tau(pO2) = tau0 * ( f1 / (1 + Ksv1 * pO2) + f2 / (1 + Ksv2 * pO2) ), f2 = 1 - f1",
                "variables": {
                    "tau": f"predicted lifetime (\u00b5s) at a given pO2",
                    "tau0": "lifetime (\u00b5s) at zero pO2 (no quenching)",
                    "Ksv1": f"Stern-Volmer quenching constant for site 1 ({self.po2_unit_label}\u207b\u00b9)",
                    "f1": "fractional contribution of site 1 to the unquenched emission (0-1)",
                    "Ksv2": f"Stern-Volmer quenching constant for site 2 ({self.po2_unit_label}\u207b\u00b9)",
                    "f2": "fractional contribution of site 2 (= 1 - f1) - not stored separately, derived from f1",
                    "pO2": f"oxygen level ({self.po2_unit_label})",
                },
            },
            "fit_parameters": self.get_calib_params_snapshot(),
        }
        tau_pO2 = self.get_calibration_tau_pO2()
        if tau_pO2 is not None:
            tau_data, pO2_data = tau_pO2
            data["calibration_data"] = {
                "tau_us": [float(v) for v in tau_data],
                "pO2": [float(v) for v in pO2_data],
                "pO2_unit": self.po2_unit_label,
            }
        with open(file_path, "w") as f:
            json.dump(data, f, indent=2)

    def export_calibration_data_csv(self, file_path):
        """Writes the raw lifetime/pO2 calibration data this calibration's
        fit was actually based on - a plain, Excel-friendly companion to
        calibration_data inside calibration_info.json (same numbers, easier
        to open directly). Only meaningful when the active parameters came
        from fitting real imported data (self.calibration_raw_cols is not
        None) - returns False and writes nothing when they were only ever
        entered/edited directly as fitting parameters, with no underlying
        data to export. Tab-delimited - see _export_plot_data_tables's own
        comment (prtl.py) on why."""
        tau_pO2 = self.get_calibration_tau_pO2()
        if tau_pO2 is None:
            return False
        tau_data, pO2_data = tau_pO2
        with open(file_path, "w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["Lifetime tau (\u00b5s)", f"pO2 ({self.po2_unit_label})"])
            for tau, p in zip(tau_data, pO2_data):
                w.writerow([tau, p])
        return True

    # --- Stern-Volmer plot ---------------------------------------------------

    def update_sv_plot(self):
        canvas = self.ui.sv_plot_canvas
        ax = canvas.axes
        ax.clear()
        canvas.style_axes()

        tau_pO2 = self.get_calibration_tau_pO2()
        has_data = tau_pO2 is not None
        p_max = 250.0

        if has_data:
            tau_data, pO2_data = tau_pO2
            ax.scatter(pO2_data, tau_data, s=28, color=canvas._ACCENT2,
                       edgecolors=canvas._BG, linewidths=0.5, label="Calibration data", zorder=3)
            if len(pO2_data) > 0:
                p_max = max(p_max, float(np.nanmax(pO2_data)) * 1.1)

        if self.calib_params is not None:
            tau0, Ksv1, f1, Ksv2 = (self.calib_params["tau0"], self.calib_params["Ksv1"],
                                     self.calib_params["f1"], self.calib_params["Ksv2"])
            p_fit = np.linspace(0, p_max, 200)
            tau_fit = two_site_tau(p_fit, tau0, Ksv1, f1, Ksv2)
            ax.plot(p_fit, tau_fit, color=canvas._ACCENT, linewidth=2, label="Two-site fit", zorder=2)

        ax.set_xlabel(f"pO2 ({self.po2_unit_label})")
        ax.set_ylabel("Lifetime τ (µs)")
        ax.set_title("Stern-Volmer Two-Site Model")
        # tighten the figure's own margins so there's minimal dead space
        # between the box edges and the title/xlabel
        canvas.fig.tight_layout(pad=0.6)

        legend = None
        if has_data or self.calib_params is not None:
            # Anchored a little inside the axes' right edge (not flush at
            # 1.0) so the legend box itself never overlaps the figure's own
            # right edge; loc='best' would make the parameter box's position
            # unpredictable, so this stays a fixed corner.
            legend = ax.legend(loc="upper right", bbox_to_anchor=(0.96, 0.98),
                                facecolor=canvas._AX_BG, edgecolor=canvas._BORDER, fontsize=8)
            for text in legend.get_texts():
                text.set_color(canvas._FG)

        canvas.draw()  # a real draw is needed before the legend has a queryable extent

        if self.calib_params is not None:
            tau0, Ksv1, f1, Ksv2 = (self.calib_params["tau0"], self.calib_params["Ksv1"],
                                     self.calib_params["f1"], self.calib_params["Ksv2"])
            f2 = 1.0 - f1
            param_text = (f"$\\tau_0$ = {tau0:.3g} µs\n"
                          f"$K_{{sv1}}$ = {Ksv1:.3g} {self.po2_unit_label}$^{{-1}}$, $f_1$ = {f1:.3g}\n"
                          f"$K_{{sv2}}$ = {Ksv2:.3g} {self.po2_unit_label}$^{{-1}}$, $f_2$ = {f2:.3g}")
            if self.calib_r_squared is not None:
                param_text += f"\n$R^2$ = {self.calib_r_squared:.4g}"
            text_x, text_y = 0.97, 0.95
            legend_bbox_axes = None
            if legend is not None:
                try:
                    renderer = canvas.get_renderer()
                    legend_bbox_axes = legend.get_window_extent(renderer=renderer).transformed(ax.transAxes.inverted())
                    text_y = legend_bbox_axes.y0 - 0.03  # just below the legend's bottom edge, whatever its size
                    text_x = (legend_bbox_axes.x0 + legend_bbox_axes.x1) / 2.0  # centered under the legend, not right-edge-aligned
                except Exception:
                    pass
            param_artist = ax.text(text_x, text_y, param_text, transform=ax.transAxes, ha="center", va="top",
                    color=canvas._FG, fontsize=9,
                    bbox=dict(boxstyle="round", facecolor=canvas._AX_BG, edgecolor=canvas._BORDER))
            canvas.draw()  # a real draw is needed before the param box has a queryable extent

            if legend_bbox_axes is not None:
                # The 'round' bbox around the text adds its own padding, so
                # anchoring the text at the legend's centre x does not
                # guarantee the two *boxes'* centres line up exactly -
                # measure both boxes' actual centres and nudge the param
                # box so they match, regardless of font/box padding.
                try:
                    renderer = canvas.get_renderer()
                    param_bbox_axes = param_artist.get_window_extent(renderer=renderer).transformed(ax.transAxes.inverted())
                    legend_center = (legend_bbox_axes.x0 + legend_bbox_axes.x1) / 2.0
                    param_center = (param_bbox_axes.x0 + param_bbox_axes.x1) / 2.0
                    dx = legend_center - param_center
                    if abs(dx) > 1e-6:
                        param_artist.set_position((text_x + dx, text_y))
                        canvas.draw()

                    # a long pO2 unit string (e.g. '% Air Sat') can make the
                    # box wider than the legend, so perfect centering isn't
                    # always possible without spilling past the axes edge -
                    # shift it back fully inside as a last resort instead
                    param_bbox_axes = param_artist.get_window_extent(renderer=canvas.get_renderer()).transformed(ax.transAxes.inverted())
                    shift_x = shift_y = 0.0
                    if param_bbox_axes.x0 < 0.0:
                        shift_x = -param_bbox_axes.x0 + 0.01
                    elif param_bbox_axes.x1 > 1.0:
                        shift_x = 1.0 - param_bbox_axes.x1 - 0.01
                    if param_bbox_axes.y1 > 1.0:
                        shift_y = 1.0 - param_bbox_axes.y1 - 0.01
                    elif param_bbox_axes.y0 < 0.0:
                        shift_y = -param_bbox_axes.y0 + 0.01
                    if shift_x or shift_y:
                        cur_x, cur_y = param_artist.get_position()
                        param_artist.set_position((cur_x + shift_x, cur_y + shift_y))
                        canvas.draw()
                except Exception:
                    pass

    def update_sv_ratio_plot(self):
        """The Stern-Volmer Ratio Plot: \u03c4\u2080/\u03c4 vs pO2 - a standard
        diagnostic for how close the calibration is to ideal (single-site)
        Stern-Volmer behavior, which is a straight line through the
        origin at ratio 1.0; curvature reflects how much the fitted
        two-site model actually deviates from that. Needs a fit (\u03c4\u2080)
        to make sense at all - without one there's no reference lifetime
        to divide by, so this stays blank (axes/labels only) until then,
        even once raw calibration data has been imported."""
        canvas = self.ui.sv_ratio_canvas
        ax = canvas.axes
        ax.clear()
        canvas.style_axes()

        tau_pO2 = self.get_calibration_tau_pO2()
        has_data = tau_pO2 is not None
        p_max = 250.0
        has_fit = self.calib_params is not None

        if has_fit:
            tau0 = self.calib_params["tau0"]
            if has_data:
                tau_data, pO2_data = tau_pO2
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio_data = tau0 / np.asarray(tau_data, dtype=float)
                ax.scatter(pO2_data, ratio_data, s=28, color=canvas._ACCENT2,
                           edgecolors=canvas._BG, linewidths=0.5, label="Calibration data", zorder=3)
                if len(pO2_data) > 0:
                    p_max = max(p_max, float(np.nanmax(pO2_data)) * 1.1)

            Ksv1, f1, Ksv2 = self.calib_params["Ksv1"], self.calib_params["f1"], self.calib_params["Ksv2"]
            p_fit = np.linspace(0, p_max, 200)
            tau_fit = two_site_tau(p_fit, tau0, Ksv1, f1, Ksv2)
            ratio_fit = tau0 / tau_fit
            ax.plot(p_fit, ratio_fit, color=canvas._ACCENT, linewidth=2, label="Two-site fit", zorder=2)

        ax.set_xlabel(f"pO2 ({self.po2_unit_label})")
        ax.set_ylabel("\u03c4\u2080 / \u03c4 (-)")
        ax.set_title("Stern-Volmer Ratio")
        canvas.fig.tight_layout(pad=0.6)

        if has_fit:
            # the ratio is 1.0 (its own minimum) at pO2=0 and rises with
            # pO2, so the upper-left is the one corner the curve/data
            # never crowd - unlike the main SV plot's own upper-right,
            # which is where tau (and so this ratio) is at its highest
            legend = ax.legend(loc="upper left", bbox_to_anchor=(0.04, 0.98),
                                facecolor=canvas._AX_BG, edgecolor=canvas._BORDER, fontsize=8)
            for text in legend.get_texts():
                text.set_color(canvas._FG)

        canvas.draw()

    # --- O2 conversion image -------------------------------------------------

    def refresh_o2_image(self):
        """Recompute the pO2 image for the currently selected measurement
        using the active calibration parameters, and re-render it."""
        if self.calib_params is None:
            self._last_o2_image = None
            self.ui.o2_image_lbl.clear()
            self.ui.o2_image_lbl.setText("No calibration parameters set")
            self.ui.o2_image_lbl.setAlignment(Qt.AlignCenter)
            return

        index = self.ui.calib_measurement_cb.currentIndex()
        if not (0 <= index < len(self.rld_list)):
            self._last_o2_image = None
            self.ui.o2_image_lbl.clear()
            self.ui.o2_image_lbl.setText("No measurement available")
            self.ui.o2_image_lbl.setAlignment(Qt.AlignCenter)
            return

        rld = self.rld_list[index]
        if rld.average_lifetime is None:
            self._last_o2_image = None
            self.ui.o2_image_lbl.clear()
            self.ui.o2_image_lbl.setText("Selected measurement has no decay time image")
            self.ui.o2_image_lbl.setAlignment(Qt.AlignCenter)
            return

        lifetime_img = rld.average_lifetime
        if lifetime_img.ndim == 3 and lifetime_img.shape[2] == 3:
            lifetime_img = lifetime_img[:, :, 0]

        tau0, Ksv1, f1, Ksv2 = (self.calib_params["tau0"], self.calib_params["Ksv1"],
                                self.calib_params["f1"], self.calib_params["Ksv2"])
        self._last_o2_image = two_site_pO2_from_tau(lifetime_img, tau0, Ksv1, f1, Ksv2)
        self.plot_o2_preview()

    def plot_o2_preview(self):
        """Re-render the cached pO2 image with the current min/max display
        range, without recomputing the conversion (same pattern as the other
        preview panels on the Single Acquisition tab)."""
        if self._last_o2_image is None:
            return
        o2_min = self.ui.o2_min_sb.value()
        o2_max = self.ui.o2_max_sb.value()
        # invalid (NaN) pixels are shown at the bottom of the LUT rather than as garbage values
        display_img = np.nan_to_num(self._last_o2_image, nan=o2_min)
        self.ui.o2_image_lbl.set_image(display_img, vmin=o2_min, vmax=o2_max, cmap='plasma')

    def save_o2_image(self):
        """Save the O2 image currently shown on the Calibration tab (for
        the selected measurement, converted with the active calibration)
        into a folder the user picks: the O2 image itself in its own
        subfolder (named after the measurement it's from), plus
        calibration_info.json and calibration_data.csv (the latter only
        when this calibration came from an actual data fit - see
        export_calibration_data_csv's own docstring) at that folder's own
        top level - the same structure/reasoning as every other O2-image
        save path in the app (PRTL's own sequence saves, "Save from
        Import")."""
        if self._last_o2_image is None:
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Warning)
            msg.setText("No O2 image to save.")
            msg.setWindowTitle("Warning")
            msg.exec()
            return
        folder = QFileDialog.getExistingDirectory(self, "Select folder to save into", os.getcwd())
        if not folder:
            return

        index = self.ui.calib_measurement_cb.currentIndex()
        sub_folder_name = f"{self.rld_list[index].measurement_number:04d}" if 0 <= index < len(self.rld_list) else "O2_image"
        sub_folder = os.path.join(folder, sub_folder_name)
        os.makedirs(sub_folder, exist_ok=True)
        cv2.imwrite(os.path.join(sub_folder, "O2_image.tif"), self._last_o2_image)

        try:
            self.export_calibration_info(os.path.join(folder, "calibration_info.json"))
        except Exception as e:
            print(f"Could not write calibration_info.json: {e}")
        try:
            self.export_calibration_data_csv(os.path.join(folder, "calibration_data.csv"))
        except Exception as e:
            print(f"Could not write calibration_data.csv: {e}")

    def add_measurement_to_combos(self, label, jump=True):
        """Keep the Single Acquisition tab's measurement selector and the
        Calibration tab's measurement selector in sync. `jump=False` adds
        the item without moving the current selection - used for PRTL
        acquisitions so a background PRTL run never yanks the combo away
        from whatever measurement the user is currently browsing on the
        Single Acquisition / Calibration tabs."""
        self.ui.select_measurement_cb.addItem(label)
        self.ui.calib_measurement_cb.addItem(label)
        if jump:
            self.ui.select_measurement_cb.setCurrentIndex(self.ui.select_measurement_cb.count() - 1)
            self.ui.calib_measurement_cb.setCurrentIndex(self.ui.calib_measurement_cb.count() - 1)

    MAX_MEASUREMENTS_CACHE = 30  # cap on RLD instances (raw window1/window2/dark frames) held in memory at once

    def add_measurement(self, rld, source_label, jump=True):
        """Register a newly-acquired/loaded RLD instance as a selectable
        measurement on both the Single Acquisition and Calibration tabs -
        used by both a manual acquisition/load and by PRTL, so a PRTL
        acquisition really does show up as e.g. 'measurement 2' there, with
        no copying: the same RLD object (and its numpy arrays) is referenced
        directly, never duplicated.

        Also enforces MAX_MEASUREMENTS_CACHE: once more than that many
        measurements are held, the oldest is evicted (dropped from
        rld_list/both combos) so the raw image arrays it was holding onto
        can be garbage-collected. This is purely an in-memory cache limit -
        anything already written to disk (via Save Measurement / PRTL
        auto-save) is completely unaffected."""
        self.measurement_counter += 1
        rld.measurement_number = self.measurement_counter  # stable, permanent label for this measurement - unlike its position in rld_list, this never shifts when older entries get evicted, so anything that needs to say "measurement #N" (e.g. PRTLS's image titles) should read this, never a list index
        label = f"{self.measurement_counter} ({source_label})"
        rld.keep_plot_record = (source_label != "PRTL")  # see _evict_old_measurements
        self.rld_list.append(rld)
        self.add_measurement_to_combos(label, jump=jump)
        self._evict_old_measurements()

    def _evict_old_measurements(self):
        """Drop the oldest cached measurement(s) once over the cache cap.
        Both combo boxes and rld_list are always kept in lockstep (same
        index removed from all three), so index-based lookups
        (change_measurement_selection, refresh_o2_image, ...) stay valid."""
        while len(self.rld_list) > self.MAX_MEASUREMENTS_CACHE:
            old = self.rld_list[0]
            del self.rld_list[0]
            self.ui.select_measurement_cb.removeItem(0)
            self.ui.calib_measurement_cb.removeItem(0)
            if getattr(old, "keep_plot_record", False) and old.average_lifetime is not None:
                # The raw frames are what the cap is really about, and they
                # are still dropped (this stand-in doesn't reference them) -
                # but the ROI plots (rate-vs-measurement, and a newly drawn
                # ROI's backfill) need only the averaged lifetime image, its
                # timestamp and its number, so keep exactly that. Otherwise
                # those plots silently stopped growing at the cap, since
                # they recompute from scratch over the cached list each
                # time. Deliberately NOT done for PRTL (timelapse)
                # acquisitions: a long run can take thousands of images, and
                # keeping one lifetime image for each would be unbounded -
                # those already feed their plots point-by-point as they
                # arrive. A new object rather than slimming `old` in place,
                # since self.rld may still reference `old` (e.g. selected in
                # the combo while a sequence runs) and must stay saveable.
                self.evicted_measurements.append(types.SimpleNamespace(
                    average_lifetime=old.average_lifetime,
                    start_time_ns=old.start_time_ns,
                    measurement_number=old.measurement_number,
                ))

    def plot_history(self):
        """Every measurement the ROI plots should consider, oldest first:
        the lightweight records of ones already evicted from rld_list (see
        _evict_old_measurements), then rld_list itself. This - not
        rld_list alone - is what plots recompute from, so they keep
        growing past MAX_MEASUREMENTS_CACHE."""
        return self.evicted_measurements + self.rld_list

#endregion


#region Event handler functions

    def validate_delay1_sb(self):
        difference = self.ui.delay1_sb.value() % 0.0625
        if difference > 0:
            if (difference > 0.03125):
                new_value = self.ui.delay1_sb.value() + (0.0625 - difference)
            else:
                new_value = self.ui.delay1_sb.value() - difference                
            self.ui.delay1_sb.setValue(new_value)

    def validate_delay2_sb(self):
        difference = self.ui.delay2_sb.value() % 0.0625
        if difference > 0:
            if (difference > 0.03125):
                new_value = self.ui.delay2_sb.value() + (0.0625 - difference)
            else:
                new_value = self.ui.delay2_sb.value() - difference                
            self.ui.delay2_sb.setValue(new_value)

    def validate_pulse_width_sb(self):
        difference = self.ui.pulse_width_sb.value() % 0.0625
        if difference > 0:
            if (difference > 0.03125):
                new_value = self.ui.pulse_width_sb.value() + (0.0625 - difference)
            else:
                new_value = self.ui.pulse_width_sb.value() - difference                
            self.ui.pulse_width_sb.setValue(new_value)

    def image_tau(self):
        if hasattr(self, "prtl") and self.prtl._running:
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Warning)
            msg.setText("A PRTLS measurement sequence is running. Please use 'Stop Sequence' on the PRTLS tab first.")
            msg.setWindowTitle("PRTL sequence running")
            msg.exec()
            return
        if (len(self.rld_list) >= self.MAX_MEASUREMENTS_CACHE
                and not self.ui.auto_save_ckb.isChecked()
                and not self._cache_cap_warning_shown):
            # Only here (a manual Single Acquisition) - never for a PRTL
            # sequence, whose acquisitions don't go through image_tau, and
            # not when Auto save is on, since then nothing is lost: every
            # image is already on disk. Shown once per session.
            self._cache_cap_warning_shown = True
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Warning)
            msg.setWindowTitle("Older images will be discarded")
            msg.setText(
                f"{self.MAX_MEASUREMENTS_CACHE} measurements are already held in memory. "
                "From now on, each new image taken here discards the oldest one to save memory.\n\n"
                "The ROI plots keep their data points. To keep every image itself, "
                "turn on Auto save or save measurements manually.\n\n"
                "This message will only be shown once."
            )
            msg.exec()
        self.rld = RLD_manager.RLD() # prepare new measurement
        self.extract_gui_inputs()  # Ensure parameters are up to date
        self.rld.attach_hardware(self.camera, self.serial_connection)  # Attach hardware
        if self.rld.run() == -1: # button should be disabled if devices are not connected, but just in case
            # message box to inform user that acquisition failed
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Warning)
            msg.setText("Error: Image acquisition failed. Please check camera and controller connections.")
            msg.setWindowTitle("Error")
            msg.exec()
            return
        self.add_measurement(self.rld, "measured", jump=True)
        print(f"number of measurements in session: {len(self.rld_list)}")
        if self.ui.auto_save_ckb.isChecked():
            # save images to cwd/timestamp folder with yyyy-mm-dd_hh-mm-ss format
            folder = time.strftime("%Y-%m-%d_%H-%M-%S")
            if not os.path.exists(folder):
                os.makedirs(folder)
            self.save_measurement(folder)
        self.plot_preview_images()
        self.refresh_o2_image()  # auto-update the Calibration tab's O2 image to this newest measurement
        if hasattr(self, "prtl"):
            # this measurement is now the "most recent" one - reflect it on the
            # PRTL tab's lifetime/O2 display too (no time-series point: a
            # standalone acquisition here isn't part of a PRTL cycle timeline)
            self.prtl.update_display(self.rld, contributes_to_timeseries=False)

    def load_measurement(self):
        #get image set folder from user. Open folder selection dialog
        data_folder_path = QFileDialog.getExistingDirectory(self, "Select Data Folder", os.getcwd())
        if not data_folder_path:
            return  # User cancelled    
        self.rld = RLD_manager.RLD() 
        load_image_status = self.rld.load_images_from_folder(data_folder_path)

        if load_image_status == 0:
           pass 
        elif not load_image_status:
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Warning)
            msg.setText("Error: No valid image sets found in the selected folder.")
            msg.setWindowTitle("Warning")
            msg.exec()
            return
        elif load_image_status == -1:
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Warning)
            msg.setText("Warning: Unequal number of window1, window2 and/or dark images in folder.")
            msg.setWindowTitle("Warning")
            msg.exec()

        config_path = next((os.path.join(data_folder_path, f) for f in os.listdir(data_folder_path) if f.endswith('.conf')), "")
        config_file_status = self.rld.load_settings_from_file(config_path)

        if config_file_status == 0:
            self.apply_settings_to_gui() 
        else:
            self.config_file_error_popup(config_file_status)

        self.rld.calculate_average_lifetime()

        self.add_measurement(self.rld, "loaded", jump=True)
        print(f"number of measurements in session: {len(self.rld_list)}")

        self.plot_preview_images()
        self.refresh_o2_image()  # auto-update the Calibration tab's O2 image to this newest measurement
        if hasattr(self, "prtl"):
            self.prtl.update_display(self.rld, contributes_to_timeseries=False, is_new_acquisition=False)

    def config_file_error_popup(self, config_file_status):
        if config_file_status == -1:
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Warning)
            msg.setText("Incomplete settings in config file. Using default settings.")
            msg.setWindowTitle("Warning")
            msg.exec()
        elif config_file_status == -2:
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Warning)
            msg.setText("Corrupt config file. Settings left unchanged.")
            msg.setWindowTitle("Error")
            msg.exec()
        elif config_file_status is None:
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Information)
            msg.setText("No .conf file found. Using default settings.")
            msg.setWindowTitle("Info")
            msg.exec()

    def save_lifetime_image(self):
        #todo: enable button only when there is a lifetime image to save
        if self.rld and self.rld.average_lifetime is not None:
            file_path, _ = QFileDialog.getSaveFileName(self, "Save Lifetime Image", "lifetime_image.tif", "TIFF Files (*.tif);;All Files (*)")
            if file_path:
                lifetime_img = self.rld.average_lifetime
                
                cv2.imwrite(file_path, lifetime_img)
        else:
            #pop up QMessageBox to inform user that there is no lifetime image to save
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Warning)
            msg.setText("No decay time image to save.")
            msg.setWindowTitle("Warning")
            msg.exec()

    def save_measurement_folder_dialog(self):
        file_path = QFileDialog.getExistingDirectory(self, "Select Save Directory", os.getcwd())
        if not file_path:
            return  # User cancelled
        self.save_measurement(file_path)

    def save_measurement(self, file_path = None):
        #todo: enable button only when there are images to save

        #save raw images, average lifetime image, and settings.conf
        #probably better to move to RLD manager class later and just pass the file path here (also config file and timestamps)
        if self.rld and self.rld.image_dict and len(self.rld.image_dict.get("window1", [])) > 0 and len(self.rld.image_dict.get("window2", [])) > 0 and len(self.rld.image_dict.get("dark", [])) > 0:
            for i, img in enumerate(self.rld.image_dict.get("window1", [])):
                cv2.imwrite(os.path.join(file_path, f"window1_{i:03d}.tif"), img) 
            for i, img in enumerate(self.rld.image_dict.get("window2", [])):
                cv2.imwrite(os.path.join(file_path, f"window2_{i:03d}.tif"), img) 
            for i, img in enumerate(self.rld.image_dict.get("dark", [])):
                cv2.imwrite(os.path.join(file_path, f"dark_{i:03d}.tif"), img)
            if self.rld.average_lifetime is not None:
                cv2.imwrite(os.path.join(file_path, "lifetime_image.tif"), self.rld.average_lifetime)
                if self.ui.save_o2_image_ckb.isChecked() and self.calib_params is not None:
                    lifetime_img = self.rld.average_lifetime
                    if lifetime_img.ndim == 3 and lifetime_img.shape[2] == 3:
                        lifetime_img = lifetime_img[:, :, 0]
                    tau0 = self.calib_params["tau0"]
                    Ksv1 = self.calib_params["Ksv1"]
                    f1 = self.calib_params["f1"]
                    Ksv2 = self.calib_params["Ksv2"]
                    o2_img = two_site_pO2_from_tau(lifetime_img, tau0, Ksv1, f1, Ksv2)
                    cv2.imwrite(os.path.join(file_path, "O2_image.tif"), o2_img)
                    # a record of exactly what calibration produced this O2
                    # image - same reasoning as every other O2-image save
                    # path in the app (PRTL's own sequence saves, "Save
                    # from Import"); calibration_data.csv is only actually
                    # written when there's real fitted data behind it (see
                    # export_calibration_data_csv's own docstring)
                    try:
                        self.export_calibration_info(os.path.join(file_path, "calibration_info.json"))
                    except Exception as e:
                        print(f"Could not write calibration_info.json: {e}")
                    try:
                        self.export_calibration_data_csv(os.path.join(file_path, "calibration_data.csv"))
                    except Exception as e:
                        print(f"Could not write calibration_data.csv: {e}")
        else:
            msg = QMessageBox()
            msg.setIcon(QMessageBox.Warning)
            msg.setText("No images to save.")
            msg.setWindowTitle("Warning")
            msg.exec()
            return

        #save settings.conf
        #right now, if the settings are loaded from file AFTER acquiring images, the wrong settings are saved.
        config = configparser.ConfigParser()
        config['ImagingParameters'] = {
            'exposure_time_us': str(self.rld.params.exposure_time_us),
            'delay_window1_us': str(self.rld.params.delay_window1_us),
            'delay_window2_us': str(self.rld.params.delay_window2_us),
            'end_delay_us': str(self.rld.params.end_delay_us),
            'pulse_width_us': str(self.rld.params.pulse_width_us),
            'light_intensity': str(self.rld.params.light_intensity),
            'sets_to_acquire': str(self.rld.params.sets_to_acquire),
            'exposures_per_frame': str(self.rld.params.exposures_per_frame),
        }
        with open(os.path.join(file_path, 'settings.conf'), 'w') as configfile:
            config.write(configfile)


        if self.rld.start_time_ns and self.rld.end_time_ns:    # this is not guaranteed to be available if images were loaded from a folder
            #write timestamps to a text file
            with open(os.path.join(file_path, 'timestamps.txt'), 'w') as timestamps_file:
                #start time
                timestamps_file.write(f"Start timestamp: {self.rld.start_time_ns}\n")
                timestamps_file.write(f"End timestamp: {self.rld.end_time_ns}\n")
                timestamps_file.write(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S', self.rld.start_time_localtime)}:{self.rld.start_time_localtime_ms:.3f}\n")
                timestamps_file.write(f"End time: {time.strftime('%Y-%m-%d %H:%M:%S',self.rld.end_time_localtime)}:{self.rld.end_time_localtime_ms:.3f}\n")
                timestamps_file.write("Image acquisition timestamps (window, index, timestamp):\n")
                for key, ts_list in self.rld.image_start_time_dict.items():
                    for index, timestamp in enumerate(ts_list):
                        timestamps_file.write(f"{key}, {index}, {timestamp}\n")

    def save_measurement_prtl(self, rld, folder_path, save_o2=True):
        """Save a single PRTL-loop acquisition to folder_path. Mirrors
        save_measurement(), but takes the RLD instance explicitly (PRTL runs
        acquisitions on a background thread using their own throwaway RLD
        objects, not self.rld) and only includes the O2 image when
        save_o2 is True (PRTL's own 'Save O2 images' toggle) and a
        calibration is active."""
        os.makedirs(folder_path, exist_ok=True)
        if rld and rld.image_dict and len(rld.image_dict.get("window1", [])) > 0 and len(rld.image_dict.get("window2", [])) > 0 and len(rld.image_dict.get("dark", [])) > 0:
            for i, img in enumerate(rld.image_dict.get("window1", [])):
                cv2.imwrite(os.path.join(folder_path, f"window1_{i:03d}.tif"), img)
            for i, img in enumerate(rld.image_dict.get("window2", [])):
                cv2.imwrite(os.path.join(folder_path, f"window2_{i:03d}.tif"), img)
            for i, img in enumerate(rld.image_dict.get("dark", [])):
                cv2.imwrite(os.path.join(folder_path, f"dark_{i:03d}.tif"), img)
            if rld.average_lifetime is not None:
                cv2.imwrite(os.path.join(folder_path, "lifetime_image.tif"), rld.average_lifetime)
                if save_o2:
                    calib = self.get_calib_params_snapshot()
                    if calib is not None:
                        lifetime_img = rld.average_lifetime
                        if lifetime_img.ndim == 3 and lifetime_img.shape[2] == 3:
                            lifetime_img = lifetime_img[:, :, 0]
                        o2_img = two_site_pO2_from_tau(lifetime_img, calib["tau0"], calib["Ksv1"], calib["f1"], calib["Ksv2"])
                        cv2.imwrite(os.path.join(folder_path, "O2_image.tif"), o2_img)

        config = configparser.ConfigParser()
        config['ImagingParameters'] = {
            'exposure_time_us': str(rld.params.exposure_time_us),
            'delay_window1_us': str(rld.params.delay_window1_us),
            'delay_window2_us': str(rld.params.delay_window2_us),
            'end_delay_us': str(rld.params.end_delay_us),
            'pulse_width_us': str(rld.params.pulse_width_us),
            'light_intensity': str(rld.params.light_intensity),
            'sets_to_acquire': str(rld.params.sets_to_acquire),
            'exposures_per_frame': str(rld.params.exposures_per_frame),
        }
        with open(os.path.join(folder_path, 'settings.conf'), 'w') as configfile:
            config.write(configfile)

        if rld.start_time_ns and rld.end_time_ns:
            with open(os.path.join(folder_path, 'timestamps.txt'), 'w') as timestamps_file:
                timestamps_file.write(f"Start timestamp: {rld.start_time_ns}\n")
                timestamps_file.write(f"End timestamp: {rld.end_time_ns}\n")
                timestamps_file.write(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S', rld.start_time_localtime)}:{rld.start_time_localtime_ms:.3f}\n")
                timestamps_file.write(f"End time: {time.strftime('%Y-%m-%d %H:%M:%S', rld.end_time_localtime)}:{rld.end_time_localtime_ms:.3f}\n")
                timestamps_file.write("Image acquisition timestamps (window, index, timestamp):\n")
                for key, ts_list in rld.image_start_time_dict.items():
                    for index, timestamp in enumerate(ts_list):
                        timestamps_file.write(f"{key}, {index}, {timestamp}\n")

    def change_measurement_selection(self):
        #change measurement to selection in combo box
        index = self.ui.select_measurement_cb.currentIndex()
        if 0 <= index < len(self.rld_list):
            self.rld = self.rld_list[index]
            self.apply_settings_to_gui()
            self.plot_preview_images()
            if hasattr(self, "prtl"):
                # let the user browse older cached measurements from the
                # Single Acquisition tab and see them reflected on the PRTL
                # tab's image panels too (never adds a time-series point -
                # that only happens for measurements taken live by PRTL)
                self.prtl.update_display(self.rld, contributes_to_timeseries=False, is_new_acquisition=False)
    
    def clear_measurements(self):
        self.rld_list = []
        self.evicted_measurements = []
        self.ui.select_measurement_cb.clear()
        self.ui.calib_measurement_cb.clear()
        self.rld = RLD_manager.RLD() 
        self.plot_preview_images()
        self.refresh_o2_image()
        if hasattr(self, "prtl"):
            self.prtl.clear_all()  # previously left PRTLS's own image displays, ROIs, and all four plots showing stale data that no longer corresponded to anything in rld_list

    def clear_selected_measurement(self):
        index = self.ui.select_measurement_cb.currentIndex()
        if 0 <= index < len(self.rld_list):
            del self.rld_list[index]
            self.ui.select_measurement_cb.removeItem(index)
            self.ui.calib_measurement_cb.removeItem(index)
            if self.rld_list:
                new_index = min(index, len(self.rld_list) - 1)
                self.rld = self.rld_list[new_index]
                self.ui.select_measurement_cb.setCurrentIndex(new_index)
                self.ui.calib_measurement_cb.setCurrentIndex(new_index)
            else:
                self.rld = RLD_manager.RLD() 
            self.plot_preview_images()
            self.refresh_o2_image()

    def load_settings(self):
        config_path, _ = QFileDialog.getOpenFileName(self, "Load Settings File", os.getcwd(), "Config Files (*.conf);;All Files (*)")
        if not config_path:
            return
        #perhaps best to create new RLD instance here to avoid conflicts with existing images/parameters... at least if the current instance contains images...
        config_file_status = self.rld.load_settings_from_file(config_path)
        if config_file_status == 0:
            self.apply_settings_to_gui() 
        else:
            self.config_file_error_popup(config_file_status)

    def save_settings(self):
        file_path, _ = QFileDialog.getSaveFileName(self, "Save Settings File", "settings.conf", "Config Files (*.conf);;All Files (*)")
        if not file_path:
            return
        self.extract_gui_inputs()
        config = configparser.ConfigParser()
        config['ImagingParameters'] = {
            'exposure_time_us': str(self.rld.params.exposure_time_us),
            'delay_window1_us': str(self.rld.params.delay_window1_us),
            'delay_window2_us': str(self.rld.params.delay_window2_us),
            'end_delay_us': str(self.rld.params.end_delay_us),
            'pulse_width_us': str(self.rld.params.pulse_width_us),
            'light_intensity': str(self.rld.params.light_intensity),
            'sets_to_acquire': str(self.rld.params.sets_to_acquire),
            'exposures_per_frame': str(self.rld.params.exposures_per_frame),
        }
        with open(file_path, 'w') as configfile:
            config.write(configfile)

#endregion

    def extract_gui_inputs(self):
        """Extract user inputs from GUI spinboxes and store them in an ImagingParameters instance."""
        params = ImagingParameters(
            exposure_time_us=self.ui.exposure_sb.value(),
            delay_window1_us=self.ui.delay1_sb.value(),
            delay_window2_us=self.ui.delay2_sb.value(),
            end_delay_us=self.ui.end_delay_sb.value(),
            pulse_width_us=self.ui.pulse_width_sb.value(),
            light_intensity=self.ui.light_intensity_sb.value(),
            sets_to_acquire=self.ui.sets_to_acquire_sb.value(),
            exposures_per_frame=self.ui.exposures_per_frame_sb.value(),
        )
        # safety net: a new, fully-built params object is swapped in under a
        # lock (rather than mutating fields in place) so a PRTL background
        # acquisition reading self.rld.params always sees either the
        # complete old set or the complete new set, never a half-updated one.
        with self.settings_lock:
            self.rld.params = params
        #print("Extracted parameters:", params)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    mainWindow = MainWindow()
    mainWindow.ui.show()  # Show the loaded UI
    sys.exit(app.exec())